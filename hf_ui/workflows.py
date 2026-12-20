"""Background job wrappers: the server-side machinery behind the runner's
jobs — record mutation, state persistence, error scrubbing.

Arch Major 2: moved out of server.py so the app-assembly module keeps
only routes/middleware/lifespan. These bodies run in the JobRunner's
worker threads (the ThreadPoolExecutor), never on the request path.
"""
import copy
import logging
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from . import audit, config, discovery
from . import state as state_mod
from .local_dir import check_hot_artifact_destination
from .records import MUTATING_STATUSES
from .sizes import hot_size, record_size
from .sources import get_source
from .update_checks import CHECK_INTERVAL_SECONDS, check_record
from .util import scrub_error

log = logging.getLogger("hf_ui.workflows")

# Truncation cap for persisted error strings (named so the magic
# [:500] slice has a single owner — Linting N2; ERR_RESPONSE_MAX — the
# HTTP-response-surface cap — lives in util.py — Arch Major 2).
ERR_MESSAGE_MAX = 500   # state.json `message`/`error` fields

# Themed review (Arch M2 + Tests m2): sleep between the import-all
# job's in-place retries of a 429 budget-exhausted item. The shared
# REMOTE_LOOKUP_SEM contention is usually transient (concurrent UI
# traffic drains its slots within seconds), so one short fixed delay
# between attempts is enough; tests monkeypatch this to 0.
IMPORT_RETRY_DELAY_SECONDS = 2

# R8-LintM6: error scrubbing moved to util.scrub_error (was workflows' own
# underscore-private that server.py imported across the package).


# ---------------------------------------------------------------------------
# Job wrappers (run in the ThreadPoolExecutor; never crash the server)
# ---------------------------------------------------------------------------

def _emit_changed(record_id: str, before: dict | None,
                  after_fields: dict, *, actor: str = "anonymous",
                  action: str = "fields.changed") -> None:
    """The state-change audit event for `after_fields` (field -> new
    value) applied on top of the record's pre-update copy `before`
    — emits only the fields that actually CHANGED (a no-op settle
    writes nothing). Never raises (audit.record's contract)."""
    if before is None:
        return
    changes = {k: (before.get(k), v) for k, v in after_fields.items()
               if before.get(k) != v}
    if not changes:
        return
    model = {"id": record_id}
    if before.get("name"):
        model["name"] = before["name"]
    audit.record("state-change", action, actor=actor, model=model,
                 changes=changes)


def _persist_sizes(record_id: str, actor: str = "anonymous") -> None:
    """H6: persist size_bytes/hot_size_bytes on completion so the 5 s poll
    does not have to re-walk every model directory. A persisted 0 is a
    measured zero (genuinely empty model) and stops future re-walks (F10);
    an unmeasurable size (None) is no longer persisted as a fake 0."""
    st = state_mod.store()
    # Ponytail S1: fetch once — the old code took two full record copies
    # of the same data (the None-check copy + the use copy).
    rec = st.get(record_id)
    if rec is None:
        return
    try:
        fields = {}
        sz = record_size(rec)
        # Arch m11: None means "not yet measured" — persisting a fake 0
        # would stop every future re-walk.
        if sz is not None:
            fields["size_bytes"] = sz
        # H-1 pass re-review: hot_size() can now return None too
        # (unmeasurable head) — same treatment: an unmeasurable hot
        # size is NOT persisted (the poll path's TTL cache re-derives
        # it), so no fake '0 B' and no stale value is frozen into
        # state.json.
        hot_sz = hot_size(rec) if rec.get("hot") else 0
        if hot_sz is not None:
            fields["hot_size_bytes"] = hot_sz
        # Round-14 review: an unmeasurable-everything hot record yields an
        # EMPTY fields dict — skip the update entirely instead of paying a
        # full serialize+fsync state save that changes no field.
        if fields:
            st.update(record_id, **fields)
            _emit_changed(record_id, rec, fields, actor=actor)
    except Exception:
        log.exception("%s: size persistence failed", record_id)


def _apply_job_changes(record_id: str, before: dict, after: dict,
                       actor: str = "anonymous") -> None:
    """Persist only the fields the job changed (Arch M1).

    A whole-record upsert written from the job-start snapshot would clobber
    concurrent field updates (e.g. update_available written by a check_one
    that ran mid-download). Re-read current state and write only the
    job's delta; drop the result entirely if the record was removed
    mid-job (H5: no resurrecting stale copies).

    `status` is deliberately EXCLUDED from the delta: both jobs that call
    this settle their terminal status explicitly afterwards
    (_persist_job_success / _settle_error), and those runs are ordered
    AFTER _persist_sizes (MEDIUM-2: 'measure + persist sizes BEFORE
    settling status=done'). Letting the delta write status='done' early
    broke exactly that invariant — a poll (or the e2e poll-wait) could
    observe done in the window before the sizes landed and read
    size_bytes=None (CI failure 2026-12-10). The transient job status
    ('downloading'/'making_hot'/'updating') stays visible until the
    settle, which is also the honest UI state while a hot resync is
    still running."""
    st = state_mod.store()
    if st.get(record_id) is None:
        log.warning("%s: record removed mid-job, dropping result", record_id)
        return
    changed = {k: v for k, v in after.items()
               if k != "status" and before.get(k) != v}
    if changed:
        st.update(record_id, **changed)
        # The delta's own values are the after side; the pre-job
        # snapshot is the before side.
        _emit_changed(record_id, before, changed, actor=actor)


def _persist_job_success(record_id: str, record: dict,
                         extra: dict | None = None,
                         actor: str = "anonymous") -> None:
    """Persist the job's terminal state explicitly (F1).

    The status/message a job settles to ("done" + cleared message) can be
    EQUAL to the pre-job snapshot values — e.g. an update on an already-
    done record, where before.status == after.status == "done" — so
    `_apply_job_changes()`' delta drops them while the store still holds
    the transient status ("updating"/"making_hot") written at job start.
    Without this write the record would sit busy forever (409 on
    DELETE/UPDATE/MAKE-HOT/check until a restart).
    """
    st = state_mod.store()
    cur = st.get(record_id)
    if cur is None:
        return  # removed mid-job — nothing to settle
    fields = {"status": "done", "message": record.get("message", ""),
              "error": None, "error_op": None}
    if extra:
        fields.update(extra)
    st.update(record_id, **fields)
    _emit_changed(record_id, cur, fields, actor=actor,
                  action="status.changed")


def _settle_error(record_id: str, message: str,
                  op: str | None = None,
                  actor: str = "anonymous") -> None:
    """R8-S1: the shared job error-settle tail (was triplicated across
    job_download/job_make_hot/job_delete, plus job_download's
    hot-resync settle). Writes status="error" + message + error in one
    update; no-ops when the record was removed mid-job (H5: no
    resurrecting stale copies). Callers pass the ALREADY-scrubbed +
    truncated message.

    `op` tags WHICH job failed (error_op: "download" / "make_hot" /
    "delete") so the make-hot route can distinguish a failed make-hot
    (safe to retry — the sources re-validate the cold copy) from a
    failed download (must retry the download first — Bugs MEDIUM-1).
    Job-start updates and _persist_job_success clear the tag."""
    st = state_mod.store()
    cur = st.get(record_id)
    if cur is not None:
        fields = {"status": "error", "message": message, "error": message,
                  "error_op": op}
        st.update(record_id, **fields)
        _emit_changed(record_id, cur, fields, actor=actor,
                      action="status.changed")


def job_download(record_id: str, updating: bool = False,
                 actor: str = "anonymous") -> None:
    """Run the download job for `record_id` on a worker thread (updating
    =True re-downloads the latest version instead of the first fetch).

    Guarantees the caller (the job queue) a function that never raises:
    every failure — including an unknown `source` value in a hand-edited
    state.json — settles on the record as status="error" + a scrubbed,
    truncated message tagged error_op="download", and the measured
    (possibly partial) size is persisted either way. A record deleted
    mid-job ends the job quietly: no resurrect, no error write.
    Success goes through _apply_job_changes + _persist_sizes +
    _persist_job_success, in that order."""
    st = state_mod.store()
    record = st.get(record_id)
    if not record:
        log.warning("%s: record gone before job start", record_id)
        return
    label = record.get("repo_id") or record.get("name") or record_id
    # F10: get_source() inside the try — an unknown source value (e.g. in a
    # hand-edited state.json) must end in status="error", not silently
    # leave the record "pending"/busy forever.
    status = "updating" if updating else "downloading"
    st.update(record_id, status=status, message=f"{status}...", error=None,
              error_op=None)
    # R6-Arch-3: deepcopy — a shallow `dict(record)` leaves nested
    # structures (record["files"]) aliased between before/after, so a
    # source that mutates them in place makes the delta comparison see
    # identical objects and silently drop the change from state.json.
    before = copy.deepcopy(record)
    try:
        src = get_source(record["source"])
        # Ponytail D1: the base-class start_update shim is gone — an
        # update IS a re-download of the latest version.
        # Arch M3 / Bugs LOW-3 (round-12 review, queued pass): the
        # progress SINK — the source reports progress through this
        # callback and the JOB layer persists it under the canonical
        # store key (record_id), never record["id"]. The source layer
        # no longer touches the state singleton at all (see
        # ModelSource.start_download's contract).
        def _report_progress(message: str) -> None:
            """Progress sink: lands the source's phase/percent text in the
            record's poll-visible `message`, keyed by record_id (the store
            key) rather than record["id"] — transient, never persisted as
            a terminal state."""
            st.update(record_id, message=message)

        src.start_download(record, on_progress=_report_progress)
        _apply_job_changes(record_id, before, record, actor=actor)
        # R6-B1: updating a HOT model re-downloads into the COLD root
        # only — without this the hot copy (what downstream consumers
        # actually load) silently keeps serving the old snapshot while
        # status=done + update_available=False affirms "HOT and up to
        # date". `before` is the pre-job snapshot, so before["hot"] is
        # the pre-update hot state.
        if before.get("hot"):
            # R6-B1: the hot copy must serve what the download just
            # wrote. All three combos resync through make_hot now:
            # cache-mode re-verifies the hot cache (snapshot_download
            # against $HF_HOME_HOT), and a local_dir record (hot since
            # destination-dir make-hot was introduced) re-seeds the hot
            # snapshots from the just-refreshed destination dir.
            try:
                # C1 (themed review): the resync calls src.make_hot,
                # so it needs the same destination-side gate as
                # job_make_hot — the artifact is derived from the
                # persisted local_dir (no route-time check has ever
                # seen it). A refusal flows into the existing settle
                # below ("update applied to cold copy but hot resync
                # failed: hot resync refused: ..."), keeping hot=True:
                # the cold update succeeded, the stale hot copy is
                # still the last working copy.
                reason = check_hot_artifact_destination(st, record)
                if reason is not None:
                    raise RuntimeError(f"hot resync refused: {reason}")
                # Perf-F2 (themed review, round 2): forward the job's
                # progress sink so the (now hours-long) hot resync
                # reports progress on /update and /redownload instead
                # of zero progress.
                src.make_hot(record, on_progress=_report_progress)
            except Exception as e:  # noqa: BLE001 — job boundary: settle, never re-raise
                # R6-B1: the cold update already succeeded — settle
                # from the scrubbed exception text only (make_hot may
                # have partially mutated `record`), and keep
                # hot=True: the stale hot copy is still the last
                # working copy (recover via re-running update, or
                # delete + re-make-hot).
                msg = ("update applied to cold copy but hot resync "
                       "failed: " + scrub_error(e))[:ERR_MESSAGE_MAX]
                # Security L-1: scrub the traceback (same treatment
                # as the outer except below).
                log.error("%s: hot resync failed:\n%s", label,
                          scrub_error(traceback.format_exc()))
                # R8-S1: shared error-settle tail (msg is already
                # scrubbed + truncated above). No op tag: the record
                # is hot=True here, so the make-hot route can never
                # be reached for it — the recovery path is re-running
                # the update.
                _settle_error(record_id, msg, actor=actor)
                _persist_sizes(record_id, actor=actor)
                return
        # MEDIUM-2: measure + persist sizes BEFORE settling status=done —
        # _persist_sizes() re-reads the record via st.get() and no-ops if
        # it is gone; persisting "done" first would leave a record that
        # was deleted mid-success without its measured size ever stored.
        _persist_sizes(record_id, actor=actor)
        # F1: explicitly persist the terminal status/message (see above).
        # F5: a successful update has by definition caught the record up
        # to date — clear the "new version" badge it was driven by.
        _persist_job_success(
            record_id, record,
            {"update_available": False} if updating else None,
            actor=actor)
        log.info("%s: %s done", label, status)
    except Exception as e:  # noqa: BLE001 — job wrapper: settle, never re-raise
        # Security L-1: scrub the traceback before it hits the log —
        # requests exceptions can embed URLs with token=..., while the
        # state.json values below already go through scrub_error().
        log.error("%s: %s failed:\n%s", label, status,
                  scrub_error(traceback.format_exc()))
        # R8-S1: shared error-settle tail (arg already scrubbed +
        # truncated).
        _settle_error(record_id, scrub_error(e)[:ERR_MESSAGE_MAX],
                      op="download", actor=actor)
        # Perf M-1 / Arch M1: persist the (partial) size on the failure
        # path too — otherwise size_bytes stays None and every 5 s poll
        # re-walks the model directory forever.
        _persist_sizes(record_id, actor=actor)


def job_make_hot(record_id: str, actor: str = "anonymous") -> None:
    """Run the make-hot job for `record_id`: hand the record to the
    source's make_hot so the serving copy under $HOT_MODEL_ROOT exists,
    after check_hot_artifact_destination has approved that destination.

    Never raises either: a policy refusal or any source failure settles
    status="error" + scrubbed message with error_op="make_hot" (what
    makes the make-hot route offer a retry), and sizes are persisted on
    the failure path too. A record deleted mid-job ends the job quietly.
    The record's `hot` flag ends up wherever src.make_hot got to — a
    partial pass is reported, not rolled back."""
    st = state_mod.store()
    record = st.get(record_id)
    if not record:
        return
    # Bugs F2 (themed review, round 4): a RETRY after a failed
    # make-hot fetches a record whose persisted message is the
    # previous failure ("make hot failed: ..."). _persist_job_success
    # settles "message" from THIS dict, so the stale message would
    # ride status=done into state.json — and the source's falsy-only
    # notices (the offline-skip notice) would be suppressed by it.
    # Clear the dict's message at job start (the store-side
    # "making_hot..." write below is the transient status, not the
    # terminal value).
    record["message"] = ""
    label = record.get("repo_id") or record.get("name") or record_id
    # F10: get_source() inside the try (same rationale as job_download).
    st.update(record_id, status="making_hot", message="making hot...",
              error=None, error_op=None)
    # R6-Arch-3: same deepcopy rationale as job_download.
    before = copy.deepcopy(record)
    try:
        src = get_source(record["source"])

        # Progress sink (UI request: more status messages): the source
        # reports make-hot phase/progress events ('copying cold cache...',
        # '<file>: N%' during the hot-cache download pass) straight into
        # the record's poll-visible message — same protocol as
        # job_download's _report_progress.
        def _report_progress(message: str) -> None:
            """Progress sink (same protocol as job_download's): the
            source's make-hot phase text becomes the record's poll-visible
            `message` until the job's terminal write replaces it."""
            st.update(record_id, message=message)

        # C1 (themed review): validate the make-hot ARTIFACT
        # destination (derived from the persisted local_dir — see
        # check_hot_artifact_destination) BEFORE src.make_hot merges
        # into it. The raise flows into the existing except below, so
        # the refusal settles "make hot failed: <reason>" with
        # op="make_hot" — retryable once the user resolves the
        # collision (the make-hot route accepts error_op="make_hot"
        # records for retry).
        reason = check_hot_artifact_destination(st, record)
        if reason is not None:
            log.error("%s: make-hot refused: %s", label, reason)
            raise RuntimeError(reason)
        src.make_hot(record, on_progress=_report_progress)
        _apply_job_changes(record_id, before, record, actor=actor)
        # MEDIUM-2: measure + persist sizes BEFORE settling status=done —
        # _persist_sizes() re-reads the record via st.get() and no-ops if
        # it is gone; persisting "done" first would leave a record that
        # was deleted mid-success without its measured size ever stored.
        _persist_sizes(record_id, actor=actor)
        # F1: explicitly persist the terminal status/message.
        _persist_job_success(record_id, record, actor=actor)
        log.info("%s: make-hot done", label)
    except Exception as e:  # noqa: BLE001 — job wrapper: settle, never re-raise
        # Security L-1: scrub the traceback (same treatment as job_download).
        log.error("%s: make-hot failed:\n%s", label,
                  scrub_error(traceback.format_exc()))
        # R8-S1: shared error-settle tail (message already scrubbed +
        # truncated).
        _settle_error(record_id,
                      f"make hot failed: {scrub_error(e)}"[:ERR_MESSAGE_MAX],
                      op="make_hot", actor=actor)
        _persist_sizes(record_id, actor=actor)   # Perf M-1 / Arch M1


def job_delete(record_id: str, actor: str = "anonymous") -> None:
    """F10 (review High #2) + R12-BugsL2 (round-12 review Bugs LOW-2):
    an unknown/corrupt `source` value in state is settled OUT instead
    of leaving the record stuck in status="deleting" forever — and
    because there is nothing source-specific to clean up for a source
    this build doesn't know, the record is REMOVED (pre-F10 it got
    stuck 'deleting'; F10 settled it status='error', but the DELETE
    route accepts error-state records for retry, so EVERY retry
    settled error identically and the record could never be deleted
    via the API — manual state.json surgery only)."""
    st = state_mod.store()
    record = st.get(record_id)
    if not record:
        return
    label = record.get("repo_id") or record.get("name") or record_id
    st.update(record_id, status="deleting", message="deleting...",
              error=None, error_op=None)
    try:
        # F10: get_source() inside the try (sibling-wrapper contract).
        # R12-BugsL2: .get() — a record MISSING the key entirely
        # (hand-edited state.json) is the same unknown-source class.
        src = get_source(record.get("source"))
    except ValueError:
        # R12-BugsL2 (Bugs LOW-2): unknown source -> remove the record
        # outright instead of settling status='error' (see the
        # docstring: the error-settle was a retry loop that could
        # never succeed via the API).
        st.remove(record_id)
        log.info("%s: removed record with unknown source %r "
                 "(nothing source-specific left to clean)",
                 record_id, record.get("source"))
        return
    try:
        # C1 (themed review): validate the make-hot ARTIFACT the
        # delete's rmtree would remove (derived from the persisted
        # local_dir — see check_hot_artifact_destination). A refusal
        # settles "delete failed: <reason>" with op="delete" through
        # the existing except below: the record stays (retryable once
        # the user resolves the collision) and NOTHING is rmtree'd.
        reason = check_hot_artifact_destination(st, record)
        if reason is not None:
            raise RuntimeError(reason)
        src.start_delete(record)
    except Exception as e:  # noqa: BLE001 — job wrapper: settle, never re-raise
        # Security L-1: scrub the traceback (same treatment as job_download).
        log.error("%s: delete failed:\n%s", label,
                  scrub_error(traceback.format_exc()))
        # R8-S1: shared error-settle tail (message already scrubbed +
        # truncated).
        _settle_error(record_id,
                      f"delete failed: {scrub_error(e)}"[:ERR_MESSAGE_MAX],
                      op="delete", actor=actor)
        return
    st.remove(record_id)
    # Discovery-listing invalidation: without it the deleted model kept
    # showing in the UI's 'unmanaged on disk' panel for up to 30 s (the
    # DISCOVER_LIST_TTL window) — indistinguishable from 'delete didn't
    # remove everything'. Bust the cache so the next poll re-lists disk.
    discovery.invalidate_discover_listing()
    log.info("%s: deleted", label)
    # Arch M2 / F9: mid-operation GC removed here (unlocked race +
    # worker-thread cost) — orphaned hot blobs wait for the startup pass
    # (see _gc_orphaned_hot_blobs docstring).


def job_check_all(force: bool = False, actor: str = "anonymous") -> None:
    """F-6: run the all-models update check as a tracked background job
    instead of synchronously in a request thread (no per-model <=30 s remote
    calls blocking the API, no thread-pool pinning).

    `actor` is the enqueuer (threaded through jobs.JobRunner.submit)
    — it attributes this job's job-lifecycle audit events (jobs.py)
    AND rides into every per-model ``update_checks.check_record`` call
    below, which emits its own state-change audit event when a check
    changes a field.

    Arch M2 / Perf F3: records in a busy status are skipped (their files
    are being mutated), checks fan out to a bounded pool instead of
    sequentially pinning one of the two job-pool workers, and the shared
    HfApi client comes from sources/huggingface._hf_api() (R8-LintM1:
    module-private in sources/huggingface.py — update_checks.py has no
    _hf_api).

    Note (Perf M-2 / Arch Minor 7): this job holds ONE of the two
    job-pool workers while the nested 4-thread pool runs, with
    linearly-scaling worst-case duration. At LAN scale (a few dozen
    models, 6 h throttle) this is accepted; move it to a dedicated
    executor if the library grows.
    """
    st = state_mod.store()
    now = time.time()
    due: list[tuple[str, dict]] = []
    skipped = 0
    for mid, rec in st.models().items():
        if rec.get("status") in MUTATING_STATUSES:
            skipped += 1
            continue
        if not force and rec.get("last_update_check"):
            try:
                ts = datetime.fromisoformat(rec["last_update_check"]).timestamp()
                if now - ts < CHECK_INTERVAL_SECONDS:
                    skipped += 1
                    continue
            # R6-Sec-L2a: a hand-edited state.json can hold a
            # non-string last_update_check — fromisoformat() then raises
            # TypeError, and only ValueError was caught, aborting the
            # whole check-all job (job exceptions are never retrieved).
            except (ValueError, TypeError):
                pass
        due.append((mid, dict(rec)))
    checked = 0
    if due:
        # Round-13 (Arch Medium-3) + themed review (Arch M1): pool
        # width from the shared WIDTH constant — this pool is its own
        # INDEPENDENT limiter (the third one, built at the same width
        # as _CHECK_SEM and REMOTE_LOOKUP_SEM; worst case ~3x width
        # concurrent remote calls, each limiter enforcing its own cap).
        with ThreadPoolExecutor(
                max_workers=config.MAX_CONCURRENT_REMOTE_CALLS,
                thread_name_prefix="check") as pool:
            for fut in [pool.submit(check_record, r, mid, actor=actor)
                        for mid, r in due]:
                try:
                    fut.result()
                    checked += 1
                except Exception:
                    log.exception("check-all: a model check raised")
    log.info("check-all done: %d model(s) checked, %d skipped (busy/throttled)",
             checked, skipped)


def job_import_all(actor: str = "anonymous") -> None:
    """F-6: import-everything runs as a tracked background job —
    never synchronously on the request path — because each Civitai
    item can cost up to ~30 s of remote metadata fetches.

    `actor` is accepted (and unused here) so the runner can pass the
    enqueuer through uniformly — see job_check_all's note on the
    per-item audit scope (each imported record's creation is observable
    via the record itself in state.json; this job's queued/started/
    finished events cover the batch run).

    Sequential by design (no nested pool): REMOTE_LOOKUP_SEM admits
    MAX_CONCURRENT_REMOTE_CALLS (4) concurrent remote lookups, so a
    parallel loop WOULD get some remote parallelism — the honest
    rationale is scale, not the semaphore: at LAN scale (a handful of
    unmanaged dirs) sequential best-effort import is the simpler,
    ordered, log-readable choice, and the shared remote-lookup
    semaphore still bounds the worst case. (Themed review, Perf #3:
    the old wording claimed the semaphore "already caps global
    remote-call concurrency, so a parallel loop would not buy remote
    parallelism" — inaccurate; parallelization was rated optional at
    this scale and stays off.)

    Each item goes through discovery.import_one() — the same core the
    single-import route uses: expected preconditions (already tracked,
    not on disk, budget exhausted) arrive as ImportRefusal, not
    exceptions, and the refusal's STATUS CODE classifies the counter
    (409 already-tracked = skipped; anything else = failed — themed
    review, Arch Medium-4: not the reason text). A 429 refusal is the
    one counter-classification exception: the shared REMOTE_LOOKUP_SEM
    budget saturated by CONCURRENT UI traffic is transient contention,
    not a permanent failure of the item, so the job retries the same
    import_one() call in place — up to 2 retries (3 attempts total),
    sleeping IMPORT_RETRY_DELAY_SECONDS between attempts — and only a
    429 that PERSISTS through the retries counts as failed (themed
    review, Arch M2 + Tests m2). An UNEXPECTED
    exception from the import core is logged (message scrubbed —
    exception text may embed secrets) and the loop continues: one bad
    item must never abort the rest.

    An EMPTY discovery list is the job's own business now (themed
    review, Perf #2: the route's pre-request-path pre-check is gone —
    see import_all_discovered): the loop is a no-op and the summary
    line carries the "nothing to import" wording.

    At job start: snapshot the current tracked sets via
    discovery.tracked_sets() (record ids / repo_ids / civitai_dirs —
    the single owner of the derivation, themed review, Arch Minor-6)
    and take the discovery list from that snapshot — the same inputs
    GET /api/models uses.
    """
    st = state_mod.store()
    sets = discovery.tracked_sets(st.models(strip_files=True))
    items = discovery.discover_untracked(sets["repo_ids"],
                                         sets["civitai_dirs"],
                                         sets["ids"],
                                         sets["local_dirs"])
    imported = skipped = failed = 0
    for item in items:
        # Themed review (Lint): both .get()s can be absent/None (a
        # hand-built discovery item) — fall back to "?" so log lines
        # never read "import-all: None raised".
        label = item.get("repo_id") or item.get("model_dir") or "?"
        # Destination-dir rows (UI request): the repo id is not
        # recoverable from loose files, so bulk import cannot settle
        # them — they need the import panel's 'org/repo' prompt. Skip
        # (counted skipped, not failed: nothing went wrong), leaving
        # them in the panel for a per-row import.
        if item.get("source") == "huggingface" and item.get("dest_dir") \
                and not item.get("repo_id"):
            skipped += 1
            log.info("import-all: %s: destination dir needs a repo id; "
                     "import it from the panel", item["dest_dir"])
            continue
        try:
            rec, refusal = discovery.import_one(
                st, item["source"],
                repo_id=item.get("repo_id"), model_dir=item.get("model_dir"))
            # Themed review (Arch M2 + Tests m2 + Perf F1 nuance): a
            # 429 refusal is the shared REMOTE_LOOKUP_SEM budget
            # saturated by CONCURRENT UI traffic — transient
            # contention, not a permanent failure of THIS item — so
            # the old "everything else = failed" counter labeled
            # contention permanent. Retry the same import_one() call
            # in place: up to 2 retries (3 attempts total), sleeping
            # IMPORT_RETRY_DELAY_SECONDS between attempts so the
            # concurrent callers can drain their budget slots.
            # Contention that PERSISTS through the retries is
            # genuinely worth surfacing -> counts failed below
            # (the warning-log path, unchanged).
            retries = 0
            while rec is None and refusal.status_code == 429 \
                    and retries < 2:
                retries += 1
                log.info("import-all: %s: remote-lookup budget "
                         "exhausted (429); retry %d/2 in %d s",
                         label, retries, IMPORT_RETRY_DELAY_SECONDS)
                time.sleep(IMPORT_RETRY_DELAY_SECONDS)
                rec, refusal = discovery.import_one(
                    st, item["source"],
                    repo_id=item.get("repo_id"),
                    model_dir=item.get("model_dir"))
            if rec is not None:
                imported += 1
            elif refusal.status_code == 409:
                # "model already tracked" — a concurrent single-import
                # between snapshot and this item: benign.
                skipped += 1
                log.info("import-all: %s already tracked; skipping", label)
            else:
                failed += 1
                log.warning("import-all: %s not imported: %s",
                            label, refusal.reason)
        except Exception as e:  # noqa: BLE001 — per-item: count failed, keep sweeping
            # util.scrub_error — exception text may embed secrets.
            # Themed review (Arch Medium-5): log.exception() appends the
            # RAW traceback (unscrubbed str(e)) after the formatted
            # message — defeating the scrub. Log the scrubbed traceback
            # text explicitly instead.
            failed += 1
            tb = "".join(traceback.format_exception(e))
            log.error("import-all: %s raised:\n%s", label, scrub_error(tb))
    log.info("import-all done: %d imported, %d skipped (already tracked), "
             "%d failed%s",
             imported, skipped, failed,
             " (nothing to import)" if not items else "")
