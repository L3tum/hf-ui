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

from . import config, stats
from . import state as state_mod
from .records import MUTATING_STATUSES
from .sources import get_source
from .util import scrub_secrets

log = logging.getLogger("hf_ui.workflows")

# Truncation cap for persisted error strings (named so the magic
# [:500] slice has a single owner — Linting N2; ERR_RESPONSE_MAX stays
# in server.py — Arch Major 2).
ERR_MESSAGE_MAX = 500   # state.json `message`/`error` fields


def _scrub(msg) -> str:
    """Replace absolute container paths with $VAR names, then delegate the
    secret replacement to util.scrub_secrets (Arch M3 / Ponytail N3: the
    secret replace loop now lives in util — one owner). Error text sent to
    callers / state.json must not leak the filesystem layout or the
    Civitai API key / HF token (HP-1 / L-NEW-5: requests exceptions embed
    full download URLs including token=...)."""
    msg = str(msg or "")
    for var, path in (("$MODEL_ROOT", config.MODEL_ROOT),
                     ("$HOT_MODEL_ROOT", config.HOT_MODEL_ROOT),
                     ("$HF_HOME_COLD", config.HF_HOME_COLD),
                     ("$HF_HOME_HOT", config.HF_HOME_HOT),
                     ("$CIVITAI_DIR_COLD", config.CIVITAI_DIR_COLD),
                     ("$CIVITAI_DIR_HOT", config.CIVITAI_DIR_HOT)):
        if path:
            msg = msg.replace(path, var)
    return scrub_secrets(msg, (config.CIVITAI_API_KEY, config.HF_TOKEN))


# ---------------------------------------------------------------------------
# Job wrappers (run in the ThreadPoolExecutor; never crash the server)
# ---------------------------------------------------------------------------

def _persist_sizes(record_id: str):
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
        sz = stats.record_size(rec)
        # Arch m11: None means "not yet measured" -- persisting a fake 0
        # would stop every future re-walk.
        if sz is not None:
            fields["size_bytes"] = sz
        fields["hot_size_bytes"] = (stats.hot_size(rec) if rec.get("hot") else 0)
        st.update(record_id, **fields)
    except Exception:
        log.exception("%s: size persistence failed", record_id)


def _apply_job_changes(record_id: str, before: dict, after: dict):
    """Persist only the fields the job changed (Arch M1).

    A whole-record upsert written from the job-start snapshot would clobber
    concurrent field updates (e.g. update_available written by a check_one
    that ran mid-download). Re-read current state and write only the
    job's delta; drop the result entirely if the record was removed
    mid-job (H5: no resurrecting stale copies).
    """
    st = state_mod.store()
    if st.get(record_id) is None:
        log.warning("%s: record removed mid-job, dropping result", record_id)
        return
    changed = {k: v for k, v in after.items() if before.get(k) != v}
    if changed:
        st.update(record_id, **changed)


def _persist_job_success(record_id: str, record: dict, extra: dict | None = None):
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
    if st.get(record_id) is None:
        return  # removed mid-job — nothing to settle
    fields = {"status": "done", "message": record.get("message", ""),
              "error": None}
    if extra:
        fields.update(extra)
    st.update(record_id, **fields)


def _job_download(record_id: str, updating: bool = False):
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
    st.update(record_id, status=status, message=f"{status}...", error=None)
    # R6-Arch-3: deepcopy — a shallow `dict(record)` leaves nested
    # structures (record["files"]) aliased between before/after, so a
    # source that mutates them in place makes the delta comparison see
    # identical objects and silently drop the change from state.json.
    before = copy.deepcopy(record)
    try:
        src = get_source(record["source"])
        # Ponytail D1: the base-class start_update shim is gone — an
        # update IS a re-download of the latest version.
        src.start_download(record)
        _apply_job_changes(record_id, before, record)
        # R6-B1: updating a HOT model re-downloads into the COLD root
        # only — without this the hot copy (what downstream consumers
        # actually load) silently keeps serving the old snapshot while
        # status=done + update_available=False affirms "HOT and up to
        # date". `before` is the pre-job snapshot, so before["hot"] is
        # the pre-update hot state.
        if before.get("hot"):
            if record.get("source") == "huggingface" and record.get("local_dir"):
                # impossible combo — the make-hot route rejects
                # local_dir models, so they can never be hot.
                log.info("%s: hot record with local_dir; skipping hot "
                         "resync", label)
            else:
                try:
                    src.make_hot(record)
                except Exception as e:
                    # R6-B1: the cold update already succeeded — settle
                    # from the scrubbed exception text only (make_hot may
                    # have partially mutated `record`), and keep
                    # hot=True: the stale hot copy is still the last
                    # working copy (recover via re-running update, or
                    # delete + re-make-hot).
                    msg = ("update applied to cold copy but hot resync "
                           "failed: " + _scrub(e))[:ERR_MESSAGE_MAX]
                    # Security L-1: scrub the traceback (same treatment
                    # as the outer except below).
                    log.error("%s: hot resync failed:\n%s", label,
                              _scrub(traceback.format_exc()))
                    if st.get(record_id) is not None:
                        st.update(record_id, status="error",
                                  message=msg, error=msg)
                    _persist_sizes(record_id)
                    return
        # MEDIUM-2: measure + persist sizes BEFORE settling status=done —
        # _persist_sizes() re-reads the record via st.get() and no-ops if
        # it is gone; persisting "done" first would leave a record that
        # was deleted mid-success without its measured size ever stored.
        _persist_sizes(record_id)
        # F1: explicitly persist the terminal status/message (see above).
        # F5: a successful update has by definition caught the record up
        # to date — clear the "new version" badge it was driven by.
        _persist_job_success(
            record_id, record,
            {"update_available": False} if updating else None)
        log.info("%s: %s done", label, status)
    except Exception as e:
        # Security L-1: scrub the traceback before it hits the log —
        # requests exceptions can embed URLs with token=..., while the
        # state.json values below already go through _scrub().
        log.error("%s: %s failed:\n%s", label, status,
                  _scrub(traceback.format_exc()))
        if st.get(record_id) is not None:
            st.update(record_id, status="error",
                      message=_scrub(e)[:ERR_MESSAGE_MAX],
                      error=_scrub(e)[:ERR_MESSAGE_MAX])
        # Perf M-1 / Arch M1: persist the (partial) size on the failure
        # path too — otherwise size_bytes stays None and every 5 s poll
        # re-walks the model directory forever.
        _persist_sizes(record_id)


def _job_make_hot(record_id: str):
    st = state_mod.store()
    record = st.get(record_id)
    if not record:
        return
    label = record.get("repo_id") or record.get("name") or record_id
    # F10: get_source() inside the try (same rationale as _job_download).
    st.update(record_id, status="making_hot", message="making hot...", error=None)
    # R6-Arch-3: same deepcopy rationale as _job_download.
    before = copy.deepcopy(record)
    try:
        src = get_source(record["source"])
        src.make_hot(record)
        _apply_job_changes(record_id, before, record)
        # MEDIUM-2: measure + persist sizes BEFORE settling status=done —
        # _persist_sizes() re-reads the record via st.get() and no-ops if
        # it is gone; persisting "done" first would leave a record that
        # was deleted mid-success without its measured size ever stored.
        _persist_sizes(record_id)
        # F1: explicitly persist the terminal status/message.
        _persist_job_success(record_id, record)
        log.info("%s: make-hot done", label)
    except Exception as e:
        # Security L-1: scrub the traceback (same treatment as _job_download).
        log.error("%s: make-hot failed:\n%s", label,
                  _scrub(traceback.format_exc()))
        if st.get(record_id) is not None:
            st.update(record_id, status="error",
                      message=f"make hot failed: {_scrub(e)}"[:ERR_MESSAGE_MAX],
                      error=_scrub(e)[:ERR_MESSAGE_MAX])
        _persist_sizes(record_id)   # Perf M-1 / Arch M1


def _job_delete(record_id: str):
    """F10 (review High #2): an unknown/corrupt `source` value in state
    now settles to status="error" instead of leaving the record stuck
    in status="deleting" forever."""
    st = state_mod.store()
    record = st.get(record_id)
    if not record:
        return
    label = record.get("repo_id") or record.get("name") or record_id
    st.update(record_id, status="deleting", message="deleting...", error=None)
    try:
        # F10: get_source() inside the try (sibling-wrapper contract).
        src = get_source(record["source"])
        src.start_delete(record)
    except Exception as e:
        # Security L-1: scrub the traceback (same treatment as _job_download).
        log.error("%s: delete failed:\n%s", label,
                  _scrub(traceback.format_exc()))
        if st.get(record_id) is not None:
            st.update(record_id, status="error",
                      message=f"delete failed: {_scrub(e)}"[:ERR_MESSAGE_MAX],
                      error=_scrub(e)[:ERR_MESSAGE_MAX])
        return
    st.remove(record_id)
    log.info("%s: deleted", label)
    # Arch M2 / F9: mid-operation GC removed here (unlocked race +
    # worker-thread cost) — orphaned hot blobs wait for the startup pass
    # (see _gc_orphaned_hot_blobs docstring).


def _job_check_all(force: bool = False):
    """F-6: run the all-models update check as a tracked background job
    instead of synchronously in a request thread (no per-model <=30 s remote
    calls blocking the API, no thread-pool pinning).

    Arch M2 / Perf F3: records in a busy status are skipped (their files
    are being mutated), checks fan out to a bounded pool instead of
    sequentially pinning one of the two job-pool workers, and the shared
    HfApi client comes from stats._hf_api().

    Note (Perf M-2 / Arch Minor 7): this job holds ONE of the two
    job-pool workers while the nested 4-thread pool runs, with
    linearly-scaling worst-case duration. At LAN scale (a few dozen
    models, 6 h throttle) this is accepted; move it to a dedicated
    executor if the library grows.
    """
    st = state_mod.store()
    now = time.time()
    due = []
    skipped = 0
    for rec in st.models().values():
        if rec.get("status") in MUTATING_STATUSES:
            skipped += 1
            continue
        if not force and rec.get("last_update_check"):
            try:
                ts = datetime.fromisoformat(rec["last_update_check"]).timestamp()
                if now - ts < stats.CHECK_INTERVAL_SECONDS:
                    skipped += 1
                    continue
            # R6-Sec-L2a: a hand-edited state.json can hold a
            # non-string last_update_check — fromisoformat() then raises
            # TypeError, and only ValueError was caught, aborting the
            # whole check-all job (job exceptions are never retrieved).
            except (ValueError, TypeError):
                pass
        due.append(dict(rec))
    checked = 0
    if due:
        # (import moved to module top — Linting N4)
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="check") as pool:
            for fut in [pool.submit(stats.check_record, r) for r in due]:
                try:
                    fut.result()
                    checked += 1
                except Exception:
                    log.exception("check-all: a model check raised")
    log.info("check-all done: %d model(s) checked, %d skipped (busy/throttled)",
             checked, skipped)
