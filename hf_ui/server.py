"""FastAPI app: all routes + static UI."""
import base64
import contextlib
import glob
import hmac
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict

from . import config, jobs, stats
from . import state as state_mod
from .sources import SOURCES, get_source
from .sources.base import CandidatesError, is_safe_model_path, slugify
from .util import scrub_secrets, sizekb_to_bytes

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("hf_ui.server")

# Truncation caps for persisted/returned error strings (named so the
# magic [:500]/[:300] slices have a single owner — Linting N2).
ERR_MESSAGE_MAX = 500   # state.json `message`/`error` fields
ERR_RESPONSE_MAX = 300  # HTTP 400 response `error` fields

# Statuses in which a record's files are being mutated; destructive or
# conflicting operations refuse to run while one of these is active (H5).
# ("pending" counts as busy for the 409 guard even though no job runs yet.)
BUSY_STATUSES = {"pending", "downloading", "updating", "making_hot", "deleting"}

# Statuses in which files are actively being written — check-all skips
# these (N4: derived from BUSY_STATUSES so the two lists cannot drift).
MUTATING_STATUSES = BUSY_STATUSES - {"pending"}

if not (config.HF_UI_USERNAME and config.HF_UI_PASSWORD):
    log.warning(
        "hf-ui is running WITHOUT authentication. Set HF_UI_USERNAME and "
        "HF_UI_PASSWORD in production. Do not expose the port to untrusted networks."
    )


# ---------------------------------------------------------------------------
# Startup reconciliation (CRIT-2)
# ---------------------------------------------------------------------------

def _reconcile_interrupted_jobs():
    """Mark records stuck in a busy status as `error` after a restart.

    status is persisted when a job starts; if the previous process died
    mid-job (deploy, OOM, SIGTERM) no job is actually running, and without
    this step DELETE/hot/update would refuse with 409 'model is busy'
    forever, unrecoverable from the API.
    """
    st = state_mod.store()
    for mid, rec in st.models().items():
        if rec.get("status") in BUSY_STATUSES:
            log.warning("%s: interrupted by server restart (was %s)",
                        mid, rec.get("status"))
            st.update(mid, status="error", message="interrupted by server restart",
                      error="job interrupted by server restart")


def _clean_stale_part_files():
    """Remove *.part files (and their .part.meta resume sidecars) left by
    an interrupted Civitai download.

    Civitai downloads stream to <dest>.part then os.replace(); at startup
    no job is running, so any .part file is from a dead process. Keeping
    the partial file across a restart would let a stale byte-prefix from
    a DIFFERENT server lifetime poison a resumed download, so we clean
    both at boot (resume only works within one server lifetime).
    """
    if not os.path.isdir(config.CIVITAI_DIR_COLD):
        return
    for part in glob.glob(os.path.join(config.CIVITAI_DIR_COLD, "*", "*.part")):
        for p in (part, part + ".meta"):
            with contextlib.suppress(OSError):
                os.unlink(p)
                log.info("removed stale partial download: %s", p)


def _clean_stale_state_tmp():
    """F8: `.state-*.tmp` are the temp files of atomic state writes; they
    only survive a SIGKILL between write and rename. At startup no write
    is in flight, so any leftover is garbage from a dead process."""
    d = os.path.dirname(config.STATE_FILE)
    if not os.path.isdir(d):
        return
    for tmp in glob.glob(os.path.join(d, ".state-*.tmp")):
        with contextlib.suppress(OSError):
            os.unlink(tmp)
            log.info("removed stale state temp file: %s", tmp)


def _gc_orphaned_hot_blobs():
    """Arch Minor 1: unhot/delete remove the hot repo dir but leave the
    shared content-addressed blobs under $HF_HOME_HOT/hub/blobs/ — a slow
    disk leak. GC pass: keep every blob still referenced by a symlink
    inside a live hot repo, delete the rest. Conservative on purpose:
    files only, only inside hub/blobs/, only when positively unreferenced
    (symlink targets resolve with realpath).

    Arch M2 / F9 / Perf Major 1: runs at STARTUP ONLY now. The two
    mid-operation call sites (delete job / unhot route) were removed:
    the two-phase pass had no lock (a blob created between collect and
    delete was treated as orphan -> dangling symlink in a just-made-hot
    model) and it walked the entire hot library on the synchronous
    request path (multi-second stalls on NFS/CIFS roots). Orphaned
    blobs accumulate until the next restart — accepted trade-off."""
    hub = os.path.join(config.HF_HOME_HOT, "hub")
    blobs_root = os.path.join(hub, "blobs")
    if not os.path.isdir(blobs_root):
        return
    blobs_real = os.path.realpath(blobs_root)
    referenced = set()
    for entry in os.listdir(hub):
        repo_path = os.path.join(hub, entry)
        if not entry.startswith("models--") or not os.path.isdir(repo_path):
            continue
        for root, _dirs, files in os.walk(repo_path):
            for f in files:
                p = os.path.join(root, f)
                if not os.path.islink(p):
                    continue
                tgt = os.path.realpath(p)
                if tgt.startswith(blobs_real + os.sep):
                    referenced.add(tgt)
    removed = 0
    for root, _dirs, files in os.walk(blobs_root):
        for f in files:
            p = os.path.join(root, f)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            if os.path.realpath(p) not in referenced:
                with contextlib.suppress(OSError):
                    os.unlink(p)
                    removed += 1
    if removed:
        log.info("GC: removed %d orphaned blob(s) from %s", removed, blobs_root)


@asynccontextmanager
async def _lifespan(_app):
    _reconcile_interrupted_jobs()
    _clean_stale_part_files()
    _clean_stale_state_tmp()
    _gc_orphaned_hot_blobs()
    runner.reset()   # respawn workers a previous lifespan cycle tore down (tests)
    yield
    # F2 / Arch M3: explicit shutdown path. Log anything in flight, stop
    # accepting new jobs, and do NOT wait out multi-hour downloads: the
    # pool workers are daemon threads (see jobs.py), so the process exits
    # promptly and `docker stop` no longer pays the full stop-timeout.
    # Interrupted records are reconciled to `error` on next startup.
    in_flight = runner.running_keys()
    if in_flight:
        log.warning("shutting down with %d in-flight job(s): %s "
                    "(records will be marked `error` on next startup)",
                    len(in_flight), in_flight)
    runner.shutdown(wait=False)


app = FastAPI(title="hf-ui", lifespan=_lifespan,
              # L-NEW-1: the interactive API docs / OpenAPI schema would be
              # a click-playground for the destructive endpoints in open
              # mode; the README documents the API.
              docs_url=None, redoc_url=None, openapi_url=None)
runner = jobs.JobRunner(max_workers=2)


@app.exception_handler(HTTPException)
def _http_exception_handler(request, exc):
    """Arch M5: single error envelope {"error": ...} for every HTTPException
    (FastAPI's default renders {"detail"}); app-returned JSONResponses
    already use {"error"}."""
    return JSONResponse(status_code=exc.status_code,
                        content={"error": exc.detail}, headers=exc.headers)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@app.middleware("http")
async def _auth_middleware(request, call_next):
    """HTTP Basic auth when HF_UI_USERNAME/HF_UI_PASSWORD are configured.
    When unset the app runs open (LAN tool) — see startup warning.

    Any malformed / non-ASCII Authorization value yields a clean 401,
    never a 500 (Security L-3). The expected header is computed per
    request so config changes (tests) take effect immediately; the cost
    is a base64 encode of a short string.
    """
    # Arch Minor 8: /api/health is exempt from auth — it exposes nothing
    # sensitive ({"ok": true}) and credential-less probes (Dockerfile
    # HEALTHCHECK, orchestrators) must read a healthy app as up.
    if request.url.path == "/api/health":
        return await call_next(request)
    if config.HF_UI_USERNAME and config.HF_UI_PASSWORD:
        try:
            expected = "Basic " + base64.b64encode(
                f"{config.HF_UI_USERNAME}:{config.HF_UI_PASSWORD}".encode()
            ).decode()
            provided = request.headers.get("Authorization", "")
            ok = hmac.compare_digest(provided, expected)
        except Exception:
            ok = False
        if not ok:
            return JSONResponse(
                status_code=401,
                content={"error": "authentication required"},
                headers={"WWW-Authenticate": 'Basic realm="hf-ui"'},
            )
    return await call_next(request)


MAX_BODY_BYTES = 1024 * 1024   # L-NEW-6: every legitimate body is tiny JSON


@app.middleware("http")
async def _body_size_middleware(request, call_next):
    """L-NEW-6: FastAPI has no built-in request-body size limit. A
    credential-less (open-mode) client could otherwise pin an anyio
    worker by uploading a multi-GB body — amplifying the accepted DoS
    class. All real bodies here are a few hundred bytes; cap at 1 MB.
    (Content-Length only; chunked bodies without a length header are
    rare from browsers and remain subject to the accepted-LAN trust.)"""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BODY_BYTES:
        return JSONResponse(
            status_code=413,
            content={"error": "request body too large"},
        )
    return await call_next(request)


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
    before = dict(record)
    try:
        src = get_source(record["source"])
        if updating:
            src.start_update(record)
        else:
            src.start_download(record)
        _apply_job_changes(record_id, before, record)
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
        log.exception("%s: %s failed", label, status)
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
    before = dict(record)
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
        log.exception("%s: make-hot failed", label)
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
        log.exception("%s: delete failed", label)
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
            except ValueError:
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _record_or_404(mid: str) -> dict:
    rec = state_mod.store().get(mid)
    if rec is None:
        raise HTTPException(404, "model not found")
    return rec


def _queue_model_job(mid: str, job, *args) -> JSONResponse:
    """Busy-guard + submit pattern shared by the delete / make-hot / update
    routes (Ponytail S1: the guard + submit block was repeated 3× verbatim).
    202 + queued, or 202 + queued:false when the runner refuses
    (Arch m6: say WHY — busy vs shutting-down), or 409 while busy.
    """
    rec = _record_or_404(mid)
    if rec.get("status") in BUSY_STATUSES:
        return JSONResponse(status_code=409,
                            content={"error": f"model is busy ({rec['status']})"})
    if not runner.submit(mid, job, *args):
        reason = ("job already running" if mid in runner.running_keys()
                  else "server is shutting down")
        return JSONResponse(status_code=202,
                            content={"queued": False, "reason": reason})
    return JSONResponse(status_code=202, content={"queued": True, "id": mid})


def record_id_for(source: str, *, repo_id: str | None = None,
                  civitai_model_id: int | None = None,
                  slug: str | None = None) -> str:
    """Single owner of record-ID derivation (Ponytail S3: the add and import
    routes used to each re-implement the `org/repo` -> `org--repo` and
    `civitai-{id}-{slug}` naming)."""
    if source == "huggingface":
        return (repo_id or "").replace("/", "--")
    return f"civitai-{civitai_model_id or 'unknown'}-{slug or ''}"


def _enrich(record: dict) -> dict:
    """Fill in size bytes for records whose size is not yet known.
    Perf H1: live walks are TTL-cached (stats.POLL_SIZE_TTL_SECONDS
    window, kept above the UI poll interval — see that constant) so UI
    polling does not re-walk a growing download on every poll.

    Prefer sizes persisted by jobs on completion (H6). None = "not yet
    measured" → compute live (TTL-cached); a persisted 0 is a measured
    zero and is used as-is (no re-walk on every poll, Perf F10).

    Also exposes `busy` (Ponytail N1: the UI no longer mirrors
    BUSY_STATUSES in JavaScript — single source of truth stays in
    Python)."""
    out = dict(record)
    out["busy"] = record.get("status") in BUSY_STATUSES
    sz = record.get("size_bytes")
    out["size_bytes"] = sz if sz is not None else stats.poll_record_size(record)
    if record.get("hot"):
        hsz = record.get("hot_size_bytes")
        out["hot_size_bytes"] = hsz if hsz is not None else stats.poll_hot_size(record)
    return out


def _discover(tracked_repo_ids: set, tracked_civitai_dirs: set,
              tracked_ids: frozenset = frozenset()) -> list[dict]:
    """Models present on disk but not tracked in state."""
    discovered = []
    hub_cold = os.path.join(config.HF_HOME_COLD, "hub")
    hub_hot = os.path.join(config.HF_HOME_HOT, "hub")
    if os.path.isdir(hub_cold):
        for entry in sorted(os.listdir(hub_cold)):
            if not entry.startswith("models--") or not os.path.isdir(os.path.join(hub_cold, entry)):
                continue
            # Review Arch m8 / Security L-4: match tracked record-ids FIRST.
            # The naive inverse ("--" -> "/") is lossy for repo names that
            # contain "--" themselves; reversing such a dir fabricates a repo
            # id that imports "successfully" as a permanently dead record.
            if entry[len("models--"):] in tracked_ids:
                continue
            repo_id = entry[len("models--"):].replace("--", "/", 1)
            if repo_id in tracked_repo_ids:
                continue
            head = stats.hf_head_commit(repo_id)
            discovered.append({
                "source": "huggingface",
                "cache_dir": entry,
                "repo_id": repo_id,
                # HP-3: TTL-cached so the 5 s poll does not re-walk
                # untracked repos every cycle.
                "size_bytes": stats.discover_repo_size(config.HF_HOME_COLD, repo_id, head),
                "hot": os.path.isdir(os.path.join(hub_hot, entry)),
            })
    if os.path.isdir(config.CIVITAI_DIR_COLD):
        for entry in sorted(os.listdir(config.CIVITAI_DIR_COLD)):
            d = os.path.join(config.CIVITAI_DIR_COLD, entry)
            if not os.path.isdir(d) or entry in tracked_civitai_dirs:
                continue
            m = re.match(r"^(\d+)-(.*)$", entry)
            discovered.append({
                # Arch M9: host identity is not recoverable from disk, so
                # discovered civitai dirs default to civitai.com — the
                # import route only accepts "civitai.com"/"civitai.red",
                # and the old bare "civitai" value was not a usable source
                # id (which is why the UI hardcoded "civitai.com"). A
                # civitai.red-origin dir imported this way is
                # checked/downloaded through civitai.com — documented
                # limitation; the UI pass switches index.html to send
                # d.source verbatim, making the server the single owner
                # of the default.
                "source": "civitai.com",
                "cache_dir": entry,
                "model_dir": entry,
                "model_id": int(m.group(1)) if m else None,
                "size_bytes": stats.discover_dir_size(d),
                "hot": os.path.isdir(os.path.join(config.CIVITAI_DIR_HOT, entry)),
            })
    return discovered


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def _reserved_model_paths() -> list[str]:
    """hf-ui's own infrastructure sub-paths under the managed roots.

    L-NEW-2: a model's `local_dir` must never resolve into these — a
    malicious repo's file names could otherwise scatter files into the
    state dir / civitai root (latent write primitive). The hot-side
    equivalents are reserved too, because snapshot_download would
    scatter repo-controlled names into $HOT_MODEL_ROOT/civitai and
    $HF_HOME_HOT, and make_hot's copytree(dirs_exist_ok=True) would
    merge them (review High #4)."""
    return [config.CIVITAI_DIR_COLD,            # $MODEL_ROOT/civitai
            os.path.dirname(config.STATE_FILE), # $MODEL_ROOT/.hf-ui
            config.HF_HOME_COLD,                # cold HF cache
            config.CIVITAI_DIR_HOT,             # $HOT_MODEL_ROOT/civitai
            config.HF_HOME_HOT]                 # hot HF cache


def _is_reserved_model_path(path: str) -> bool:
    rp = os.path.realpath(path)
    for root in _reserved_model_paths():
        rbase = os.path.realpath(root)
        if rp == rbase or rp.startswith(rbase + os.sep):
            return True
    return False


@app.get("/")
def index():
    # L-NEW-7: clickjacking overlay on the static UI (open mode); the UI
    # has no external assets, so the CSP only whitelists self + inline.
    return FileResponse(os.path.join(STATIC_DIR, "index.html"),
                        headers={"X-Frame-Options": "DENY",
                                 "Content-Security-Policy":
                                     "default-src 'self'; "
                                     "script-src 'unsafe-inline'; "
                                     "style-src 'unsafe-inline'"})


@app.get("/api/health")
def health():
    return {"ok": True}


class AddModelRequest(BaseModel):
    source: str
    name: str | None = None
    local_dir: str | None = None
    # Comma-separated file patterns (the only form the UI / API users send;
    # the list form was unused and undocumented — removed, Ponytail S2).
    include: str | None = None


@app.post("/api/models", status_code=202)
def add_model(req: AddModelRequest):
    if req.source == "torrent":
        return JSONResponse(status_code=400,
                            content={"error": "torrent support is planned, not yet implemented"})
    if req.source not in SOURCES:
        return JSONResponse(status_code=400, content={"error": f"unknown source: {req.source}"})
    src = SOURCES[req.source]

    include = None
    if req.include:
        include = [p.strip() for p in req.include.split(",") if p.strip()] or None

    # H1: containment check on the client-supplied destination. huggingface_hub
    # applies no sandboxing to local_dir, and the remote repo controls file
    # names + content, so only paths inside the managed roots are allowed.
    local_dir = (req.local_dir or "").strip() or None
    if local_dir and not is_safe_model_path(local_dir):
        return JSONResponse(
            status_code=400,
            content={"error": "local_dir must resolve to a path under "
                              "$MODEL_ROOT or $HOT_MODEL_ROOT"},
        )
    if local_dir and _is_reserved_model_path(local_dir):
        # L-NEW-2: reserved infrastructure sub-paths are not model dirs.
        return JSONResponse(
            status_code=400,
            content={"error": "local_dir must not be under hf-ui's own "
                              "state/civitai/cache sub-paths"},
        )

    name = (req.name or "").strip()
    if not name:
        return JSONResponse(status_code=400, content={"error": "name is required"})

    try:
        meta = src.resolve(name, local_dir=local_dir, include=include)
    except CandidatesError as e:
        return JSONResponse(status_code=409, content={"candidates": e.candidates})
    except requests.RequestException as e:
        log.warning("resolve failed (remote): %s", e)
        return JSONResponse(
            status_code=400,
            content={"error": _scrub(f"remote lookup failed: {e}")[:ERR_RESPONSE_MAX]})
    except (ValueError, RuntimeError, KeyError) as e:
        # F6: KeyError = malformed upstream response (e.g. Civitai JSON
        # missing `id`) -> clean 400, not a 500.
        return JSONResponse(status_code=400, content={"error": _scrub(str(e))[:ERR_RESPONSE_MAX]})

    st = state_mod.store()
    if req.source == "huggingface":
        mid = record_id_for(req.source, repo_id=meta["repo_id"])
    else:
        mid = record_id_for(req.source,
                            civitai_model_id=meta["civitai_model_id"],
                            slug=slugify(meta.get("name") or ""))
    if st.get(mid):
        return JSONResponse(status_code=409, content={"error": f"model already tracked: {mid}"})

    rec = state_mod.new_record(
        id=mid,
        source=req.source,
        local_dir=local_dir,
        include=include,
        **meta,
    )
    st.upsert(rec)
    if not runner.submit(mid, _job_download, mid):
        # F3: submit() returns False for TWO reasons — runner closed
        # (terminal) vs a job with the same key already in flight (two
        # concurrent adds of the same NEW model both passed the
        # st.get(mid) 409 check before either upserted). Same disambiguation
        # as _queue_model_job: the same-key case is 202 — the concurrent
        # request's job will run the download.
        # Arch M5 (status note): the two refusal statuses differ on
        # purpose — add-route refusal is TERMINAL (the record was just
        # created and the job can never run, so the user must re-add:
        # 503), while queue-route refusal is TRANSIENT (the record exists
        # and the same operation can simply be retried once the runner
        # is healthy: 202 + queued:false).
        if mid in runner.running_keys():
            log.info("%s: download already in flight (concurrent add)", mid)
            return {"id": mid}
        # Arch m6: if the runner refused (shutting down), settle the record
        # now instead of leaving it "pending" until the next boot's
        # reconciliation marks it error.
        state_mod.store().update(
            mid, status="error",
            message="server is shutting down; re-add the model",
            error="job queue closed")
        return JSONResponse(status_code=503, content={
            "id": mid,
            "error": "server is shutting down; re-add the model"})
    log.info("queued download: %s (%s)", mid, req.source)
    return {"id": mid}


@app.get("/api/models")
def list_models():
    st = state_mod.store()
    models = []
    tracked_repo_ids = set()
    tracked_civitai_dirs = set()
    tracked_ids = {rec["id"] for rec in st.models().values() if rec.get("id")}
    for rec in st.models().values():
        model = _enrich(rec)
        # Perf #4: files[] is write-side metadata the UI never reads from the
        # list -- strip it from the poll payload (GET /api/models/{id} still
        # returns the full record).
        model.pop("files", None)
        models.append(model)
        if rec.get("repo_id"):
            tracked_repo_ids.add(rec["repo_id"])
        if rec.get("civitai_dir"):
            tracked_civitai_dirs.add(rec["civitai_dir"])
    return {"models": models,
            "discovered": _discover(tracked_repo_ids, tracked_civitai_dirs,
                                    tracked_ids)}


@app.get("/api/models/{mid}")
def get_model(mid: str):
    return _enrich(_record_or_404(mid))


@app.post("/api/models/{mid}/hot", status_code=202)
def make_hot(mid: str):
    rec = _record_or_404(mid)
    # Arch m4: a local_dir model's files live where the user pointed us,
    # never in the cold HF cache — make-hot would "succeed" (nothing to
    # copy) while the record stays hot=False and _persist_sizes walks a
    # dir that never existed.
    if rec.get("source") == "huggingface" and rec.get("local_dir"):
        return JSONResponse(status_code=400, content={
            "error": "make-hot is not supported for models downloaded "
                     "with a local_dir (their files never land in the "
                     "cold HF cache)"})
    return _queue_model_job(mid, _job_make_hot, mid)


@app.post("/api/models/{mid}/unhot")
def unhot(mid: str):
    rec = _record_or_404(mid)
    if rec.get("status") in BUSY_STATUSES:
        return JSONResponse(status_code=409,
                            content={"error": f"model is busy ({rec['status']})"})
    # Deliberately synchronous (documented exception to the queue-everything
    # policy): unhot is a local rmtree of the hot copy only; queueing it would
    # require a 5th busy status mirrored in the JS poller for no real gain.
    # Review High #3: an unknown source value is a data-validity failure
    # (400), not a server error (500).
    try:
        src = get_source(rec["source"])
    except ValueError as e:
        return JSONResponse(status_code=400,
                            content={"error": _scrub(str(e))[:ERR_RESPONSE_MAX]})
    try:
        src.unhot(rec)
    except Exception as e:
        log.exception("%s: unhot failed", mid)
        raise HTTPException(400, f"unhot failed: {_scrub(e)}") from e
    # Field-level update (review High #3): the old code upserted the whole
    # pre-operation record snapshot, clobbering any field written
    # concurrently during the unhot (e.g. check_one's update_available
    # badge + throttle stamp).
    state_mod.store().update(mid, hot=False, hot_size_bytes=0)
    # Arch M2 / F9: mid-operation GC removed here (unlocked race +
    # synchronous request-path cost) — orphaned hot blobs wait for the
    # startup pass (see _gc_orphaned_hot_blobs docstring).
    return {"hot": False}


@app.post("/api/models/{mid}/update", status_code=202)
def update_model(mid: str):
    return _queue_model_job(mid, _job_download, mid, True)


@app.delete("/api/models/{mid}", status_code=202)
def delete_model(mid: str):
    return _queue_model_job(mid, _job_delete, mid)


@app.post("/api/models/{mid}/check-updates")
def check_one(mid: str):
    """One-model update check.

    Deliberately synchronous (documented exception): a single bounded
    ~30 s remote call whose result the caller wants immediately. Refuses
    while files are being mutated (Arch m6).
    """
    rec = _record_or_404(mid)
    if rec.get("status") in MUTATING_STATUSES:
        return JSONResponse(status_code=409,
                            content={"error": f"model is busy ({rec['status']})"})
    return stats.check_record(rec)


class CheckAllBody(BaseModel):
    force: bool = False


@app.post("/api/models/check-updates", status_code=202)
def check_all(body: CheckAllBody | None = None):
    """F-6: the all-models check runs as a tracked background job, not
    synchronously in a request thread."""
    force = bool(body.force) if body else False
    if not runner.submit("check-all", _job_check_all, force):
        return JSONResponse(status_code=202,
                            content={"queued": False, "reason": "check already running"})
    return {"queued": True, "force": force}


class ImportRequest(BaseModel):
    # model_dir starts with "model_" -> silence Pydantic's namespace warning
    model_config = ConfigDict(protected_namespaces=())

    source: str
    repo_id: str | None = None
    model_dir: str | None = None


@app.post("/api/discovered/import")
def import_discovered(req: ImportRequest):
    """Track an existing on-disk model without downloading.

    For Civitai dirs this makes a best-effort remote metadata fetch
    (F4) so the imported record settles: without a recorded
    `civitai_version_id` the update badge stays "?" forever, and without
    a recorded `files` list every remote primary file counts as
    "unrecorded" -> permanent false "new version" badge.
    """
    st = state_mod.store()
    if req.source == "huggingface":
        if not req.repo_id or "/" not in req.repo_id:
            return JSONResponse(status_code=400, content={"error": "repo_id 'org/repo' required"})
        # Arch m10: verify the repo actually exists in the local cold cache
        # before tracking it — otherwise a client could fabricate
        # status="done" records for repos that are not on disk.
        cache_dir = stats.hf_repo_cache_dir(config.HF_HOME_COLD, req.repo_id)
        if not os.path.isdir(cache_dir):
            return JSONResponse(
                status_code=400,
                content={"error": f"repo {req.repo_id} not found in the local HF cache"})
        mid = record_id_for("huggingface", repo_id=req.repo_id)
        if st.get(mid):
            return JSONResponse(status_code=409, content={"error": f"model already tracked: {mid}"})
        rec = state_mod.new_record(
            id=mid, source="huggingface", name=req.repo_id, repo_id=req.repo_id,
            status="done", message="imported (pre-existing model)",
            remote_sha=stats.hf_head_commit(req.repo_id),
        )
        rec["size_bytes"] = stats.record_size(rec)
        st.upsert(rec)
        log.info("imported discovered HF model: %s", req.repo_id)
        return st.get(mid)
    if req.source in ("civitai.com", "civitai.red"):
        model_dir = (req.model_dir or "").strip()
        # C1: model_dir is client-supplied and later feeds into rmtree paths,
        # so it must be a single existing directory name directly under the
        # cold civitai root — no slashes, no "."/"..", must exist.
        bad = (not model_dir or "/" in model_dir
               or model_dir in (".", "..")
               or not os.path.isdir(os.path.join(config.CIVITAI_DIR_COLD, model_dir)))
        if bad:
            return JSONResponse(
                status_code=400,
                content={"error": "model_dir must be an existing directory directly "
                                  "under $MODEL_ROOT/civitai"},
            )
        d = os.path.realpath(os.path.join(config.CIVITAI_DIR_COLD, model_dir))
        if not d.startswith(os.path.realpath(config.CIVITAI_DIR_COLD) + os.sep):
            return JSONResponse(
                status_code=400,
                content={"error": "model_dir escapes the civitai root"})
        m = re.match(r"^(\d+)-(.*)$", model_dir)
        model_id = int(m.group(1)) if m else None
        # Review Bugs LOW-5: slugify the suffix so the record-id matches what
        # the add route derives for the same remote model -- an unslugged
        # suffix would track one model twice under two record ids.
        slug = slugify(m.group(2) if m else model_dir)
        mid = record_id_for(req.source, civitai_model_id=model_id, slug=slug)
        if st.get(mid):
            return JSONResponse(status_code=409, content={"error": f"model already tracked: {mid}"})
        rec = state_mod.new_record(
            id=mid, source=req.source, name=slug,
            civitai_model_id=model_id, civitai_dir=model_dir,
            status="done", message="imported (pre-existing model)",
        )
        # F4: settle the record — record the remote version + files so
        # update checks work and no permanent false "new version" badge.
        # Best-effort: an import must not fail on a network blip, so a
        # fetch failure keeps the (unresolved) record and the first
        # successful update check settles it instead.
        if model_id is not None:
            try:
                src = get_source(req.source)
                # Arch M4: public wrappers — the route layer no longer
                # reaches into CivitaiSource privates.
                model = src.fetch_model(model_id)
                version = src.latest_version(model)
                rec["civitai_version_id"] = version["id"]
                rec["remote_version_updated_at"] = version.get("updatedAt")
                rec["publish_date"] = (model.get("createdAt")
                                       or version.get("publishedAt"))
                # size/sha from the API (same baseline download uses), so
                # the first update check compares equal values and does
                # not flag a false positive from API sizeKB rounding.
                rec["files"] = [
                    {"name": f.get("name"),
                     "api_name": f.get("name"),
                     "size_bytes": sizekb_to_bytes(f),  # S3
                     "sha256": (f.get("hashes") or {}).get("SHA256") or None}
                    for f in src.version_files(version)
                ]
            except Exception as e:
                log.warning("%s: remote metadata fetch failed at import "
                            "(%s); record settles on the first update check",
                            model_dir, _scrub(e))
        rec["size_bytes"] = stats.record_size(rec)
        st.upsert(rec)
        log.info("imported discovered Civitai model dir: %s", model_dir)
        return st.get(mid)
    return JSONResponse(status_code=400, content={"error": f"cannot import source: {req.source}"})
