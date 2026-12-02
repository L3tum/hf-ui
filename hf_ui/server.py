"""FastAPI app: all routes + static UI."""
import base64
import hmac
import logging
import os
import re
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict

from . import config, jobs, stats
from . import state as state_mod
from .reconcile import run_startup_reconciliation
from .records import BUSY_STATUSES, MUTATING_STATUSES, ModelRecord
from .sources import SOURCES, get_source
from .sources.base import CandidatesError, RemoteLookupError, is_safe_model_path, slugify
from .sources.huggingface import hf_head_commit, hf_repo_cache_dir
from .workflows import _job_check_all, _job_delete, _job_download, _job_make_hot, _scrub

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class _LogInjectionFilter(logging.Filter):
    """Security L-NEW-1 (CWE-117): user/remote-controlled strings (model
    names, imported repo_id, Civitai API `name`) can carry CR/LF — a forged
    'ERROR:' line in the docker logs is trivial otherwise. Escape newlines
    in the rendered message (only when present, so the common path is free)."""

    def filter(self, record):
        msg = record.getMessage()
        if "\n" in msg or "\r" in msg:
            record.msg = msg.replace("\r", "\\r").replace("\n", "\\n")
            record.args = None
        return True


# Security L-NEW-1 (CWE-117): handler-level (not root-logger-level):
# a logger filter would not see records from the hf_ui.* child loggers.
for _handler in logging.getLogger().handlers:
    _handler.addFilter(_LogInjectionFilter())

log = logging.getLogger("hf_ui.server")

# Truncation cap for HTTP 400 response error strings (named so the
# magic [:300] slice has a single owner — Linting N2; ERR_MESSAGE_MAX
# and BUSY/MUTATING_STATUSES moved with their consumers — Arch Major 2/4).
ERR_RESPONSE_MAX = 300  # HTTP 400 response `error` fields

# Security M-3: check_one performs a synchronous ~30 s remote call ON
# THE REQUEST PATH; N parallel check-one calls would pin all ~40 anyio
# worker threads. Bound the in-flight synchronous checks (same width as
# the check-all nested pool below) and refuse with 429 past the cap.
_MAX_CONCURRENT_CHECKS = 4
_CHECK_SEM = threading.Semaphore(_MAX_CONCURRENT_CHECKS)

# R6-P4 (Security M-3): the M-3 rationale now also covers the REMOTE
# portions of the add + import routes — Civitai's add-route resolve()
# (_search/_fetch_model) and import-route metadata fetch are the same
# class of up-to-30 s synchronous remote call. An open-mode hostile
# LAN client opening >40 concurrent Civitai adds/imports would
# otherwise starve polling and every other route by pinning all ~40
# anyio worker threads. Same non-blocking acquire + 429 treatment as
# _CHECK_SEM. (HF paths make no remote calls and stay unbounded.)
_MAX_CONCURRENT_REMOTE_LOOKUPS = 4
_REMOTE_SEM = threading.Semaphore(_MAX_CONCURRENT_REMOTE_LOOKUPS)

if not (config.HF_UI_USERNAME and config.HF_UI_PASSWORD):
    log.warning(
        "hf-ui is running WITHOUT authentication. Set HF_UI_USERNAME and "
        "HF_UI_PASSWORD in production. Do not expose the port to untrusted networks."
    )


@asynccontextmanager
async def _lifespan(_app):
    # Arch Major 2: the four startup passes now live in reconcile.py
    # (same order, one entry point).
    run_startup_reconciliation()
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


@app.exception_handler(Exception)
def _unhandled_exception_handler(request, exc):
    """Round-7 Arch m-1: an unhandled (non-HTTPException) error used to fall
    through to Starlette's plain-text 'Internal Server Error' response, which
    broke the single {"error": ...} envelope. The real traceback goes to the
    server log; the client gets the envelope with a generic message (no
    internals leaked)."""
    # Starlette invokes this handler on a threadpool thread, OUTSIDE the
    # except-block context — log.exception()'s implicit sys.exc_info()
    # would be empty there (verified empirically on starlette 1.10);
    # pass `exc` explicitly so the real traceback lands in the server log.
    log.error("unhandled exception on %s %s", request.method,
              request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"error": "internal server error"})


STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


MAX_BODY_BYTES = 1024 * 1024   # L-NEW-6: every legitimate body is tiny JSON


@app.middleware("http")
async def _body_size_middleware(request, call_next):
    """L-NEW-6: FastAPI has no built-in request-body size limit. A
    credential-less (open-mode) client could otherwise pin an anyio
    worker by uploading a multi-GB body — amplifying the accepted DoS
    class. All real bodies here are a few hundred bytes; cap at 1 MB.

    Security M-1: chunked bodies carry no Content-Length header, so
    they BYPASS the cap — Starlette would accumulate the ENTIRE body
    in memory before JSON parsing (unbounded growth -> OOM -> all
    in-flight downloads abandoned). Chunked bodies are now rejected
    with 411 before anything is read; every legitimate JSON client
    sends Content-Length."""
    # Security M-1: reject at the very top of request handling, without
    # calling call_next (the body must never be read/accumulated).
    if request.headers.get("transfer-encoding"):
        return JSONResponse(
            status_code=411,
            content={"error": "chunked transfer-encoding is not supported; send Content-Length"},
        )
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BODY_BYTES:
        return JSONResponse(
            status_code=413,
            content={"error": "request body too large"},
        )
    return await call_next(request)


# Security L-2: registration order is load-bearing: last-registered is
# outermost (runs first) — auth must run before the body cap so
# unauthenticated oversized requests get 401, not 413.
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
    routes (Ponytail S1: the guard + submit block was repeated three
    times verbatim).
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


def _enrich(record: ModelRecord) -> ModelRecord:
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
            # R6-P1: TTL-cached — re-reading every untracked repo's refs
            # head on every 5-15 s poll was the one uncached per-poll
            # disk access that scales with library size (NFS/SMB
            # $MODEL_ROOT).
            head = stats.discover_head_commit(repo_id)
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
    # R6-Sec-L3: object-src 'none' blocks <object>/<embed> plugin
    # injection; base-uri + form-action 'self' pin <base> rewrites and
    # form submission targets.
    # Security L-NEW-2 (round 7): nosniff stops the browser from
    # MIME-sniffing the response body into another content type.
    return FileResponse(os.path.join(STATIC_DIR, "index.html"),
                        headers={"X-Frame-Options": "DENY",
                                 "X-Content-Type-Options": "nosniff",
                                 "Content-Security-Policy":
                                     "default-src 'self'; "
                                     "script-src 'unsafe-inline'; "
                                     "style-src 'unsafe-inline'; "
                                     "object-src 'none'; "
                                     "base-uri 'self'; "
                                     "form-action 'self'"})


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

    # R6-P4 (Security M-3): resolve() is the route's only remote call
    # for Civitai (up-to-30 s synchronous _search/_fetch_model).
    # Non-blocking acquire — refuse with 429 instead of pinning another
    # anyio worker. The HF path does no remote call -> no sem.
    remote_lookup = req.source in ("civitai.com", "civitai.red")
    if remote_lookup and not _REMOTE_SEM.acquire(blocking=False):
        return JSONResponse(
            status_code=429,
            content={"error": "too many concurrent adds in flight; retry shortly"})
    try:
        meta = src.resolve(name)
    except CandidatesError as e:
        return JSONResponse(status_code=409, content={"candidates": e.candidates})
    except RemoteLookupError as e:
        # Arch Minor 3: sources surface remote lookup failures as
        # RemoteLookupError (one exception type, library-agnostic).
        log.warning("resolve failed (remote): %s", e)
        return JSONResponse(
            status_code=400,
            content={"error": _scrub(f"remote lookup failed: {e}")[:ERR_RESPONSE_MAX]})
    except (ValueError, RuntimeError, KeyError) as e:
        # F6: KeyError = malformed upstream response (e.g. Civitai JSON
        # missing `id`) -> clean 400, not a 500.
        return JSONResponse(status_code=400, content={"error": _scrub(str(e))[:ERR_RESPONSE_MAX]})
    finally:
        # R6-P4: release only what was acquired (the HF path skips).
        if remote_lookup:
            _REMOTE_SEM.release()

    st = state_mod.store()
    if req.source == "huggingface":
        mid = record_id_for(req.source, repo_id=meta["repo_id"])
    else:
        mid = record_id_for(req.source,
                            civitai_model_id=meta["civitai_model_id"],
                            slug=slugify(meta.get("name") or ""))
    if st.get(mid):
        return JSONResponse(status_code=409, content={"error": f"model already tracked: {mid}"})

    # R6-B5: record-id dedup is slug-based, so a remote rename (same
    # civitai_model_id, new name/slug) would slip past st.get(mid) and
    # download the same model twice under a second id. Scan existing
    # records for same source + civitai_model_id — one full deepcopy
    # pass over st.models(), fine at LAN scale (the same cost
    # list_models pays on every poll).
    if meta.get("civitai_model_id") is not None:
        for rec in st.models().values():
            if (rec.get("source") == req.source
                    and rec.get("civitai_model_id") == meta["civitai_model_id"]):
                return JSONResponse(
                    status_code=409,
                    content={"error": f"model already tracked "
                                      f"(civitai model id {meta['civitai_model_id']})"})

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
    # Perf H1: st.models() does a full copy.deepcopy of every record on
    # each call — fetch ONCE and reuse for both the tracked_ids set and
    # the loop below (the dict is only read, so this is a pure win).
    records = st.models()
    tracked_ids = {rec["id"] for rec in records.values() if rec.get("id")}
    for rec in records.values():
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
    # Perf M3: idempotency — an already-hot record must not re-copy the
    # entire model to the hot cache (O(model size) I/O) on a duplicate
    # click; answer success with no job queued.
    if rec.get("hot"):
        return {"hot": True}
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

    Security M-3: in-flight synchronous checks are bounded by
    _CHECK_SEM (429 past the cap) — closes the one cheap vector of the
    accepted remote-call DoS class (SECURITY.md 'Accepted risks').
    """
    rec = _record_or_404(mid)
    if rec.get("status") in MUTATING_STATUSES:
        return JSONResponse(status_code=409,
                            content={"error": f"model is busy ({rec['status']})"})
    # Security M-3: non-blocking acquire — refuse with 429 instead of
    # pinning another anyio worker with a ~30 s remote call.
    if not _CHECK_SEM.acquire(blocking=False):
        return JSONResponse(
            status_code=429,
            content={"error": "too many update checks in flight; retry shortly"})
    try:
        return stats.check_record(rec)
    finally:
        _CHECK_SEM.release()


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
    (F4) so the imported record settles AT IMPORT TIME: recording the
    `civitai_version_id` + `files` list now keeps the first update check
    a true comparison — a record without them settles only on its
    first successful update check (Bugs HIGH-2:
    CivitaiSource.check_for_updates adopts the latest version as its
    baseline), and without a recorded `files` list its first check
    flags a false "new version" until that check records the baseline.
    A fetch failure keeps the (unresolved) record; it settles on the
    first successful update check instead.
    """
    st = state_mod.store()
    if req.source == "huggingface":
        if not req.repo_id or "/" not in req.repo_id:
            return JSONResponse(status_code=400, content={"error": "repo_id 'org/repo' required"})
        # R6-B5: HF repo ids are case-insensitive — canonicalize after the
        # format check so a client cannot fabricate a case-variant twin
        # of a tracked repo (record id + cache dir are case-sensitive).
        req.repo_id = req.repo_id.lower()
        # Arch m10: verify the repo actually exists in the local cold cache
        # before tracking it — otherwise a client could fabricate
        # status="done" records for repos that are not on disk.
        cache_dir = hf_repo_cache_dir(config.HF_HOME_COLD, req.repo_id)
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
            remote_sha=hf_head_commit(req.repo_id),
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
            # R6-P4 (Security M-3): the metadata fetch is a synchronous
            # remote call — same non-blocking acquire + 429 as the
            # add-route resolve. The record upsert happens AFTER this
            # block, so a 429 has no side effects.
            if not _REMOTE_SEM.acquire(blocking=False):
                return JSONResponse(
                    status_code=429,
                    content={"error": "too many concurrent imports in flight; retry shortly"})
            try:
                src = get_source(req.source)
                # Arch M4: public wrappers — the route layer no longer
                # reaches into CivitaiSource privates.
                model = src.fetch_model(model_id)
                version = src.latest_version(model)
                # R6-S1: shared stamp trio + files-record builder (was
                # triplicated / verbatim-duplicated vs civitai.py).
                rec.update(src.version_meta_stamps(model, version))
                rec["files"] = src.version_files_as_records(version)
            except Exception as e:
                log.warning("%s: remote metadata fetch failed at import "
                            "(%s); record settles on the first update check",
                            model_dir, _scrub(e))
            finally:
                # R6-P4: release only what was acquired.
                _REMOTE_SEM.release()
        rec["size_bytes"] = stats.record_size(rec)
        st.upsert(rec)
        log.info("imported discovered Civitai model dir: %s", model_dir)
        return st.get(mid)
    return JSONResponse(status_code=400, content={"error": f"cannot import source: {req.source}"})
