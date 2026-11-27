"""FastAPI app: all routes + static UI."""
import base64
import contextlib
import glob
import hmac
import logging
import os
import re
import time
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

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("hf_ui.server")

# Statuses in which a record's files are being mutated; destructive or
# conflicting operations refuse to run while one of these is active (H5).
# ("pending" counts as busy for the 409 guard even though no job runs yet.)
BUSY_STATUSES = {"pending", "downloading", "updating", "making_hot", "deleting"}

# Statuses in which files are actively being written — check-all skips these.
MUTATING_STATUSES = {"downloading", "updating", "making_hot", "deleting"}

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
    """Remove *.part files left by an interrupted Civitai download.

    Civitai downloads stream to <dest>.part then os.replace(); at startup no
    job is running, so any .part file is from a dead process.
    """
    if not os.path.isdir(config.CIVITAI_DIR_COLD):
        return
    for part in glob.glob(os.path.join(config.CIVITAI_DIR_COLD, "*", "*.part")):
        with contextlib.suppress(OSError):
            os.unlink(part)
            log.info("removed stale partial download: %s", part)


@asynccontextmanager
async def _lifespan(_app):
    _reconcile_interrupted_jobs()
    _clean_stale_part_files()
    yield


app = FastAPI(title="hf-ui", lifespan=_lifespan)
runner = jobs.JobRunner(max_workers=2)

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
                content={"detail": "authentication required"},
                headers={"WWW-Authenticate": 'Basic realm="hf-ui"'},
            )
    return await call_next(request)


def _scrub(msg) -> str:
    """Replace absolute container paths and secrets with $VAR names so error
text sent to callers / state.json does not leak the filesystem layout or
the Civitai API key (HP-1: requests exceptions embed full download URLs
including token=...)."""
    msg = str(msg or "")
    for var, path in (("$MODEL_ROOT", config.MODEL_ROOT),
                     ("$HOT_MODEL_ROOT", config.HOT_MODEL_ROOT),
                     ("$HF_HOME_COLD", config.HF_HOME_COLD),
                     ("$HF_HOME_HOT", config.HF_HOME_HOT),
                     ("$CIVITAI_DIR_COLD", config.CIVITAI_DIR_COLD),
                     ("$CIVITAI_DIR_HOT", config.CIVITAI_DIR_HOT)):
        if path:
            msg = msg.replace(path, var)
    if config.CIVITAI_API_KEY:
        msg = msg.replace(config.CIVITAI_API_KEY, "[REDACTED]")
    return msg


# ---------------------------------------------------------------------------
# Job wrappers (run in the ThreadPoolExecutor; never crash the server)
# ---------------------------------------------------------------------------

def _persist_sizes(record_id: str):
    """H6: persist size_bytes/hot_size_bytes on completion so the 5 s poll
    does not have to re-walk every model directory. A persisted 0 is a
    measured zero (genuinely empty model) and stops future re-walks (F10)."""
    st = state_mod.store()
    if st.get(record_id) is None:
        return
    try:
        rec = st.get(record_id)
        st.update(record_id,
                  size_bytes=stats.record_size(rec),
                  hot_size_bytes=(stats.hot_size(rec) if rec.get("hot") else 0))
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


def _job_download(record_id: str, updating: bool = False):
    st = state_mod.store()
    record = st.get(record_id)
    if not record:
        log.warning("%s: record gone before job start", record_id)
        return
    label = record.get("repo_id") or record.get("name") or record_id
    src = get_source(record["source"])
    status = "updating" if updating else "downloading"
    st.update(record_id, status=status, message=f"{status}...", error=None)
    before = dict(record)
    try:
        if updating:
            src.start_update(record)
        else:
            src.start_download(record)
        _apply_job_changes(record_id, before, record)
        _persist_sizes(record_id)
        log.info("%s: %s done", label, status)
    except Exception as e:
        log.exception("%s: %s failed", label, status)
        if st.get(record_id) is not None:
            st.update(record_id, status="error",
                      message=_scrub(e)[:500], error=_scrub(e)[:500])


def _job_make_hot(record_id: str):
    st = state_mod.store()
    record = st.get(record_id)
    if not record:
        return
    label = record.get("repo_id") or record.get("name") or record_id
    src = get_source(record["source"])
    st.update(record_id, status="making_hot", message="making hot...", error=None)
    before = dict(record)
    try:
        src.make_hot(record)
        _apply_job_changes(record_id, before, record)
        _persist_sizes(record_id)
        log.info("%s: make-hot done", label)
    except Exception as e:
        log.exception("%s: make-hot failed", label)
        if st.get(record_id) is not None:
            st.update(record_id, status="error",
                      message=f"make hot failed: {_scrub(e)}"[:500],
                      error=_scrub(e)[:500])


def _job_delete(record_id: str):
    st = state_mod.store()
    record = st.get(record_id)
    if not record:
        return
    label = record.get("repo_id") or record.get("name") or record_id
    src = get_source(record["source"])
    st.update(record_id, status="deleting", message="deleting...", error=None)
    try:
        src.start_delete(record)
    except Exception as e:
        log.exception("%s: delete failed", label)
        st.update(record_id, status="error",
                  message=f"delete failed: {_scrub(e)}"[:500],
                  error=_scrub(e)[:500])
        return
    st.remove(record_id)
    log.info("%s: deleted", label)


def _job_check_all(force: bool = False):
    """F-6: run the all-models update check as a tracked background job
    instead of synchronously in a request thread (no per-model <=30 s remote
    calls blocking the API, no thread-pool pinning).

    Arch M2 / Perf F3: records in a busy status are skipped (their files
    are being mutated), checks fan out to a bounded pool instead of
    sequentially pinning one of the two job-pool workers, and the shared
    HfApi client comes from stats._hf_api().
    """
    from concurrent.futures import ThreadPoolExecutor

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


def _queue_model_job(mid: str, job, *args) -> dict | JSONResponse:
    """Busy-guard + submit pattern shared by the delete / make-hot / update
    routes (Ponytail S1: the guard + submit block was repeated 3× verbatim).
    Returns the 202 payload, or a 409/202 JSONResponse to pass through.
    """
    rec = _record_or_404(mid)
    if rec.get("status") in BUSY_STATUSES:
        return JSONResponse(status_code=409,
                            content={"error": f"model is busy ({rec['status']})"})
    if not runner.submit(mid, job, *args):
        return JSONResponse(status_code=202,
                            content={"queued": False, "reason": "job already running"})
    return {"queued": True}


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
    """Record + size fields. Prefer sizes persisted by jobs on completion
    (H6). None = "not yet measured" → compute live; a persisted 0 is a
    measured zero and is used as-is (no re-walk on every poll, Perf F10).

    Also exposes `busy` (Ponytail N1: the UI no longer mirrors BUSY_STATUSES
    in JavaScript — single source of truth stays in Python)."""
    out = dict(record)
    out["busy"] = record.get("status") in BUSY_STATUSES
    sz = record.get("size_bytes")
    out["size_bytes"] = sz if sz is not None else stats.record_size(record)
    if record.get("hot"):
        hsz = record.get("hot_size_bytes")
        out["hot_size_bytes"] = hsz if hsz is not None else stats.hot_size(record)
    return out


def _discover(tracked_repo_ids: set, tracked_civitai_dirs: set) -> list:
    """Models present on disk but not tracked in state."""
    discovered = []
    hub_cold = os.path.join(config.HF_HOME_COLD, "hub")
    hub_hot = os.path.join(config.HF_HOME_HOT, "hub")
    if os.path.isdir(hub_cold):
        for entry in sorted(os.listdir(hub_cold)):
            if not entry.startswith("models--") or not os.path.isdir(os.path.join(hub_cold, entry)):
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
                "source": "civitai",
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

@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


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

    name = (req.name or "").strip()
    if not name:
        return JSONResponse(status_code=400, content={"error": "name is required"})

    try:
        meta = src.resolve(name, local_dir=local_dir, include=include)
    except CandidatesError as e:
        return JSONResponse(status_code=409, content={"candidates": e.candidates})
    except requests.RequestException as e:
        log.warning("resolve failed (remote): %s", e)
        return JSONResponse(status_code=400,
                            content={"error": _scrub(f"remote lookup failed: {e}")[:300]})
    except (ValueError, RuntimeError) as e:
        return JSONResponse(status_code=400, content={"error": _scrub(str(e))[:300]})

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
    runner.submit(mid, _job_download, mid)
    log.info("queued download: %s (%s)", mid, req.source)
    return {"id": mid}


@app.get("/api/models")
def list_models():
    st = state_mod.store()
    models = []
    tracked_repo_ids = set()
    tracked_civitai_dirs = set()
    for rec in st.models().values():
        models.append(_enrich(rec))
        if rec.get("repo_id"):
            tracked_repo_ids.add(rec["repo_id"])
        if rec.get("civitai_dir"):
            tracked_civitai_dirs.add(rec["civitai_dir"])
    return {"models": models, "discovered": _discover(tracked_repo_ids, tracked_civitai_dirs)}


@app.get("/api/models/{mid}")
def get_model(mid: str):
    return _enrich(_record_or_404(mid))


@app.post("/api/models/{mid}/hot", status_code=202)
def make_hot(mid: str):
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
    src = get_source(rec["source"])
    try:
        src.unhot(rec)
    except Exception as e:
        log.exception("%s: unhot failed", mid)
        raise HTTPException(400, f"unhot failed: {_scrub(e)}") from e
    state_mod.store().upsert(rec)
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
        slug = m.group(2) if m else model_dir
        mid = record_id_for(req.source, civitai_model_id=model_id, slug=slug)
        if st.get(mid):
            return JSONResponse(status_code=409, content={"error": f"model already tracked: {mid}"})
        rec = state_mod.new_record(
            id=mid, source=req.source, name=slug,
            civitai_model_id=model_id, civitai_dir=model_dir,
            status="done", message="imported (pre-existing model)",
        )
        rec["size_bytes"] = stats.record_size(rec)
        st.upsert(rec)
        log.info("imported discovered Civitai model dir: %s", model_dir)
        return st.get(mid)
    return JSONResponse(status_code=400, content={"error": f"cannot import source: {req.source}"})
