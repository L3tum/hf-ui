"""Size computation + HF/Civitai update checks."""
import logging
import os
import threading
import time

from . import config, state
from .sources.base import CIVITAI_BASES, repo_dir_name
from .sources.civitai import select_version_files
from .sources.civitai import session as _session
from .util import SHA_RE, dir_size, iso_value, sizekb_to_bytes

log = logging.getLogger("hf_ui.stats")


def _check_interval_seconds() -> int:
    """F7: a set-but-empty `HF_UI_CHECK_INTERVAL` (classic compose footgun:
    `HF_UI_CHECK_INTERVAL:` in an env block) used to crash the app at
    import time (`int('')` -> ValueError); malformed values log and fall
    back to the default instead.

    Ponytail N2: the os.environ read is deliberate and call-time (not a
    config.py constant) so tests can monkeypatch the env — every other
    setting is import-time config.
    """
    raw = (os.environ.get("HF_UI_CHECK_INTERVAL") or "").strip()
    if not raw:
        return 6 * 3600
    try:
        return int(raw)
    except ValueError:
        log.warning("HF_UI_CHECK_INTERVAL=%r is not an integer; "
                    "using the default (6 h)", raw)
        return 6 * 3600


CHECK_INTERVAL_SECONDS = _check_interval_seconds()
# All other tunables are env vars (Arch m15) — check throttle now too.

# One HfApi client per process (Arch M2: check-all used to construct one
# per model). Lazy so importing stats does not import huggingface_hub.
_HF_API = None

# M8: the update checks share civitai.py's process-wide Civitai HTTP
# session (connection reuse, F6) instead of keeping a second
# module-private session for the same API.

# Named constants (Lint: magic numbers).
_API_TIMEOUT_S = 30
SIZE_DRIFT_TOLERANCE_BYTES = 10 * 1024   # drift within 10 KB == unchanged


def _hf_api():
    global _HF_API
    if _HF_API is None:
        from huggingface_hub import HfApi
        _HF_API = HfApi(token=config.HF_TOKEN or None)
    return _HF_API


def hf_repo_cache_dir(home: str, repo_id: str) -> str:
    return os.path.join(home, "hub", repo_dir_name(repo_id))


# L-1: a "sha" that is not 40 lowercase hex chars (a mistagged tag like
# "v1.2.3", or a user-supplied head_commit) would index a phantom
# snapshot dir and report 0 bytes instead of warning. Validator is
# util.SHA_RE (S2: no longer a local duplicate).


def hf_head_commit(repo_id: str) -> str | None:
    """Head commit of a repo in the cold cache (content of refs/main)."""
    refs = os.path.join(hf_repo_cache_dir(config.HF_HOME_COLD, repo_id), "refs", "main")
    if os.path.isfile(refs):
        try:
            with open(refs) as f:
                return f.read().strip() or None
        except OSError:
            return None
    return None


def hf_repo_size(home: str, repo_id: str, head_commit: str | None) -> int:
    """Size of the repo's current snapshot dir (the 'measured' size
    the UI shows).

    Shared-blob symlinks count once: dedup by (st_dev, st_ino) --
    same semantics as util.dir_size(), which this now delegates to
    (review Simplify S1)."""
    if not head_commit:
        return 0
    # L-1: refuse non-sha head values (see util.SHA_RE).
    if not SHA_RE.match(head_commit):
        log.warning("hf_repo_size: %r is not a git sha; refusing to "
                    "measure", head_commit)
        return 0
    return dir_size(os.path.join(hf_repo_cache_dir(home, repo_id),
                                "snapshots", head_commit))


def record_size(record: dict) -> int | None:
    """Computed size for a record (not persisted).

    Review Arch m11: returns None -- not 0 -- when the size cannot be
    measured (unknown source, IO error).  0 is a *measured* sentinel
    that would stop every future re-walk; None keeps "not yet measured"."""
    from .sources import SOURCES

    try:
        return int(SOURCES[record["source"]].record_size(record))
    except Exception:
        log.exception("record_size failed for %s", record.get("id"))
        return None


# ---------------------------------------------------------------------------
# TTL cache for _discover() sizes (HP-3: the UI polls every 5 s; untracked
# model dirs used to be fully re-walked on every poll)
# ---------------------------------------------------------------------------

DISCOVER_TTL_SECONDS = 300  # 5 min is plenty for "what is on disk" answers
_discover_cache: dict[tuple, tuple[float, int]] = {}
_discover_cache_lock = threading.Lock()


def _ttl_lookup(key: tuple, ttl_seconds: int) -> int | None:
    """Value if the entry exists and is younger than `ttl_seconds`."""
    with _discover_cache_lock:
        ent = _discover_cache.get(key)
        if ent is not None and time.time() - ent[0] < ttl_seconds:
            return ent[1]
    return None


def _ttl_store(key: tuple, value: int):
    with _discover_cache_lock:
        # N3 (Ponytail): no speculative eviction — the cache is bounded by
        # the number of model dirs on disk, which a LAN tool does not have
        # thousands of.
        _discover_cache[key] = (time.time(), value)


# Perf H1: while a download is in flight, size_bytes stays None until the
# job settles, so EVERY poll re-walks the growing model directory (a
# stat-storm on NFS/SMB shares that competes with the download itself).
# The poll path now caches its live size walks for a short window — a
# few-seconds-old number is fine for progress display. Job-side
# persistence (_persist_sizes) keeps using the uncached
# record_size()/hot_size() above.
# Perf Major 2: this TTL MUST stay strictly above the UI active-poll
# interval (5 s, POLL_ACTIVE_MS in hf_ui/static/index.html) — at TTL ==
# poll interval a cache hit expires before the very next poll (a read-only
# hit never refreshes the timestamp), so a record with size_bytes=None
# re-walks the full directory every 5 s: the stat-storm above.
POLL_SIZE_TTL_SECONDS = 15


def poll_record_size(record: dict) -> int | None:
    """TTL-cached record_size() for the poll hot path (Perf H1)."""
    key = ("poll-size", record.get("source"), record.get("id"))
    cached = _ttl_lookup(key, POLL_SIZE_TTL_SECONDS)
    if cached is not None:
        return cached
    value = record_size(record)
    if value is not None:
        _ttl_store(key, value)
    return value


def poll_hot_size(record: dict) -> int:
    """TTL-cached hot_size() for the poll hot path (Perf H1)."""
    key = ("poll-hot-size", record.get("source"), record.get("id"))
    cached = _ttl_lookup(key, POLL_SIZE_TTL_SECONDS)
    if cached is not None:
        return cached
    value = hot_size(record)
    _ttl_store(key, value)
    return value


def discover_repo_size(home: str, repo_id: str, head_commit: str | None) -> int:
    """TTL-cached hf_repo_size for the poll hot path."""
    key = ("hf", home, repo_id, head_commit)
    cached = _ttl_lookup(key, DISCOVER_TTL_SECONDS)
    if cached is not None:
        return cached
    v = hf_repo_size(home, repo_id, head_commit)
    _ttl_store(key, v)
    return v


def discover_dir_size(path: str) -> int:
    """TTL-cached dir size for the poll hot path."""
    key = ("dir", path)
    cached = _ttl_lookup(key, DISCOVER_TTL_SECONDS)
    if cached is not None:
        return cached
    v = dir_size(path)
    _ttl_store(key, v)
    return v


def hot_size(record: dict) -> int:
    """Size of the hot copy of a record (0 when not hot)."""
    src = record.get("source")
    if src == "huggingface" and record.get("repo_id"):
        head = record.get("remote_sha") or hf_head_commit(record["repo_id"])
        return hf_repo_size(config.HF_HOME_HOT, record["repo_id"], head) if head else 0
    if src in CIVITAI_BASES and record.get("civitai_dir"):
        return dir_size(os.path.join(config.CIVITAI_DIR_HOT, record["civitai_dir"]))
    return 0


# ---------------------------------------------------------------------------
# Update checks
# ---------------------------------------------------------------------------

def check_record(record: dict) -> dict:
    """Run the update check for one record, persist the result, return it.

    Network failures set update_available=None and never raise.
    """
    st = state.store()
    src_id = record.get("source")
    if src_id == "huggingface":
        _check_hf(record)
    elif src_id in CIVITAI_BASES:
        _check_civitai(record, CIVITAI_BASES[src_id])
    else:
        return record
    fields = {
        "update_available": record.get("update_available"),
        "last_update_check": record.get("last_update_check"),
        "remote_last_modified": record.get("remote_last_modified"),
    }
    return st.update(record["id"], **fields) or record


def _check_hf(record: dict):
    # F6: a hand-edited state.json record may lack repo_id — a bare
    # KeyError here would 500 the check-updates endpoint.
    repo_id = record.get("repo_id")
    if not repo_id:
        record["update_available"] = None
        return
    try:
        info = _hf_api().repo_info(repo_id)
    except Exception as e:
        log.warning("%s: update check failed: %s", repo_id, e)
        record["update_available"] = None
        return
    # Only stamp last_update_check on a successful check, so a failed check
    # does not silence the 6 h throttle window.
    record["last_update_check"] = state.now_iso()
    baseline = record.get("remote_sha") or hf_head_commit(repo_id)
    record["remote_last_modified"] = iso_value(getattr(info, "last_modified", None))
    record["update_available"] = (info.sha != baseline) if baseline else None


def _check_civitai(record: dict, base: str):
    version_id = record.get("civitai_version_id")
    if not version_id:
        record["update_available"] = None
        return
    try:
        r = _session.get(f"{base}/api/v1/model-versions/{version_id}",
                         timeout=_API_TIMEOUT_S)
        r.raise_for_status()
        v = r.json()
    except Exception as e:
        log.warning("civitai version %s: update check failed: %s", version_id, e)
        record["update_available"] = None
        return
    # Only stamp last_update_check on a successful check.
    record["last_update_check"] = state.now_iso()
    changed = False
    # Files are recorded with api_name = raw API file name (download time)
    # plus name = sanitized on-disk name. Match on the raw name so a
    # sanitized recorded name doesn't cause a permanent false positive.
    recorded = {
        (f.get("api_name") or f.get("name")): f for f in record.get("files", [])
    }
    # F1: iterate exactly the file set the downloader fetches (civitai
    # select_version_files = single source of truth); pre-F1 this side
    # ALSO treated non-primary type=="Model" files as expected, which
    # the download side ignores -> permanent false-positive 'new
    # version' + redundant re-downloads.
    for f in select_version_files(v.get("files", [])):
        rec = recorded.get(f.get("name"))
        if rec is None:
            changed = True
            continue
        sha = (f.get("hashes") or {}).get("SHA256")
        rec_sha = rec.get("sha256")
        if sha and rec_sha and sha.lower() != rec_sha.lower():
            changed = True
        size_api = sizekb_to_bytes(f)  # S3: shared sizeKB->bytes
        rec_size = rec.get("size_bytes") or 0
        if size_api and rec_size and abs(size_api - rec_size) > SIZE_DRIFT_TOLERANCE_BYTES:
            changed = True
    if (
        record.get("remote_version_updated_at")
        and v.get("updatedAt")
        and v["updatedAt"] != record["remote_version_updated_at"]
    ):
        changed = True
    record["update_available"] = changed
