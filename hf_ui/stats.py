"""Size computation + update-check dispatch."""
import copy
import logging
import os
import threading
import time

from . import config, state
from .records import ModelRecord
from .sources.base import CIVITAI_BASES
from .sources.huggingface import hf_head_commit, hf_repo_size  # R6-D1
from .util import dir_size, env_int

log = logging.getLogger("hf_ui.stats")

# R6-lint: named owner for the 6 h default used by _check_interval_seconds'
# empty + malformed fallbacks (was two bare `6 * 3600` literals).
_DEFAULT_CHECK_INTERVAL_SECONDS = 6 * 3600


def _check_interval_seconds() -> int:
    """F7: a set-but-empty `HF_UI_CHECK_INTERVAL` (classic compose footgun:
    `HF_UI_CHECK_INTERVAL:` in an env block) used to crash the app at
    import time (`int('')` -> ValueError); malformed values log and fall
    back to the default instead.

    Ponytail N2: the os.environ read is deliberate and call-time (not a
    config.py constant) so tests can monkeypatch the env — every other
    setting is import-time config.
    Ponytail S1: the read-parse core is util.env_int (shared with
    __main__._port_default).
    """
    value, raw = env_int("HF_UI_CHECK_INTERVAL",
                         _DEFAULT_CHECK_INTERVAL_SECONDS)
    if raw is not None:
        log.warning("HF_UI_CHECK_INTERVAL=%r is not an integer; "
                    "using the default (6 h)", raw)
        return _DEFAULT_CHECK_INTERVAL_SECONDS
    return value


CHECK_INTERVAL_SECONDS = _check_interval_seconds()
# All other tunables are env vars (Arch m15) — check throttle now too.


# Perf P-1 (round 7): record ids whose record_size() failure has already
# been warned about once; a SUCCESS discards the id again, so a record
# that recovers and later fails again can warn once more.
_size_fail_warned: set = set()


def record_size(record: ModelRecord) -> int | None:
    """Computed size for a record (not persisted).

    Review Arch m11: returns None -- not 0 -- when the size cannot be
    measured (unknown source, IO error).  0 is a *measured* sentinel
    that would stop every future re-walk; None keeps "not yet measured"."""
    from .sources import SOURCES

    try:
        size = int(SOURCES[record["source"]].record_size(record))
    except Exception as e:
        # Perf P-1 (round 7): demoted from log.exception() — a full
        # traceback on EVERY 5 s poll, forever, for a hand-edited state
        # file — to a ONE-TIME warning per record id (see
        # poll_record_size's negative cache below).
        rid = record.get("id")
        if rid not in _size_fail_warned:
            _size_fail_warned.add(rid)
            log.warning("record_size failed for %s: %s", rid, e)
        return None
    _size_fail_warned.discard(record.get("id"))
    return size


# ---------------------------------------------------------------------------
# TTL cache for _discover() sizes (HP-3: the UI polls every 5 s; untracked
# model dirs used to be fully re-walked on every poll)
# ---------------------------------------------------------------------------

DISCOVER_TTL_SECONDS = 300  # 5 min is plenty for "what is on disk" answers
# R6-P1: values are ints (sizes) or str heads (discover_head_commit).
# Perf P-1 (round 7): poll_record_size() failures store the
# _POLL_SIZE_FAIL sentinel (negative cache), hence the `| object`.
_discover_cache: dict[tuple, tuple[float, int | str | object]] = {}
_discover_cache_lock = threading.Lock()


def _ttl_lookup(key: tuple, ttl_seconds: int) -> int | str | None:
    """Value if the entry exists and is younger than `ttl_seconds`."""
    with _discover_cache_lock:
        ent = _discover_cache.get(key)
        if ent is not None and time.time() - ent[0] < ttl_seconds:
            return ent[1]
    return None


def _ttl_store(key: tuple, value: int | str | object):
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

# Perf P-1 (round 7): negative-cache sentinel — poll_record_size() stores
# this for records whose record_size() failed, giving the failure the
# same POLL_SIZE_TTL_SECONDS window as a success (no re-raise, no re-log,
# no re-walk on every 5 s poll until the window expires).
_POLL_SIZE_FAIL = object()


def poll_record_size(record: dict) -> int | None:
    """TTL-cached record_size() for the poll hot path (Perf H1)."""
    key = ("poll-size", record.get("source"), record.get("id"))
    cached = _ttl_lookup(key, POLL_SIZE_TTL_SECONDS)
    if cached is not None:
        # Perf P-1 (round 7): negative-cache hit — return None WITHOUT
        # recomputing (no re-raise, no re-log) for the whole window.
        return None if cached is _POLL_SIZE_FAIL else cached
    value = record_size(record)
    # Perf P-1 (round 7): failures get the same TTL window as successes
    # — a record whose record_size() keeps raising (unknown `source` in
    # a hand-edited state file) must not re-raise + log on every poll.
    _ttl_store(key, _POLL_SIZE_FAIL if value is None else value)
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


# R8-L2: short TTL for the negative-cache entry in discover_head_commit()
# below. Pre-R8-L2 a None from hf_head_commit was NEVER cached, so a
# repo with unresolvable refs paid O(snapshot-count) syscalls on EVERY
# 5-15 s poll; pinning None for the full DISCOVER_TTL_SECONDS would
# delay seeing a head that appears between polls (a download finishing)
# too long, so failures get their own short TTL.
HEAD_MISS_TTL_SECONDS = 60
_HEAD_MISS = object()


def discover_head_commit(repo_id: str) -> str | None:
    """TTL-cached hf_head_commit for the poll hot path (R6-P1).

    Non-None values are cached for DISCOVER_TTL_SECONDS. R8-L2: a
    missing refs head (hf_head_commit -> None) is now cached too, but
    only for the short HEAD_MISS_TTL_SECONDS window — pre-fix None was
    never cached, so a repo with unresolvable refs paid O(snapshot-
    count) syscalls on EVERY 5-15 s poll; caching None for the full
    300 s would delay seeing a head that appears between polls (a
    download finishing).
    """
    key = ("hf-head", repo_id)
    with _discover_cache_lock:
        ent = _discover_cache.get(key)
    if ent is not None:
        ttl = (HEAD_MISS_TTL_SECONDS if ent[1] is _HEAD_MISS
               else DISCOVER_TTL_SECONDS)
        if time.time() - ent[0] < ttl:
            return None if ent[1] is _HEAD_MISS else ent[1]
    v = hf_head_commit(repo_id)
    _ttl_store(key, _HEAD_MISS if v is None else v)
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

def check_record(record: ModelRecord) -> ModelRecord:
    """Run the update check for one record, persist the result, return it.

    R8-F3: persist ONLY the fields the check actually changed. The
    previous field list persisted files/civitai_version_id from the
    REQUEST-TIME snapshot even when the check never touched them — a
    check in flight during an update then settled LAST and restored the
    pre-update files/civitai_version_id over the update job's settle
    (record/disk mismatch + a false "new version" badge). Settle-on-
    first-check still rides along correctly: when the check WRITES
    civitai_version_id/files/publish_date, those are changed fields and
    are persisted.
    """
    from .sources import SOURCES

    src = SOURCES.get(record.get("source"))
    if src is None:
        return record
    # R8-F3: persist only what the check changed (pre/post diff). The
    # pre-snapshot is a DEEP copy (Arch M1): a shallow dict(record)
    # would alias record["files"] between before/after, so a source
    # that mutates the files list in place (the natural shape of the
    # planned torrent source) would diff as "unchanged" and its change
    # would be silently never persisted — the same aliasing trap
    # _job_download pays this deepcopy cost for (R6-Arch-3).
    pre = copy.deepcopy(record)
    src.check_for_updates(record)
    changed = {k: record[k] for k in record if record.get(k) != pre.get(k)}
    if not changed:
        return record
    st = state.store()
    return st.update(record["id"], **changed) or record
