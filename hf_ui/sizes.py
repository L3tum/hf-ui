"""Size-measurement dispatch + measurement-result TTL caches.

Round-13 split (Arch H-3): stats.py used to carry four unrelated
responsibilities — size-measurement dispatch, poll-path TTL caches,
discovery-path TTL caches, and update-check logic — and reached into
provider implementations instead of the base ABC. This module owns
the measurement dispatch (record_size / hot_size) and the poll-path
TTL caches (poll_record_size / poll_hot_size), plus the shared
measurement-result cache `discover_cache`: discovery.py's discover-path
caches ride the SAME cache instance (namespaced keys) because both
cache families are measurement answers the 5-15 s UI poll re-derives.
Arch #6 (themed review) moved the cache IMPLEMENTATION to
hf_ui/ttlcache.py — this module no longer hand-rolls a dict + lock +
ttl_lookup / ttl_store, and discovery drives the shared instance
through TtlCache's public get / set / invalidate_prefix instead of
reaching in here. update_checks.py owns the
update-check logic. (The former stats.py re-export façade that kept
the old import sites working during the round-13 migration was
deleted once every site imported from the owning modules.)

Contract notes (carried over from stats.py):
- int | None: None = "not yet measured" / unmeasurable — a persisted
  0 is a MEASURED zero (genuinely empty) and stops future re-walks
  (Perf F10).
- POLL_SIZE_TTL_SECONDS must stay strictly above the UI active-poll
  interval (pinned by
  test_sizes_update_checks.test_poll_size_ttl_exceeds_ui_active_poll_interval
  [Ponytail S4 (themed project-wide review)]).
"""
import logging

from . import sources, ttlcache
from .records import ModelRecord

log = logging.getLogger("hf_ui.sizes")

# ---------------------------------------------------------------------------
# Shared measurement-result TTL machinery
# ---------------------------------------------------------------------------

# Round-13 (H-2, Security LOW-1 / Ponytail S1): the "no entry" answer is
# the TTL_MISS sentinel, NOT a raw None — pre-round-13 ttl_lookup()
# returned None on a miss, which is indistinguishable from a CACHED
# None answer, so unmeasurable sizes (record_size/hot_size/hf_repo_size
# -> None) and HEAD misses (hf_head_commit -> None) were never actually
# cached: they recomputed — and hf_repo_size's 'not a git sha' warning
# re-logged — on EVERY 5-15 s UI poll, forever. A raw None is now a
# perfectly cacheable value: "the answer within this window is None".
# The value sentinels that existed to work around this
# (_SIZE_UNMEASURABLE / _HEAD_MISS) and the _POLL_SIZE_FAIL failure tag
# are gone — the value IS the answer, whatever it is. (The fixed failure
# modes stay fixed: record_size() failures still get the one-time
# warning + the same TTL window, and miss answers still ride their own
# short TTLs where the value itself selects them — see
# discovery.discover_head_commit.)
TTL_MISS = ttlcache.MISS

# R6-P1: values are ints (sizes) or str heads (discover_head_commit);
# round-13 H-2: or None (an unmeasurable/absent answer — cacheable like
# any other value now).
#
# Arch #6 (themed review): this was a bare dict + a threading.Lock + the
# ttl_lookup / ttl_store helpers this module hand-rolled, in the same
# shape oidc.py and discovery.py hand-rolled theirs. All four now share
# ttlcache.TtlCache. The INSTANCE stays here and stays the single
# shared one (poll + discover paths, namespaced keys) because those are
# measurement answers the same UI poll re-derives, and because
# tests/conftest.py's cache-isolation fixture reaches it by this name.
# The two intended consequences of consolidating: an expired entry is
# evicted on the next write and the entry count is bounded by
# ttlcache.MAX_ENTRIES — TTL durations, cache keys and invalidation
# timing are unchanged.
discover_cache = ttlcache.TtlCache()


# Perf P-1 (round 7): record ids whose record_size() failure has already
# been warned about once; a SUCCESS discards the id again, so a record
# that recovers and later fails again can warn once more.
_size_fail_warned: set = set()


def record_size(record: ModelRecord) -> int | None:
    """Computed size for a record (not persisted).

    Review Arch m11: returns None — not 0 — when the size cannot be
    measured (unknown source, IO error).  0 is a *measured* sentinel
    that would stop every future re-walk; None keeps "not yet measured".

    Arch Major 1/3: dispatch through the source registry — adding a
    provider means implementing ModelSource.record_size(), not adding
    an `if src ==` branch here (round-13 Arch Medium-1 generalized the
    same rule to the hot side, see hot_size()).

    Note: `sources.SOURCES` is resolved through the module attribute at
    call time (the old stats.py imported SOURCES function-locally for
    exactly this reason) — tests patch `hf_ui.sources.SOURCES` and
    expect the patch to be seen here.
    """
    try:
        size = sources.SOURCES[record["source"]].record_size(record)
        # R12-SecL4 (round-12 review, Security L-4): the source's
        # record_size() may return None = 'not yet measured'
        # (hf_repo_size's unmeasurable-head sentinel — R11-BugsL4's
        # falsy-head path plus R12's non-sha-head path). Pre-R12 the
        # int(None) coercion below raised TypeError into the
        # except-branch, logging a spurious 'record_size failed'
        # warning and parking the record id in the _size_fail_warned
        # negative cache.
        if size is None:
            return None
        size = int(size)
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
    """TTL-cached record_size() for the poll hot path (Perf H1).

    Round-13 H-2 (Security LOW-1): the answer — int OR None (both a
    failure and an unmeasurable answer are None) — is cached VERBATIM
    under its own key. Pre-round-13 the None answer rode the
    _POLL_SIZE_FAIL sentinel, which conflated 'record_size raised'
    with 'record_size answered unmeasurable' — the inconsistency the
    round-12 _SIZE_UNMEASURABLE fix applied to the HOT path only.
    Functionally both are 'the window's answer is None', so they now
    cache identically, and a failure still keeps its one-time warning +
    window (record_size's _size_fail_warned + this cache)."""
    key = ("poll-size", record.get("source"), record.get("id"))
    cached = discover_cache.get(key)
    if cached is not TTL_MISS:
        return cached
    value = record_size(record)
    discover_cache.set(key, value, POLL_SIZE_TTL_SECONDS)
    return value


def poll_hot_size(record: dict) -> int | None:
    """TTL-cached hot_size() for the poll hot path (Perf H1).

    R12-SecL4: int | None — hot_size() can return None (unmeasurable
    HF head; see its docstring). Round-13 H-2: that None caches
    directly under its own key (pre-round-13 it rode the
    _SIZE_UNMEASURABLE sentinel — same window semantics, no longer
    needing a value tag because the shared cache's MISS sentinel
    distinguishes "no entry" from "the answer is None"; Arch #6 moved
    this cache to hf_ui/ttlcache.py and kept that distinction)."""
    key = ("poll-hot-size", record.get("source"), record.get("id"))
    cached = discover_cache.get(key)
    if cached is not TTL_MISS:
        return cached
    value = hot_size(record)
    discover_cache.set(key, value, POLL_SIZE_TTL_SECONDS)
    return value


def hot_size(record: ModelRecord) -> int | None:
    """Size of the hot copy of a record.

    R12-SecL4 (Security L-4): returns None when the HF head is
    unmeasurable (hf_repo_size's non-sha sentinel) — the same
    None-means-unmeasured semantics as record_size(), so a '0 B'
    never displays for an unmeasurable model.

    H-1 pass re-review (Bugs LOW potential): a record with NO resolvable
    head at all (remote_sha absent AND no local refs head) is
    unmeasurable too — None, not the old `return 0`, which displayed a
    persistent measured '0 B' on the hot side while the cold side
    reported '—' for the same record.

    Round-13 (Arch Medium-1): the provider-specific measurement moved
    onto the sources (ModelSource.hot_size) — this dispatch has no
    `if src ==` branches anymore; adding a provider means implementing
    its hot_size(), not touching this module. The unknown/absent-
    source fallback (a measured zero, pinned by
    test_check_record_fields.test_hot_size_unknown_source_returns_zero)
    stays here."""
    s = sources.SOURCES.get(record.get("source"))
    if s is None:
        return 0
    return s.hot_size(record)
