"""Arch #6 (themed review): the one TTL cache every call site shares.

Pins hf_ui/ttlcache.py's own contract — the pieces the four hand-rolled
caches each re-implemented (and, in none of them, evicted):

- expiry at the boundary, with the same strict `<` sizes' ttl_lookup
  used, so the migrated call sites keep the windows their tests pin;
- eviction of expired entries on write, and the size bound — the ONLY
  intended behavioural deltas of the consolidation;
- exact + prefix invalidation: the public seam discovery invalidates
  through instead of popping keys out of sizes' dict;
- the deterministic clock seam (no sleeping, no rewriting stored
  entries from outside the cache);
- a small multi-thread smoke test: jobs run in a thread pool and all
  four caches are process-global.

Then the encapsulation half of the finding: discovery reaches the
shared measurement cache through its public API only.
"""
import threading
import time

from hf_ui import discovery as discovery_mod
from hf_ui import sizes
from hf_ui.ttlcache import MAX_ENTRIES, MISS, TtlCache


class FakeClock:
    """Deterministic clock: the cache reads time through this seam."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _cache(**kwargs) -> TtlCache:
    return TtlCache(clock=FakeClock(), **kwargs)


# ---------------------------------------------------------------------------
# Expiry
# ---------------------------------------------------------------------------

def test_hit_inside_the_window_and_miss_at_the_boundary():
    clock = FakeClock()
    cache = TtlCache(clock=clock)
    cache.set("k", 42, 60)
    clock.advance(59)
    assert cache.get("k") == 42, "inside the window is a hit"
    clock.advance(1)
    assert cache.get("k") is MISS, \
        "Arch #6 keeps the predecessors' strict < boundary: an entry at " \
        "exactly its TTL is already expired"
    assert cache.get("never-stored") is MISS


def test_none_is_a_cacheable_answer_and_miss_is_a_sentinel():
    """Round-13 H-2's contract, now owned by the cache itself: "no
    entry" must stay distinguishable from "the answer is None" — that
    is why sizes/discovery/oidc all cache None answers at all."""
    cache = _cache()
    assert cache.get("k") is MISS
    cache.set("k", None, 60)
    assert cache.get("k") is None


def test_a_short_window_for_the_failure_answer_is_declared_at_the_write():
    """The oidc negative-cache / discovery HEAD-miss idiom: the failure
    answer rides a short window, the success answer the long one. Both
    windows come from the writer that already knows which answer it is
    storing."""
    clock = FakeClock()
    cache = TtlCache(clock=clock)
    cache.set("head", None, 60)      # discovery.discover_head_commit(None)
    cache.set("size", 7, 300)        # discovery.discover_dir_size(7)
    clock.advance(61)
    assert cache.get("head") is MISS
    assert cache.get("size") == 7


def test_ttl_none_never_expires():
    """oidc's JWK -> public-key memo: a converted key stayed valid until
    the process died. ttl=None says that; a very long number would not,
    and the TTL durations of the migrated caches are unchanged."""
    clock = FakeClock()
    cache = TtlCache(clock=clock)
    key = object()
    cache.set("kid", key, None)
    clock.advance(MAX_ENTRIES * 1000)
    assert cache.get("kid") is key


def test_reads_do_not_refresh_the_window():
    """Perf Major 2's invariant, carried over: a hit that re-stamped its
    own entry would keep an expired size alive forever under a poll loop
    that never stops reading — reads stay read-only."""
    clock = FakeClock()
    cache = TtlCache(clock=clock)
    cache.set("k", 1, 60)
    clock.advance(59)
    assert cache.get("k") == 1
    clock.advance(1)
    assert cache.get("k") is MISS


def test_a_write_refreshes_the_window():
    clock = FakeClock()
    cache = TtlCache(clock=clock)
    cache.set("k", 1, 60)
    clock.advance(59)
    cache.set("k", 2, 60)
    clock.advance(59)
    assert cache.get("k") == 2, "a re-write starts a new window"


# ---------------------------------------------------------------------------
# Eviction + size bound (the two intended deltas)
# ---------------------------------------------------------------------------

def test_expired_entries_are_evicted_on_write():
    clock = FakeClock()
    cache = TtlCache(clock=clock)
    cache.set("old", 1, 10)
    assert len(cache) == 1
    clock.advance(11)
    assert len(cache) == 1, "nothing sweeps without a write"
    assert cache.get("old") is MISS
    assert len(cache) == 1, "get() is a read: it must not mutate the cache"
    cache.set("new", 2, 10)
    assert "old" not in cache, \
        "Arch #6 delta 1: an expired entry is EVICTED (the four " \
        "predecessors only ever ignored one, and grew forever)"
    assert len(cache) == 1


def test_the_bound_evicts_oldest_writes_first():
    cache = TtlCache(max_entries=4, clock=FakeClock())
    for i in range(6):
        cache.set(i, i, 100)
    assert len(cache) == 4, "Arch #6 delta 2: the entry count is bounded"
    assert 0 not in cache and 1 not in cache, "the oldest writes go first"
    assert 4 in cache and 5 in cache, "the newest entries survive"


def test_a_never_expiring_entry_still_respects_the_bound():
    """oidc's public-key cache is the ttl=None case, and it is the cache
    the finding called out as unbounded — the bound must cover it."""
    cache = TtlCache(max_entries=3, clock=FakeClock())
    for i in range(5):
        cache.set(i, i, None)
    assert len(cache) == 3
    assert 0 not in cache and 4 in cache


# ---------------------------------------------------------------------------
# Invalidation
# ---------------------------------------------------------------------------

def test_invalidate_takes_the_exact_key():
    cache = _cache()
    cache.set(("dir", "/a"), 1, 300)
    cache.set(("dir", "/b"), 2, 300)
    assert cache.invalidate(("dir", "/a")) is True
    assert cache.invalidate(("dir", "/a")) is False, "a second drop is a no-op"
    assert ("dir", "/a") not in cache
    assert cache.get(("dir", "/b")) == 2, "exact invalidation takes one key"


def test_invalidate_prefix_takes_a_key_group():
    cache = _cache()
    cache.set(("discover-listing", "/root"), ["a"], 30)
    cache.set(("discover-listing", "/other"), ["b"], 30)
    cache.set(("discover-dest-dirs",), ["/root/x"], 30)
    cache.set(("dir", "/root"), 7, 300)
    assert cache.invalidate_prefix(("discover-listing",)) == 2
    assert cache.get(("discover-dest-dirs",)) == ["/root/x"], \
        "a sibling key-group is not collateral damage"
    assert cache.invalidate_prefix(("discover-dest-dirs",)) == 1
    assert cache.get(("dir", "/root")) == 7, \
        "a prefix drop takes the group, never the whole cache"


def test_clear_empties_the_cache():
    cache = _cache()
    cache.set("k", 1, 300)
    cache.clear()
    assert len(cache) == 0


# ---------------------------------------------------------------------------
# Concurrency (jobs run in a thread pool; these caches are shared)
# ---------------------------------------------------------------------------

def test_concurrent_gets_sets_and_invalidations_stay_consistent():
    errors: list[str] = []
    stop = threading.Event()
    cache = TtlCache(max_entries=64, clock=time.time)

    def writer(tid: int) -> None:
        try:
            for i in range(400):
                cache.set((tid, i % 20), i, 60)
                if i % 7 == 0:
                    cache.invalidate((tid, i % 20))
                if i % 23 == 0:
                    cache.invalidate_prefix((tid,))
        except Exception as e:
            errors.append(f"writer {tid}: {e!r}")

    def reader(tid: int) -> None:
        try:
            while not stop.is_set():
                v = cache.get((tid % 4, 3))
                if v is not MISS and not isinstance(v, int):
                    errors.append(f"reader {tid}: torn value {v!r}")
                cache.get(("absent", tid))
        except Exception as e:
            errors.append(f"reader {tid}: {e!r}")

    writers = [threading.Thread(target=writer, args=(t,)) for t in range(4)]
    readers = [threading.Thread(target=reader, args=(t,)) for t in range(4)]
    for t in writers + readers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    for t in readers:
        t.join()

    assert errors == [], errors
    assert len(cache) <= 64, "the bound holds under concurrent writers"


# ---------------------------------------------------------------------------
# Arch #6's encapsulation half: discovery uses the public API
# ---------------------------------------------------------------------------

def test_discovery_no_longer_carries_sizes_cache_internals():
    """The breach the finding named: discovery imported sizes' lock and
    the ttl_lookup / ttl_store pair and popped keys out of sizes' dict
    by hand (comments at the old discovery.py:312 / :605 / :669
    described that coupling). None of those names may come back."""
    for gone in ("discover_cache_lock", "ttl_lookup", "ttl_store",
                 "_discover_cache"):
        assert not hasattr(discovery_mod, gone), \
            f"Arch #6: discovery must not hold sizes' cache internal {gone!r}"
    # ...and sizes no longer hand-rolls the lookup/store helpers either.
    assert not hasattr(sizes, "ttl_lookup")
    assert not hasattr(sizes, "ttl_store")


def test_the_shared_cache_offers_no_cross_module_mutation():
    """The private dict is gone, not renamed: the object sizes hands out
    cannot be assigned into or popped from by any caller, which is what
    made the old cross-module pop possible."""
    assert isinstance(sizes.discover_cache, TtlCache)
    for mutator in ("__setitem__", "pop", "popitem", "setdefault", "update"):
        assert not hasattr(sizes.discover_cache, mutator), \
            f"Arch #6: {mutator} would let a caller mutate the cache behind " \
            "its owner's back — the discovery/sizes breach needs this gone"
    # The one surviving handle by the old name is gone too, not renamed:
    # sizes.discover_cache_lock was an alias of the cache's own lock kept
    # ONLY for conftest._clean_ttl_cache's wrapper; that fixture now uses
    # the public clear() (atomic under the cache's own RLock). A second
    # exported lock handle would invite caller-side composition around
    # the cache again — the encapsulation Arch #6 removed.
    assert not hasattr(sizes, "discover_cache_lock"), \
        "Arch #6: the cache's lock must not be exported under a second " \
        "name — the public get/set/invalidate/clear API is the seam"


def test_invalidate_discover_listing_uses_the_public_prefix_api(monkeypatch):
    """Both halves of the invalidation contract: the same keys go away at
    the same moment (the listing + dest-dir groups, and nothing else),
    and it happens by calling the cache's public invalidate_prefix."""
    cache = sizes.discover_cache
    cache.clear()
    cache.set(("discover-listing", "/root"), ["x"], 30)
    cache.set(("discover-dest-dirs",), ["/root/x"], 30)
    cache.set(("poll-size", "huggingface", "m"), 5, sizes.POLL_SIZE_TTL_SECONDS)
    cache.set(("hf-head", "org/x"), "a" * 40, discovery_mod.DISCOVER_TTL_SECONDS)

    seen: list[tuple] = []
    real = cache.invalidate_prefix

    def spy(prefix):
        seen.append(prefix)
        return real(prefix)

    monkeypatch.setattr(cache, "invalidate_prefix", spy)
    discovery_mod.invalidate_discover_listing()

    assert seen == [("discover-listing",), ("discover-dest-dirs",)], \
        "Arch #6: discovery invalidates through the cache's own API"
    assert ("discover-listing", "/root") not in cache
    assert ("discover-dest-dirs",) not in cache
    assert cache.get(("poll-size", "huggingface", "m")) == 5, \
        "an import/delete must not disturb the size answers' own windows"
    assert cache.get(("hf-head", "org/x")) == "a" * 40
