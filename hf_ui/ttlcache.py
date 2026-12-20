"""One TTL cache for the whole app (themed-review finding Arch #6).

Four hand-rolled TTL caches used to coexist: ``sizes.discover_cache``
with its ``ttl_lookup`` / ``ttl_store`` helpers, discovery's
discover-path caches, ``oidc._oidc_cache`` and
``oidc._public_key_cache``. Each carried its own dict + threading.Lock
+ "is this entry still young?" compare; none of them ever evicted an
expired entry (all four grew without bound); and discovery reached
through sizes' module namespace to pop keys out of sizes' dict by hand.
This module owns the ONE implementation. The call sites keep their own
TTL durations, cache keys and invalidation timing — those are the
behaviours the suite pins.

The two intended deltas over the four predecessors, and only those:
expired entries are actually evicted (on write), and the entry count is
bounded by ``max_entries``.

Contract carried over from the predecessors:
- A miss answers the ``MISS`` sentinel, never ``None``: ``None`` is a
  perfectly cacheable answer ("the window's answer is None", round-13
  H-2), so "no entry" needs its own object.
- ``ttl`` is declared at the WRITE, not at the read. Every key family
  has exactly one writer, and the failure answers pick their own short
  window at the moment they are known (oidc's failed-fetch negative
  cache, discovery's HEAD-miss cache). Storing the deadline is also
  what makes eviction possible at all: with a read-side TTL the cache
  could not tell an expired entry from a live one, which is exactly why
  none of the four ever evicted.
- A read never refreshes a timestamp (a hit that re-stamped its own
  entry is the stat-storm POLL_SIZE_TTL_SECONDS exists to prevent);
  only a write does.
- Thread-safe: jobs run in a thread pool and share these caches. The
  lock is an RLock so a caller can compose operations atomically
  (tests/conftest.py's fixture wraps ``clear()`` in it).
- ``clock`` is an instance attribute (default ``time.time``), the seam
  tests install a fake into — deterministic expiry, no sleeping and no
  rewriting stored entries from the outside.
"""
import threading
import time
from collections.abc import Callable
from typing import Any

# "There is no (fresh) entry" — a distinct object because None is an answer.
MISS = object()

# Backstop, not policy: the measurement caches are already bounded in
# practice by "model dirs on disk x a handful of key families", and a
# LAN library is hundreds of models, so this never fires for a real
# one. It exists because a bug (or a path-keyed key that keeps
# changing) must not be able to grow an in-process dict without bound
# — Arch #6's memory half.
MAX_ENTRIES = 1024


class TtlCache:
    """get / set + exact and prefix invalidation over one locked dict."""

    def __init__(self, max_entries: int = MAX_ENTRIES,
                 clock: Callable[[], float] = time.time):
        self.lock = threading.RLock()
        self.clock = clock
        self.max_entries = max_entries
        # key -> (expiry deadline | None for never, value)
        self._entries: dict[Any, tuple[float | None, Any]] = {}

    def get(self, key: Any) -> Any:
        """The cached value, or MISS when there is no unexpired entry."""
        with self.lock:
            ent = self._entries.get(key)
            if ent is None or (ent[0] is not None and self.clock() >= ent[0]):
                return MISS
            return ent[1]

    def set(self, key: Any, value: Any, ttl: float | None) -> None:
        """Cache ``value`` for ``ttl`` seconds (``None`` = never expires)."""
        now = self.clock()
        with self.lock:
            # Pop first, so a re-write lands at the END of the
            # insertion-ordered dict: "oldest entry" below is then
            # always the oldest write.
            self._entries.pop(key, None)
            self._entries[key] = (None if ttl is None else now + ttl, value)
            dead = [k for k, (by, _) in self._entries.items()
                    if by is not None and now >= by]
            for k in dead:
                del self._entries[k]
            # Insertion order is the write order (the pop above), so the
            # excess to shed is the front of the dict.
            excess = len(self._entries) - self.max_entries
            if excess > 0:
                for k in list(self._entries)[:excess]:
                    del self._entries[k]

    def invalidate(self, key: Any) -> bool:
        """Drop one exact key; True when it was there."""
        with self.lock:
            return self._entries.pop(key, None) is not None

    def invalidate_prefix(self, prefix: tuple) -> int:
        """Drop every entry whose tuple key starts with ``prefix`` and
        return the count. This is the PUBLIC seam a caller needs to
        say "drop my key group" (discovery's cached root listings)
        without reaching into another module's dict — Arch #6's
        encapsulation half."""
        with self.lock:
            n = len(prefix)
            stale = [k for k in self._entries
                     if k == prefix or (isinstance(k, tuple)
                                        and k[:n] == prefix)]
            for k in stale:
                del self._entries[k]
            return len(stale)

    def clear(self) -> None:
        with self.lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self.lock:
            return len(self._entries)

    def __iter__(self):
        with self.lock:
            return iter(list(self._entries))
