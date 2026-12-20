"""In-process SSE event bus (docs/research-sse.md §4).

Per-subscriber bounded ``asyncio.Queue`` + ``threading.Lock``.
``publish()`` is callable from ANY thread (worker threads, anyio pool
threads, ``logging.Handler.emit``) via ``loop.call_soon_threadsafe()``;
slow subscribers DROP (never block the publisher — events are
regenerable "state changed, refetch" notifications; a drop counter
advances). ``publish()`` must NEVER raise: it is called from
``logbuf.emit()`` and from state mutations on the shutdown path, so a
closed-loop ``RuntimeError`` is swallowed.

Log batching (spec §2/§4): ``enqueue_log(entry)`` appends the SAME
immutable entry dict (the one ``logbuf`` already appended to its ring
buffer) to every subscriber's pending list. The FIRST pending entry
arms a single debounced timer on the event loop (``call_later`` with
LOG_FLUSH_SECONDS); when it fires, each subscriber's pending entries
are flushed into its queue as ONE ``logs`` event per ≤50 entries — i.e.
batches are flushed ≤500 ms after the first line, whatever the log
rate. The events carry the SAME ``seq`` values ``GET /api/logs``
serves, so the client cursor dedupes. Entries pending when a subscriber
unsubscribes are discarded from the SSE stream (they remain in the ring
buffer for the poll path).

Imports only stdlib — no dependency on other hf_ui modules (state.py
and logbuf.py import THIS module; the layering stays acyclic).
"""
import asyncio
import itertools
import json
import logging
import threading

log = logging.getLogger("hf_ui.events")

# Per-subscriber queue bound: absorbs the worst realistic burst
# (check-all over a dozens-model library = dozens of events) without
# risking memory growth from a wedged client (research-sse §4).
SUBSCRIBER_QUEUE_MAX = 128
# Process-wide subscriber cap: DoS guard for open-mode LAN deployments
# (browsers open one stream per tab; 16 >> any realistic tab count).
MAX_SUBSCRIBERS = 16
# Max entries per ``logs`` batch event (spec §4: ≤50).
LOG_BATCH_MAX = 50
# Heartbeat cadence seconds: under nginx's default proxy_read_timeout
# 60 s (research-sse §7 risk 1); the SSE comment keeps proxies from
# closing the idle stream.
HEARTBEAT_SECONDS = 20.0
# Log-batch flush window: the debounced timer fires ≤ this long after
# the first pending entry (spec §2: "flushed every ≤500 ms").
LOG_FLUSH_SECONDS = 0.5

_lock = threading.Lock()
_subscribers: dict[int, asyncio.Queue] = {}
_sid_seq = itertools.count(1)
_loop: asyncio.AbstractEventLoop | None = None
_drops = 0                # slow-subscriber drops (queue-full), process-wide
_drop_logged = False       # the drop debug-log fires at most once (spec §4)
_log_pending: dict[int, list[dict]] = {}   # sid -> entries awaiting flush
_flush_scheduled = False  # the debounced flush timer is armed


def bind_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Bind the running event loop (server.py ``_lifespan`` startup)."""
    global _loop
    _loop = loop


def unbind() -> None:
    """Unbind the loop (server.py ``_lifespan`` shutdown). In-flight
    publishes/enqueues become no-ops.

    Also RESETS the debounced log-flush state (themed review, finding
    5): if the bound loop dies while the ≤LOG_FLUSH_SECONDS flush timer
    is armed-but-unfired, ``_flush_scheduled`` would stay True — and
    after a same-process ``bind_loop()`` (a lifespan restart), every
    later ``enqueue_log()`` would see the timer as "already armed" when
    it is NOT (it belonged to the dead loop) and never re-arm it: log
    batches would never flush again (the SSE log stream silently dead,
    the pending buffer growing unbounded). The RuntimeError/except
    branches of ``enqueue_log()`` disarm the same flag for THEIR
    scheduling failures; this is the no-exception counterpart (the
    dead-loop path). The pending-entry buffer is cleared too: those
    entries were bound to the dead loop's timer and will never flush
    from it (they remain in the ring buffer for the poll path — the
    same discard semantics as unsubscribe())."""
    global _loop, _flush_scheduled, _log_pending
    with _lock:
        _flush_scheduled = False
        _log_pending = {}
    _loop = None


def subscriber_count() -> int:
    """Test/ops hook: how many SSE subscribers are live."""
    with _lock:
        return len(_subscribers)


def drops() -> int:
    """Test/ops hook: process-wide slow-subscriber drop counter."""
    return _drops


def subscribe() -> tuple[int, asyncio.Queue] | None:
    """Register a subscriber. Returns ``(sid, queue)`` or ``None`` when
    the process-wide cap (MAX_SUBSCRIBERS) is already reached — the SSE
    route renders that as a 503 envelope (research-sse §4)."""
    with _lock:
        if len(_subscribers) >= MAX_SUBSCRIBERS:
            return None
        sid = next(_sid_seq)
        q: asyncio.Queue = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_MAX)
        _subscribers[sid] = q
        return sid, q


def unsubscribe(sid: int) -> None:
    """Remove a subscriber (the stream generator's ``finally``).
    Idempotent. Also discards that subscriber's pending log entries —
    they are never delivered and must not linger (memory)."""
    with _lock:
        _subscribers.pop(sid, None)
        _log_pending.pop(sid, None)


def publish(event: dict) -> None:
    """Fan out ONE event to every subscriber. Thread-safe.
    NEVER raises (module contract — see docstring)."""
    loop = _loop
    if loop is None:
        return   # loop unbound (pre-lifespan / post-shutdown): no-op
    try:
        with _lock:
            queues = list(_subscribers.values())
        if not queues:
            return
        for q in queues:
            # Safe from any thread INCLUDING the loop thread (it only
            # schedules). A closed loop raises RuntimeError — swallowed
            # below (the shutdown race documented in the module
            # docstring).
            loop.call_soon_threadsafe(_queue_event, q, event)
    except RuntimeError:
        pass
    except Exception:  # noqa: BLE001 — never-raise publish (runs from Handler.emit)
        # Belt-and-braces: the never-raise contract covers every other
        # surprise too (publish runs from logging.Handler.emit()).
        # Deliberately SILENT: logging from here could recurse (a log
        # record -> emit() -> enqueue_log() -> another scheduling
        # failure -> log ...), and a loop that fails to schedule is a
        # dying process anyway.
        pass


def _queue_event(q: asyncio.Queue, event: dict) -> None:
    """Runs ON the loop thread (scheduled via call_soon_threadsafe).
    Drop policy: a full queue drops the NEW event + increments the
    process drop counter — never block the publisher. The debug log
    fires AT MOST ONCE (spec §4) — drops are a pathological state and
    one line is enough to find them."""
    global _drops, _drop_logged
    try:
        q.put_nowait(event)
    except asyncio.QueueFull:
        _drops += 1
        if not _drop_logged:
            _drop_logged = True
            log.debug("SSE subscriber queue full — dropping events "
                      "(drop counter: %d)", _drops)


def enqueue_log(entry: dict) -> None:
    """Hand ONE log entry to the batched log stream (logbuf.emit()).
    Thread-safe; NEVER raises (same contract as publish()). The entry
    dict is treated as IMMUTABLE after this (logbuf never mutates its
    entries, so the SAME dict is shared between the ring buffer and
    every subscriber's pending list — no copies)."""
    global _flush_scheduled
    loop = _loop
    if loop is None:
        return   # loop unbound: the SSE route (the only subscriber
                 # creator) cannot have run, so nothing accumulates
    try:
        with _lock:
            if not _subscribers:
                return
            for sid in _subscribers:
                _log_pending.setdefault(sid, []).append(entry)
            scheduled = _flush_scheduled
            if not scheduled:
                _flush_scheduled = True
        if not scheduled:
            # call_later is NOT thread-safe — arm it on the loop thread
            # via call_soon_threadsafe.
            loop.call_soon_threadsafe(_arm_log_flush, loop)
    except RuntimeError:
        # The loop closed between the _loop read and the schedule call
        # (shutdown race): disarm so the NEXT enqueue can re-arm on a
        # fresh loop (a lifespan restart) instead of stranding pending
        # entries forever.
        with _lock:
            _flush_scheduled = False
    except Exception:  # noqa: BLE001 — never raise from a logging hook
        # Any other scheduling failure leaves "armed" a lie (no timer
        # will fire) — disarm for the same reason. Deliberately silent
        # (logging from here could recurse: a log record -> emit() ->
        # enqueue_log() -> another scheduling failure -> log ...).
        with _lock:
            _flush_scheduled = False


def _arm_log_flush(loop: asyncio.AbstractEventLoop) -> None:
    """Runs ON the loop thread: start the debounced flush timer."""
    loop.call_later(LOG_FLUSH_SECONDS, _flush_pending_logs)


def _flush_pending_logs() -> None:
    """Runs ON the loop thread (the debounced timer): hand each
    subscriber its pending entries as ONE ``logs`` event per
    ≤LOG_BATCH_MAX entries. A subscriber that unsubscribed before the
    flush simply does not receive its entries (unsubscribe already
    popped its pending list — nothing to deliver)."""
    global _flush_scheduled, _drops, _log_pending, _drop_logged
    with _lock:
        pending = _log_pending
        _log_pending = {}
        _flush_scheduled = False
        queues = {sid: _subscribers.get(sid) for sid in pending}
    for sid, entries in pending.items():
        q = queues.get(sid)
        if q is None:
            continue   # subscriber gone: entries stay in the ring buffer
        for i in range(0, len(entries), LOG_BATCH_MAX):
            batch = entries[i:i + LOG_BATCH_MAX]
            event = {"type": "logs", "entries": batch,
                     "last": batch[-1].get("seq", 0)}
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                _drops += 1
                if not _drop_logged:
                    _drop_logged = True
                    log.debug("SSE subscriber queue full — dropping log "
                              "batches (drop counter: %d)", _drops)


def format_sse(event: dict) -> str:
    """One SSE data frame: ``data: <json>\\n\\n`` (the wire format the
    client's EventSource hands to ``onmessage`` as ``e.data``)."""
    return "data: " + json.dumps(event, separators=(",", ":")) + "\n\n"
