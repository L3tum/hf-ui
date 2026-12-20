"""SSE event-bus unit tests (hf_ui/events.py) — the scenario pins from
docs/research-sse.md §6 that don't need the HTTP layer:

- publish() is callable from ANY thread (loop.call_soon_threadsafe);
- slow subscribers DROP (bounded queue, publisher never blocks, a drop
  counter advances);
- publish()/enqueue_log() with _loop unbound -> no exception, no effect
  (spec scenario 7);
- publish()/enqueue_log() against a CLOSED loop -> the RuntimeError is
  swallowed (the never-raise contract state.py/logbuf.py rely on);
- subscriber cap (MAX_SUBSCRIBERS) -> the next subscribe() is refused
  (spec scenario 6, bus-level variant);
- log batching: pending entries flush as <=50-entry `logs` events
  within the flush window; the same seq values /api/logs serves;
- unsubscribe discards that subscriber's pending log entries;
- format_sse() wire format.
"""
import asyncio
import logging
import threading

import pytest

from hf_ui import events


@pytest.fixture(autouse=True)
def _fresh_bus(monkeypatch):
    """The bus is module-global state; reset it per test so drop
    counters / subscriber counts start clean (and the loop binding
    never leaks into the next test)."""
    events.unbind()
    monkeypatch.setattr(events, "_subscribers", {})
    monkeypatch.setattr(events, "_log_pending", {})
    monkeypatch.setattr(events, "_drops", 0)
    monkeypatch.setattr(events, "_drop_logged", False)
    monkeypatch.setattr(events, "_flush_scheduled", False)
    yield
    events.unbind()


def _entry(seq: int) -> dict:
    return {"seq": seq, "ts": f"t{seq}", "level": "INFO",
            "src": "hf_ui.test", "msg": f"line {seq}"}


def test_format_sse_wire_format():
    """One frame = ``data: <compact-json>\\n\\n`` — exactly what
    EventSource hands to onmessage as e.data."""
    ev = {"type": "model", "id": "org--repo", "status": "downloading"}
    assert events.format_sse(ev) == (
        'data: {"type":"model","id":"org--repo",'
        '"status":"downloading"}\n\n')


def test_publish_unbound_loop_no_exception_no_effect():
    """Spec scenario 7: with the loop unbound (pre-lifespan /
    post-shutdown) publish + enqueue_log are no-ops that never raise."""
    events.publish({"type": "model", "id": "x", "status": "pending"})
    events.enqueue_log(_entry(1))
    assert events.subscriber_count() == 0
    assert events.drops() == 0


def test_publish_closed_loop_never_raises():
    """The shutdown race: _loop is bound but already CLOSED. With a
    subscriber present, call_soon_threadsafe raises RuntimeError — the
    never-raise contract swallows it (publish() runs from state
    mutations on the shutdown path)."""
    loop = asyncio.new_event_loop()
    events.bind_loop(loop)
    loop.close()
    sid, _q = events.subscribe()
    try:
        events.publish({"type": "model", "id": "x", "status": "done"})
        assert events.drops() == 0   # nothing was delivered or dropped
    finally:
        events.unsubscribe(sid)


def test_enqueue_log_closed_loop_never_raises_and_disarms():
    """Same race on the log path, WITH a subscriber present (so the
    scheduling is actually attempted). The RuntimeError path must
    disarm _flush_scheduled so a later enqueue can re-arm on a fresh
    loop instead of stranding pending entries forever."""
    loop = asyncio.new_event_loop()
    events.bind_loop(loop)
    sid, _q = events.subscribe()
    try:
        loop.close()
        events.enqueue_log(_entry(1))     # must not raise
        assert events._flush_scheduled is False
    finally:
        events.unsubscribe(sid)


def test_publish_delivers_from_another_thread():
    """The production pattern: publish() called from a WORKER THREAD
    (state mutations happen on job-worker threads), delivered into the
    subscriber's queue on the event loop."""
    async def drive() -> dict:
        events.bind_loop(asyncio.get_running_loop())
        sid, q = events.subscribe()
        try:
            def pub():
                events.publish({"type": "model", "id": "m",
                                "status": "downloading"})
            t = threading.Thread(target=pub)
            t.start()
            t.join()
            return await asyncio.wait_for(q.get(), timeout=5)
        finally:
            events.unsubscribe(sid)

    ev = asyncio.run(drive())
    assert ev == {"type": "model", "id": "m", "status": "downloading"}


def test_publish_with_no_subscribers_is_a_noop():
    async def drive() -> None:
        events.bind_loop(asyncio.get_running_loop())
        events.publish({"type": "model", "id": "m", "status": "x"})
        await asyncio.sleep(0.01)

    asyncio.run(drive())   # must not raise / schedule anything
    assert events.drops() == 0


def test_slow_subscriber_drops(monkeypatch, caplog):
    """Spec scenario 6 (bus-level): a queue that cannot keep up drops
    the NEW events + advances the process drop counter — the publisher
    never blocks. The debug log fires AT MOST ONCE (spec §4), not once
    per dropped event."""
    monkeypatch.setattr(events, "SUBSCRIBER_QUEUE_MAX", 2)
    caplog.set_level(logging.DEBUG, logger="hf_ui.events")
    # Isolate the bus from the ring-buffer handler: at DEBUG level the
    # drop-log record itself would re-enter emit() -> enqueue_log() ->
    # an extra (dropped) entry, polluting the exact drop count.
    monkeypatch.setattr(logging.getLogger("hf_ui"), "handlers", [])

    async def drive() -> tuple[int, int]:
        events.bind_loop(asyncio.get_running_loop())
        sid, q = events.subscribe()
        try:
            for i in range(5):
                events.publish({"type": "model", "id": "m", "status": str(i)})
            await asyncio.sleep(0.05)   # let the scheduled callbacks run
            return q.qsize(), events.drops()
        finally:
            events.unsubscribe(sid)

    qsize, drops = asyncio.run(drive())
    assert qsize == 2, "the queue must stay bounded (maxsize=2)"
    assert drops == 3, "the three overflowed events must be counted"
    drop_logs = [rec for rec in caplog.records
                 if "dropping events" in rec.getMessage()]
    assert len(drop_logs) == 1, \
        "the drop debug-log must fire once, not once per dropped event"


def test_subscriber_cap_refuses_new_subscriptions(monkeypatch):
    """Spec scenario 6 (cap): past MAX_SUBSCRIBERS, subscribe() returns
    None (the SSE route renders that as a 503 envelope)."""
    monkeypatch.setattr(events, "MAX_SUBSCRIBERS", 2)
    a = events.subscribe()
    b = events.subscribe()
    assert a is not None and b is not None
    assert events.subscribe() is None
    assert events.subscriber_count() == 2

    events.unsubscribe(a[0])
    c = events.subscribe()
    assert c is not None, "capacity frees up after an unsubscribe"
    events.unsubscribe(c[0])


def test_log_batch_flushed_within_window(monkeypatch):
    """Spec §2 log batching: three pending lines flush as ONE `logs`
    event within the flush window, carrying the same seq values
    /api/logs serves (the client cursor dedupes)."""
    monkeypatch.setattr(events, "LOG_FLUSH_SECONDS", 0.05)

    async def drive() -> dict:
        events.bind_loop(asyncio.get_running_loop())
        sid, q = events.subscribe()
        try:
            for i in range(1, 4):
                events.enqueue_log(_entry(i))
            return await asyncio.wait_for(q.get(), timeout=5)
        finally:
            events.unsubscribe(sid)

    ev = asyncio.run(drive())
    assert ev["type"] == "logs"
    assert [e["seq"] for e in ev["entries"]] == [1, 2, 3]
    assert ev["last"] == 3
    assert ev["entries"][0] is not None and ev["entries"][0]["msg"] == "line 1"


def test_log_batch_splits_at_log_batch_max(monkeypatch):
    """120 pending lines flush as three `logs` events: 50 / 50 / 20 —
    the LOG_BATCH_MAX cap per event (spec §4: <=50 entries)."""
    monkeypatch.setattr(events, "LOG_FLUSH_SECONDS", 0.02)

    async def drive() -> list[dict]:
        events.bind_loop(asyncio.get_running_loop())
        sid, q = events.subscribe()
        try:
            for i in range(1, 121):
                events.enqueue_log(_entry(i))
            return [await asyncio.wait_for(q.get(), timeout=5)
                    for _ in range(3)]
        finally:
            events.unsubscribe(sid)

    evs = asyncio.run(drive())
    assert [len(e["entries"]) for e in evs] == [50, 50, 20]
    assert evs[0]["last"] == 50
    assert evs[1]["last"] == 100
    assert evs[2]["last"] == 120


def test_enqueue_log_without_subscribers_does_not_accumulate(monkeypatch):
    """With no subscribers there is nobody to flush to — entries must
    NOT accumulate (no unbounded growth before the first stream opens).
    A subscriber arriving later gets nothing retroactive."""
    monkeypatch.setattr(events, "LOG_FLUSH_SECONDS", 0.02)

    async def drive() -> None:
        events.bind_loop(asyncio.get_running_loop())
        for i in range(1, 6):
            events.enqueue_log(_entry(i))
        await asyncio.sleep(0.05)
        assert events._log_pending == {}

        sid, q = events.subscribe()
        try:
            await asyncio.sleep(0.05)   # let a flush window pass
            assert q.empty(), "no retroactive log delivery"
        finally:
            events.unsubscribe(sid)

    asyncio.run(drive())


def test_unsubscribe_discards_pending_logs(monkeypatch):
    """Pending entries of an unsubscribed subscriber are discarded from
    the SSE stream (they remain in the ring buffer for the poll path) —
    the flush timer fires later and delivers nothing."""
    monkeypatch.setattr(events, "LOG_FLUSH_SECONDS", 0.05)

    async def drive() -> None:
        events.bind_loop(asyncio.get_running_loop())
        sid, q = events.subscribe()
        events.enqueue_log(_entry(1))
        events.unsubscribe(sid)        # pending entry discarded
        await asyncio.sleep(0.15)      # the flush timer fires: nothing
        assert q.empty()
        assert events.drops() == 0

    asyncio.run(drive())


def test_log_batch_drop_on_full_queue(monkeypatch, caplog):
    """Drop policy applies to log batches too: a subscriber whose queue
    is already full drops the batches (each counted) instead of
    blocking the loop-thread flush. LOG_BATCH_MAX=2 with 5 pending
    entries -> three batch events, all dropped; the at-most-once debug
    log (spec §4) fires on the FIRST drop only."""
    monkeypatch.setattr(events, "SUBSCRIBER_QUEUE_MAX", 1)
    monkeypatch.setattr(events, "LOG_FLUSH_SECONDS", 0.02)
    monkeypatch.setattr(events, "LOG_BATCH_MAX", 2)
    caplog.set_level(logging.DEBUG, logger="hf_ui.events")
    # Isolate the bus from the ring-buffer handler (same reason as in
    # test_slow_subscriber_drops: the drop-log record would re-enter
    # emit() -> enqueue_log() -> an extra dropped entry).
    monkeypatch.setattr(logging.getLogger("hf_ui"), "handlers", [])

    async def drive() -> tuple[int, int]:
        events.bind_loop(asyncio.get_running_loop())
        sid, q = events.subscribe()
        try:
            q.put_nowait({"type": "model", "id": "filler", "status": "x"})
            for i in range(5):
                events.enqueue_log(_entry(i + 1))
            await asyncio.sleep(0.05)
            return events.drops(), q.qsize()
        finally:
            events.unsubscribe(sid)

    drops, qsize = asyncio.run(drive())
    assert qsize == 1, "the filler event stays; every batch is dropped"
    assert drops == 3, "5 entries / LOG_BATCH_MAX=2 -> three batches"
    drop_logs = [rec for rec in caplog.records
                 if "dropping log batches" in rec.getMessage()]
    assert len(drop_logs) == 1, "at-most-once debug log (spec §4)"


class _BrokenLoop:
    """Stand-in loop whose call_soon_threadsafe raises a NON-
    RuntimeError — forces the `except Exception` defensive branch
    (the one that protects logging.Handler.emit() from ANY surprise)."""

    def call_soon_threadsafe(self, *args, **kwargs):
        raise ValueError("scheduling blew up")


def test_publish_belt_and_braces_exception_branch():
    """publish() swallows a non-RuntimeError scheduling failure (the
    never-raise contract) and reports it via the debug log."""
    events.bind_loop(_BrokenLoop())
    sid, _q = events.subscribe()
    try:
        events.publish({"type": "model", "id": "x", "status": "y"})
        assert events.drops() == 0
    finally:
        events.unsubscribe(sid)


def test_enqueue_log_belt_and_braces_exception_branch_disarms():
    """enqueue_log() swallows a non-RuntimeError scheduling failure AND
    disarms _flush_scheduled — otherwise the 'armed' flag would be a
    lie (no timer to fire) and pending entries would never flush."""
    events.bind_loop(_BrokenLoop())
    sid, _q = events.subscribe()
    try:
        events.enqueue_log(_entry(1))     # must not raise
        assert events._flush_scheduled is False
    finally:
        events.unsubscribe(sid)


def test_unbind_resets_armed_but_unfired_flush_state(monkeypatch):
    """Themed review (finding 5) regression, end-to-end: the bound
    loop dies with the <=LOG_FLUSH_SECONDS log-flush timer
    ARMED-BUT-UNFIRED (enqueue_log() ran with subscribers present, so
    _flush_scheduled is True + the pending buffer is non-empty, but
    the flush never fired). Pre-fix, unbind() left _flush_scheduled
    True — after a same-process bind_loop() every later enqueue_log()
    saw the timer as "already armed" when it was NOT (it belonged to
    the dead loop) and never re-armed it: log batches never flushed
    again. The fix resets _flush_scheduled + clears _log_pending
    inside unbind().

    Deterministic "armed but unfired": LOG_FLUSH_SECONDS is patched
    far beyond the test's window, so the arm really happens (call_later
    on the live loop) but the flush can never fire inside it."""
    monkeypatch.setattr(events, "LOG_FLUSH_SECONDS", 9999.0)

    async def drive() -> dict:
        events.bind_loop(asyncio.get_running_loop())
        sid, q = events.subscribe()
        try:
            events.enqueue_log(_entry(1))
            await asyncio.sleep(0.01)   # the arm callback runs on the
                                        # loop thread: timer armed but
                                        # unfired (9999 s >> window)
            assert events._flush_scheduled is True
            assert events._log_pending[sid] == [_entry(1)]
            # The loop "dies" (lifespan shutdown) armed-but-unfired:
            events.unbind()
            # The fix's state reset (asserted directly):
            assert events._flush_scheduled is False
            assert events._log_pending == {}
            # Same-process rebind (lifespan restart):
            events.bind_loop(asyncio.get_running_loop())
            monkeypatch.setattr(events, "LOG_FLUSH_SECONDS", 0.05)
            events.enqueue_log(_entry(2))   # must RE-ARM the flush
            return await asyncio.wait_for(q.get(), timeout=5)
        finally:
            events.unsubscribe(sid)

    ev = asyncio.run(drive())
    assert ev["type"] == "logs"
    assert [e["seq"] for e in ev["entries"]] == [2], \
        "pre-unbind pending entry discarded (unbind semantics); only the post-rebind entry flushes"
    assert ev["last"] == 2


def test_flush_skips_gone_subscriber_race_window():
    """The race window where a subscriber vanishes between the snapshot
    and the delivery loop (sid is in the snapshot's pending dict but
    no longer in _subscribers): the flush skips it — the entries stay
    in the ring buffer for the poll path. Simulated by injecting the
    post-unsubscribe state directly."""
    events._log_pending[999] = [_entry(1)]   # fake sid: no subscriber
    events._flush_pending_logs()            # sync — no loop needed
    assert events._log_pending == {}
    assert events.drops() == 0
    assert events._flush_scheduled is False
