"""logbuf.py defensive-guard pins (test hygiene round).

Pins here:
- snapshot() fallback: a non-integer `after` cursor ("not-an-int", None)
  falls back to after=0 — the whole buffer is returned, not zero
  entries (the UI's incremental-poll cursor is never silently reset).
- RingBufferHandler.emit() never raises into the app: a record whose
  getMessage() raises (record.msg is an object whose __str__ blows up)
  is swallowed by the `try: ... except Exception: return` guard — the
  buffer is unchanged (no entry appended, seq not advanced).

The ring buffer is process-global, so every test starts from
logbuf.clear() and seeds through logbuf.install() — the explicit
install is required since Arch #8 (themed review): the ring attach
moved off hf_ui.server's module import to app lifespan startup, so a
module running before any lifespan boot must attach it itself (the
same call the lifespan makes; it stays idempotent).
"""
import logging

from hf_ui import logbuf


def _seed_entry(message: str) -> None:
    """Log one record through the "hf_ui" logger (the same idiom the
    /api/logs pins in tests/api/test_api_paths.py use)."""
    logging.getLogger("hf_ui").info(message)


def test_snapshot_invalid_after_falls_back_to_zero():
    """A non-integer `after` (string / None) is coerced to after=0 —
    every buffered entry (seq > 0 = all) comes back, so a garbage cursor
    from the UI re-fetches from the start instead of returning an empty
    response forever."""
    logbuf.install()  # Arch #8: the ring attaches at startup, not import
    logbuf.clear()
    _seed_entry("logbuf-pin-A")
    _seed_entry("logbuf-pin-B")

    entries_str, last_str = logbuf.snapshot("not-an-int")
    msgs_str = [e["msg"] for e in entries_str]
    assert "logbuf-pin-A" in msgs_str and "logbuf-pin-B" in msgs_str, \
        "after=0 fallback must return the whole buffer, not zero entries"
    assert msgs_str.index("logbuf-pin-A") < msgs_str.index("logbuf-pin-B")
    # after=0 => seq > 0 for every entry => the entries ARE the buffer
    # (no eviction at this size), so the high-water equals the newest
    # entry's seq (entries + last are read under the same _lock).
    assert all(e["seq"] > 0 for e in entries_str)
    assert last_str == entries_str[-1]["seq"]

    entries_none, last_none = logbuf.snapshot(None)
    msgs_none = [e["msg"] for e in entries_none]
    assert "logbuf-pin-A" in msgs_none and "logbuf-pin-B" in msgs_none, \
        "None cursor must fall back the same way as a bad string"
    assert all(e["seq"] > 0 for e in entries_none)
    assert last_none == entries_none[-1]["seq"]


def test_emit_never_raises_when_getmessage_raises():
    """A LogRecord whose getMessage() raises (msg is an object whose
    __str__ raises) must be swallowed by emit()'s guard — no exception
    into the app, no buffer mutation (the seq is only advanced AFTER
    the try-block succeeded, so the failed record consumes nothing)."""

    class _Boom:
        def __str__(self):
            raise ValueError("simulated __str__ failure")

    logbuf.clear()
    handler = logbuf.install()
    _seed_entry("logbuf-seed-before-boom")
    entries_before, last_before = logbuf.snapshot(0)
    assert [e["msg"] for e in entries_before] == ["logbuf-seed-before-boom"]

    record = logging.LogRecord(name="hf_ui", level=logging.INFO,
                               pathname=__file__, lineno=1,
                               msg=_Boom(), args=None, exc_info=None)
    handler.emit(record)   # must NOT raise

    entries_after, last_after = logbuf.snapshot(0)
    assert entries_after == entries_before, \
        "a failed emit must not append to the buffer"
    assert last_after == last_before, \
        "a failed emit must not advance the seq cursor"
