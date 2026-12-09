"""In-memory ring buffer of the app's log output (the /api/logs backend).

The Logs tab in the UI reads this buffer — it is a mirror of what the
process already writes to stdout/stderr via the root StreamHandler
(server.py's logging.basicConfig), NOT a second logging pipeline: a
RingBufferHandler is attached to the "hf_ui" package logger at server
import time, so every hf_ui.* record that propagates (propagate=True is
the logging default) lands here too.

Bounded by design: MAX_ENTRIES lines, then oldest-drop. Memory-only —
a restart clears it (the docker logs remain the durable copy).
"""
import logging
import threading
import time
from collections import deque

from .util import scrub_error

# ~1000 formatted lines; a line is short (formatter caps nothing, but
# app messages are one-liners) — worst case a few hundred KB.
MAX_ENTRIES = 1000
# Per-response cap for /api/logs: a fresh client fetching with after=0
# gets at most this many of the OLDEST entries dropped (it receives the
# newest ones); the UI catches up on the following poll.
RESPONSE_MAX = 500

_lock = threading.Lock()
_seq = 0
_buf: deque = deque(maxlen=MAX_ENTRIES)

_FORMATTER = logging.Formatter(
    "%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")


class RingBufferHandler(logging.Handler):
    """Append every record to the module ring buffer with a monotonic
    seq number (the UI's incremental-poll cursor). Structured fields (ts
    / level / src / raw message) — the UI renders the line, so the
    buffer must not embed a pre-formatted timestamp (the UI would show
    it twice)."""

    def emit(self, record: logging.LogRecord) -> None:
        global _seq
        try:
            # Same $VAR path + secret scrubbing as every error text that
            # reaches the API surface (util.scrub_error): the Logs tab is
            # a browser-visible surface, so raw container paths and any
            # token a log line picked up must not reach it verbatim.
            # (record.getMessage() reflects the log-injection filter's
            # CR/LF escaping — the filter mutates record.msg/args.)
            msg = scrub_error(record.getMessage())
            ts = _FORMATTER.formatTime(record, "%H:%M:%S")
        except Exception:   # logging must never raise into the app
            return
        with _lock:
            _seq += 1
            _buf.append({"seq": _seq, "ts": ts,
                         "level": record.levelname, "src": record.name,
                         "msg": msg})


def install() -> logging.Handler:
    """Attach the ring-buffer handler to the "hf_ui" logger (idempotent —
    module import must be repeatable under test re-imports). Returns the
    handler so the caller can attach extra filters (server.py adds its
    log-injection filter)."""
    logger = logging.getLogger("hf_ui")
    for h in logger.handlers:
        if isinstance(h, RingBufferHandler):
            return h
    handler = RingBufferHandler()
    handler.setFormatter(_FORMATTER)
    logger.addHandler(handler)
    return handler


def snapshot(after: int) -> tuple[list[dict], int]:
    """Entries with seq > after (oldest first, newest RESPONSE_MAX kept)
    plus the buffer's current high-water seq (returned even when the
    entry list is empty, so the UI's cursor always advances)."""
    try:
        after = int(after)
    except (TypeError, ValueError):
        after = 0
    with _lock:
        entries = [e for e in _buf if e["seq"] > after]
        last = _seq
    return entries[-RESPONSE_MAX:], last


def clear() -> None:
    """Test/diagnostics helper: empty the buffer and reset the cursor."""
    global _seq
    with _lock:
        _buf.clear()
        _seq = 0


def now_hms() -> str:
    """Shared timestamp format for anyone formatting outside logging."""
    return time.strftime("%H:%M:%S")
