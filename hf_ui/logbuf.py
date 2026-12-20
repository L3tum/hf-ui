"""In-memory ring buffer of the app's log output (the /api/logs backend).

The Logs tab in the UI reads this buffer — it is a mirror of what the
process already writes to stdout/stderr via the root StreamHandler
(server.py's logging.basicConfig), NOT a second logging pipeline: a
RingBufferHandler is attached to the "hf_ui" package logger at app
lifespan startup (server._configure_logging — Arch #8, themed review:
moved off module import so importing the app object no longer mutates
the host process's logging), so every hf_ui.* record that propagates
(propagate=True is the logging default) lands here too. install()
itself stays idempotent for direct/test use.

Bounded by design: MAX_ENTRIES lines, then oldest-drop. Memory-only —
a restart clears it (the docker logs remain the durable copy).
"""
import logging
import threading
from collections import deque

from . import events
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
            # SSE (research-sse §2 point B): build the entry FIRST and
            # hand the SAME dict to the event bus after the append —
            # it is immutable from here on (no copy needed). The bus
            # never raises (events.enqueue_log contract), so this
            # preserves emit()'s "logging must never raise into the
            # app" contract.
            entry = {"seq": _seq, "ts": ts,
                     "level": record.levelname, "src": record.name,
                     "msg": msg}
            _buf.append(entry)
        events.enqueue_log(entry)


def install() -> logging.Handler:
    """Attach the ring-buffer handler to the "hf_ui" logger (idempotent —
    module import must be repeatable under test re-imports; Arch #8's
    lifespan startup may re-run it, and a second lifespan cycle in one
    process must not double-capture). Returns the handler so the caller
    can attach extra filters (server.py adds its log-injection filter).

    Pin the "hf_ui" logger level to at most INFO while attaching.
    Before Arch #8 (themed review) that visibility came for free from
    server.py's import-time ``basicConfig(level=INFO)`` on the ROOT
    logger; with logging setup now behind app startup (where
    basicConfig is a no-op if the host process — e.g. pytest's
    capturing plugin — already has root handlers), the ring could
    otherwise silently capture NOTHING. Setting "hf_ui" itself (not
    root) is the narrower choice: the buffer's contract is to mirror
    hf_ui.* records, and host-process logger levels stay untouched.
    NOTSET or anything above INFO would drop INFO records, so both are
    raised to INFO; a deliberately deeper (DEBUG) setting is kept."""
    logger = logging.getLogger("hf_ui")
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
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
