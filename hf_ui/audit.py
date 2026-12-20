"""Persistent task/audit log: append-only JSONL next to state.json.

Every user command hf-ui performs gets one line in
$MODEL_ROOT/.hf-ui/audit.jsonl (``config.AUDIT_FILE``) — who
(``actor``), what (``action``), which record (``model``), what changed
(``changes`` = field -> {"before": ..., "after": ...}), with what
result (``result`` = "ok" | "error" | "refused"), plus one line per
state transition (``kind``: state-change) and per job phase
(``kind``: job-lifecycle). One JSON object per line.

The coverage contract (themed review finding 3 — the promise the routes
now KEEP, pinned by tests/api/test_audit_coverage.py): every mutating
command that resolves to a target record writes EXACTLY ONE api-call
line whatever the outcome — ``result="ok"`` on success (or its
idempotent no-op), ``result="refused"`` on an action-level rejection
(400/409/429/503 admission & gate refusals, busy 409s, duplicate
admissions — "refused" spans the whole add/import/queue/check/gguf
surface now, not just add/import's entry-time validation), and
``result="error"`` when a failure interrupted the command (the finding
6b idiom: record + re-raise, so even a 500 leaves its trace).
Accepted background jobs ADD their job-lifecycle lines on top — those
carry the job, the command line is the submit-time ``.queued`` event's
sibling at the route. Documented NO-LINE exceptions (deliberate, not
coverage holes): 404s (no target record to attribute the command to),
middleware rejections that never reached a handler (auth 401/403,
body 411/413, validation 422), and the SSE subscriber-cap 429 (a
stream admission, not a command).

Durability contract (deliberately WEAKER than state.py's — research
decision, documented in README "Audit log"):

- **No per-line fsync.** ``state.json`` is the source of truth for the
  model library and writes temp+replace+fsync; the audit log is a
  lower-stakes history — a crash at worst loses the most recent
  events, never the library. Lines reach disk via the normal OS page
  cache on the process's usual flush/shutdown path.
- **Writes NEVER raise into app code** — the same try/except-swallow
  contract as ``logbuf.RingBufferHandler.emit``: a failed audit write
  is dropped with a ``log.warning`` (the command it describes still
  happens; the audit is best-effort).

Confidentiality contract (the SAME posture as ``state.json``, unlike
the deliberately weaker durability contract above — Security LOW-1):
the log holds actor identities (OIDC ``sub`` / Basic usernames) plus
the whole mutation history, so the generation is created 0600 by its
own ``O_CREAT`` mode — mirroring the 0600 ``state.json`` gets from
``state.py``'s ``mkstemp`` + ``os.replace`` — and a pre-existing
generation's WORLD bits are cleared on the next append (group bits are
left alone; see the note at the chmod in ``record``).

Concurrency: open-per-write append under a module-level
``threading.Lock`` — safe from FastAPI's route threads, JobRunner's
two worker threads, and logging-thread calls (no shared fd, so no
interleaved partial lines).

Rotation: when the current generation grows past
``config.AUDIT_MAX_BYTES`` it is renamed ``audit.jsonl`` ->
``audit.jsonl.1`` (ONE generation; an older ``.1`` is overwritten).
A cap <= 0 DISABLES rotation entirely (``HF_UI_AUDIT_MAX_BYTES=0`` =
keep the audit indefinitely — the rotation check in ``record()``
requires a strictly positive cap; a 0/negative cap used to rotate on
every write, so the audit never persisted past one line).
``seq`` values are per-generation event numbers (1..N) and restart at
1 after a rotation; they are assigned from a lock-guarded counter
seeded ONCE per generation from the generation's existing line count
(the pre-fix code re-read the WHOLE file on every event — an O(n)
cost per event on the request path), then incremented under
``audit._lock`` per event. The read API (``snapshot()`` /
``GET /api/audit``) exposes only the current generation, so a
client whose cursor outlives a rotation re-requests with ``after=0``
(the UI detects the high-water drop itself and re-syncs).
``audit.jsonl.1`` stays on disk for manual inspection.

Entry shape (fields omitted when empty, to keep lines small)::

    {"seq": 7, "ts": "2026-07-09T12:00:00+00:00", "actor": "tom",
     "kind": "state-change", "action": "model.note.set",
     "model": {"id": "org--m", "name": "org/m"},
     "changes": {"note": {"before": null, "after": "x"}},
     "result": "ok"}

``kind`` is one of "api-call" (a user command that mutated state or
was accepted as a job), "job-lifecycle" (queued/started/finished/
failed for a tracked background job), or "state-change" (record-field
transitions observed in the workflow layer).
"""
import contextlib
import json
import logging
import os
import stat
import threading

from . import config
from .util import ERR_RESPONSE_MAX, now_iso, scrub_error

log = logging.getLogger("hf_ui.audit")

# Serializes seq assignment + rotation + the append itself.
_lock = threading.Lock()

# Values longer than this (once JSON-encoded) are truncated in the
# audit line so one huge field (e.g. a long files[] list) cannot bloat
# a generation past its cap in a single event.
_VALUE_MAX = 512

# Mode for a freshly created generation: the audit log carries actor
# identities + the full mutation history, so it gets the same 0600
# posture as state.json (Security LOW-1). ``record`` sets it in the
# O_CREAT open; a umask can only clear bits from it, never add them.
_FILE_MODE = 0o600

# The generation's seq counter (themed review, finding 2a): seeded
# lazily exactly once per generation from the existing line count, then
# incremented under _lock per event — the pre-fix _line_count() re-read
# the WHOLE file on every record() call (an O(n^2) wall-time cost as
# the generation grew, paid under audit._lock AND the runner lock the
# submit path holds across it).
_seq_file: str | None = None   # path the counter was seeded for
_seq_next = 0                 # next seq to assign in _seq_file
# (inode, size) of _seq_file as of this process's LAST write (None =
# unknown: startup or right after a rotation). Detects out-of-band
# replacement/truncation of the file between events (test fixtures
# wiping $MODEL_ROOT between tests is the main case) so the counter
# re-seeds from the line count instead of numbering past the file's
# actual lines.
_seq_state: tuple[int, int] | None = None

# snapshot()'s parsed-generation cache (themed review, finding 2b):
# ONE slot (only one current-generation file exists at a time), keyed
# by (path, inode, size). Any append grows the size; a rotation swaps
# the inode — either invalidates the slot and the next snapshot()
# re-reads. The value is (path, inode, size, total_nonblank_lines,
# parsed_entries): unparsable lines count toward `total` (the
# high-water) but produce no entry — exactly like the uncached read.
_gen_cache: tuple[str, int, int, int, list[dict]] | None = None


def _file() -> str:
    """Current-generation file path, read at CALL TIME so tests can
    monkeypatch config.AUDIT_FILE (and so AUDIT_FILE moves with
    STATE_FILE if the constant is swapped)."""
    return config.AUDIT_FILE


def _value(v) -> str:
    """Line form of a value: strings pass through verbatim (no JSON
    quoting), everything else is JSON-encoded compactly (None ->
    "null"); representations longer than ``_VALUE_MAX`` are
    truncated with a "..." marker. Every value becomes a string so
    an oversized field (e.g. a long files[] list) cannot bloat a
    generation past its cap in a single event."""
    if isinstance(v, str):
        s = v
    else:
        try:
            s = json.dumps(v, separators=(",", ":"))
        except (TypeError, ValueError):
            s = str(v)
    if len(s) > _VALUE_MAX:
        s = s[:_VALUE_MAX - 3] + "..."
    return s


def record(kind: str, action: str, *, actor: str = "anonymous",
           model: dict | None = None, params: dict | None = None,
           changes: dict | None = None, result: str = "ok",
           error: str | None = None, job: str | None = None) -> None:
    """Append one event. NEVER raises (see module docstring).

    ``model`` is ``{"id": ..., "name": ...}`` when the event concerns
    a record; ``job`` is the JobRunner key (== the record id for
    model jobs, "check-all" / "import-all" for batch jobs).

    Every emitted value passes a size/secret guard: ``changes`` values
    via ``_value`` (JSON-encoded compactly, capped at ``_VALUE_MAX``),
    ``params`` values via the SAME ``_value`` guard (themed review,
    finding 6c: params used to escape the truncation this docstring
    promises — one oversized param could bloat a generation past its
    cap in a single event), ``model`` values via it too (Security
    LOW-2 / Bugs LOW-4: ``model`` used to be stored verbatim, and a
    remote-influenced Civitai model name reaches it from the network),
    and ``error`` via ``util.scrub_error`` + ``ERR_RESPONSE_MAX``.
    """
    global _seq_file, _seq_next, _seq_state
    try:
        entry = {"seq": None,  # filled under the lock below
                 "ts": now_iso(),
                 "actor": actor or "anonymous",
                 "kind": kind,
                 "action": action,
                 "result": result}
        if model:
            # Same guard as params/changes (Security LOW-2 / Bugs
            # LOW-4): `model` is not always local — the name comes from
            # the Civitai API / a repo id, so one remote string used to
            # be able to bloat a line past the generation cap. Short
            # strings pass through _value unchanged, so the normal
            # {"id": ..., "name": ...} line is byte-for-byte what it
            # was. Still omitted entirely when `model` is falsy.
            entry["model"] = {k: _value(v) for k, v in model.items()}
        if job:
            entry["job"] = job
        if params:
            # Same truncation guard as `changes` values (finding 6c).
            entry["params"] = {k: _value(v) for k, v in params.items()}
        if changes:
            entry["changes"] = {k: {"before": _value(b), "after": _value(a)}
                                for k, (b, a) in changes.items()}
        if error:
            # Error text can embed absolute paths + the Civitai key /
            # HF token (download URLs carry token=...) — scrub before
            # it lands in a file the operator reads by hand.
            entry["error"] = scrub_error(error)[:ERR_RESPONSE_MAX]
        with _lock:
            path = _file()
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            # Seed the seq counter lazily exactly once per generation
            # (finding 2a). A path swap (test monkeypatch of
            # config.AUDIT_FILE / a STATE_FILE move) re-seeds from that
            # file's existing lines.
            if path != _seq_file:
                _seq_file = path
                _seq_next = _line_count(path) + 1
                _seq_state = None
            try:
                st = os.stat(path)
            except OSError:
                st = None
            # Security LOW-1: a generation created before this fix (or
            # by hand) is group-/other-readable — tighten it on the
            # next append. POLICY: clear the WORLD bits only, leave the
            # owner and GROUP bits alone. Our own creates are 0600, so
            # a group bit can only be deliberate (an operator widening
            # the file for a log shipper that reads through a dedicated
            # group is the least-privilege way to do it), while the
            # world bits are never intentional — they are exactly what
            # the old open(path, "a") + process umask produced. So this
            # is idempotent, never touches a 0600 file (no chmod at
            # all), respects a deliberate 0640, and closes the actual
            # hole (world-readable). A directory at the path is skipped
            # (the S_ISREG test: chmod there would be a wrong-file
            # side effect, and the append below fails anyway). chmod
            # changes neither inode nor size, so the _seq_state
            # baseline below is untouched, and a chmod failure (not the
            # owner) must not cost the event — best-effort contract.
            if st is not None and stat.S_ISREG(st.st_mode):
                mode = stat.S_IMODE(st.st_mode)
                if mode & 0o007:
                    with contextlib.suppress(OSError):
                        os.chmod(path, mode & ~0o007)
            # Out-of-band change detection: the file DISAPPEARED or
            # CHANGED (inode/size) since our last write -> our
            # generation memory is stale (the main case is a test
            # fixture wiping $MODEL_ROOT between tests without
            # changing the path) and the counter would number past the
            # file's actual lines (breaking last == highest seq on a
            # clean generation). Re-seed from the line count (one
            # full read; the rare path only). A state of None means
            # "counter just (re)seeded / rotated" — adopt the current
            # on-disk state as the baseline without re-seeding (the
            # counter is already consistent with that file).
            if _seq_state is None:
                _seq_state = ((st.st_ino, st.st_size)
                              if st is not None else None)
            elif st is None or (st.st_ino, st.st_size) != _seq_state:
                _seq_next = _line_count(path) + 1
                _seq_state = ((st.st_ino, st.st_size)
                              if st is not None else None)
            # The file does not exist yet on the very first event —
            # getsize() would raise FileNotFoundError (guarded by the
            # st read above). A cap <= 0 disables rotation entirely
            # (finding 4: the pre-fix condition `getsize(path) >
            # AUDIT_MAX_BYTES` was true for EVERY non-empty file with
            # a 0/negative cap — the audit rotated on every write and
            # never persisted).
            if st is not None and config.AUDIT_MAX_BYTES > 0 \
                    and st.st_size > config.AUDIT_MAX_BYTES:
                os.replace(path, path + ".1")
                # A new generation restarts at seq 1 (module
                # docstring: per-generation event numbers).
                _seq_next = 1
                _seq_state = None
            seq = _seq_next
            _seq_next += 1
            entry["seq"] = seq
            line = json.dumps(entry, separators=(",", ":"))
            # Security LOW-1: create with mode 0600 AT OPEN TIME rather
            # than chmod-ing after the fact (which leaves a window
            # where a brand-new audit.jsonl is umask-readable). The
            # O_CREAT mode applies only when this call creates the
            # file; a pre-existing file is handled by the tightening
            # above. os.fdopen keeps the old text-append + UTF-8
            # semantics — mode "a", NOT "w", which would add O_TRUNC
            # and truncate the generation.
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT,
                         _FILE_MODE)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            # Record this write's file state as the next event's
            # out-of-band-change baseline. An append keeps the inode
            # and grows the size by exactly the line's bytes, so the
            # common path is arithmetic; a just-created / just-rotated
            # file needs one stat.
            if _seq_state is None:
                try:
                    st2 = os.stat(path)
                    _seq_state = (st2.st_ino, st2.st_size)
                except OSError:
                    _seq_state = None
            else:
                _seq_state = (_seq_state[0], _seq_state[1] + len(line) + 1)
    except Exception as e:  # noqa: BLE001 — never raise (module contract)
        log.warning("audit write failed (%s %s): %s", kind, action, e)


def _line_count(path: str) -> int:
    """Number of complete lines in the file (0 when missing)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def snapshot(after: int = 0) -> tuple[list[dict], int]:
    """Read the CURRENT generation only (``audit.jsonl`` — the rotated
    ``audit.jsonl.1`` stays on disk for manual inspection, never served).

    Returns ``(entries, high_water)`` where entries are the lines with
    ``seq > after`` (``after < 1`` -> everything, oldest first) and
    ``high_water`` is the generation's total NON-BLANK line count:
    it equals the highest seq on a well-formed generation, but it also
    counts lines that fail to parse (a torn last line from a crash
    mid-write counts toward the high-water yet produces no entry) —
    so it is an upper bound on the highest seq, not an equality
    (themed review, finding 9: the pre-fix docstring claimed the
    equality). Never raises.

    The parsed generation is CACHED keyed by (path, inode, size) and
    served from memory until the file changes — any append grows the
    size, a rotation swaps the inode (finding 2b: the pre-fix code
    re-read + re-parsed the whole generation on every poll). If the
    file changes DURING a read (a concurrent append grew the size, a
    rotation swapped the inode), the just-parsed result is served for
    this call (complete lines only — a torn last line fails the json
    parse and is skipped, the same read-under-append behavior the
    uncached code had) but NOT cached, so the next call re-reads:
    callers never observe a torn generation.

    The returned entry dicts are the CACHED objects — callers must
    treat them as read-only (FastAPI's JSON encoder does; nothing in
    hf-ui mutates them). Do not mutate a returned dict in place.
    """
    global _gen_cache
    try:
        path = _file()
        # Fast path: the cached generation still matches on disk.
        cached = _gen_cache
        if cached is not None:
            c_path, c_ino, c_size, c_total, c_entries = cached
            if c_path == path:
                try:
                    st = os.stat(path)
                except OSError:
                    st = None
                if st is not None and st.st_ino == c_ino \
                        and st.st_size == c_size:
                    return ([e for e in c_entries
                             if after < 1 or e.get("seq", 0) > after],
                            c_total)
        # Slow path: read + parse (the pre-fix path, now also seeding
        # the cache).
        st1 = os.stat(path)
        entries: list[dict] = []
        total = 0
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    obj = json.loads(line)
                except ValueError:
                    log.warning("skipping unparsable audit line")
                    continue
                entries.append(obj)
        # Staleness guard (finding 2b): the file changed mid-read (a
        # concurrent append grew the size, a rotation swapped the
        # inode) -> do NOT cache this read; the next call re-reads.
        st2 = os.stat(path)
        if st2.st_ino == st1.st_ino and st2.st_size == st1.st_size:
            _gen_cache = (path, st1.st_ino, st1.st_size, total, entries)
        return ([e for e in entries
                 if after < 1 or e.get("seq", 0) > after]), total
    except OSError:
        return [], 0
