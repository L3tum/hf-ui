"""Thread-safe JSON state store with atomic writes (temp file + os.replace)."""
import contextlib
import copy
import json
import logging
import os
import tempfile
import threading
import time
from typing import Any

from .records import KNOWN_STATUSES, ModelRecord

# R6-Arch-1: now_iso() moved to util.py (leaf clock utility, not a
# persistence concern).
from .util import now_iso

log = logging.getLogger("hf_ui.state")


class StateStore:
    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._data = {"version": 1, "models": {}}
        # H-1 (round-13 review, Perf F-1): the save path no longer holds
        # the process-wide data lock across fsync — see _snapshot() /
        # _commit_snapshot() for the seq-guarded commit protocol that
        # keeps the on-disk file monotonic without the lock held slow.
        self._save_seq = 0        # last snapshot serialized (under _lock)
        self._committed_seq = 0   # last snapshot whose file replaced
        self._load()

    def _load(self) -> None:
        # Fresh-read semantics: reset to empty, then overlay file contents.
        self._data = {"version": 1, "models": {}}
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("models"), dict):
                    self._data = data
                    # R11-PonytailS1: ONE heal pass + ONE write. The
                    # three healings below (drop non-dict entries, heal
                    # malformed status -> error, adopt the store key as
                    # the id for records missing 'id') used to each
                    # call the fsync'd atomic write right after their
                    # own pass — one corrupt file triggered up to
                    # THREE redundant writes. They now compute all
                    # their fixes first and persist ONCE if anything
                    # changed (the "persist the healed file" semantics:
                    # the fix sticks across restarts instead of
                    # repeating every boot). Warning messages and
                    # per-heal behavior are unchanged.
                    #
                    # Bugs MEDIUM-1: non-object entries in `models`
                    # (None / strings / numbers / nested lists) used to
                    # survive load and then make models() raise
                    # TypeError at startup (dict(None) etc.). Drop them
                    # here — this is the heal path, NOT the
                    # corrupt-backup path.
                    bad = [mid for mid, rec in data["models"].items()
                           if not isinstance(rec, dict)]
                    if bad:
                        for mid in bad:
                            log.warning(
                                "state: models[%r] is not an object, "
                                "dropping it from %s", mid, self.path)
                            del data["models"][mid]
                    # Bugs MEDIUM-1 (round 7): a dict record whose
                    # `status` is not a member of KNOWN_STATUSES (missing
                    # key, a list/dict/int/None — unhashable values make
                    # `rec.get("status") in BUSY_STATUSES` raise TypeError
                    # at startup (reconcile.py / server.py busy guards),
                    # so uvicorn never binds and `restart: unless-`
                    # stopped turns it into an infinite Docker
                    # crash-loop — or an unknown string) slips through
                    # the non-dict heal above. Heal such records in
                    # place to status="error" + a one-line explanation
                    # and persist the cleaned file (this is the HEAL
                    # path, NOT the corrupt-backup path) so the fix
                    # sticks across restarts instead of re-bricking
                    # every boot. Same malformed-state root cause
                    # behind Perf P-1 (a bad `source`/`status` makes
                    # size measurement re-fail on every poll).
                    bad_status = [
                        (mid, rec.get("status"))
                        for mid, rec in data["models"].items()
                        if not isinstance(rec.get("status"), str)
                        or rec.get("status") not in KNOWN_STATUSES]
                    if bad_status:
                        for mid, bad in bad_status:
                            log.warning(
                                "state: models[%r] has malformed status "
                                "%r in %s; set to 'error'",
                                mid, bad, self.path)
                            rec = data["models"][mid]
                            rec["status"] = "error"
                            # Always set it (the record was corrupt) —
                            # a stale pre-existing `error` string would
                            # otherwise describe a DIFFERENT failure.
                            rec["error"] = (
                                f"malformed status {bad!r} in state "
                                f"file; set to 'error' at load time")
                    # Security L-1 / Bugs LOW-1: a record whose `id`
                    # field is MISSING (absent or empty) used to reach
                    # update_checks.check_record's `st.update(record["id"],
                    # **changed)` as an unhandled KeyError -> permanent
                    # 500 on the check-updates path (reachable via a
                    # hand-edited state.json — the README documents
                    # state.json as hand-writable). Bugs LOW-3 (round
                    # 12): a record whose `id` field is present but
                    # MISMATCHES the store's dict key is the same
                    # drift class on the persistence side — the
                    # `st.update(record["id"], ...)` sites (update_checks.
                    # check_record's badge/throttle-stamp write and
                    # civitai.py's per-file progress write) would then
                    # land on a DIFFERENT record's key (cross-record
                    # contamination) or on a key that exists in no
                    # record (silent lost update). In well-formed
                    # files the store's dict key IS the canonical
                    # record id (upsert() keys by record["id"]), so
                    # heal in place: adopt the key as the record's id.
                    # Same heal-not-backup path as the status heal
                    # above; persist so the fix sticks across restarts.
                    bad_id = [mid for mid, rec in data["models"].items()
                              if rec.get("id") != mid]
                    if bad_id:
                        for mid in bad_id:
                            rec = data["models"][mid]
                            log.warning(
                                "state: models[%r] has id %r != store "
                                "key %r in %s; adopting the store key",
                                mid, rec.get("id"), mid, self.path)
                            data["models"][mid]["id"] = mid
                    # Bugs-replay M1-M3: a record whose `local_dir`
                    # field holds a NON-STRING (hand-edited state.json
                    # — the README documents state.json as
                    # hand-writable) reaches the make-hot rework's
                    # local_dir consumers with the wrong type:
                    # hot_size()'s poll chain -> os.path.realpath
                    # TypeError -> 500 on every GET /api/models poll;
                    # find_local_dir_overlap's containment-aware
                    # entry scan -> 500 on local_dir assignment +
                    # destination-dir import;
                    # start_delete's policy gate -> a non-retryable
                    # TypeError settle = a permanent stuck-delete
                    # loop. Heal at load time, same as the status/id
                    # heals above: non-string -> None ("no
                    # local_dir"), which every consumer already
                    # treats as 'nothing to do'.
                    # Bugs LOW (themed review, round 3): NUL-byte
                    # STRING values pass the non-string check above
                    # but kill every consumer — realpath() raises
                    # ValueError -> 500 on every GET /api/models
                    # poll, plus stuck unhot/delete (the same class
                    # the non-string heal above fixes). Healed the
                    # same way: non-string OR NUL-containing -> None.
                    bad_local_dir = [
                        (mid, rec.get("local_dir"))
                        for mid, rec in data["models"].items()
                        if rec.get("local_dir") is not None
                        and (not isinstance(rec.get("local_dir"), str)
                             or "\x00" in rec.get("local_dir"))]
                    if bad_local_dir:
                        for mid, ld in bad_local_dir:
                            # Sec L3 (themed review, round 5): the
                            # message says what the heal actually
                            # clears — non-string OR NUL-byte values.
                            log.warning(
                                "state: models[%r] has non-string or "
                                "NUL-byte local_dir %r in %s; "
                                "cleared (treated as unset)",
                                mid, ld, self.path)
                            data["models"][mid]["local_dir"] = None
                    # R11-PonytailS1: the single healed write for the
                    # whole pass — fires only when at least one
                    # healing occurred above.
                    if bad or bad_status or bad_id or bad_local_dir:
                        # RLock: _save() -> _snapshot() re-enters on the
                        # load() call path (lock already held) and
                        # acquires fresh on the __init__ path; the slow
                        # fsync runs without the lock (H-1, round-13).
                        self._save()   # atomic healed write
                    # Arch Minor 10: `"version": 1` used to be inert —
                    # at least surface it now, so a future schema change
                    # can migrate old files instead of silently
                    # misreading them.
                    if data.get("version") != 1:
                        log.warning(
                            "state file %s has version %r (this build "
                            "understands version 1); loading as-is",
                            self.path, data.get("version"))
                else:
                    raise ValueError("unexpected state schema")
            except Exception:
                # P2-3: second-granularity timestamps collide when two
                # corrupt files are restored in the same second — make
                # the name unique so the first backup survives.
                backup = f"{self.path}.corrupt-{int(time.time())}.bak"
                n = 2
                while os.path.exists(backup):
                    backup = f"{self.path}.corrupt-{int(time.time())}-{n}.bak"
                    n += 1
                try:
                    os.replace(self.path, backup)
                    log.exception(
                        "state file %s unreadable, moved to %s and starting fresh",
                        self.path, backup,
                    )
                except OSError:
                    log.exception(
                        "state file %s unreadable and could not be backed up, starting fresh",
                        self.path,
                    )
        self._data.setdefault("version", 1)
        self._data.setdefault("models", {})

    def _snapshot(self) -> tuple[str, int]:
        """Serialize the current in-memory state to JSON under the data
        lock and assign it the next write-seq. Returns (payload, seq).

        H-1 (round-13 review, Perf F-1): the serialization (and thus the
        seq bump) is the ONLY save step that needs the data lock — it is
        an in-memory operation that takes microseconds. The caller then
        writes + fsyncs WITHOUT the lock held, so the UI's 5-15 s poll
        reads (get()/models()) no longer block behind a slow fsync on
        NFS/SMB network-mounted $MODEL_ROOT deployments.
        """
        with self._lock:
            self._save_seq += 1
            seq = self._save_seq
            return json.dumps(self._data, indent=2, default=str), seq

    def _commit_snapshot(self, payload: str, seq: int) -> None:
        """Write `payload` to a temp file, fsync it (slow op, lock-free),
        then os.replace() it over the state file — unless an equal-or-
        newer snapshot has ALREADY committed (the seq-guard).

        H-1 (round-13 review, Perf F-1): the seq-guard is what makes the
        lock-free fsync safe. Snapshots serialize under the data lock in
        mutation order, so a newer snapshot's bytes are a strict superset
        of an older one's mutations. The on-disk file therefore always
        advances monotonically in snapshot order: when this writer's
        fsync finishes last but a newer snapshot already replaced the
        file, the newer file already contains everything this payload
        does — discarding it is loss-free. The only lock acquisitions
        here are the seq bookkeeping and the rename itself (a cheap
        metadata op on every filesystem, including NFS).
        """
        d = os.path.dirname(self.path) or "."
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".state-", suffix=".tmp")
        commit = False
        try:
            with os.fdopen(fd, "w") as f:
                f.write(payload)
                f.flush()
                # F8: fsync before the rename so a power loss between
                # write and replace cannot leave a truncated state.json
                # (atomicity was already preserved; this is the durability
                # half). H-1 (round-13): runs WITHOUT the data lock held.
                os.fsync(f.fileno())
            with self._lock:
                commit = seq > self._committed_seq
                if commit:
                    os.replace(tmp, self.path)
                    self._committed_seq = seq
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        if not commit:
            # Superseded: an equal-or-newer file already on disk
            # subsumes this payload's mutations — unlink our temp.
            with contextlib.suppress(OSError):
                os.unlink(tmp)

    def _save(self) -> None:
        """One immediate durable write of the current state.

        CRIT-2 / Arch M-6: temp file + fsync + atomic rename, so a
        crash mid-write never leaves a half-written state.json and
        concurrent readers never see a torn file. The file is rewritten
        whole on every call — this app has tens of records, not
        thousands; a full rewrite keeps the write path trivial and
        atomic.

        H-1 (round-13 review, Perf F-1): durability semantics are
        unchanged from the old _save_locked() contract — every
        update()/upsert()/remove() still returns only after its state
        is on disk — but the fsync no longer holds the process-wide
        data lock (pre-fix every concurrent get()/models() read
        blocked for the full serialize + fsync + rename duration).
        Either this snapshot's own file lands (os.replace), or a
        newer snapshot's file already landed and subsumes its
        mutations (the seq-guard discard in _commit_snapshot) — in
        both cases the caller's mutations are durable on return.
        """
        payload, seq = self._snapshot()
        self._commit_snapshot(payload, seq)

    def models(self, strip_files: bool = False) -> dict:
        """{id: record-copy} for all records; strip_files=True omits the
        `files` key from each copy (the write-side metadata the poll
        payload never ships), every other value deep-copied as usual."""
        with self._lock:
            if strip_files:
                # Perf P1: files[] is the only expensive/mutable-list field
                # — skip it instead of deep-copying then discarding it.
                return {
                    mid: {k: copy.deepcopy(v) for k, v in r.items()
                          if k != "files"}
                    for mid, r in self._data["models"].items()
                }
            # Arch M7: deep copy — dict(r) left `files` (and the dicts
            # inside it) aliased between store and caller.
            return {mid: copy.deepcopy(r)
                    for mid, r in self._data["models"].items()}

    def get(self, mid: str) -> ModelRecord | None:
        with self._lock:
            r = self._data["models"].get(mid)
            # Arch M7: deep copy — dict(r) left `files` (and the dicts
            # inside it) aliased between store and caller.
            return copy.deepcopy(r) if r else None

    def upsert(self, record: ModelRecord) -> None:
        with self._lock:
            # Arch M7: store a copy — dict(record) aliased the caller's
            # `files` list back INTO the store.
            self._data["models"][record["id"]] = copy.deepcopy(record)
        self._save()

    def update(self, mid: str, **fields: Any) -> ModelRecord | None:
        """Update fields of one record; writes immediately and returns the
        new record or None.

        Review High #8: the L-2/L-5 coalescing machinery is gone — every
        write is immediate and durable.  Its only remaining call site was a
        per-file progress string, so at LAN state-file sizes the simpler
        immediate-write semantics win.

        H-1 (round-13 review, Perf F-1): the mutation (microseconds) and
        the result copy happen under the data lock; the durable write
        follows via _save() WITHOUT the lock held. Safe because
        _snapshot() re-takes the lock at serialize time, so this
        writer's mutation is always captured in its own snapshot — and
        any concurrent mutation lands in a LATER snapshot whose file
        supersedes this one (see _commit_snapshot)."""
        with self._lock:
            r = self._data["models"].get(mid)
            if not r:
                return None
            r.update(fields)
            # Arch M7: deep copy (same aliasing rationale as get()).
            result = copy.deepcopy(r)
        self._save()
        return result

    def remove(self, mid: str) -> None:
        with self._lock:
            self._data["models"].pop(mid, None)
        self._save()


_store = None


def store() -> StateStore:
    """Lazy singleton built from config.STATE_FILE.

    R11-ArchM1 (round-11 decision, recorded): this singleton is the
    app's DELIBERATE single-instance seam — workflows, server, update_checks
    and reconcile call state.store() directly, and that is intentional,
    not technical debt to remove. (Arch m-1, round-12 pass re-review:
    the old list also named sources/huggingface and sources/civitai —
    R12-ArchM3 moved the sources layer's progress writes to the
    on_progress sink, so sources/ now has zero store() call sites.)
    There is deliberately NO file lock around the state file: the
    single-process assumption is documented in docs/SECURITY.md
    (Arch m13), so StateStore's in-process RLock is the whole
    concurrency story.
    """
    global _store
    if _store is None:
        from . import config

        _store = StateStore(config.STATE_FILE)
    return _store


def new_record(**fields: Any) -> ModelRecord:
    """Build a record with all schema fields defaulted."""
    rec = {
        "id": None,
        "source": None,
        "name": None,
        "repo_id": None,
        "civitai_model_id": None,
        "civitai_version_id": None,
        # R11-PonytailS2: civitai_dir is read all over (workflows.py,
        # sources/civitai.py) but used to be absent from BOTH the
        # ModelRecord TypedDict and this default dict — the record
        # schema was drifting from reality. None for HF records.
        "civitai_dir": None,
        "local_dir": None,
        "include": None,
        # HF revision (branch/tag/PR ref) — None = default branch.
        "revision": None,
        # User's free-form note about the model; None = no note.
        "note": None,
        "files": [],
        "hot": False,
        "status": "pending",
        "message": "",
        "added_at": now_iso(),
        "downloaded_at": None,
        # None = "not yet measured" (triggers a live walk in _enrich);
        # 0 = measured zero (a genuinely empty model) — avoids a permanent
        # re-walk on every poll for records whose size stays 0 (Perf F10).
        "size_bytes": None,
        "hot_size_bytes": None,
        "publish_date": None,
        "remote_last_modified": None,
        "remote_sha": None,
        "remote_version_updated_at": None,
        "last_update_check": None,
        "update_available": None,
        "error": None,
        # Which operation settled the current error (see records.py) —
        # None on a fresh/healthy record.
        "error_op": None,
    }
    rec.update(fields)
    return rec
