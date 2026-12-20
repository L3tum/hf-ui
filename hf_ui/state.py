"""Thread-safe JSON state store with atomic writes (temp file + os.replace)."""
import contextlib
import copy
import json
import logging
import os
import tempfile
import threading
import time
from typing import Any, cast

from . import events, schema
from .records import ModelRecord

# R6-Arch-1: the ISO clock lives in util.py (a leaf utility, not a
# persistence concern). Since Arch #4 the record defaults — including
# the `added_at` stamp — belong to hf_ui/schema.py, which is now the
# only module on this path that needs the clock.

log = logging.getLogger("hf_ui.state")


class StateStore:
    # The whole file in memory: {"version": int, "models": {id: record}}.
    # The value type is deliberately `Any`, not `ModelRecord`: a loaded
    # file is exactly what the operator (or an older build) wrote until
    # `schema.sanitize_loaded_record` has had its say, and the type
    # system must not claim otherwise about untrusted input. The
    # ModelRecord view is what `get()`/`models()` hand out — the deep
    # copies that leave this object are the schema-sanitized ones.
    _data: dict[str, Any]

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._data = {"version": schema.CURRENT_VERSION, "models": {}}
        # H-1 (round-13 review, Perf F-1): the save path no longer holds
        # the process-wide data lock across fsync — see _snapshot() /
        # _commit_snapshot() for the seq-guarded commit protocol that
        # keeps the on-disk file monotonic without the lock held slow.
        self._save_seq = 0        # last snapshot serialized (under _lock)
        self._committed_seq = 0   # last snapshot whose file replaced
        self._load()

    def _load(self) -> None:
        # Fresh-read semantics: reset to empty, then overlay file contents.
        self._data = {"version": schema.CURRENT_VERSION, "models": {}}
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("models"), dict):
                    self._data = data
                    # Bugs MEDIUM-1: non-object entries in `models`
                    # (None / strings / numbers / nested lists) are not
                    # records at all, so the schema has nothing to heal
                    # — drop them here (the HEAL path, NOT the
                    # corrupt-backup path). Only the bad ENTRY goes; the
                    # sibling records are untouched, so one hand-edit
                    # typo never costs the operator the whole library
                    # (the same data-safety line the backup path holds).
                    bad = [mid for mid, rec in data["models"].items()
                           if not isinstance(rec, dict)]
                    for mid in bad:
                        log.warning(
                            "state: models[%r] is not an object, "
                            "dropping it from %s", mid, self.path)
                        del data["models"][mid]
                    # Arch #4 (themed review, High): the field-level
                    # rules that used to be hand-written passes here —
                    # `status` (Bugs MEDIUM-1 round 7), `id`
                    # (Security L-1 / Bugs LOW-1, Bugs LOW-3 round 12),
                    # `local_dir` (Bugs-replay M1-M3, Bugs LOW round 3,
                    # Security L-3 round 5) — are ONE declarative table
                    # now: hf_ui/schema.py FIELDS, the same table the
                    # save path (`upsert`/`update` via
                    # `schema.enforce_save`) reads, so the two edges
                    # cannot drift. Per record, one pass over the table
                    # validates/types/defaults every field and warns.
                    # R11-PonytailS1 is preserved exactly: every fix is
                    # computed first and persisted ONCE if anything
                    # changed, so the healed file survives the restart
                    # instead of re-bricking every boot — and a CLEAN
                    # file (even a minimal hand-written one, whose absent
                    # fields stay absent — see sanitize_loaded_record)
                    # still triggers no write.
                    #
                    # The two rules whose absence is the defect (status,
                    # id) keep their historical actions verbatim:
                    # status -> "error" + explanation (NOT "pending",
                    # which is a BUSY status and would freeze the record
                    # behind the 409 guards forever); id -> adopt the
                    # store key (it is canonical: upsert() keys by
                    # record["id"]). Everything else heals to its
                    # declared default, and NO record is ever dropped
                    # because one field is bad.
                    healed = False
                    for mid, rec in data["models"].items():
                        if schema.sanitize_loaded_record(rec, mid, self.path):
                            healed = True
                    # Arch #4 unknown-key policy: KEEP the operator's
                    # foreign keys verbatim and warn once per file (see
                    # schema.warn_unknown_keys for WHY dropping them
                    # would destroy hand-edited data and a newer build's
                    # fields on rollback). Deliberately NOT counted as a
                    # healing: a clean-but-foreign-keyed file is still
                    # not rewritten.
                    schema.warn_unknown_keys(data["models"], self.path)
                    if bad or healed:
                        # RLock: _save() -> _snapshot() re-enters on the
                        # load() call path (lock already held) and
                        # acquires fresh on the __init__ path; the slow
                        # fsync runs without the lock (H-1, round-13).
                        self._save()   # atomic healed write
                    # Arch Minor 10: `"version": 1` used to be inert —
                    # at least surface it now, so a future schema change
                    # can migrate old files instead of silently
                    # misreading them.
                    if data.get("version") != schema.CURRENT_VERSION:
                        log.warning(
                            "state file %s has version %r (this build "
                            "understands version %d); loading as-is",
                            self.path, data.get("version"),
                            schema.CURRENT_VERSION)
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
        # The envelope is exactly the two keys schema.ENVELOPE_KEYS
        # names; both are guaranteed here so every reader can assume
        # them (Arch #4: the version literal lives in the schema).
        self._data.setdefault("version", schema.CURRENT_VERSION)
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

    def models(self, strip_files: bool = False) -> dict[str, ModelRecord]:
        """{id: record-copy} for all records; strip_files=True omits the
        `files` key from each copy (the write-side metadata the poll
        payload never ships), every other value deep-copied as usual."""
        with self._lock:
            if strip_files:
                # Perf P1: files[] is the only expensive/mutable-list field
                # — skip it instead of deep-copying then discarding it.
                copies: dict[str, ModelRecord] = {}
                for mid, r in self._data["models"].items():
                    # The cast is the static bridge from the runtime
                    # dict (whose keys the load schema has vouched for)
                    # to the ModelRecord mirror; key order is the
                    # record's own, minus `files`.
                    copies[mid] = cast("ModelRecord", copy.deepcopy(
                        {k: v for k, v in r.items() if k != "files"}))
                return copies
            # Arch M7: deep copy — dict(r) left `files` (and the dicts
            # inside it) aliased between store and caller.
            return {mid: copy.deepcopy(r)
                    for mid, r in self._data["models"].items()}

    def get(self, mid: str) -> ModelRecord | None:
        with self._lock:
            r = self._data["models"].get(mid)
            if not r:
                # Unchanged contract (note: `not r`, not `is None`): a
                # missing record and a `{}` record both read as "no
                # record", which is what every caller has always seen.
                return None
            # Arch M7: deep copy — dict(r) left `files` (and the dicts
            # inside it) aliased between store and caller. The declared
            # type is the ModelRecord view of a slot that the load
            # schema has already sanitized.
            rec: ModelRecord = copy.deepcopy(r)
            return rec

    def upsert(self, record: ModelRecord) -> None:
        # Arch #4 save gate: the record is validated against the SAME
        # table `_load` reads, BEFORE anything mutates — state.json IS
        # the library record, so a field the store cannot vouch for must
        # not be persisted and believed forever. An unknown key raises
        # (only app code names keys, so it is always a programmer error);
        # a wrong-typed field is refused with an ERROR log and dropped
        # while the rest of the record lands. Full policy:
        # schema.enforce_save. `fields` is what actually lands — for a
        # well-typed fresh record from new_record() that is the whole
        # record, unchanged.
        fields = schema.enforce_save(record, op="upsert")
        mid = fields["id"]  # enforce_save guarantees a non-empty str
        with self._lock:
            # Arch M7: store a copy — dict(record) aliased the caller's
            # `files` list back INTO the store.
            self._data["models"][mid] = copy.deepcopy(fields)
        self._save()
        # SSE (research-sse §2 point A): emit AFTER _save() returns =
        # "state is durable". Never inside the store lock; events.
        # publish() never raises (bus contract), so the durability
        # contract above is untouched.
        events.publish({"type": "model", "id": mid,
                        "status": record.get("status")})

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
        supersedes this one (see _commit_snapshot).

        Arch #4 save gate: every field is validated against
        hf_ui/schema.py FIELDS *before* the record is touched, so a
        wrong-typed value can no longer reach the record and be believed
        forever. An unknown key raises SchemaViolation (a programmer
        error — no operator input names a field); a wrong-typed value is
        refused with an ERROR log and dropped while the valid fields of
        the same write still apply. A record deleted under this write
        still returns None.
        """
        fields = schema.enforce_save(fields, op="update", store_key=mid)
        with self._lock:
            r = self._data["models"].get(mid)
            if not r:
                return None
            r.update(fields)
            # Arch M7: deep copy (same aliasing rationale as get()).
            result: ModelRecord = copy.deepcopy(r)
        self._save()
        # SSE (research-sse §2 point A): emit after the durable write
        # (see upsert()). `mid` is the store key — canonical record id.
        events.publish({"type": "model", "id": mid,
                        "status": result.get("status")})
        return result

    def remove(self, mid: str) -> None:
        with self._lock:
            self._data["models"].pop(mid, None)
        self._save()
        # SSE (research-sse §2 point A): status null = record gone —
        # the UI's next refresh() re-renders without it.
        events.publish({"type": "model", "id": mid, "status": None})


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
    """Build a record with all schema fields defaulted.

    Arch #4 (themed review): this used to be a second hand-written copy
    of the record shape — 27 keys maintained in parallel with the
    TypedDict and with whatever `_load` tolerated, which is exactly how
    the record schema drifted from reality (R11-PonytailS2 caught
    `civitai_dir` missing from BOTH of them). The defaults now come from
    `schema.record_defaults()`, derived from the SAME `FIELDS` table
    `_load` validates against and `upsert`/`update` write through, so a
    fresh record cannot disagree with what the store accepts or with what
    a load hands back, and a field added to `FIELDS` appears here on its
    own. The drift tripwire
    (tests/unit/test_followup_pins.py::test_record_schema_owners_agree)
    fails if this dict, `records.ModelRecord` and `FIELDS` ever part ways.

    The per-field notes that used to sit in the literal — civitai_dir's
    R11-PonytailS2 history, the size_bytes None-vs-0 distinction behind
    Perf F10, error_op's meaning — now live on their `Field` entries in
    hf_ui/schema.py, next to the rules that enforce them.
    """
    # `record_defaults()` is the runtime dict (schema.Record); the cast
    # is the static bridge to the ModelRecord mirror in records.py — the
    # keys are, by construction, exactly the declared field set.
    merged: dict[str, Any] = {**schema.record_defaults(), **fields}
    return cast("ModelRecord", merged)
