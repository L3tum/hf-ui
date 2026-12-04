"""Thread-safe JSON state store with atomic writes (temp file + os.replace)."""
import contextlib
import copy
import json
import logging
import os
import tempfile
import threading
import time

from .records import KNOWN_STATUSES, ModelRecord

# R6-Arch-1: now_iso() moved to util.py (leaf clock utility, not a
# persistence concern).
from .util import now_iso

log = logging.getLogger("hf_ui.state")


class StateStore:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.RLock()
        self._data = {"version": 1, "models": {}}
        self._load()

    def _load(self):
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
                    # Security L-1 / Bugs LOW-1: a record MISSING its
                    # `id` field (absent or empty) used to reach
                    # stats.check_record's `st.update(record["id"],
                    # **changed)` as an unhandled KeyError -> permanent
                    # 500 on the check-updates path (reachable via a
                    # hand-edited state.json — the README documents
                    # state.json as hand-writable). In well-formed
                    # files the store's dict key IS the canonical
                    # record id (upsert() keys by record["id"]), so
                    # heal in place: adopt the key as the record's id.
                    # Same heal-not-backup path as the status heal
                    # above; persist so the fix sticks across restarts.
                    no_id = [mid for mid, rec in data["models"].items()
                             if not rec.get("id")]
                    if no_id:
                        for mid in no_id:
                            log.warning(
                                "state: models[%r] is missing its 'id' "
                                "field in %s; adopting the store key",
                                mid, self.path)
                            data["models"][mid]["id"] = mid
                    # R11-PonytailS1: the single healed write for the
                    # whole pass — fires only when at least one
                    # healing occurred above.
                    if bad or bad_status or no_id:
                        # RLock: re-enters on the load() call path (lock
                        # already held), acquires on the __init__ path.
                        with self._lock:
                            self._save_locked()   # atomic healed write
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

    def _save_locked(self):
        d = os.path.dirname(self.path) or "."
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".state-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(self._data, f, indent=2, default=str)
                # F8: fsync before the rename so a power loss between
                # write and replace cannot leave a truncated state.json
                # (atomicity was already preserved; this is the durability
                # half).
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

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

    def load(self):
        """Re-read the state file from disk (replaces in-memory data).

        (test-only surface — the process-wide singleton is never
        reloaded in production)."""
        with self._lock:
            self._load()

    def get(self, mid: str):
        with self._lock:
            r = self._data["models"].get(mid)
            # Arch M7: deep copy — dict(r) left `files` (and the dicts
            # inside it) aliased between store and caller.
            return copy.deepcopy(r) if r else None

    def upsert(self, record: dict):
        with self._lock:
            # Arch M7: store a copy — dict(record) aliased the caller's
            # `files` list back INTO the store.
            self._data["models"][record["id"]] = copy.deepcopy(record)
            self._save_locked()

    def update(self, mid: str, **fields):
        """Update fields of one record; writes immediately and returns the
        new record or None.

        Review High #8: the L-2/L-5 coalescing machinery is gone -- every
        write is immediate and durable.  Its only remaining call site was a
        per-file progress string, so at LAN state-file sizes the simpler
        immediate-write semantics win."""
        with self._lock:
            r = self._data["models"].get(mid)
            if not r:
                return None
            r.update(fields)
            self._save_locked()
            # Arch M7: deep copy (same aliasing rationale as get()).
            return copy.deepcopy(r)

    def remove(self, mid: str):
        with self._lock:
            self._data["models"].pop(mid, None)
            self._save_locked()


_store = None


def store() -> StateStore:
    """Lazy singleton built from config.STATE_FILE.

    R11-ArchM1 (round-11 decision, recorded): this singleton is the
    app's DELIBERATE single-instance seam — workflows, server, stats,
    sources/huggingface and sources/civitai all call state.store()
    directly, and that is intentional, not technical debt to remove.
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


def new_record(**fields) -> ModelRecord:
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
    }
    rec.update(fields)
    return rec
