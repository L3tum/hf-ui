"""Thread-safe JSON state store with atomic writes (temp file + os.replace)."""
import contextlib
import json
import logging
import os
import tempfile
import threading
import time
from datetime import datetime, timezone

log = logging.getLogger("hf_ui.state")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StateStore:
    # L-2/L-5: rapid non-critical updates (download progress messages,
    # size re-measures) used to each rewrite the whole pretty-printed
    # state file + fsync — an N-file Civitai download meant N full
    # rewrites. Now they are coalesced into one write at most
    # _FLUSH_DELAY seconds apart; critical mutations (new records,
    # terminal status transitions, removes) still write immediately.
    _FLUSH_DELAY = 1.0

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.RLock()
        self._data = {"version": 1, "models": {}}
        self._flush_timer: threading.Timer | None = None
        self._dirty = False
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

    def models(self) -> dict:
        """{id: record-copy} for all records."""
        with self._lock:
            return {mid: dict(r) for mid, r in self._data["models"].items()}

    def load(self):
        """Re-read the state file from disk (replaces in-memory data)."""
        with self._lock:
            if self._flush_timer is not None:
                self._flush_timer.cancel()
                self._flush_timer = None
            self._dirty = False
            self._load()

    def get(self, mid: str):
        with self._lock:
            r = self._data["models"].get(mid)
            return dict(r) if r else None

    def upsert(self, record: dict):
        with self._lock:
            self._data["models"][record["id"]] = dict(record)
            self._dirty = False
            self._save_locked()

    def update(self, mid: str, **fields):
        """Update fields on one record; returns the new record or None.

        `flush=False` marks the change for the coalesced background
        write instead of writing immediately (L-2/L-5). Use it only for
        non-critical progress fields (message, size_bytes): losing them
        on a crash is harmless (a stale message / a re-walked size).
        Status transitions must keep the default (flush=True)."""
        flush = fields.pop("flush", True)
        with self._lock:
            r = self._data["models"].get(mid)
            if not r:
                return None
            r.update(fields)
            if flush:
                self._dirty = False
                self._save_locked()
            else:
                self._schedule_flush_locked()
            return dict(r)

    def _schedule_flush_locked(self):
        """(called with the lock held) one debounced background write."""
        self._dirty = True
        if self._flush_timer is not None:
            self._flush_timer.cancel()
        t = threading.Timer(self._FLUSH_DELAY, self._flush)
        t.daemon = True
        self._flush_timer = t
        t.start()

    def _flush(self):
        with self._lock:
            if not self._dirty:
                return
            self._dirty = False
            self._save_locked()

    def flush(self):
        """Force-write any coalesced updates now (and cancel the timer).

        Called by tests and by shutdown paths so no update is left
        pending."""
        with self._lock:
            if self._flush_timer is not None:
                self._flush_timer.cancel()
                self._flush_timer = None
            if self._dirty:
                self._dirty = False
                self._save_locked()

    def remove(self, mid: str):
        with self._lock:
            self._data["models"].pop(mid, None)
            self._dirty = False
            self._save_locked()


_store = None


def store() -> StateStore:
    """Lazy singleton built from config.STATE_FILE."""
    global _store
    if _store is None:
        from . import config

        _store = StateStore(config.STATE_FILE)
    return _store


def new_record(**fields) -> dict:
    """Build a record with all schema fields defaulted."""
    rec = {
        "id": None,
        "source": None,
        "name": None,
        "repo_id": None,
        "civitai_model_id": None,
        "civitai_version_id": None,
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
