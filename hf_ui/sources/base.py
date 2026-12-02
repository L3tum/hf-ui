"""ModelSource protocol + shared helpers."""
import os
import re

from ..records import ModelRecord


def _is_strictly_inside(path: str, base_dirs) -> bool:
    """True when `path` (resolved) is STRICTLY inside one of `base_dirs`
    — never a base itself. Shared by is_safe_model_path() (this module)
    and civitai._is_safe_civitai_dir() (Ponytail S2: the two containment
    loops were byte-identical)."""
    rp = os.path.realpath(path)
    return any(rp.startswith(os.path.realpath(base) + os.sep)
               for base in base_dirs)


def is_safe_model_path(path: str) -> bool:
    """True when `path` (resolved) is STRICTLY inside MODEL_ROOT or
    HOT_MODEL_ROOT — never the root itself. Used to validate client-supplied
    paths before they reach snapshot_download(local_dir=...) or rmtree.

    Strict containment is deliberate: accepting the root itself would let
    start_delete() run rmtree($MODEL_ROOT), wiping every model + state.json.
    """
    from .. import config

    return _is_strictly_inside(path, (config.MODEL_ROOT, config.HOT_MODEL_ROOT))


class ModelSource:
    """A model source (huggingface / civitai.<domain> / torrent).

    Job-function contract (called from server.py job wrappers):
      - start_download(record): mutate `record` in place; set status="done"
        on success, raise on failure. The update job calls the same
        method (Ponytail D1: the start_update shim is gone — an update
        IS a re-download of the latest version).
      - make_hot(record) / unhot(record) / start_delete(record): same
        pattern.
    Update-check contract (Arch Major 1/3): check_for_updates(record) is
    called by stats.check_record from the server side; it mutates
    `record` in place (update_available / last_update_check / ...) and
    NEVER raises — remote failures settle update_available=None. The
    base default is a no-op for sources without remote state (torrent);
    subclasses with remote state override.
    Persistence contract (Arch M3): the caller does NOT upsert the whole
    mutated record (that would clobber field updates written concurrently
    mid-job, e.g. a check_one's update_available badge during a download).
    Instead it persists only the job's DELTA — `_apply_job_changes(record_id,
    before, after)` re-reads current state and writes just the fields the
    job changed — plus an explicit terminal settle,
    `_persist_job_success(record_id, record)`, which writes status="done"
    + cleared message/error even when they equal the pre-job snapshot
    (where the delta write would drop them). On failure the wrapper
    settles status="error" the same way.
    R6-Arch-1: one documented exception — a source MAY persist transient
    progress mid-job via `state.store().update(record_id, message=...)`
    (Civitai's per-file progress line is user-visible in the UI, which
    polls state.json). Those writes touch ONLY the `message` field, never
    a field the job-delta comparison reads, so they cannot clobber
    concurrent writes. (`now_iso()` lives in util.py — a clock utility,
    not a persistence concern.)
    """

    def resolve(self, name) -> dict:
        """Resolve a user-supplied name to record metadata.

        Returns a dict of record fields to merge into the record.
        Raises ValueError when unresolvable, or CandidatesError (Civitai)
        when the name is ambiguous.

        S1 (round 7): the dead local_dir/include params are gone — the
        add route puts them on the RECORD itself, not on resolve().
        """
        raise NotImplementedError

    def start_download(self, record: ModelRecord):
        raise NotImplementedError

    def check_for_updates(self, record: ModelRecord):
        # Arch Major 1/3: no remote update semantics by default — sources
        # without remote state (torrent) inherit this no-op; the HF and
        # Civitai sources override. Mutates `record` in place, never
        # raises (see the class docstring contract).
        pass

    def make_hot(self, record: ModelRecord):
        raise NotImplementedError

    def unhot(self, record: ModelRecord):
        raise NotImplementedError

    def start_delete(self, record: ModelRecord):
        raise NotImplementedError

    def record_size(self, record: ModelRecord) -> int:
        raise NotImplementedError


class CandidatesError(Exception):
    """Civitai search returned multiple plausible models."""

    def __init__(self, candidates):
        self.candidates = candidates
        super().__init__(f"{len(candidates)} candidate models")


class RemoteLookupError(Exception):
    """Remote lookup (search/model fetch) failed — network or upstream
    HTTP error (Arch Minor 3 / Tests M5). The route layer turns it into
    a clean 400 instead of leaking transport details."""


# Canonical Civitai base hosts — the single source of truth (Ponytail N3:
# previously duplicated in stats.py and sources/__init__.py).
CIVITAI_BASES = {
    "civitai.com": "https://civitai.com",
    "civitai.red": "https://civitai.red",
}


def repo_dir_name(repo_id: str) -> str:
    """HF cache layout name for a repo id ('org/repo' -> 'models--org--repo')."""
    return "models--" + repo_id.replace("/", "--")


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (name or "").strip()).strip("-").lower()
    return s or "model"
