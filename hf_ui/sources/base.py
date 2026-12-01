"""ModelSource protocol + shared helpers."""
import os
import re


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
        on success, raise on failure.
      - make_hot(record) / start_update(record) / unhot(record) /
        start_delete(record): same pattern.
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
    """

    def resolve(self, name, local_dir=None, include=None) -> dict:
        """Resolve a user-supplied name to record metadata.

        Returns a dict of record fields to merge into the record.
        Raises ValueError when unresolvable, or CandidatesError (Civitai)
        when the name is ambiguous.
        """
        raise NotImplementedError

    def start_download(self, record: dict):
        raise NotImplementedError

    def start_update(self, record: dict):
        self.start_download(record)

    def make_hot(self, record: dict):
        raise NotImplementedError

    def unhot(self, record: dict):
        raise NotImplementedError

    def start_delete(self, record: dict):
        raise NotImplementedError

    def record_size(self, record: dict) -> int:
        raise NotImplementedError


class CandidatesError(Exception):
    """Civitai search returned multiple plausible models."""

    def __init__(self, candidates):
        self.candidates = candidates
        super().__init__(f"{len(candidates)} candidate models")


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
