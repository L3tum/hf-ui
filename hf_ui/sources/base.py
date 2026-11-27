"""ModelSource protocol + shared helpers."""
import os
import re


def is_safe_model_path(path: str) -> bool:
    """True when `path` (resolved) is STRICTLY inside MODEL_ROOT or
    HOT_MODEL_ROOT — never the root itself. Used to validate client-supplied
    paths before they reach snapshot_download(local_dir=...) or rmtree.

    Strict containment is deliberate: accepting the root itself would let
    start_delete() run rmtree($MODEL_ROOT), wiping every model + state.json.
    """
    from .. import config

    rp = os.path.realpath(path)
    for base in (os.path.realpath(config.MODEL_ROOT),
                 os.path.realpath(config.HOT_MODEL_ROOT)):
        if rp.startswith(base + os.sep):
            return True
    return False


class ModelSource:
    """A model source (huggingface / civitai.<domain> / torrent).

    Job-function contract (called from server.py job wrappers):
      - start_download(record): mutate `record` in place; set status="done"
        on success, raise on failure.
      - make_hot(record) / start_update(record) / unhot(record) /
        start_delete(record): same pattern.
    The caller persists the mutated record via state.upsert() after success
    and sets status="error" if the function raised.
    """

    name = ""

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


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (name or "").strip()).strip("-").lower()
    return s or "model"
