"""Record schema + status vocabulary for the model state file.

Arch #4 (themed review, High): this module keeps the STATIC shape (the
`ModelRecord` annotation mypy reads) and the status vocabulary, and is a
deliberate zero-dependency leaf (imports only `typing`) because ~a dozen
modules need those. The RUNTIME rules for the same fields — type,
nullability, required/optional, default, allowed keys — are declared
once in hf_ui/schema.py `FIELDS`, which imports this module (never the
other way round) and is read by BOTH state edges: `StateStore._load`
(heal untrusted/hand-edited values) and `upsert`/`update` (refuse to
persist what the store cannot vouch for). Keeping a TypedDict next to a
runtime table is the one duplication Python forces here (a TypedDict
cannot be synthesised from data in a way a type checker understands), so
the agreement of the two is pinned by a test, not by discipline:
tests/unit/test_followup_pins.py::test_record_schema_owners_agree.
"""
from typing import Any, TypedDict


# Arch Major 4: single typed owner of the record schema — state.new_record()
# fills these fields with their defaults; server._enrich adds `busy` for
# the UI (not persisted). TypedDict: zero runtime cost.
#
# Arch #4 caveat, so nobody reads this as enforcement: `total=False` makes
# EVERY field optional to the type checker, and `StateStore.update(**
# fields)` takes **fields: Any, so no static check could ever see a
# wrong-typed or misspelled write. That is why the enforcement below lives
# in hf_ui/schema.py at RUNTIME (the store's read and write edges) — the
# annotation here documents the shape, the schema defends it.
class ModelRecord(TypedDict, total=False):
    id: str | None
    source: str | None
    name: str | None
    repo_id: str | None
    civitai_model_id: int | None
    civitai_version_id: int | None
    # On-disk Civitai model dir name (under the cold/hot civitai roots),
    # set by resolve()/import for Civitai records; None for HF records.
    civitai_dir: str | None
    local_dir: str | None
    include: list[str] | None
    # HF git revision (branch / tag / PR ref) the record tracks; None = the
    # repo's default branch. Drives snapshot_download(revision=...) and the
    # update check's repo_info(revision=...).
    revision: str | None
    # User's free-form note about the model; editable at any time, even
    # while a job is running; None = no note.
    note: str | None
    # Per-file manifests, built by this app from a remote payload
    # (`sources/civitai.version_files_as_records`): {"name", "api_name",
    # "size_bytes", "sha256"}. `dict[str, Any]` because the VALUES are
    # the API's — each of those four can arrive as None (a missing hash)
    # — so the honest rule for this field, on both schema edges, is "a
    # list of objects" (schema.py `elem=(dict,)`), not a nested shape.
    files: list[dict[str, Any]]
    hot: bool
    status: str
    message: str
    added_at: str
    downloaded_at: str | None
    size_bytes: int | None
    hot_size_bytes: int | None
    publish_date: str | None
    remote_last_modified: str | None
    remote_sha: str | None
    remote_version_updated_at: str | None
    last_update_check: str | None
    update_available: bool | None
    error: str | None
    # Which job settled the current error ("download" / "make_hot" /
    # "delete"); None = no error, or a legacy/hand-edited record without
    # the tag. Lets the make-hot route re-allow make-hot after a
    # MAKE-HOT failure (a retry is safe — both sources re-validate the
    # cold copy themselves) while still refusing it after a DOWNLOAD
    # failure (Bugs MEDIUM-1's partial-download concern).
    error_op: str | None
    # Added by server._enrich for the UI (Ponytail N1), not persisted.
    busy: bool


# Note length cap for the request schemas' `note` field
# (server.AddModelRequest.note + server.SetNoteRequest.note — one
# constant, one contract for the same field; themed review, Ponytail
# N3: the 1024 literal was cross-referenced at both schema sites).
NOTE_MAX_LENGTH = 1024

# Statuses in which a record's files are being mutated; destructive or
# conflicting operations refuse to run while one of these is active (H5).
# ("pending" counts as busy for the 409 guard even though no job runs yet.)
BUSY_STATUSES = {"pending", "downloading", "updating", "making_hot", "deleting"}

# Bugs MEDIUM-1 (round 7): full status vocabulary — the ONLY values the
# app ever writes: BUSY_STATUSES + the terminal "done"/"error". Records
# carrying anything else in state.json (missing key, list/dict/int/
# None, unknown string — hand-edited file) are healed to "error" at
# load time by StateStore._load, through the `status` entry of
# hf_ui/schema.py FIELDS (Arch #4: the vocabulary is declared here, the
# heal rule is declared there and imports this constant).
KNOWN_STATUSES = BUSY_STATUSES | {"done", "error"}

# Statuses in which files are actively being written — check-all skips
# these (N4: derived from BUSY_STATUSES so the two lists cannot drift).
MUTATING_STATUSES = BUSY_STATUSES - {"pending"}


def record_id_for(source: str, *, repo_id: str | None = None,
                  civitai_model_id: int | None = None,
                  slug: str | None = None) -> str:
    """Single owner of record-ID derivation (Ponytail S3: the add and import
    routes used to each re-implement the `org/repo` -> `org--repo` and
    `civitai-{id}-{slug}` naming).

    R12-ArchM2 (round-12 review, Architecture M2, queued pass): moved
    out of server.py — pure record-identity logic with no transport
    dependency; records.py is the schema/identity module."""
    if source == "huggingface":
        return (repo_id or "").replace("/", "--")
    return f"civitai-{civitai_model_id or 'unknown'}-{slug or ''}"
