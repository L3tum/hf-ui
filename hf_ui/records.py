"""Record schema + status vocabulary for the model state file."""
from typing import TypedDict


# Arch Major 4: single typed owner of the record schema — state.new_record()
# fills these fields with their defaults; server._enrich adds `busy` for
# the UI (not persisted). TypedDict: zero runtime cost.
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
    files: list[dict]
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
    # Added by server._enrich for the UI (Ponytail N1), not persisted.
    busy: bool


# Statuses in which a record's files are being mutated; destructive or
# conflicting operations refuse to run while one of these is active (H5).
# ("pending" counts as busy for the 409 guard even though no job runs yet.)
BUSY_STATUSES = {"pending", "downloading", "updating", "making_hot", "deleting"}

# Bugs MEDIUM-1 (round 7): full status vocabulary — the ONLY values the
# app ever writes: BUSY_STATUSES + the terminal "done"/"error". Records
# carrying anything else in state.json (missing key, list/dict/int/
# None, unknown string — hand-edited file) are healed to "error" at
# load time by StateStore._load.
KNOWN_STATUSES = BUSY_STATUSES | {"done", "error"}

# Statuses in which files are actively being written — check-all skips
# these (N4: derived from BUSY_STATUSES so the two lists cannot drift).
MUTATING_STATUSES = BUSY_STATUSES - {"pending"}
