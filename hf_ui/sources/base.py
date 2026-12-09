"""ModelSource protocol + shared helpers."""
import os
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable

from .. import config
from ..records import ModelRecord

# R6-P4 (Security M-3) SHARED remote-lookup budget: caps the in-flight
# synchronous remote calls an unauthenticated request burst can pin
# (config.MAX_CONCURRENT_REMOTE_CALLS slots). The object lives here
# (not in server.py) because its two callers sit in different import
# hierarchies: server.py's routes (add-model resolve + the
# discovered-import route) and discovery.import_one() (the per-model
# import core). discovery.py cannot import server.py (server.py imports
# discovery for settle_imported), so the semaphore lives in this shared
# module; server.py and discovery.py acquire the object directly.
REMOTE_LOOKUP_SEM = threading.Semaphore(config.MAX_CONCURRENT_REMOTE_CALLS)


def _is_strictly_inside(path: str, base_dirs: tuple[str, ...]) -> bool:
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
    return _is_strictly_inside(path, (config.MODEL_ROOT, config.HOT_MODEL_ROOT))


class ModelSource(ABC):
    """A model source (huggingface / civitai.<domain>).

    Ponytail S3 (themed project-wide review): resolve / start_download /
    make_hot / unhot / start_delete / record_size are @abstractmethod —
    their old `raise NotImplementedError` default bodies were
    documented-unreachable (both concrete sources override all six) —
    while check_for_updates and hot_size keep reachable defaults for
    sources without remote-state / hot-storage semantics.

    Job-function contract (called from server.py job wrappers):
      - start_download(record): mutate `record` in place; set status="done"
        on success, raise on failure. The update job calls the same
        method (Ponytail D1: the start_update shim is gone — an update
        IS a re-download of the latest version).
      - make_hot(record) / unhot(record) / start_delete(record): same
        pattern.
    Update-check contract (Arch Major 1/3): check_for_updates(record) is
    called by update_checks.check_record from the server side; it mutates
    `record` in place (update_available / last_update_check / ...) and
    NEVER raises — remote failures settle update_available=None. The
    base default is a no-op for sources without remote state;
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

    @abstractmethod
    def resolve(self, name: str) -> dict:
        """Resolve a user-supplied name to record metadata.

        Returns a dict of record fields to merge into the record.
        Raises ValueError when unresolvable, or CandidatesError (Civitai)
        when the name is ambiguous.

        S1 (round 7): the dead local_dir/include params are gone — the
        add route puts them on the RECORD itself, not on resolve().
        """
        raise NotImplementedError

    @abstractmethod
    def start_download(self, record: ModelRecord,
                       on_progress: Callable[[str], None] | None = None) -> None:
        """Download the record's remote model into the cold root.

        Arch M3 (round-12 review, queued pass): `on_progress`, when
        given, is a callback the source calls with a progress message
        string while the download is in flight (e.g. Civitai's
        per-file 'downloading <name> (i/N)...'). The callback belongs
        to the JOB layer (workflows.job_download), which persists it
        under the job's canonical store key. The SOURCE layer never
        touches the state singleton — pre-R12 CivitaiSource wrote
        progress via state.store().update(record["id"], ...) directly,
        which reached into the global singleton from the source layer
        (Arch M1/M3) and keyed the write on record["id"] (the
        Bugs LOW-3 drift class)."""
        raise NotImplementedError

    def check_for_updates(self, record: ModelRecord) -> None:  # noqa: B027 deliberate no-op
        # Arch Major 1/3: no remote update semantics by default — sources
        # without remote state inherit this no-op; the HF and Civitai
        # sources override. Mutates `record` in place, never raises
        # (see the class docstring contract).
        pass

    @abstractmethod
    def make_hot(self, record: ModelRecord,
                 on_progress: Callable[[str], None] | None = None) -> None:
        # `on_progress` (same sink protocol as start_download): optional
        # phase/progress messages the JOB layer persists via
        # st.update(record_id, message=...). Sources never touch the
        # state singleton themselves (Arch M3).
        raise NotImplementedError

    @abstractmethod
    def unhot(self, record: ModelRecord) -> None:
        raise NotImplementedError

    @abstractmethod
    def start_delete(self, record: ModelRecord) -> None:
        raise NotImplementedError

    @abstractmethod
    def record_size(self, record: ModelRecord) -> int | None:
        # R12-SecL4: int | None — 'not yet measured' is a legitimate
        # result (see sizes.record_size's contract), not just an int.
        raise NotImplementedError

    def hot_size(self, record: ModelRecord) -> int | None:
        # Round-13 (Arch Medium-1): the hot-side size measurement lives
        # on the source — the stats-layer dispatch (sizes.hot_size) has
        # no `if src ==` branches; adding a provider means implementing
        # its hot_size(), not touching the stats layer. Sources without
        # hot-storage semantics report a measured zero (nothing ever
        # lands in the hot root for them); HF and Civitai override.
        # int | None contract matches record_size: None = unmeasurable
        # (never a persisted fake 0).
        return 0


class CandidatesError(Exception):
    """Civitai search returned multiple plausible models."""

    def __init__(self, candidates: list[dict]) -> None:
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
