"""ModelSource protocol + shared helpers."""
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from .. import config
from ..paths import is_safe_model_path  # noqa: F401 — re-export, see below
from ..records import ModelRecord

# Arch #5 (themed review, Medium): the containment primitives MOVED to
# hf_ui/paths.py (the leaf that broke the local_dir <-> sources/* import
# cycle). The import above is a RE-EXPORT, not a second home: exactly ONE
# definition exists (paths.is_safe_model_path) and this name binds the
# SAME object (identity-pinned in tests/unit/test_paths_leaf.py). It
# stays only because existing green pins outside this change set
# (tests/unit/test_unit.py:388, tests/api/test_security.py:82) import
# the name from hf_ui.sources.base; new call sites import from
# hf_ui.paths.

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
    a field the job-delta comparison reads, so cannot clobber concurrent
    writes. (`now_iso()` lives in util.py — a clock utility, not a
    persistence concern.)

    Discovery contract (Arch #3, themed review, Medium): a source with a
    DIRECTORY LAYOUT under $MODEL_ROOT — dirs the poll lists as
    "unmanaged models" and that import_one() can adopt without a
    download — declares it HERE instead of discovery.py/reconcile.py
    importing its internals: discover_roots / owns_dir_entry /
    is_tracked_dir / discover_row / import_discovered / 
    sweep_stale_temp_files below. Every default answers like a source
    with NO on-disk layout (no roots, claims nothing, refuses to import,
    sweeps nothing), the same pattern as check_for_updates/hot_size — a
    provider without disk semantics implements none of them, and
    discovery.py + reconcile.py iterate the REGISTRY
    (sources.SOURCES) through these hooks, so a third provider lands by
    implementing ModelSource alone (the advertised story Arch #3 said
    was false: discovery used to import seven concrete HF/Civitai
    functions and reconcile imported Civitai's model_dirname). The
    hooks receive their inputs (tracked sets, TTL-cached measure callables,
    the caller's record lookup) as data — per Arch M3 a source still
    never touches the state singleton itself.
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

    # ------------------------------------------------------------------
    # Discovery contract (Arch #3) — see the class docstring.
    # ------------------------------------------------------------------

    def discover_roots(self) -> tuple[str, str] | None:
        """`(cold_root, hot_root)` scanned for this provider's untracked
        model dirs, or None (default: no on-disk layout, nothing to
        list). Read at CALL time (tests and operators move the roots
        via config; never cache the tuple at construction).

        Registry order decides who OWNS a root: discover_untracked
        scans each distinct cold_root ONCE, for the first registered
        source that declares it (both Civitai hosts share one root and
        are deduped that way — the host identity a discovered row
        carries is the first host's, the Arch M9 disk-can't-tell rule)."""
        return None

    def owns_dir_entry(self, name: str) -> bool:
        """True when the bare entry `name` inside discover_roots()[0] is
        one of this provider's model dirs. Default False: a source that
        does claim roots must implement this (the default would list
        nothing). HF matches its 'models--' prefix, Civitai claims
        every directory (its dirs carry no reserved prefix)."""
        return False

    def is_tracked_dir(self, name: str, tracked: dict) -> bool:
        """True when discovered entry `name` is already tracked and must
        not be offered again. `tracked` is the discovery.tracked_sets
        derivation of the current records ({"ids", "repo_ids",
        "civitai_dirs", "local_dirs"}) — each provider matches its
        entries against the view that identifies ITS on-disk dirs
        (Civitai: civitai_dirs; HF: ids/repo_ids, lowercase-insensitive).
        Default False: a provider that claims roots implements this —
        getting it wrong is the ghost-loop class (a tracked dir offered
        every poll, 409 on click)."""
        return False

    def discover_row(self, name: str, *, cold_root: str, hot: bool,
                     measure: "DiscoverMeasure") -> dict:
        """The discovered-panel row dict for entry `name` (its "source" /
        "cache_dir" / size keys are the provider's — the UI reads them
        verbatim). Only called when owns_dir_entry passed and
        is_tracked_dir declined; NO base default (a provider that
        claims roots must build its own row). `measure` is the
        TTL-cached measurement bag; `hot` is the cached is-in-hot-root
        flag (it rides the cached listing tuple, Perf F-2)."""
        raise NotImplementedError(
            f"{type(self).__name__} claims discover_roots() but does not "
            f"build discovery rows")

    def import_discovered(self, *, source: str, repo_id: str | None,
                          model_dir: str | None,
                          services: "ImportServices",
                          ) -> tuple[dict | None, str | None,
                                     "ImportRefusal | None"]:
        """Adopt ONE untracked on-disk model THIS provider owns, with no
        download. Called by discovery.import_one() after its registry
        lookup; `source` is the registry key the caller used (record
        identity is keyed on it), `repo_id`/`model_dir` the caller's
        arguments verbatim.

        Returns, in import_one's exact order of checks:
        - ``(fields, log_label, None)`` — record fields (INCLUDING the
          derived "id") for discovery to pass to state.new_record and
          settle_imported (the settle — size + upsert + cache
          invalidation + log — stays in discovery, which owns state);
        - ``(None, None, refusal)`` — an expected precondition failure;
          construct the ImportRefusal HERE so the HTTP code rides with
          its own reason (Arch Medium-4: codes are never recovered from
          message text).
        Remote best-effort enrichment (Civitai's F4 fetch under
        REMOTE_LOOKUP_SEM) belongs to the provider — so does the 429
        refusal when the shared budget is saturated. Default: refuse
        like an unimportable source (a provider with no adoptable disk
        layout)."""
        return None, None, ImportRefusal(f"cannot import source: {source}",
                                         400)

    def sweep_stale_temp_files(self, records: dict[str, ModelRecord]) -> None:  # noqa: B027 deliberate no-op
        # Reconcile-side hook (Arch #3): remove this provider's temp
        # leftovers from interrupted downloads in ITS cold root at
        # startup (reconcile._clean_stale_part_files delegates here per
        # registered source). The temp-file NAMING CONVENTION is the
        # provider's own (.part + .part.meta is Civitai's; HF's cache
        # writes leave no swept pattern); `records` is the caller's
        # st.models() view so a provider can protect completed files
        # legitimately named like a temp file (R11-BugsL2) WITHOUT the
        # source touching the state singleton (Arch M3). Default no-op
        # for providers without interrupted-download residue.
        pass


@dataclass(frozen=True, slots=True)
class ImportRefusal:
    """An expected import precondition failure: the human-readable
    reason (byte-identical to the old route error text) + the HTTP
    status code the route maps it to.

    Themed review, Arch Medium-4 ("the most fragile seam"): the route
    used to recover 409-vs-429-vs-400 from reason-string PREFIXES
    (server._import_reason_status()) — the wording WAS load-bearing
    control flow. The code now rides with the reason AT THE SOURCE,
    so renaming a message can never change a status code (and the
    import-all job classifies its skipped/failed counters on the
    code, not the text).

    Themed review (Ponytail S-1): frozen slots dataclass — the hand-rolled
    __slots__ + __init__ it used to carry is exactly what
    @dataclass(frozen=True, slots=True) generates for free, and field
    access (refusal.reason / refusal.status_code) stays byte-identical
    for the consumers in server.py / workflows.py / tests.

    Arch #3: the class MOVED here from discovery.py with the import
    refusals — import_discovered() implementations construct it, and
    the source layer cannot import discovery (discovery imports the
    registry). discovery.py re-exports this SAME object, so
    `discovery.ImportRefusal is sources.base.ImportRefusal` (pinned in
    tests/unit/test_provider_abc_contract.py) and every existing
    consumer keeps working."""

    reason: str
    status_code: int


@dataclass(frozen=True, slots=True)
class ImportServices:
    """The caller-provided services discovery.import_one() hands an
    import_discovered() implementation (Arch #3).

    Arch M3 discipline: the provider gets CALLS, not the store —
    get_record answers "already tracked?" for a derived record id and
    head_commit_at_dir reads a refs head from an on-disk repo dir; the
    settle (size + upsert + cache invalidation + log) stays in
    discovery. head_commit_at_dir is bound to discovery's module-level
    hf_head_commit_dir NAME at call time — that name is the existing
    green pins' monkeypatch point (tests/api/test_import_all.py
    patches it to prove a cache import reads refs exactly once), so
    the provider MUST call it through the bag, never import the
    concrete helper itself."""

    get_record: Callable[[str], "ModelRecord | None"]
    head_commit_at_dir: Callable[[str], "str | None"]


@dataclass(frozen=True, slots=True)
class DiscoverMeasure:
    """The TTL-cached measurement callables discover_untracked() hands
    each discover_row() (Arch #3): the row builder asks for answers, it
    does not import measurement internals. head_commit / repo_size are
    the HF-cache-layout family (refs-head read + per-head repo size;
    providers without that layout simply do not call them), dir_size is
    generic. They ride discover_*'s TTL caches exactly as the
    pre-Arch-#3 inline loop did — the poll-performance pins
    (tests/api/test_poll_perf.py) count syscalls THROUGH these callables."""

    head_commit: Callable[[str], "str | None"]
    repo_size: Callable[[str, str, "str | None"], "int | None"]
    dir_size: Callable[[str], int]


class CandidatesError(Exception):
    """Civitai search returned multiple plausible models."""

    def __init__(self, candidates: list[dict]) -> None:
        self.candidates = candidates
        super().__init__(f"{len(candidates)} candidate models")


class RemoteLookupError(Exception):
    """Remote lookup (search/model fetch) failed — network or upstream
    HTTP error (Arch Minor 3 / Tests M5).

    Taxonomy (b) — UPSTREAM: the client did nothing wrong and a retry
    may succeed, so the route layer answers 502 with the scrubbed
    reason, NOT 400 (Arch #7 completion; the 400 this docstring used to
    promise made a Civitai outage indistinguishable from a typo in the
    model name — see hf_ui/add_model.py's resolve arms and
    tests/api/test_error_taxonomy.py)."""


class MalformedUpstreamError(RemoteLookupError, ValueError):
    """Arch #7 completion (themed review): the upstream answered, but
    its PAYLOAD is unusable — a non-object JSON body, an `items` list of
    non-objects, or a model object without the `id` we key on.

    Cause class (b), not (a): this is Civitai's data, the client cannot
    fix it by re-typing, and the add route maps it to 502 like any other
    upstream failure. It deliberately subclasses ValueError AS WELL, so
    every existing source-level contract that says "a bad payload is a
    ValueError, never a crash" (tests/unit/test_round5_pins.py,
    tests/unit/test_civitai_pipeline.py) keeps holding verbatim — and
    because add_model.py catches RemoteLookupError BEFORE ValueError,
    the more specific class wins at the route."""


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
