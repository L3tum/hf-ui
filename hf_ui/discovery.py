"""On-disk discovery + import settlement.

R12-ArchM2 (round-12 review, Architecture M2, queued pass): this
logic lived in server.py — the transport/assembly module — although it
has no transport dependency: discover_untracked() reads config roots +
sizes TTL helpers, find_civitai_twin() reads records, and
settle_imported() writes state. Moving it out keeps server.py
route-only and makes each unit reachable without importing the app
assembly (which pulls FastAPI, the middleware stack, and the job
runner).

Round-13 (Arch H-3): the discover-path TTL caches moved here from
stats.py, next to their only caller (discover_untracked).

Arch #3 (themed review, Medium): this module used to import SEVEN
concrete HF/Civitai functions directly (plus reconcile.py importing
Civitai's model_dirname) — "add a provider by implementing
ModelSource" was false for anything touching disk layout. The
layout knowledge now sits behind the discovery-side hooks in
sources/base.py and this module scans the SOURCES registry; the
hf_* names that remain here are documented call-time shims (see the
block below the imports), and the only provider-specific code left
inline is _import_hf_local_dir (an HF local_dir serving-mode record,
a documented exception).
"""
import logging
import os

from . import config
from . import state as state_mod
from .local_dir import check_local_dir, find_artifact_overlap, find_local_dir_overlap
from .records import ModelRecord, record_id_for
from .sizes import TTL_MISS, discover_cache, record_size
from .sources import SOURCES, get_source
from .sources.base import (
    CIVITAI_BASES,
    REMOTE_LOOKUP_SEM,
    DiscoverMeasure,
    ImportRefusal,
    ImportServices,
)
from .state import StateStore
from .util import dir_size

log = logging.getLogger("hf_ui.discovery")


# ---------------------------------------------------------------------------
# Arch #3 compat shims (see the module docstring).
#
# These five module-level NAMES are NOT provider logic — they are
# compatibility dispatchers onto the registered HuggingFaceSource, kept
# ONLY because existing green pins outside this change set
# (tests/api/test_poll_perf.py, tests/api/test_import_all.py,
# tests/unit/test_round12_pins.py, tests/unit/test_dest_dirs.py)
# monkeypatch THESE names on THIS module, and every consumer
# (discover_head_commit / discover_repo_size / _import_hf_local_dir /
# the ImportServices bag) resolves them through module globals at CALL
# time — so replacing a shim replaces the provider hop exactly the way
# replacing the old concrete function did. When those pins move to
# hook-level patches, the shims retire together with the dispatcher
# methods on HuggingFaceSource. The answers themselves are HF layout
# knowledge and live in sources/huggingface.py.
# ---------------------------------------------------------------------------

def hf_head_commit(repo_id: str) -> str | None:
    """Shim -> HuggingFaceSource.local_head_commit."""
    return get_source("huggingface").local_head_commit(repo_id)


def hf_head_commit_dir(repo_dir: str) -> str | None:
    """Shim -> HuggingFaceSource.local_head_commit_at_dir."""
    return get_source("huggingface").local_head_commit_at_dir(repo_dir)


def hf_repo_cache_dir(home: str, repo_id: str) -> str:
    """Shim -> HuggingFaceSource.repo_cache_dir."""
    return get_source("huggingface").repo_cache_dir(home, repo_id)


def hf_repo_size(repo_dir: str, head_commit: str | None) -> int | None:
    """Shim -> HuggingFaceSource.repo_size_at."""
    return get_source("huggingface").repo_size_at(repo_dir, head_commit)


def remote_head_commit(repo_id: str, revision: str | None = None) -> str | None:
    """Shim -> HuggingFaceSource.remote_head."""
    return get_source("huggingface").remote_head(repo_id, revision)


def tracked_sets(records: dict[str, ModelRecord]) -> dict[str, set]:
    """The three tracked-set derivations (record ids, HF repo_ids,
    Civitai model dirs) every discover_untracked() call site feeds
    from the st.models(strip_files=True) view (themed review, Arch
    Minor-6: the ~4-line derivation was triplicated across
    server.list_models / the old import-all route / workflows.
    job_import_all).

    Takes the already-fetched view instead of the store so a caller
    that ALSO needs the records (list_models enriches them for the
    poll payload) fetches ONCE — st.models() deep-copies every
    record (server.list_models's Perf H1 note), and the old route's
    second fetch was exactly the cost the pre-check removal (themed
    review, Perf #2) was out to save."""
    return {
        "ids": {rec["id"] for rec in records.values() if rec.get("id")},
        "repo_ids": {rec["repo_id"] for rec in records.values()
                     if rec.get("repo_id")},
        "civitai_dirs": {rec["civitai_dir"] for rec in records.values()
                         if rec.get("civitai_dir")},
        # Destination-dir models (local_dir records): their dirs must not
        # resurface as importable 'unmanaged' candidates (a tracked model's
        # own files are managed, not untracked) — and their subtrees are
        # pruned from the scan entirely.
        "local_dirs": {rec["local_dir"] for rec in records.values()
                       if rec.get("local_dir")},
    }


def discover_untracked(tracked_repo_ids: set, tracked_civitai_dirs: set,
                       tracked_ids: frozenset = frozenset(),
                       tracked_local_dirs: frozenset = frozenset()) -> list[dict]:
    """Models present on disk but not tracked in state.

    (Was server._discover — R12-ArchM2 move, behavior unchanged except
    Perf M-2 below.)

    UI request (destination-dir discovery): a THIRD scan covers plain
    model dirs under $MODEL_ROOT — files materialized by
    snapshot_download(local_dir=...) or moved there by hand, which live
    in NO cache layout and were previously invisible to import. The
    repo id is not recoverable from loose files, so the row carries
    repo_id=None and the UI asks for 'org/repo' before importing
    (import_one's local_dir branch verifies the repo exists remotely).

    Arch #3: the per-provider loops are now ONE registry scan — every
    registered source whose discover_roots() is not None lists its own
    cold root, claims its own entries (owns_dir_entry), matches the
    tracked sets (is_tracked_dir) and builds its own row
    (discover_row). Sources sharing one cold root are deduped to the
    first registrant (both Civitai hosts; the Arch M9 host-default
    note lives with CivitaiSource.discover_row), and registry order
    (huggingface, civitai.com, civitai.red) preserves the row ORDER
    the old hardcoded loops produced. The destination-dir scan below
    stays inline: it is a $MODEL_ROOT-wide HF local_dir convention, a
    documented exception, not provider-owned layout.
    """
    tracked = {"ids": tracked_ids,
               "repo_ids": tracked_repo_ids,
               "civitai_dirs": tracked_civitai_dirs,
               "local_dirs": tracked_local_dirs}
    # The TTL-cached measurement bag rows are annotated with
    # (DiscoverMeasure, base.py): the caches + their patched seams
    # live HERE, the row shape lives with the provider.
    measure = DiscoverMeasure(head_commit=discover_head_commit,
                              repo_size=discover_repo_size,
                              dir_size=discover_dir_size)
    discovered: list[dict] = []
    scanned: set[tuple[str, str]] = set()
    for src in SOURCES.values():
        roots = src.discover_roots()
        if roots is None or roots in scanned:
            continue
        scanned.add(roots)
        cold_root, hot_root = roots
        # Perf M-2 (round-12 review) + round-13 H-2/Perf F-2: the
        # listing itself is TTL-cached (discover_listing) AND carries
        # per-entry is-dir flags for both roots in the cached tuples —
        # pre-round-13 every 5-15 s poll re-listed both cold roots AND
        # re-statted every entry live.
        for entry, is_dir, hot_dir in discover_listing(cold_root, hot_root):
            if not is_dir or not src.owns_dir_entry(entry):
                continue
            # Review Arch m8 / Security L-4 / R10-H1 (the ghost-loop
            # matching: "--"-lossy ids, case-variant twins): the
            # tracked-set rules moved WITH the layout to the provider
            # that owns it (HuggingFaceSource.is_tracked_dir).
            if src.is_tracked_dir(entry, tracked):
                continue
            discovered.append(src.discover_row(entry, cold_root=cold_root,
                                               hot=hot_dir, measure=measure))
    for dest in discover_destination_dirs_cached(set(tracked_local_dirs)):
        discovered.append({
            "source": "huggingface",
            "dest_dir": dest,
            # Not recoverable from loose files — the import UI asks for
            # 'org/repo'; import_one's local_dir branch verifies the repo
            # remotely (best-effort) before settling the record.
            "repo_id": None,
            "size_bytes": discover_dir_size(dest),
            "hot": False,
        })
    return discovered


# Destination-dir discovery (UI request: import must see loose model
# dirs under $MODEL_ROOT). A candidate is a directory that DIRECTLY
# contains at least one file with a model-ish extension — destination
# dirs from snapshot_download(local_dir=...) mirror the repo's file
# layout, so weights/config files sit at the top or one level down, and
# requiring one keeps random non-model folders out of the import panel.
_MODEL_FILE_EXTS = (".safetensors", ".gguf", ".bin", ".pt", ".pth",
                    ".ckpt", ".onnx")
# Depth cap below $MODEL_ROOT: a destination dir is a top-level-ish
# location the user chose; scanning arbitrarily deep would walk the
# whole library (NFS/SMB) for marginal candidates.
_DEST_SCAN_MAX_DEPTH = 4


def discover_destination_dirs(tracked_local_dirs: set) -> list[str]:
    """Untracked destination-dir style model dirs under $MODEL_ROOT.

    Sorted, deterministic. Rules:
    - a directory DIRECTLY containing a model-ish file is a candidate;
    - its subtree belongs to it (reported once, never re-reported);
    - reserved paths (civitai root, .hf-ui state dir, HF caches) are
      pruned — the cache/civitai scans own those;
    - a tracked record's local_dir and its subtree are pruned — a
      tracked model's files are managed, not unmanaged;
    - hidden dirs are skipped, symlinks never descend (os.walk default)
      and a realpath escape from $MODEL_ROOT is refused (same paranoia
      class as is_safe_model_path); deeper than _DEST_SCAN_MAX_DEPTH is
      not descended.
    """
    root = config.MODEL_ROOT
    if not os.path.isdir(root):
        return []
    root_real = os.path.realpath(root)
    # Security-LOW-2 class (themed review, round 3): a hand-edited
    # state.json can carry a non-string or NUL-byte local_dir until the
    # next load-heal; every consumer treats such a value as poison —
    # realpath() on a NUL string raises ValueError, on a non-string
    # TypeError -> 500 on GET /api/models. Guarded like
    # local_dir.hot_local_dir_for's (the sibling-consumer convention).
    tracked_real = {os.path.realpath(p) for p in tracked_local_dirs
                    if isinstance(p, str) and p and "\x00" not in p}
    found: list[str] = []
    claimed: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        depth = 0 if dirpath == root else dirpath[len(root):].count(os.sep) + 1
        keep = []
        for name in dirnames:
            if name.startswith("."):
                continue
            child = os.path.join(dirpath, name)
            real = os.path.realpath(child)
            if not real.startswith(root_real + os.sep):
                continue                       # symlink escape from the root
            if config.is_reserved_model_path(child):
                continue                       # civitai / .hf-ui / HF caches
            if any(real == t or real.startswith(t + os.sep)
                   for t in tracked_real):
                continue                       # a tracked model's own dir
            if any(real == c or real.startswith(c + os.sep) for c in claimed):
                continue                       # inside an already-reported dir
            if depth >= _DEST_SCAN_MAX_DEPTH:
                continue                       # depth cap
            keep.append(name)
        dirnames[:] = keep
        if dirpath == root:
            continue                           # $MODEL_ROOT itself is not a model
        if any(f.lower().endswith(_MODEL_FILE_EXTS) for f in filenames):
            found.append(dirpath)
            claimed.append(os.path.realpath(dirpath))
            dirnames[:] = []                   # the subtree belongs to it
    return sorted(found)


def discover_destination_dirs_cached(tracked_local_dirs: set) -> list[str]:
    """TTL-cached discover_destination_dirs.

    The recursive $MODEL_ROOT walk is the most expensive discovery scan
    (it can cross NFS/SMB), so it rides the SAME TTL cache family as the
    root listings — and the same invalidation: invalidate_discover_listing()
    drops this key too, so an import/delete refreshes the panel (and the
    assign-dropdown source) immediately instead of up to one TTL later."""
    key = ("discover-dest-dirs",)
    cached = discover_cache.get(key)
    if cached is not TTL_MISS:
        return cached
    v = discover_destination_dirs(tracked_local_dirs)
    discover_cache.set(key, v, DISCOVER_LIST_TTL_SECONDS)
    return v


def find_civitai_twin(models: dict, civitai_model_id: int) -> dict | None:
    """R6-B5 record-id dedup scan (was inlined in server.add_model —
    R12-ArchM2 move): the first record with a Civitai source and the
    SAME civitai_model_id, or None.

    Record-id dedup is slug-based, so a remote rename (same
    civitai_model_id, new name/slug) would slip past st.get(mid) and
    download the same model twice under a second id. The scan reads
    no `files`, so callers pass the st.models(strip_files=True) view
    (R12-D1: the same cheap view list_models pays on every poll).

    R11-BugsI1: "same source" is "ANY Civitai host" (CIVITAI_BASES,
    the registry in sources/base.py) instead of the exact request
    source — the same civitai_model_id added via civitai.red while
    already tracked under civitai.com (and vice versa) is the SAME
    remote model and must be a 409, not a second download under a
    second record id. (HF records are never in CIVITAI_BASES, so the
    scan's behavior for them is unchanged.)"""
    for rec in models.values():
        if (rec.get("source") in CIVITAI_BASES
                and rec.get("civitai_model_id") == civitai_model_id):
            return rec
    return None


def settle_imported(st: StateStore, rec: ModelRecord, log_label: str) -> dict:
    """Tail of import_discovered's HF + Civitai branches (nit: the
    size-set + upsert + log + return block was duplicated verbatim).
    `log_label` renders as "imported discovered <log_label>" — the
    per-branch wording ("HF model: org/repo" / "Civitai model dir: 42-x")
    stays byte-identical to the old branch-local log calls.

    (Was server._settle_imported — R12-ArchM2 move.)

    Invalidate the listing cache on import too: the dir just became
    tracked, and a stale 30 s listing would keep offering it as
    importable (a 409 on click)."""
    rec["size_bytes"] = record_size(rec)
    st.upsert(rec)
    invalidate_discover_listing()
    log.info("imported discovered %s", log_label)
    return st.get(rec["id"])


def invalidate_discover_listing() -> None:
    """Drop the TTL-cached root listings (the "discover-listing" keys
    and the "discover-dest-dirs" key) so the NEXT poll re-lists the
    roots live.

    Without this, a just-deleted model kept showing up in the UI's
    'unmanaged on disk' panel for up to DISCOVER_LIST_TTL_SECONDS (30 s)
    after a successful delete — indistinguishable from 'delete didn't
    remove everything'. Called by the delete job and the import tail.

    Arch #6 (themed review): this is the call site that breached the
    module boundary — it walked sizes' cache dict under sizes' lock and
    popped the keys by hand, so the invalidation depended on another
    module's private storage shape (the reason the caches could not be
    consolidated while it stood). It now asks the shared cache to drop
    its own key groups through the public
    ttlcache.TtlCache.invalidate_prefix: same keys, same moment, no
    cross-module mutation."""
    discover_cache.invalidate_prefix(("discover-listing",))
    discover_cache.invalidate_prefix(("discover-dest-dirs",))


# ---------------------------------------------------------------------------
# Per-model import core (round-15 F-6: import-all)
# ---------------------------------------------------------------------------

def _refuse(reason: str, status_code: int) -> tuple[None, ImportRefusal]:
    """import_one()'s refusal shape: (None, ImportRefusal)."""
    return None, ImportRefusal(reason, status_code)


def _import_hf_local_dir(st: StateStore, repo_id: str,
                         local_dir: str) -> tuple[dict | None,
                                                  ImportRefusal | None]:
    """import_one's destination-dir branch: track loose model files under
    $MODEL_ROOT as an HF local_dir record (UI request — these were
    invisible to import before).

    Validation mirrors the add route's local_dir rules (relative paths
    resolve against $MODEL_ROOT; containment + reserved-path refusal —
    the same hand-edited-request paranoia) plus an existence check: the
    dir IS the evidence the model exists on disk (the cache-mode
    branch's Arch m10 cache-dir check does not apply — these files were
    never in a cache layout). An empty dir is refused: 'import' means
    'track these files', and a seeded make-hot/update would find
    nothing.

    F4-for-HF: a best-effort remote sha capture (under the shared
    REMOTE_LOOKUP_SEM, same 429 semantics as the Civitai branch) gives
    the record its update-check baseline AND the sha make-hot's
    local_dir seeding needs. A fetch failure keeps the (unresolved)
    record — it settles on its first successful update check
    (check_for_updates adopts the remote head as the baseline)."""
    local_dir = (local_dir or "").strip() or None
    if local_dir is None:
        # Import-branch-specific semantics (kept HERE, not in the policy
        # function — H1): local_dir=None is routed to the cache-mode
        # branch by import_one's dispatch, so this guard is reachable
        # via blank-string input only.
        return _refuse("local_dir is required to import a destination dir",
                       400)
    # H1 (themed project-wide review): the policy check is ONE function
    # now (normalize + containment + reserved + existence + non-empty,
    # the same hand-edited-request paranoia as the add route); this
    # branch renders the verdict with its own wording.
    verdict = check_local_dir(local_dir, require_existing=True,
                              require_nonempty=True)
    local_dir = verdict.path
    if not verdict.ok:
        if verdict.kind == "containment":
            return _refuse("local_dir must resolve to a path under "
                           "$MODEL_ROOT or $HOT_MODEL_ROOT", 400)
        if verdict.kind == "reserved":
            return _refuse("local_dir must not be under hf-ui's own "
                           "state/civitai/cache sub-paths", 400)
        if verdict.kind == "reserved_ancestor":
            # Arch Minor 6 (themed review, round 3): the
            # contains-direction arm (distinct from the
            # under-direction "reserved" arm above).
            return _refuse("local_dir must not contain hf-ui's own "
                           "state/civitai/cache sub-paths", 400)
        if verdict.kind == "invalid":
            # Security LOW-1 (themed review, round 4): NUL bytes in
            # the client value — "not a valid path", not the
            # missing/empty wording.
            return _refuse("local_dir is not a valid path", 400)
        if verdict.kind == "missing":
            return _refuse(f"destination dir not found: {local_dir}", 400)
        return _refuse(f"destination dir is empty: {local_dir}", 400)
    mid = record_id_for("huggingface", repo_id=repo_id)
    if st.get(mid):
        return _refuse(f"model already tracked: {mid}", 409)
    # F-1 (themed review, round 4): containment-aware single-owner
    # scan (find_local_dir_overlap) — two records with NESTED
    # local_dirs would be mutually destructive on delete/update, so
    # import is refused, not just equality (the pre-round-4 scan was
    # find_local_dir_owner; equality is the special case).
    owner = find_local_dir_overlap(st, local_dir)
    if owner is not None:
        return _refuse(f"destination dir overlaps the local_dir of "
                       f"record {owner}", 409)
    # H2 (themed review, round 5): the entry scan was
    # local_dir->local_dir only — a candidate claiming ANOTHER
    # record's derived hot artifact passed entry and merged into
    # the incumbent's serving dir at download time.
    art_owner = find_artifact_overlap(st, local_dir)
    if art_owner is not None:
        return _refuse(f"destination dir overlaps the hot artifact of "
                       f"record {art_owner}", 409)
    rec = state_mod.new_record(
        id=mid, source="huggingface", name=repo_id, repo_id=repo_id,
        local_dir=local_dir, status="done",
        message="imported (pre-existing model)")
    if not REMOTE_LOOKUP_SEM.acquire(blocking=False):
        # The upsert happens AFTER this block, so a budget-exhausted
        # answer has no side effects (same as the Civitai branch).
        return _refuse("too many concurrent imports in flight; "
                       "retry shortly", 429)
    try:
        sha = remote_head_commit(repo_id)
        if sha:
            rec["remote_sha"] = sha
        else:
            log.warning("%s: remote sha fetch failed at import; record "
                        "settles on the first update check", local_dir)
    finally:
        REMOTE_LOOKUP_SEM.release()
    return settle_imported(st, rec, f"HF destination dir: {local_dir}"), None


def import_one(st: StateStore, source: str, *, repo_id: str | None = None,
               model_dir: str | None = None,
               local_dir: str | None = None) -> tuple[dict | None,
                                                       ImportRefusal | None]:
    """Import (track) ONE unmanaged on-disk model without downloading;
    never raises for an expected precondition.

    The per-model logic POST /api/discovered/import used to carry
    inline, extracted so the import-all background job
    (workflows.job_import_all) reuses it verbatim (F-6: multi-model
    operations run as tracked background jobs, not synchronously on
    the request path).

    Returns ``(record, None)`` on success — the same persisted record
    ``settle_imported()`` returns — or ``(None, refusal)`` where
    refusal is an ``ImportRefusal``: ``refusal.reason`` is the
    byte-identical error text the old inline route used to return and
    ``refusal.status_code`` the status code that text maps to (the
    old route-side reason-prefix -> status recovery is gone — see
    ImportRefusal).

    Civitai best-effort fetch (F4): for a Civitai dir the PROVIDER's
    import_discovered() makes the same best-effort remote metadata
    fetch the route used to make, so
    the imported record settles AT IMPORT TIME: recording the
    ``civitai_version_id`` + ``files`` list now keeps the first update
    check a true comparison — a record without them settles only on its
    first successful update check (Bugs HIGH-2:
    CivitaiSource.check_for_updates adopts the latest version as its
    baseline), and without a recorded ``files`` list its first check
    flags a false "new version" until that check records the baseline.
    The fetch runs under the shared REMOTE_LOOKUP_SEM non-blocking
    acquire — budget exhausted ->
    ``(None, ImportRefusal("too many concurrent imports in flight; "
    "retry shortly", 429))``
    with no record written (the upsert happens after this block, so a
    budget-exhausted answer has no side effects). A fetch failure keeps
    the (unresolved) record; it settles on the first successful update
    check instead.

    Arch #3: the branch bodies moved into the providers'
    import_discovered() (the registry dispatch below). What stays HERE
    is the state side of the contract (the ImportServices wiring, the
    new_record + settle tail) and one documented exception: the
    huggingface repo_id format/lowercase dispatch and its
    destination-dir (local_dir) variant — a local_dir record is HF
    serving-mode SCHEMA, not a directory-layout claim, and its
    validation (_import_hf_local_dir: containment, overlap scans,
    remote sha capture) is transport-free state work that belongs in
    this module next to settle_imported().
    """
    try:
        src = get_source(source)
    except ValueError:
        return _refuse(f"cannot import source: {source}", 400)
    if source == "huggingface":
        if not repo_id or "/" not in repo_id:
            return _refuse("repo_id 'org/repo' required", 400)
        # R6-B5: HF repo ids are case-insensitive — canonicalize after
        # the format check so a client cannot fabricate a case-variant
        # twin of a tracked repo (record id + cache dir are
        # case-sensitive).
        repo_id = repo_id.lower()
        # Destination-dir import (UI request): loose files under
        # $MODEL_ROOT claimed as an HF record. The cache-mode hook
        # below does not apply — these files were never in a cache
        # layout; the destination dir itself is the evidence the model
        # exists on disk.
        if local_dir is not None:
            return _import_hf_local_dir(st, repo_id, local_dir)
    # R8-ArchM1 (registry-derived, same rationale as add_model) +
    # Arch #3: the layout-specific import body (HF cache-dir discovery
    # + refs head, Civitai dir containment + F4 fetch + 429) runs in
    # the provider object. The services bag hands it the caller-side
    # answers WITHOUT a state-singleton import (Arch M3): get_record
    # answers "already tracked?", head_commit_at_dir reads a refs head
    # through THIS module's hf_head_commit_dir name (the green pins'
    # monkeypatch point — bound at call time, ImportServices
    # docstring). The settle (size + upsert + invalidation + log) is
    # the shared tail every import takes.
    services = ImportServices(get_record=st.get,
                              head_commit_at_dir=hf_head_commit_dir)
    fields, log_label, refusal = src.import_discovered(
        source=source, repo_id=repo_id, model_dir=model_dir,
        services=services)
    if refusal is not None:
        return None, refusal
    rec = state_mod.new_record(**fields)
    return settle_imported(st, rec, log_label), None


# ---------------------------------------------------------------------------
# Discover-path TTL caches (round-13 H-3: moved here from stats.py,
# next to their only caller — discover_untracked() above). They ride
# the shared ttlcache.TtlCache instance that sizes.discover_cache names
# — the SAME cache as the poll-path size caches — because both cache
# families are measurement answers the 5-15 s UI poll re-derives; keys
# are namespaced per-function. Arch #6 (themed review) removed the
# hand-rolled half of that arrangement: this module calls the cache's
# own get / set / invalidate_prefix and never touches a dict or a lock
# of its own. The TTL durations below are unchanged.
# ---------------------------------------------------------------------------

DISCOVER_TTL_SECONDS = 300  # 5 min is plenty for "what is on disk" answers


def discover_repo_size(home: str, repo_id: str, head_commit: str | None) -> int | None:
    """TTL-cached hf_repo_size for the poll hot path.

    R12-SecL4: int | None — hf_repo_size() can return None
    (unmeasurable head; see its docstring).

    H-1 (round-12 pass re-review) + round-13 H-2: that None caches
    directly under its own key now (the shared cache's MISS sentinel
    distinguishes "no entry" from "the answer is None") — pre-round-12
    the cached None read as "no entry", so the walk was recomputed AND
    the 'not a git sha' warning re-logged on every poll; round-13
    retired the _SIZE_UNMEASURABLE sentinel that had worked around it.

    Round-13 H-2: the home + repo_id pair resolves to the lowercased
    on-disk cache dir via hf_repo_cache_dir() (kept for the cache-key
    + call-site API) — hf_repo_size() now receives the resolved dir,
    the same layout both call sites used all along."""
    key = ("hf", home, repo_id, head_commit)
    cached = discover_cache.get(key)
    if cached is not TTL_MISS:
        return cached
    v = hf_repo_size(hf_repo_cache_dir(home, repo_id), head_commit)
    discover_cache.set(key, v, DISCOVER_TTL_SECONDS)
    return v


def discover_dir_size(path: str) -> int:
    """TTL-cached dir size for the poll hot path."""
    key = ("dir", path)
    cached = discover_cache.get(key)
    if cached is not TTL_MISS:
        return cached
    v = dir_size(path)
    discover_cache.set(key, v, DISCOVER_TTL_SECONDS)
    return v


# Perf M-2 (round-12 review): the RAW directory listings behind
# discover_untracked() were the last uncached per-poll FS access —
# every 5-15 s UI poll re-listed both cold roots (two full
# readdir sweeps on NFS/SMB $MODEL_ROOT). The listing decides WHICH
# untracked models the UI sees at all, so it gets the short end of the
# discover-TTL family (the report's 30-60 s window) — the per-entry
# size/head answers that annotate each listing entry stay on
# DISCOVER_TTL_SECONDS (300 s), computed fresh on first sight.
DISCOVER_LIST_TTL_SECONDS = 30


def discover_listing(cold_root: str, hot_root: str) -> list[tuple[str, bool, bool]]:
    """TTL-cached sorted(os.listdir(cold_root)) for the discover path
    (Perf M-2), annotated with per-entry is-dir flags for BOTH roots.

    Empty list when `cold_root` is not a directory (callers no longer
    need their own isdir guard). Returns a defensive copy — the cached
    value is shared across polls (the tuples are immutable, but the
    outer list is the one aliasing-capable shape, see
    sizes.discover_cache).

    Degradation policy (Tests #7 observation, fixed this round): a
    cold_root that IS a directory but raises OSError on os.listdir
    (unreadable) answers the SAME empty listing — refused, not crashed,
    the policy its sibling enumerator
    sources.huggingface.hf_repo_dirs_on_disk has held since R10-H1
    ("[] when the hub dir is missing or os.listdir raises OSError").
    Pre-fix the listdir below was unguarded while every consumer of
    this listing is the 5-15 s poll path: one unreadable hub root made
    GET /api/models answer 500 instead of the discovered section simply
    coming up empty (pinned by tests/unit/test_refused_not_crashed.
    test_unreadable_cold_hub_root_degrades_to_empty_listing). Like the
    missing-root answer, the degraded [] rides the TTL — a root that
    becomes readable again heals within DISCOVER_LIST_TTL_SECONDS.

    Round-13 (Perf F-2): pre-round-13 this returned bare names and
    discover_untracked() re-ran a live os.path.isdir() stat per
    untracked entry on EVERY 5-15 s poll — the last uncached per-poll
    FS access of the class this codebase has been eliminating (see
    stats.py's round-12 Perf M-2 note). The flags now ride in the
    cached tuples under DISCOVER_LIST_TTL_SECONDS (a stale flag only
    ever delays a discovered model's hot-badge by the window — the
    same staleness the listing itself already has)."""
    key = ("discover-listing", cold_root)
    cached = discover_cache.get(key)
    if cached is not TTL_MISS:
        return list(cached)
    entries: list[tuple[str, bool, bool]] = []
    if os.path.isdir(cold_root):
        try:
            names = sorted(os.listdir(cold_root))
        except OSError:
            # The degradation policy from the docstring: an unreadable
            # root answers like the missing one (pre-fix this raised
            # through discover_untracked into the route — a 500).
            names = []
        for name in names:
            entries.append((name,
                            os.path.isdir(os.path.join(cold_root, name)),
                            os.path.isdir(os.path.join(hot_root, name))))
    discover_cache.set(key, entries, DISCOVER_LIST_TTL_SECONDS)
    return entries


# R8-L2: short TTL for the miss-cache entry in discover_head_commit()
# below. Pre-R8-L2 a None from hf_head_commit was NEVER cached, so a
# repo with unresolvable refs paid O(snapshot-count) syscalls on EVERY
# 5-15 s poll; pinning None for the full DISCOVER_TTL_SECONDS would
# delay seeing a head that appears between polls (a download finishing)
# too long, so failures get their own short TTL.
HEAD_MISS_TTL_SECONDS = 60


def discover_head_commit(repo_id: str) -> str | None:
    """TTL-cached hf_head_commit for the poll hot path (R6-P1).

    Non-None values are cached for DISCOVER_TTL_SECONDS. R8-L2: a
    missing refs head (hf_head_commit -> None) is now cached too, but
    only for the short HEAD_MISS_TTL_SECONDS window — pre-fix None was
    never cached, so a repo with unresolvable refs paid O(snapshot-
    count) syscalls on EVERY 5-15 s poll; caching None for the full
    300 s would delay seeing a head that appears between polls (a
    download finishing).

    Round-13 (H-2): the miss answer is a cached None itself now — the
    answer selects its own short TTL (pre-round-13 the _HEAD_MISS
    sentinel played that role because the hand-rolled lookup could not
    return a raw None without it reading as "no entry"). Arch #6
    (themed review) moved that choice from the READ to the WRITE, where
    the answer is already in hand: the window is declared when the entry
    is stored instead of re-derived from the stored value on every read.
    Same window for the same answer."""
    key = ("hf-head", repo_id)
    cached = discover_cache.get(key)
    if cached is not TTL_MISS:
        return cached
    v = hf_head_commit(repo_id)
    discover_cache.set(key, v,
                       HEAD_MISS_TTL_SECONDS if v is None
                       else DISCOVER_TTL_SECONDS)
    return v
