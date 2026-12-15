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
"""
import logging
import os
import re
import time
from dataclasses import dataclass

from . import config
from . import state as state_mod
from .local_dir import check_local_dir, find_artifact_overlap, find_local_dir_overlap
from .records import ModelRecord, record_id_for
from .sizes import (
    TTL_MISS,
    discover_cache,
    discover_cache_lock,
    record_size,
    ttl_lookup,
    ttl_store,
)
from .sources import get_source
from .sources.base import CIVITAI_BASES, REMOTE_LOOKUP_SEM, slugify
from .sources.civitai import version_files_as_records, version_meta_stamps
from .sources.huggingface import (
    hf_head_commit,
    hf_head_commit_dir,
    hf_repo_cache_dir,
    hf_repo_dir_on_disk,
    hf_repo_size,
    remote_head_commit,
)
from .state import StateStore
from .util import dir_size, scrub_error

log = logging.getLogger("hf_ui.discovery")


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
    """
    discovered = []
    hub_cold = os.path.join(config.HF_HOME_COLD, "hub")
    hub_hot = os.path.join(config.HF_HOME_HOT, "hub")
    # Perf M-2 (round-12 review) + round-13 H-2/Perf F-2: the listing
    # itself is now TTL-cached (discover_listing, local now) AND
    # carries per-entry is-dir flags for both roots in the cached
    # tuples — pre-round-13 every 5-15 s poll re-listed both cold
    # roots AND re-statted every entry live.
    for entry, is_dir, hot_dir in discover_listing(hub_cold, hub_hot):
        if not entry.startswith("models--") or not is_dir:
            continue
        # Review Arch m8 / Security L-4: match tracked record-ids FIRST.
        # The naive inverse ("--" -> "/") is lossy for repo names that
        # contain "--" themselves; reversing such a dir fabricates a repo
        # id that imports "successfully" as a permanently dead record.
        # R10-H1: a case-variant on-disk dir (original-case download on
        # a case-sensitive FS, the flow R8-F4's import now enables)
        # would otherwise stay listed as discovered next to its tracked
        # twin forever — re-import -> 409, and a "deleted" model
        # resurrects on the next poll (ghost loop). tracked ids and
        # repo_ids are lowercase by construction -> lowercase the
        # on-disk side.
        if entry[len("models--"):].lower() in tracked_ids:
            continue
        repo_id = entry[len("models--"):].replace("--", "/", 1)
        if repo_id.lower() in tracked_repo_ids:
            continue
        # R6-P1: TTL-cached — re-reading every untracked repo's refs
        # head on every 5-15 s poll was the one uncached per-poll
        # disk access that scales with library size (NFS/SMB
        # $MODEL_ROOT).
        head = discover_head_commit(repo_id)
        discovered.append({
            "source": "huggingface",
            "cache_dir": entry,
            "repo_id": repo_id,
            # HP-3: TTL-cached so the 5 s poll does not re-walk
            # untracked repos every cycle.
            "size_bytes": discover_repo_size(config.HF_HOME_COLD, repo_id, head),
            # Round-13 Perf F-2: the flag rides in the cached tuple.
            "hot": hot_dir,
        })
    for entry, is_dir, hot_dir in discover_listing(config.CIVITAI_DIR_COLD,
                                                   config.CIVITAI_DIR_HOT):
        d = os.path.join(config.CIVITAI_DIR_COLD, entry)
        if not is_dir or entry in tracked_civitai_dirs:
            continue
        m = re.match(r"^(\d+)-(.*)$", entry)
        discovered.append({
            # Arch M9: host identity is not recoverable from disk, so
            # discovered civitai dirs default to civitai.com — the
            # import route only accepts "civitai.com"/"civitai.red",
            # and the old bare "civitai" value was not a usable source
            # id (which is why the UI hardcoded "civitai.com"). A
            # civitai.red-origin dir imported this way is
            # checked/downloaded through civitai.com — documented
            # limitation; the UI pass switches index.html to send
            # d.source verbatim, making the server the single owner
            # of the default.
            "source": "civitai.com",
            "cache_dir": entry,
            "model_dir": entry,
            "model_id": int(m.group(1)) if m else None,
            "size_bytes": discover_dir_size(d),
            # Round-13 Perf F-2: the flag rides in the cached tuple.
            "hot": hot_dir,
        })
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
    cached = ttl_lookup(key, DISCOVER_LIST_TTL_SECONDS)
    if cached is not TTL_MISS:
        return cached
    v = discover_destination_dirs(tracked_local_dirs)
    ttl_store(key, v)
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
    """Drop the TTL-cached root listings ("discover-listing" keys in
    sizes.discover_cache) so the NEXT poll re-lists the roots live.

    Without this, a just-deleted model kept showing up in the UI's
    'unmanaged on disk' panel for up to DISCOVER_LIST_TTL_SECONDS (30 s)
    after a successful delete — indistinguishable from 'delete didn't
    remove everything'. Called by the delete job and the import tail."""
    with discover_cache_lock:
        stale = [k for k in discover_cache
                 if k[0] in ("discover-listing", "discover-dest-dirs")]
        for k in stale:
            discover_cache.pop(k, None)


# ---------------------------------------------------------------------------
# Per-model import core (round-15 F-6: import-all)
# ---------------------------------------------------------------------------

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
    for the consumers in server.py / workflows.py / tests."""

    reason: str
    status_code: int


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

    Civitai best-effort fetch (F4): for a Civitai dir this makes the
    same best-effort remote metadata fetch the route used to make, so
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
    """
    if source == "huggingface":
        if not repo_id or "/" not in repo_id:
            return _refuse("repo_id 'org/repo' required", 400)
        # R6-B5: HF repo ids are case-insensitive — canonicalize after
        # the format check so a client cannot fabricate a case-variant
        # twin of a tracked repo (record id + cache dir are
        # case-sensitive).
        repo_id = repo_id.lower()
        # Destination-dir import (UI request): loose files under
        # $MODEL_ROOT claimed as an HF record. The cache-dir existence
        # check below does not apply — these files were never in a
        # cache layout; the destination dir itself is the evidence the
        # model exists on disk.
        if local_dir is not None:
            return _import_hf_local_dir(st, repo_id, local_dir)
        # Arch m10: verify the repo actually exists in the local cold
        # cache before tracking it — otherwise a client could fabricate
        # status="done" records for repos that are not on disk.
        cache_dir = hf_repo_cache_dir(config.HF_HOME_COLD, repo_id)
        if not os.path.isdir(cache_dir):
            # R8-F4: on a case-sensitive FS the on-disk dir keeps the
            # ORIGINAL case (a download outside hf-ui) — match it the
            # way _discover() lists it, then track the canonical
            # (lowercased) id.
            cache_dir = hf_repo_dir_on_disk(config.HF_HOME_COLD, repo_id)
            if cache_dir is None:
                return _refuse(f"repo {repo_id} not found in the local HF "
                               f"cache", 400)
        mid = record_id_for("huggingface", repo_id=repo_id)
        if st.get(mid):
            return _refuse(f"model already tracked: {mid}", 409)
        rec = state_mod.new_record(
            id=mid, source="huggingface", name=repo_id, repo_id=repo_id,
            status="done", message="imported (pre-existing model)",
            # R8-F4: read the refs head from the ACTUAL on-disk dir (the
            # lowercased path may not exist on a case-sensitive FS).
            remote_sha=hf_head_commit_dir(cache_dir),
        )
        return settle_imported(st, rec, f"HF model: {repo_id}"), None
    # R8-ArchM1: registry-derived (same rationale as add_model) — the
    # fetch branch below runs only for sources the registry knows as
    # Civitai hosts, bounded by REMOTE_LOOKUP_SEM (R6-P4).
    if source in CIVITAI_BASES:
        model_dir = (model_dir or "").strip()
        # C1: model_dir is caller-supplied and later feeds into rmtree
        # paths, so it must be a single existing directory name directly
        # under the cold civitai root — no slashes, no "."/"..", must
        # exist.
        bad = (not model_dir or "/" in model_dir
               or model_dir in (".", "..")
               or not os.path.isdir(os.path.join(config.CIVITAI_DIR_COLD, model_dir)))
        if bad:
            return _refuse("model_dir must be an existing directory directly "
                           "under $MODEL_ROOT/civitai", 400)
        d = os.path.realpath(os.path.join(config.CIVITAI_DIR_COLD, model_dir))
        if not d.startswith(os.path.realpath(config.CIVITAI_DIR_COLD) + os.sep):
            return _refuse("model_dir escapes the civitai root", 400)
        m = re.match(r"^(\d+)-(.*)$", model_dir)
        model_id = int(m.group(1)) if m else None
        # Review Bugs LOW-5: slugify the suffix so the record-id matches
        # what the add route derives for the same remote model — an
        # unslugged suffix would track one model twice under two record
        # ids.
        slug = slugify(m.group(2) if m else model_dir)
        mid = record_id_for(source, civitai_model_id=model_id, slug=slug)
        if st.get(mid):
            return _refuse(f"model already tracked: {mid}", 409)
        rec = state_mod.new_record(
            id=mid, source=source, name=slug,
            civitai_model_id=model_id, civitai_dir=model_dir,
            status="done", message="imported (pre-existing model)",
        )
        # F4: settle the record — record the remote version + files so
        # update checks work and no permanent false "new version"
        # badge. Best-effort: an import must not fail on a network
        # blip, so a fetch failure keeps the (unresolved) record and
        # the first successful update check settles it instead.
        if model_id is not None:
            # R6-P4 (Security M-3): the metadata fetch is a synchronous
            # remote call — same non-blocking acquire + 429-class answer
            # as the add-route resolve. The record upsert happens AFTER
            # this block, so a budget-exhausted answer has no side
            # effects.
            if not REMOTE_LOOKUP_SEM.acquire(blocking=False):
                return _refuse("too many concurrent imports in flight; "
                               "retry shortly", 429)
            try:
                src = get_source(source)
                # R8-S2: fetch_model()/latest_version() are the single
                # public set (the old delegation shells were deleted).
                model = src.fetch_model(model_id)
                version = src.latest_version(model)
                # R6-S1: shared stamp trio + files-record builder.
                rec.update(version_meta_stamps(model, version))
                rec["files"] = version_files_as_records(version)
            except Exception as e:
                log.warning("%s: remote metadata fetch failed at import "
                            "(%s); record settles on the first update check",
                            model_dir, scrub_error(e))
            finally:
                # R6-P4: release only what was acquired.
                REMOTE_LOOKUP_SEM.release()
        return settle_imported(st, rec, f"Civitai model dir: {model_dir}"), None
    return _refuse(f"cannot import source: {source}", 400)


# ---------------------------------------------------------------------------
# Discover-path TTL caches (round-13 H-3: moved here from stats.py,
# next to their only caller — discover_untracked() above). They ride
# sizes.discover_cache — the SAME dict as the poll-path size caches —
# because both cache families are measurement answers the 5-15 s UI
# poll re-derives; keys are namespaced per-function.
# ---------------------------------------------------------------------------

DISCOVER_TTL_SECONDS = 300  # 5 min is plenty for "what is on disk" answers


def discover_repo_size(home: str, repo_id: str, head_commit: str | None) -> int | None:
    """TTL-cached hf_repo_size for the poll hot path.

    R12-SecL4: int | None — hf_repo_size() can return None
    (unmeasurable head; see its docstring).

    H-1 (round-12 pass re-review) + round-13 H-2: that None caches
    directly under its own key now (sizes.ttl_lookup() distinguishes
    "no entry" from "the answer is None") — pre-round-12 the cached
    None read as "no entry", so the walk was recomputed AND the
    'not a git sha' warning re-logged on every poll; round-13 retired
    the _SIZE_UNMEASURABLE sentinel that had worked around it.

    Round-13 H-2: the home + repo_id pair resolves to the lowercased
    on-disk cache dir via hf_repo_cache_dir() (kept for the cache-key
    + call-site API) — hf_repo_size() now receives the resolved dir,
    the same layout both call sites used all along."""
    key = ("hf", home, repo_id, head_commit)
    cached = ttl_lookup(key, DISCOVER_TTL_SECONDS)
    if cached is not TTL_MISS:
        return cached
    v = hf_repo_size(hf_repo_cache_dir(home, repo_id), head_commit)
    ttl_store(key, v)
    return v


def discover_dir_size(path: str) -> int:
    """TTL-cached dir size for the poll hot path."""
    key = ("dir", path)
    cached = ttl_lookup(key, DISCOVER_TTL_SECONDS)
    if cached is not TTL_MISS:
        return cached
    v = dir_size(path)
    ttl_store(key, v)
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

    Round-13 (Perf F-2): pre-round-13 this returned bare names and
    discover_untracked() re-ran a live os.path.isdir() stat per
    untracked entry on EVERY 5-15 s poll — the last uncached per-poll
    FS access of the class this codebase has been eliminating (see
    stats.py's round-12 Perf M-2 note). The flags now ride in the
    cached tuples under DISCOVER_LIST_TTL_SECONDS (a stale flag only
    ever delays a discovered model's hot-badge by the window — the
    same staleness the listing itself already has)."""
    key = ("discover-listing", cold_root)
    cached = ttl_lookup(key, DISCOVER_LIST_TTL_SECONDS)
    if cached is not TTL_MISS:
        return list(cached)
    entries: list[tuple[str, bool, bool]] = []
    if os.path.isdir(cold_root):
        for name in sorted(os.listdir(cold_root)):
            entries.append((name,
                            os.path.isdir(os.path.join(cold_root, name)),
                            os.path.isdir(os.path.join(hot_root, name))))
    ttl_store(key, entries)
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
    value selects its own short TTL (pre-round-13 the _HEAD_MISS
    sentinel played that role because ttl_lookup() could not return a
    raw None without it reading as "no entry")."""
    key = ("hf-head", repo_id)
    with discover_cache_lock:
        ent = discover_cache.get(key)
    if ent is not None:
        ttl = (HEAD_MISS_TTL_SECONDS if ent[1] is None
               else DISCOVER_TTL_SECONDS)
        if time.time() - ent[0] < ttl:
            return ent[1]
    v = hf_head_commit(repo_id)
    ttl_store(key, v)
    return v
