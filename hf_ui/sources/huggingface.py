"""Hugging Face source: snapshot_download into the cold cache, make-hot via
copytree + shared-blob repair + a hot-cache snapshot_download run
(destination-dir records get their own plain model dir under
$HOT_MODEL_ROOT, verified with a local_dir-mode snapshot_download)."""
import contextlib
import logging
import os
import shutil
from collections.abc import Callable
from typing import TYPE_CHECKING

from .. import config
from ..local_dir import (
    check_persisted_local_dir,
    find_reserved_infra_in,
    hot_local_dir_copy,
    hot_local_dir_for,
    remove_hot_local_dir_artifact,
    reserved_infra_collision,
)
from ..records import ModelRecord, record_id_for

# R6-Arch-1: now_iso() moved to util.py (leaf clock utility).
from ..util import (
    SHA_RE,
    dir_size,
    iso_value,
    now_iso,
    scrub_error,
    scrub_secrets,
    valid_git_ref_name,
)
from .base import DiscoverMeasure, ImportRefusal, ImportServices, ModelSource, repo_dir_name

if TYPE_CHECKING:  # annotation only — the real import happens lazily in _hf_api()
    from huggingface_hub import HfApi

log = logging.getLogger("hf_ui.huggingface")


def _progress_tqdm_class(on_progress: Callable[[str], None]):
    """Build a tqdm subclass that reports per-file progress events through
    `on_progress` (UI request: 'operations should have more status
    messages'). huggingface_hub creates one bar per downloaded file with
    desc=<relative file path> (plus one aggregate bar per snapshot run),
    so overriding update() gives us: one event when a file STARTS
    downloading and one every ~10% it advances — a handful of events per
    gigabyte file, never per chunk (each event becomes a durable
    state.json write via the job layer's progress sink).

    Returns None when no sink was supplied (callers then keep the stock
    bar behavior byte-identical). Events NEVER break the download: the
    sink is wrapped, a raising/crashing sink is swallowed.

    Subtlety that makes the override actually work in a server: hf's bar
    factory resolves `disable=None` to TTY auto-detection, and a server's
    stderr is never a TTY — a disabled bar never sets `desc` and its
    update() early-returns (the counter never moves). The subclass
    therefore forces the bar ENABLED but renders it to /dev/null: the bar
    exists only to drive our events, no stderr bar spam, and a user's
    HF_HUB_DISABLE_PROGRESS_BARS=1 (an anti-stderr-spam setting) stays
    honored in spirit. Subclasses hf's own tqdm so the `name=` kwarg its
    factory injects is handled (vanilla tqdm rejects it)."""
    if on_progress is None:
        return None
    from huggingface_hub.utils import tqdm as hf_tqdm

    class _ReportingTqdm(hf_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)   # vanilla tqdm rejects it
            kwargs["disable"] = False
            kwargs["file"] = _devnull_sink()
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            try:
                if n:
                    desc = getattr(self, "desc", "") or ""
                    if desc:
                        # Own counter: a disabled bar never advances .n.
                        seen = getattr(self, "_hfui_n", 0) + n
                        self._hfui_n = seen
                        pct = int(seen * 100 / self.total) if self.total else 0
                        # -1 = nothing reported yet (report immediately —
                        # the file-start event), then each 10% bucket.
                        last = getattr(self, "_hfui_pct", -1)
                        if last < 0 or (pct // 10) > (last // 10):
                            self._hfui_pct = pct
                            on_progress(f"{desc}: {pct}%")
            except Exception:   # never let reporting break a download
                pass
            return super().update(n)

    return _ReportingTqdm


_DEVNULL_SINK = None


def _devnull_sink():
    """Module-level /dev/null writer the forced-alive bars render into
    (one fd for the process; tqdm never closes the file it is given)."""
    global _DEVNULL_SINK
    if _DEVNULL_SINK is None:
        # Process-lifetime fd, deliberately never closed (the sink exists
        # exactly as long as the process does) — hence the noqa.
        _DEVNULL_SINK = open(os.devnull, "w")  # noqa: SIM115
    return _DEVNULL_SINK


# ---------------------------------------------------------------------------
# Cache-layout helpers
# (Arch Major 1: moved from stats.py — the HF cache layout is HF-source
# knowledge, not stats knowledge; they live here now)
# ---------------------------------------------------------------------------

def hf_repo_cache_dir(home: str, repo_id: str) -> str:
    return os.path.join(home, "hub", repo_dir_name(repo_id))


def hf_repo_dirs_on_disk(home: str, repo_id: str) -> list[str]:
    """R10-H1: ALL `models--*` dirs under `<home>/hub` whose name equals
    repo_dir_name(repo_id) case-INSENSITIVELY (sorted, deterministic).
    [] when the hub dir is missing or os.listdir raises OSError."""
    hub = os.path.join(home, "hub")
    if not os.path.isdir(hub):
        return []
    target = repo_dir_name(repo_id).lower()
    try:
        entries = os.listdir(hub)
    except OSError:
        return []
    return [os.path.join(hub, entry) for entry in sorted(entries)
            if entry.lower() == target]


def hf_repo_dir_on_disk(home: str, repo_id: str) -> str | None:
    """R8-F4: the on-disk `models--*` dir for `repo_id`, matched
    case-INSENSITIVELY. HF repo ids are case-insensitive, but a
    case-sensitive filesystem keeps the original case in the dir name
    when the repo was downloaded outside hf-ui — so the canonical
    (lowercased) id must still find the on-disk dir. Returns the actual
    directory path, or None. R10-H1: first match of
    hf_repo_dirs_on_disk()."""
    dirs = hf_repo_dirs_on_disk(home, repo_id)
    return dirs[0] if dirs else None


def _resolve_cold_repo_dir(repo_id: str,
                          home: str | None = None) -> str | None:
    """S2: THE repo-dir resolution shared by every make-hot /
    head-commit / unhot site — the lowercased canonical dir
    (<home>/hub/models--org--repo) when it exists on disk, else
    the case-insensitive on-disk match (R8-F4: an original-case
    download outside hf-ui on a case-sensitive FS keeps the original
    case in the dir name), else None. `home` defaults
    to $HF_HOME_COLD (the make-hot/head-commit sites); unhot
    passes $HF_HOME_HOT (Ponytail S1, themed review round 4 —
    unhot's hand-rolled hot-side resolution was this same
    function pointed at the hot home)."""
    home = config.HF_HOME_COLD if home is None else home
    canonical = hf_repo_cache_dir(home, repo_id)
    if os.path.isdir(canonical):
        return canonical
    return hf_repo_dir_on_disk(home, repo_id)


# L-1: a "sha" that is not 40 lowercase hex chars (a mistagged tag like
# "v1.2.3", or a user-supplied head_commit) would index a phantom
# snapshot dir and report 0 bytes instead of warning. Validator is
# util.SHA_RE (S2: no longer a local duplicate).


def hf_head_commit_dir(repo_dir: str) -> str | None:
    """Head commit of a repo dir in the cold cache (the local refs head).

    R6-B2: huggingface_hub writes refs/<default-branch>, not always
    refs/main — for a repo whose default branch is e.g. 'master',
    refs/main never exists. Resolution order:
    1. refs/main, if present (preserves the common-case behavior);
    2. else the single regular file under refs/ (any default-branch name);
    3. else (zero files, or ambiguous >1) the newest snapshots/<sha>
       dir by mtime (sha-named dirs only), or None if none qualifies.

    R8-F4: takes the ACTUAL on-disk repo dir directly (a case-sensitive
    FS keeps the original case in the dir name for repos downloaded
    outside hf-ui) — the lowercased-id delegator is hf_head_commit().
    """
    refs_dir = os.path.join(repo_dir, "refs")
    refs_main = os.path.join(refs_dir, "main")
    if os.path.isfile(refs_main):
        try:
            with open(refs_main) as f:
                return f.read().strip() or None
        except OSError:
            return None
    # R6-B2: exactly one other ref file -> that IS the default branch.
    try:
        ref_files = [n for n in os.listdir(refs_dir)
                     if os.path.isfile(os.path.join(refs_dir, n))]
    except OSError:
        ref_files = []
    if len(ref_files) == 1:
        try:
            with open(os.path.join(refs_dir, ref_files[0])) as f:
                return f.read().strip() or None
        except OSError:
            return None
    # R6-B2: zero or ambiguous refs -> newest snapshots/<sha> by mtime.
    snaps_dir = os.path.join(repo_dir, "snapshots")
    try:
        names = [n for n in os.listdir(snaps_dir)
                 if SHA_RE.match(n)
                 and os.path.isdir(os.path.join(snaps_dir, n))]
    except OSError:
        return None
    if not names:
        return None
    newest = max(names, key=lambda n: os.path.getmtime(os.path.join(snaps_dir, n)))
    return newest


def hf_head_commit(repo_id: str) -> str | None:
    """Head commit of a repo in the cold cache (the local refs head).

    S2: the dir resolution is _resolve_cold_repo_dir (the canonical
    lowercased path, else the case-insensitive on-disk match — R8-F4:
    a case-variant download outside hf-ui on a case-sensitive FS keeps
    the original case in the dir name) — returns None when no on-disk
    dir exists at all."""
    repo_dir = _resolve_cold_repo_dir(repo_id)
    if repo_dir is None:
        return None
    return hf_head_commit_dir(repo_dir)


def hf_repo_size(repo_dir: str, head_commit: str | None) -> int | None:
    """Size of the repo's snapshot dir at `head_commit` (the 'measured'
    size the UI shows).

    R11-BugsL4: a FALSY head_commit is 'unmeasurable', so this returns
    None (not 0) — the documented contract of sizes.record_size()
    ('returns None — not 0 — when the size cannot be measured'); a
    stored/persisted 0 would be read as a *measured* zero and stop
    every future re-walk.

    R12-SecL4 (round-12 review, Security L-4): a NON-SHA head_commit
    value is 'unmeasurable' the same way — pre-R12 this branch returned
    0, which _persist_sizes() persisted as a *measured* zero, so the UI
    displayed '0 B' forever (the size poll path treats a persisted 0 as
    final).

    Round-13 (H-2): takes the RESOLVED repo dir instead of
    (home, repo_id) — pre-round-13 the lowercased
    hf_repo_cache_dir(home, repo_id) was baked into this function even
    though it is only ONE candidate on-disk dir on a case-sensitive
    filesystem, and HuggingFaceSource.record_size()'s case-variant
    branch (R8-F4) was a hand-rolled fork of this function that
    returned 0 where this returns None — the 'persisted 0 displays
    "0 B" forever' bug class, still live in the fork (round-13
    Ponytail S2). Callers now resolve the actual dir first (canonical
    or case-variant) and pass it in; the fork is gone (see
    record_size below).

    Shared-blob symlinks count once: dedup by (st_dev, st_ino) —
    same semantics as util.dir_size(), which this now delegates to
    (review Simplify S1)."""
    if not head_commit:
        return None
    # L-1: refuse non-sha head values (see util.SHA_RE).
    # R12-SecL4: unmeasurable -> None, NOT 0 (a persisted 0 would
    # display '0 B' forever; see docstring).
    if not SHA_RE.match(head_commit):
        log.warning("hf_repo_size: %r is not a git sha; refusing to "
                    "measure", head_commit)
        return None
    return dir_size(os.path.join(repo_dir, "snapshots", head_commit))


# One HfApi client per process (Arch M2: check-all used to construct one
# per model). Lazy so importing this module does not import
# huggingface_hub.
_HF_API = None


def _hf_api() -> "HfApi":
    global _HF_API
    if _HF_API is None:
        from huggingface_hub import HfApi
        _HF_API = HfApi(token=config.HF_TOKEN or None)
    return _HF_API


def remote_head_commit(repo_id: str, revision: str | None = None) -> str | None:
    """Remote head commit sha for repo_id — the import-time capture for
    destination-dir records (whose files carry no cache refs, so nothing
    local can answer 'what commit are we on').

    Best-effort by contract: ANY failure (offline, rate-limited, unknown
    repo) returns None and the caller keeps the record unresolved — it
    settles on its first successful update check (the Civitai F4 idiom;
    see check_for_updates' baseline adoption). Callers run this under
    the shared REMOTE_LOOKUP_SEM."""
    try:
        info_kwargs = {"timeout": 30}
        if revision:
            info_kwargs["revision"] = revision
        info = _hf_api().repo_info(repo_id, **info_kwargs)
    except Exception:
        return None
    sha = getattr(info, "sha", None)
    return sha if sha and SHA_RE.match(sha) else None


def _downloaded_commit_sha(repo_id: str, result: object) -> str | None:
    """Commit sha of what snapshot_download just wrote.

    Prefer the local refs head (authoritative for what we have on disk;
    R6-B2: hf_head_commit() resolves refs/main or the single
    refs/<default-branch> file, or the newest snapshot dir), fall back
    to extracting the sha from the return value (huggingface-hub
    ==1.31.0 returns the snapshot dir path in cache-only mode).
    """
    sha = hf_head_commit(repo_id)
    # S2: shared validator (util.SHA_RE), not a local copy.
    if sha and SHA_RE.match(sha):
        return sha
    base = os.path.basename(os.path.normpath(str(result or "")))
    return base if SHA_RE.match(base) else None


class HuggingFaceSource(ModelSource):

    # -- resolution ------------------------------------------------------

    def resolve(self, name: str) -> dict:
        """HF repo ids are case-insensitive, so ids are canonicalized
        (lowercased) at resolve time — otherwise 'Org/Repo' vs
        'org/repo' would derive two record ids + two distinct cache
        dirs (R6-B5)."""
        name = (name or "").strip()
        # R6-B5: canonicalize case at the entry point (see docstring).
        name = name.lower()
        parts = name.split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError("expected '<org>/<repo>' for Hugging Face models")
        return {"repo_id": name, "name": name}

    # -- download ---------------------------------------------------------

    def start_download(self, record: ModelRecord,
                       on_progress: Callable[[str], None] | None = None) -> None:
        """Download (or incrementally update) the repo into the cold
        cache — or into record["local_dir"] when set.

        record["include"] (the UI's filename filter) is passed VERBATIM
        to snapshot_download as allow_patterns — no parsing, no
        expansion: huggingface_hub owns the glob semantics
        (fnmatch-style, '/'-aware), so a pattern the library
        misinterprets surfaces as a library bug rather than a second,
        divergent implementation of it here. The same verbatim
        expression is applied to the hot side (_verify_hot_cache /
        _verify_hot_local_dir, F2).

        A poisoned local_dir (hand-edited state.json) raises
        RuntimeError BEFORE snapshot_download is invoked (see the
        L-3/H1 re-check below)."""
        # Arch M3 (round-12 review): protocol symmetry with
        # CivitaiSource.start_download. HF has no callback API, but the
        # tqdm_class hook (UI request: more status messages) reports
        # per-file '<file>: N%' events through the sink — see
        # _progress_tqdm_class.
        from huggingface_hub import snapshot_download

        repo_id = record["repo_id"]
        local_dir = record.get("local_dir") or None
        # Revision (branch / tag / PR ref) this record tracks; None = the
        # default branch. Passed to snapshot_download so the cold cache
        # materializes THAT revision, and to repo_info so remote_sha is the
        # revision's head (not main's).
        revision = record.get("revision") or None
        # Security LOW-3 (themed review, round 4): job-time
        # re-validation — a hand-persisted traversal-shaped revision
        # would point the library's offline refs/<revision> file read
        # outside refs/. Entry-time validation covers API adds only;
        # this covers state.json surgery. The remote-only call sites
        # (remote_head_commit / update checks) are unguarded on
        # purpose: a traversal there is a remote 404, no local read.
        if revision is not None and not valid_git_ref_name(revision):
            raise RuntimeError(
                f"revision {revision!r} is not a valid git ref name "
                "(persisted value; entry validation bypassed)")
        # L-3: the add-route validated this once; re-check at download
        # time so a record written/imported with a poisoned local_dir
        # cannot bypass the route check. R8-ArchM2: the route check is
        # bypassed by a poisoned state.json — this is the job-time last
        # line of defense (L-3's containment re-check alone would pass
        # a local_dir INSIDE $MODEL_ROOT, e.g. hf-ui's own civitai
        # root). Fires BEFORE snapshot_download is invoked.
        # H1 (themed project-wide review): the re-check is the shared
        # job-time policy function (local_dir.check_persisted_local_dir)
        # — the value is checked AS STORED (no normalization),
        # byte-identically to the pre-H1 per-site check; this site
        # raises RuntimeError from the verdict.
        if local_dir:
            verdict = check_persisted_local_dir(local_dir)
            if not verdict.ok:
                if verdict.kind == "containment":
                    raise RuntimeError(f"local_dir {local_dir} is not "
                                       "inside a managed root")
                # Security LOW-1 (themed review, round 4): a persisted
                # NUL-byte value is unusable by every downstream
                # predicate — word it as "not a usable path", not as
                # the reserved-path catch-all below.
                if verdict.kind == "invalid":
                    raise RuntimeError(f"local_dir {local_dir} is not a "
                                       "usable path (invalid bytes in "
                                       "persisted value)")
                raise RuntimeError(f"local_dir {local_dir} is a reserved "
                                   "hf-ui infrastructure path")
        log.info("%s: starting snapshot_download (local_dir=%s include=%s)",
                 repo_id, local_dir, record.get("include"))
        # R10-H1: the lowercased id would make snapshot_download create
        # a SECOND parallel models--org--repo dir beside the existing
        # case-variant dir (doubling disk usage on every update) —
        # derive the case-matched id from the on-disk dir name (the
        # same convention server._discover uses). record["repo_id"]
        # stays lowercase everywhere else.
        on_disk = hf_repo_dir_on_disk(config.HF_HOME_COLD, repo_id)
        dl_repo_id = repo_id
        if on_disk and os.path.basename(on_disk) != repo_dir_name(repo_id):
            disk_name = os.path.basename(on_disk)[len("models--"):]
            dl_repo_id = disk_name.replace("--", "/", 1)
        # Arch Minor 4: pin the COLD cache root per call — huggingface_hub
        # no longer reads a process-wide HF_HOME env var (config.py used
        # to set it at import time; that mutation is gone).
        dl_kwargs = dict(
            repo_id=dl_repo_id,
            token=config.HF_TOKEN or None,
            cache_dir=os.path.join(config.HF_HOME_COLD, "hub"),
            local_dir=local_dir,
            allow_patterns=record.get("include") or None,
        )
        # Per-file download progress (UI request): a tqdm subclass reports
        # '<file>: N%' events through the job layer's progress sink. None
        # sink -> stock behavior, byte-identical to the pre-progress shape.
        bar_cls = _progress_tqdm_class(on_progress)
        if bar_cls is not None:
            dl_kwargs["tqdm_class"] = bar_cls
        # Conditional (not revision=None) so a revision-less call stays
        # byte-identical to the pre-revision API shape.
        if revision:
            dl_kwargs["revision"] = revision
        result = snapshot_download(**dl_kwargs)
        info_sha = None
        try:
            # Perf P2: process-wide HfApi singleton — no fresh client
            # per download.
            # R12-SecM1 (Security M-1): bounded like every other remote
            # lookup in this codebase (~30 s) — huggingface_hub's
            # default is NO timeout, so a wedged huggingface.co would
            # pin one of the two job workers forever and every job
            # queued behind it.
            info_kwargs = {"timeout": 30}
            if revision:
                info_kwargs["revision"] = revision
            info = _hf_api().repo_info(repo_id, **info_kwargs)
            info_sha = getattr(info, "sha", None)
            record["publish_date"] = iso_value(getattr(info, "created_at", None))
            record["remote_last_modified"] = iso_value(getattr(info, "last_modified", None))
        except Exception:
            log.warning("%s: repo_info() failed, publish_date unknown", repo_id)
        # Prefer the local refs head (authoritative for what we have on disk);
        # in local_dir mode the cache may lack refs, so fall back to the
        # remote head sha captured at download time, then the return value.
        # For a REVISION record the API sha is preferred instead: the local
        # refs resolution (refs/main -> single ref file -> newest snapshot)
        # can mis-resolve when the cache dir already holds a main ref beside
        # the revision's (e.g. the repo was downloaded under main outside
        # hf-ui before being tracked at a branch).
        if revision:
            record["remote_sha"] = info_sha or _downloaded_commit_sha(
                repo_id, result)
        else:
            record["remote_sha"] = (
                _downloaded_commit_sha(repo_id, result) or info_sha
            )
        record["status"] = "done"
        record["downloaded_at"] = now_iso()   # R6-Arch-1: util clock
        record["message"] = ""
        log.info("%s: download done (commit %s)", repo_id, record["remote_sha"])

    # -- update check (Arch Major 1/3: moved from stats._check_hf) -------

    def check_for_updates(self, record: ModelRecord) -> None:
        """Bugs HIGH-2 / Arch Major 1: the HF-side update check — remote
        head sha vs the recorded baseline (record.remote_sha, falling
        back to the local refs/main head).

        Mutates `record` in place and never raises: a missing repo_id
        (F6: hand-edited state.json records) or a repo_info() failure
        settles update_available=None WITHOUT stamping
        last_update_check (a failed check must not silence the 6 h
        throttle window).
        """
        repo_id = record.get("repo_id")
        if not repo_id:
            record["update_available"] = None
            return
        try:
            # R12-SecM1 (Security M-1, round-12 review Priority #2):
            # huggingface_hub's default is NO timeout — a wedged
            # huggingface.co would hold this anyio worker forever, and
            # Security M-3's _CHECK_SEM counts the call in-flight the
            # whole time: a few parallel hung checks would exhaust the
            # cap permanently (every later check-one 429s, forever).
            # The ~30 s bound matches the documented accepted-risk
            # model ('a synchronous ~30 s remote call on the request
            # path').
            # Revision records check THEIR branch/tag, not main.
            info_kwargs = {"timeout": 30}
            if record.get("revision"):
                info_kwargs["revision"] = record["revision"]
            info = _hf_api().repo_info(repo_id, **info_kwargs)
        except Exception as e:
            # R8-SecF2: scrub like every sibling remote-exception log —
            # huggingface_hub exceptions can embed HF_TOKEN.
            log.warning("%s: update check failed: %s", repo_id, scrub_error(e))
            record["update_available"] = None
            return
        # Only stamp last_update_check on a successful check, so a failed
        # check does not silence the 6 h throttle window.
        record["last_update_check"] = now_iso()   # R6-Arch-1: util clock
        baseline = record.get("remote_sha") or hf_head_commit(repo_id)
        record["remote_last_modified"] = iso_value(getattr(info, "last_modified", None))
        if not baseline and info.sha:
            # Imported destination-dir records start with NO baseline
            # (no remote_sha captured at import, no local refs to
            # resolve): adopt the remote head as the baseline on the
            # first successful check — the Civitai import idiom
            # ("settles on its first successful update check") —
            # instead of returning None forever, which would pin the
            # badge at '?' and never stamp a baseline at all.
            record["remote_sha"] = info.sha
            record["update_available"] = False
        else:
            record["update_available"] = (info.sha != baseline) if baseline else None

    # -- make hot ---------------------------------------------------------

    def make_hot(self, record: ModelRecord,
                 on_progress: Callable[[str], None] | None = None) -> None:
        """Populate the HOT root for this repo.

        Mechanism (UI request: make-hot must behave like
        'HF_HOME=$HOT_MODEL_ROOT hf download <repo>'): copy the cold
        cache into the hot root as an instant base, then run a REAL
        snapshot_download against the hot cache; only when that pass
        fails (offline / rate-limited) does the make-hot settle on the
        copied files — with the failure said OUT LOUD in the record
        message.

        local_dir records: the files live in the user's destination
        dir, not the cold cache. The hot side gets (1) the cold repo
        cache subtree mirrored into the hot home — in local_dir mode
        that carries refs/main (hf writes refs into the cold
        storage_folder at download time and needs them to resolve
        revisions OFFLINE) — and (2) the model dir itself, copied
        PLAIN (NOT the HF cache layout) to
        $HOT_MODEL_ROOT/<local_dir's path relative to $MODEL_ROOT>.
        The verification pass then runs snapshot_download IN LOCAL_DIR
        MODE against that hot copy — the mode with teeth: a HEAD per
        file (or the commit's tree listing), full sha256 content-hash
        vs the remote etag for LFS files, missing files downloaded,
        and (offline) an explicit presence check that fails when the
        hot copy is incomplete. The seed step strips the per-file
        download metadata from the hot copy, so every file counts as
        'metadata outdated' and the pass verifies the WHOLE copy
        regardless of the wall-clock gap between download and
        make-hot — make-hot is always a real check, never a
        pointer-existence no-op. A local_dir already under
        $HOT_MODEL_ROOT serves from its own dir (the model can already
        be considered hot): no copy, the pass runs in place — and in
        THAT case only, the verification repairs the user's own dir
        in place (missing files downloaded into it — pinned by
        tests/e2e's
        test_local_dir_already_under_hot_root_repairs_in_place), so
        'the record's own local_dir is never modified' does NOT hold
        there; for every other record it does hold (the hot side is a
        copy and the record's own local_dir is never modified)."""
        repo_id = record["repo_id"]
        hot = os.path.join(config.HF_HOME_HOT, "hub", repo_dir_name(repo_id))
        local_dir = record.get("local_dir")
        os.makedirs(os.path.dirname(hot), exist_ok=True)
        if local_dir:
            hot_local_dir = self._seed_hot_local_dir(record, local_dir,
                                                    hot, on_progress)
            self._verify_hot_local_dir(record, repo_id, hot_local_dir,
                                       on_progress)
        else:
            # S2: shared resolution (the canonical lowercased path, else
            # the case-insensitive on-disk match — R10-H1: a case-variant
            # cold dir used to make make_hot fail permanently).
            canonical = hf_repo_cache_dir(config.HF_HOME_COLD, repo_id)
            cold = _resolve_cold_repo_dir(repo_id)
            if cold is None:
                raise RuntimeError(f"cold cache dir missing: {canonical}")
            if on_progress:
                on_progress("copying cold cache to hot root...")
            log.info("%s: copying %s -> %s", repo_id, cold, hot)
            shutil.copytree(cold, hot, symlinks=True, dirs_exist_ok=True)
            self._fix_shared_blob_links(hot)
            seed_label = "local cold copy"
            self._verify_hot_cache(record, repo_id, on_progress, seed_label)
        record["hot"] = True
        record["status"] = "done"
        if not record.get("message"):
            record["message"] = ""
        log.info("%s: hot copy complete", repo_id)

    def _seed_hot_local_dir(self, record: ModelRecord, local_dir: str,
                            hot: str,
                            on_progress: Callable[[str], None] | None) -> str:
        """Materialize the HOT side of a local_dir record; returns the
        hot-side model dir the verification pass runs against.

        The hot layout for a local_dir record is NOT an HF cache:
        hub/models--<repo>/ under the hot home holds the MIRRORED cold
        repo cache subtree (in local_dir mode that is exactly
        refs/main — hf writes refs into the cold storage_folder even
        when the files go to local_dir; without the mirror, offline
        branch-name revision resolution in the hot root finds nothing),
        and the model files themselves live in a PLAIN dir at
        $HOT_MODEL_ROOT/<local_dir's path relative to $MODEL_ROOT>
        (e.g. /models/foo -> /hot_models/foo) — including the
        .cache/huggingface tree listing local_dir mode keeps inside
        the model dir (the offline presence check reads it).

        The per-file download metadata inside the copied artifact
        (.cache/huggingface/download/*.metadata) is REMOVED after the
        copy: huggingface_hub's local_dir fast path requires ALL of
        (metadata file present + file mtime within 1 s of the
        metadata timestamp + metadata.commit_hash == revision), so
        with intact metadata a file copied within 1 s of its download
        counts as 'unchanged since download' and takes the
        zero-network fast path — verification that would run
        non-deterministically on the wall-clock gap between download
        and make-hot (exactly the 'the check never ran' failure
        mode). Without the metadata file the fast path is impossible
        at all, so the verification pass (_verify_hot_local_dir)
        always does real work — the approved 'actual full
        verification' — regardless of timing.

        A local_dir that is ALREADY under $HOT_MODEL_ROOT is its own
        hot dir (approved design: the model can already be considered
        hot) — no copy, the dir itself is returned and the
        verification pass runs against it in place (its files keep
        their own mtimes, so hf's fast path applies to the ones that
        are genuinely unchanged).

        The COPY is deliberate (never a move): unhot/delete keep their
        lossless semantics (the user's dir survives unhot) and updates
        keep their incremental re-download into local_dir.

        Re-validation mirrors start_download: a hand-edited state.json
        can carry a poisoned local_dir, and this copy would propagate
        it into the hot root."""
        repo_id = record["repo_id"]
        # H1 (themed project-wide review): the shared job-time policy
        # check (containment + reserved + existence) raised from this
        # site's verdict — the docstring's re-validation paranoia (a
        # hand-edited state.json can carry a poisoned local_dir) now
        # applies to the same shared policy function as every other
        # job-time site. check_persisted_local_dir checks the value AS
        # STORED (no normalization) — the pre-H1 byte-identical
        # semantics.
        verdict = check_persisted_local_dir(local_dir, require_existing=True)
        if not verdict.ok:
            if verdict.kind == "containment":
                raise RuntimeError(f"local_dir {local_dir} is not inside a "
                                   "permitted model root")
            if verdict.kind == "reserved":
                raise RuntimeError(f"local_dir {local_dir} is a reserved "
                                   "hf-ui infrastructure path")
            if verdict.kind == "invalid":
                raise RuntimeError(f"local_dir {local_dir} is not a "
                                   "usable path (invalid bytes in "
                                   "persisted value)")
            raise RuntimeError(f"local_dir missing: {local_dir}")
        # (1) Mirror the cold repo cache subtree (refs/main et al.)
        # into the hot home. F4: ONLY the existing refs/ and trees/
        # subdirectories — the cold repo dir may hold the FULL blob
        # store when the same repo was also downloaded in cache mode
        # (TB-scale doubling for a payload local_dir serving never
        # reads). In the pinned huggingface_hub 1.31.0 the refs/
        # mirror is what offline branch-name resolution actually
        # reads (refs/<branch> from the hot repo dir — the library
        # semantics are pinned against the installed library in
        # tests/unit/test_library_canary.py); the trees/ mirror is
        # DEFENSE-IN-DEPTH ONLY: local_dir mode reads its commit
        # listings from the artifact's OWN .cache/huggingface/trees/
        # (carried by the model-dir copy below), never from the repo
        # dir (Ponytail SIMPLIFY-1 / NOTE-2, themed review). symlinks=True
        # like the cache-mode branch: the layout is copied verbatim.
        cold = _resolve_cold_repo_dir(repo_id)
        if cold is not None:
            os.makedirs(os.path.dirname(hot), exist_ok=True)
            for sub in ("refs", "trees"):
                sub_src = os.path.join(cold, sub)
                sub_dst = os.path.join(hot, sub)
                # Bugs-F4 (themed review, round 2): equal-roots
                # config (tolerated + warned) makes cold repo dir
                # == hot repo dir — copying a dir onto itself is a
                # SameFileError that failed make-hot permanently.
                if os.path.isdir(sub_src) \
                        and os.path.realpath(sub_src) != os.path.realpath(sub_dst):
                    shutil.copytree(sub_src, sub_dst,
                                    symlinks=True, dirs_exist_ok=True)
        # (2) The model dir itself.
        hot_local_dir = hot_local_dir_for(local_dir)
        if hot_local_dir is None:
            # Unreachable after the policy check above (the value is
            # strictly inside one of the two managed roots) — loud
            # rather than silently verifying the wrong dir.
            raise RuntimeError(f"cannot derive a hot-side dir for "
                               f"local_dir {local_dir}")
        if os.path.realpath(hot_local_dir) == os.path.realpath(local_dir):
            # Already under $HOT_MODEL_ROOT — already hot.
            log.info("%s: local_dir %s is already under HOT_MODEL_ROOT; "
                     "no copy (the dir itself is the hot copy)",
                     repo_id, local_dir)
            return hot_local_dir
        # C1 (themed review): destination-side gate (backstop — the
        # job/route-layer check_hot_artifact_destination runs first on
        # every production path; this pure-config check needs no store
        # access and protects future entry points). Merging into (or
        # overwriting files in) a reserved infrastructure path would
        # destroy hf-ui's own dirs — e.g. local_dir=
        # $MODEL_ROOT/huggingface derives artifact
        # $HOT_MODEL_ROOT/huggingface, the PARENT of the default
        # HF_HOME_HOT.
        # Security M2 + F1 backstops (themed review round 3, Arch M1):
        # the shared reserved-infra collision predicate, both
        # directions.
        collision = reserved_infra_collision(hot_local_dir)
        if collision is not None:
            if config.is_reserved_model_path(hot_local_dir):
                raise RuntimeError(f"refusing to seed hot artifact "
                                   f"{hot_local_dir}: reserved hf-ui "
                                   "infrastructure path")
            raise RuntimeError(f"refusing to seed hot artifact "
                               f"{hot_local_dir}: it would destroy "
                               "the reserved infrastructure path "
                               f"{collision}")
        if on_progress:
            on_progress(f"copying local_dir to {hot_local_dir}...")
        log.info("%s: copying local_dir %s -> %s",
                 repo_id, local_dir, hot_local_dir)
        # H1 (themed review): symlinks=True like BOTH sibling copy
        # sites in this file (the cache-mode copy above and the
        # cold-repo-dir refs/trees mirror) — without it
        # copytree FOLLOWS symlinks: a broken symlink in the user's
        # model dir hard-fails make_hot (pre-rework behavior copied
        # the link, not the target), and a live symlink to shared
        # weights silently doubles disk usage (the full target is
        # materialized into the artifact — significant in this
        # project's TB-scale shared-weight workflow).
        shutil.copytree(local_dir, hot_local_dir, symlinks=True,
                        dirs_exist_ok=True)
        # Strip the per-file download metadata from the hot artifact
        # (see the docstring's full-verification rationale). Nested
        # paths keep their subdirs inside the metadata dir
        # (download/sub/file.metadata) — walk, don't glob at one level.
        meta_dir = os.path.join(hot_local_dir, ".cache", "huggingface",
                                "download")
        for root, _dirs, files in os.walk(meta_dir):
            for name in files:
                if name.endswith(".metadata"):
                    os.unlink(os.path.join(root, name))
        return hot_local_dir

    def _verify_hot_cache(self, record: ModelRecord, repo_id: str,
                          on_progress: Callable[[str], None] | None,
                          seed_label: str) -> None:
        """Re-run snapshot_download against the HOT cache so anything
        missing or corrupt gets (re)downloaded there. cache_dir= pins the
        cache root per call (Arch Minor 4: no process-wide HF_HOME env
        mutation), so this works in-process — no subprocess needed.

        R6-Arch-4: this validation pass is network-bound — offline or
        rate-limited runs raise here even though the seed copy above
        already produced a complete local copy (asymmetric failure vs
        the purely-local Civitai make-hot). The networked repair run
        happens first; only ITS failure degrades to a warning, and
        make-hot still settles done — not error — on the local copy
        (the failure is said OUT LOUD in the record message, with
        seed_label naming where that local copy came from)."""
        log.info("%s: verifying hot cache (snapshot_download with cache_dir=%s)",
                 repo_id, os.path.join(config.HF_HOME_HOT, "hub"))
        from huggingface_hub import snapshot_download

        hot_kwargs = dict(
            repo_id=repo_id,
            token=config.HF_TOKEN or None,
            cache_dir=os.path.join(config.HF_HOME_HOT, "hub"),
            # F2: honor the record's include filter on the hot side too —
            # without it this run pulled the ENTIRE repo into the hot
            # cache, including files the user excluded from the cold copy.
            # Same expression as start_download.
            allow_patterns=record.get("include") or None,
        )
        # Revision records verify THEIR revision (same rule as the cold
        # download; conditional so a revision-less call keeps the
        # pre-revision call shape).
        revision = record.get("revision")
        # A2 (Security LOW-1, themed review, round 6): job-time
        # re-validation for the cache-mode verification pass — the third
        # snapshot_download(revision=...) site; a hand-edited state.json
        # revision reaches this call verbatim (offline refs/<revision>
        # file read + traversal). Sec LOW-1 (themed review, round 7):
        # now start_download's exact expression — a 40-hex sha
        # trivially passes valid_git_ref_name ([0-9a-f] is a subset of
        # [A-Za-z0-9._/-], no "..", never absolute, 40 <= 255), so
        # dropping the SHA_RE conjunct is behavior-identical for
        # strings; valid_git_ref_name is now total over non-string
        # inputs, so a hand-edited non-string revision gets a clean
        # RuntimeError refusal instead of TypeError/AttributeError
        # from SHA_RE.match.
        if revision is not None and not valid_git_ref_name(revision):
            raise RuntimeError(
                f"revision {revision!r} is not a valid git ref name "
                "(persisted value; entry validation bypassed)")
        if revision:
            hot_kwargs["revision"] = revision
        # Same per-file progress sink as the cold download.
        bar_cls = _progress_tqdm_class(on_progress)
        if bar_cls is not None:
            hot_kwargs["tqdm_class"] = bar_cls
        try:
            if on_progress:
                on_progress("verifying hot cache against huggingface.co "
                            "(downloads missing/changed files)...")
            snapshot_download(**hot_kwargs)
        except Exception as e:
            # HF exceptions can embed the token — scrub before logging.
            scrubbed = scrub_secrets(str(e), (config.HF_TOKEN,))
            log.warning("%s: hot-cache validation failed (offline? rate "
                        "limit?); settling done on the local copy: %s",
                        repo_id, scrubbed)
            # Say it in the record too (UI request: more status messages) —
            # the old code hid this fallback in the log only, so the UI
            # claimed a verified hot copy that was never checked.
            record["message"] = ("hot cache populated from the " + seed_label
                                 + "; live verification failed: "
                                 + scrub_error(scrubbed))[:200]

    def _verify_hot_local_dir(self, record: ModelRecord, repo_id: str,
                             hot_local_dir: str,
                             on_progress: Callable[[str], None] | None) -> None:
        """Re-run snapshot_download IN LOCAL_DIR MODE against the hot
        copy — the mode with teeth. (The cache-mode pass in
        _verify_hot_cache is its opposite: its per-file 'check' is a
        pointer-existence short-circuit that passes corrupt files
        without a single network call, and offline is a silent no-op.)

        Why every copied file gets the full treatment: the seed step
        REMOVES the per-file metadata from the copied artifact (see
        _seed_hot_local_dir), which makes the library's zero-network
        fast path impossible at all, so no file can be skipped — the
        approved 'actual full verification'. LFS files (etag == sha256)
        are fully hashed locally against the remote etag (content
        verification); a mismatch or missing file is re-downloaded.

        Offline (HF_HUB_OFFLINE) with a sha pin: the commit's tree
        listing in the hot dir's own
        .cache/huggingface/trees/<sha>.json (carried by the seed copy)
        enumerates the files; present files are accepted as-is (content
        UNVERIFIABLE offline) and a missing file raises
        LocalEntryNotFoundError WITHOUT naming the file (the failure
        the cache-mode pass used to hide). With no listing at all the
        library cannot enumerate the commit's files and raises.

        The revision passed is the record's COMMIT SHA when the record
        has one (remote_sha — captured at download time), else the
        tracked branch/tag (or the default branch when the record has
        none). A raw sha short-circuits revision resolution entirely,
        so the offline presence check reads the trees listing and fails
        explicitly on any missing file; a branch name instead resolves
        through refs/<branch>, and in the pinned library version that
        lookup misses, so offline + branch-pin silently skips the
        presence check: exactly the 'the check never ran' failure mode
        this function's offline no-pin message exists to surface in
        record['message']. A sha-less record (an imported local_dir,
        never downloaded through hf-ui) falls back to the branch:
        online verification still works; offline there is no commit to
        check against and the library skips the presence check (its own
        limitation).

        The sha is also the semantically safer pin: it verifies the hot
        copy against exactly what the record says it downloaded — a
        branch-name pin could pull newer remote files into the hot copy
        mid-job while record.remote_sha still names the old commit
        (state divergence).

        Failure settles the record on status='error' (the job wrapper's
        business) with the scrubbed reason — unlike the cache-mode pass
        above, a local_dir record that fails its check does NOT settle
        done: here the check IS the verification, and 'done' would
        claim a check that never passed.

        Library internals this relies on (huggingface_hub 1.31.0
        local_dir-mode semantics: the fast-path conditions, LFS
        etag==sha256 => full-file hash, the refs/<branch> trailing-
        newline read, commit-sha short-circuiting revision resolution)
        are pinned against the INSTALLED library in
        tests/unit/test_library_canary.py — re-verify there first on a
        huggingface_hub upgrade; this docstring keeps only the app-side
        consequences (Ponytail S2, themed review round 3)."""
        sha = record.get("remote_sha")
        revision = sha if (sha and SHA_RE.match(sha)) else \
            (record.get("revision") or None)
        # Security LOW-3 (themed review, round 4): job-time
        # re-validation of the record's revision for the same
        # reason as start_download's guard (offline
        # refs/<revision> file read). Sec LOW-1 (themed review,
        # round 7): now start_download's exact expression — a
        # 40-hex sha trivially passes valid_git_ref_name ([0-9a-f]
        # is a subset of [A-Za-z0-9._/-], no "..", never absolute,
        # 40 <= 255), so dropping the SHA_RE conjunct is
        # behavior-identical for strings; valid_git_ref_name is now
        # total over non-string inputs, so a hand-edited non-string
        # revision gets a clean RuntimeError refusal instead of
        # TypeError/AttributeError from SHA_RE.match.
        if revision is not None and not valid_git_ref_name(revision):
            raise RuntimeError(
                f"revision {revision!r} is not a valid git ref name "
                "(persisted value; entry validation bypassed)")
        log.info("%s: verifying hot local_dir %s (snapshot_download "
                 "local_dir mode, revision=%s)", repo_id, hot_local_dir,
                 revision or "<default>")
        from huggingface_hub import snapshot_download

        hot_kwargs = dict(
            repo_id=repo_id,
            token=config.HF_TOKEN or None,
            cache_dir=os.path.join(config.HF_HOME_HOT, "hub"),
            local_dir=hot_local_dir,
            # Same expression as start_download (F2's include-honoring
            # rule, applied to the hot side).
            allow_patterns=record.get("include") or None,
        )
        # Same conditional shape as _verify_hot_cache: a revision-less
        # call keeps the pre-revision API shape.
        if revision:
            hot_kwargs["revision"] = revision
        # Same per-file progress sink as the cold download.
        bar_cls = _progress_tqdm_class(on_progress)
        if bar_cls is not None:
            hot_kwargs["tqdm_class"] = bar_cls
        try:
            if on_progress:
                on_progress("verifying hot local_dir against "
                            "huggingface.co (downloads missing files, "
                            "content-hashes LFS files)...")
            snapshot_download(**hot_kwargs)
        except Exception as e:
            # HF exceptions can embed the token — scrub before it
            # reaches the log / the record message / the settle.
            scrubbed = scrub_secrets(str(e), (config.HF_TOKEN,))
            log.warning("%s: hot local_dir verification failed: %s",
                        repo_id, scrubbed)
            raise RuntimeError(scrubbed) from e
        # Security LOW-1: the revision passed was NOT a commit sha
        # (no remote_sha on the record) AND huggingface_hub is
        # offline (HF_HUB_OFFLINE read at CALL TIME so tests can
        # monkeypatch it) -> the branch-name path makes hf silently
        # return the existing dir (nothing checked). Say so in the
        # record message instead of settling done in silence. Only set
        # when the message is still falsy — make_hot resets
        # record["message"] to "" at its tail when empty, so the
        # make-hot path always reaches here falsy (consistent with
        # that tail reset, never clobbering an existing message).
        if not (sha and SHA_RE.match(sha)):
            from huggingface_hub import constants as _hf_constants
            if _hf_constants.HF_HUB_OFFLINE and not record.get("message"):
                # BUGS-replay L2: hf's offline branch-name path runs
                # its presence check ONLY when BOTH refs/<revision>
                # in the HOT repo dir resolves to a commit (the seed
                # mirror carries it from the cold side) AND the
                # commit's tree listing is cached in the hot dir's
                # own .cache — otherwise hf silently returns the
                # existing dir and NOTHING was checked (an
                # uncached listing makes hf 'do nothing and keep
                # returning the folder as-is'). Only claim 'skipped'
                # when we can tell that nothing ran; when the check
                # actually ran and passed, a bare done is honest.
                #
                # H2 (themed review): mirror the library's resolution
                # EXACTLY when making that call — (a) a revision-less
                # call is resolved by snapshot_download to
                # constants.DEFAULT_REVISION ("main")
                # (_snapshot_download.py), so a revision-less record
                # still has a resolvable refs/main: treat None as
                # "main" here instead of never inspecting refs (the
                # old code claimed 'pass skipped' when the mirror's
                # refs/main + listing would have run the check).
                # (b) the library reads the ref file RAW (f.read(),
                # NO strip) and uses that value VERBATIM as the
                # tree-listing filename (trees/<value>.json) — a
                # trailing newline in refs/<branch> poisons the
                # lookup ("sha\n.json" misses), so hf's presence
                # check is silently skipped. Compare the RAW value
                # against SHA_RE: claiming 'ran' for a ref the
                # library cannot index would settle done in silence —
                # exactly the dishonest-done failure mode this
                # message exists to prevent.
                ran = False
                ref_branch = revision or _hf_constants.DEFAULT_REVISION
                ref_file = os.path.join(config.HF_HOME_HOT, "hub",
                                        repo_dir_name(repo_id),
                                        "refs", ref_branch)
                try:
                    with open(ref_file, encoding="utf-8") as f:
                        ref_raw = f.read()   # RAW — exactly like the library (no strip)
                    if SHA_RE.match(ref_raw):
                        ran = os.path.isfile(os.path.join(
                            hot_local_dir, ".cache",
                            "huggingface", "trees",
                            ref_raw + ".json"))
                except OSError:
                    ran = False
                if not ran:
                    record["message"] = (
                        "offline: verification pass skipped (no commit "
                        "sha on record - branch-name resolution needs "
                        "the network or a cached refs/<branch> + "
                        "tree listing)")

    def _fix_shared_blob_links(self, hot_repo_dir: str) -> None:
        """After copytree(symlinks=True), symlink targets that resolve OUTSIDE
        the repo dir (the Xet shared-blob-store case, e.g. ../../blobs/73/<hash>
        -> <hot_home>/hub/blobs/73/<hash>) don't exist yet. Copy the matching
        file from the same relative location under the cold hub root so the
        hot repo dir becomes fully self-contained."""
        hub_hot = os.path.join(config.HF_HOME_HOT, "hub")
        hub_cold = os.path.join(config.HF_HOME_COLD, "hub")
        prefix = hot_repo_dir + os.sep
        for root, dirs, files in os.walk(hot_repo_dir):
            for f in list(files) + list(dirs):
                p = os.path.join(root, f)
                if not os.path.islink(p):
                    continue
                raw_target = os.readlink(p)
                abs_target = os.path.normpath(os.path.join(os.path.dirname(p), raw_target))
                if abs_target == hot_repo_dir or abs_target.startswith(prefix):
                    continue  # target inside the repo dir -> fine
                if os.path.exists(abs_target):
                    continue  # already present
                rel = os.path.relpath(abs_target, hub_hot)
                src = os.path.join(hub_cold, rel)
                # L-NEW-3: the repair destination must stay inside the hot
                # hub root. Benign today (the copy source must exist under
                # the cold hub root), but if huggingface_hub's symlink
                # materialization ever changes this becomes an
                # arbitrary-file-write primitive reachable from make-hot.
                if not os.path.realpath(abs_target).startswith(
                        os.path.realpath(hub_hot) + os.sep):
                    log.warning("hot cache: refusing blob repair outside "
                                "hot hub: %s", abs_target)
                    continue
                if os.path.isfile(src):
                    os.makedirs(os.path.dirname(abs_target), exist_ok=True)
                    shutil.copy2(src, abs_target)
                    log.info("hot cache: copied shared blob from cold: %s", rel)

    def unhot(self, record: ModelRecord) -> None:
        """Remove the HOT-side artifacts for this repo.

        local_dir records additionally lose their make-hot ARTIFACT —
        the plain model dir at $HOT_MODEL_ROOT/<relpath> that make_hot
        created. A record whose local_dir is itself under
        $HOT_MODEL_ROOT serves from its own dir: that is the user's
        dir, and unhot never removes it (lossless semantics)."""
        repo_id = record["repo_id"]
        # R10-H1: same case-variant resolution as make_hot's cold
        # side (the canonical lowercased path when it exists on
        # disk, else the case-insensitive on-disk match).
        # Ponytail S1 (themed review, round 4): unhot's hand-rolled
        # hot-side resolution was _resolve_cold_repo_dir pointed at
        # the hot home — the shared helper now does it (canonical-
        # when-it-exists, else on-disk match, else None = no-op).
        hot = _resolve_cold_repo_dir(repo_id, home=config.HF_HOME_HOT)
        if hot is not None and os.path.isdir(hot):
            shutil.rmtree(hot)
        local_dir = record.get("local_dir")
        if local_dir:
            # L-3/H1 job-time re-validation, now applied to the unhot
            # site (new — pre-fix unhot had NO policy gate): a poisoned
            # state.json local_dir could otherwise rmtree a reserved
            # hf-ui infrastructure path under $HOT_MODEL_ROOT. The
            # shared helper policy-gates the persisted value
            # (check_persisted_local_dir) and removes the artifact if
            # it exists (the pre-round-5 self-delete arm — derived
            # artifact == local_dir — was provably dead and deleted:
            # hot_local_dir_copy returns None exactly in that case).
            # strict=False: a policy refusal LOGS A WARNING and SKIPS
            # the artifact removal — unhot is a synchronous
            # request-path op and still settles hot=False below.
            remove_hot_local_dir_artifact(repo_id, local_dir,
                                           strict=False)
        record["hot"] = False
        # Arch Minor 9: same bookkeeping as CivitaiSource.unhot — a stale
        # hot_size_bytes would keep _enrich() re-walking the (removed)
        # hot dir or show a ghost size.
        record["hot_size_bytes"] = 0

    # -- delete -----------------------------------------------------------

    def start_delete(self, record: ModelRecord) -> None:
        # R11-BugsL1: a hand-edited state.json can carry repo_id=None (or
        # omit it) — `record["repo_id"]` then fed None into
        # repo_dir_name() -> AttributeError, the delete job settled
        # status="error", and since the DELETE route accepts error-state
        # records every retry crashed identically: the record could never
        # be deleted via the API (empirically confirmed stuck-delete
        # loop). Treat a null/missing repo_id as 'nothing to remove from
        # the HF caches'; local_dir handling below is unchanged.
        repo_id = record.get("repo_id")
        local_dir = record.get("local_dir")
        if local_dir:
            # R8-ArchM2: a poisoned state.json record could otherwise
            # rmtree hf-ui's own infrastructure dirs — a local_dir
            # INSIDE $MODEL_ROOT passes the containment check below.
            # Containment-first (inside check_persisted_local_dir) keeps
            # the existing error message for outside-root paths unchanged.
            # H1 (themed project-wide review): the re-check is the
            # shared job-time policy function (checks the value AS
            # STORED — pre-H1 byte-identical semantics), raised BEFORE
            # rmtree.
            verdict = check_persisted_local_dir(local_dir,
                                               require_rm_safe=True)
            if not verdict.ok:
                if verdict.kind == "containment":
                    raise RuntimeError(
                        f"refusing to delete {local_dir}: not under MODEL_ROOT or HOT_MODEL_ROOT")
                # Arch F-3 (themed review, round 4): the F1 inverse
                # predicate (round 2) is now AN ARM of the shared policy
                # function (require_rm_safe=True) — the same condition and
                # the same message, composed in one place instead of
                # here-by-hand.
                if verdict.kind == "invalid":
                    raise RuntimeError(
                        f"refusing to delete {local_dir}: not a usable path "
                        "(invalid bytes in persisted value)")
                if verdict.kind == "reserved_ancestor":
                    infra = find_reserved_infra_in(local_dir)
                    raise RuntimeError(
                        f"refusing to delete {local_dir}: it would destroy "
                        f"the reserved hf-ui infrastructure path {infra}")
                raise RuntimeError(
                    f"refusing to delete {local_dir}: reserved hf-ui "
                    "infrastructure path")
            # Security-LOW-1 (themed review, round 3): the
            # artifact-side pure-config refusals (re-run AFTER this
            # rmtree by the strict backstop inside
            # remove_hot_local_dir_artifact) now ALSO run BEFORE the
            # source-dir rmtree — pre-round-3 they could only fire
            # after local_dir was already gone ("destroyed files,
            # then refused"). Unreachable via the API today (the
            # job-layer pre-gate in workflows runs the identical
            # checks first); this removes the failure mode for future
            # entry points that skip the pre-gate.
            artifact_pre = hot_local_dir_copy(local_dir)
            # Ponytail D2 (themed review, round 5): the `!= local_dir`
            # comparison was vacuous — hot_local_dir_copy returns
            # None exactly in the equality case, so the is-not-None
            # check alone suffices.
            if artifact_pre is not None:
                collision = reserved_infra_collision(artifact_pre)
                if collision is not None:
                    if config.is_reserved_model_path(artifact_pre):
                        raise RuntimeError(
                            f"refusing to delete {artifact_pre}: "
                            "reserved hf-ui infrastructure path")
                    raise RuntimeError(
                        f"refusing to delete {artifact_pre}: it would "
                        "destroy the reserved infrastructure path "
                        f"{collision}")
            if os.path.isdir(local_dir):
                log.info("%s: deleting local_dir %s", repo_id or "?", local_dir)
                shutil.rmtree(local_dir)
            # The make-hot ARTIFACT (the plain model dir under
            # $HOT_MODEL_ROOT) is part of 'delete everything' too.
            # S2: shared with unhot() via remove_hot_local_dir_artifact
            # (strict=True keeps this site's RAISE-on-refusal semantics
            # with the pre-existing exact messages). The helper
            # re-runs the policy gate on the SAME local_dir — double-
            # gate, an idempotent check: the gate above stays exactly
            # where it is (before rmtree(local_dir) itself) because a
            # refusal must precede BOTH rmtrees; the helper's gate
            # only protects the artifact step.
            remove_hot_local_dir_artifact(repo_id or "?", local_dir,
                                           strict=True)
        # R10-H1: remove EVERY case variant on both sides — the
        # lowercased-only rmtree left orphaned bytes next to the
        # removed record. R11-BugsL1: only run this when repo_id is
        # truthy (repo_dir_name(None) raises; nothing to remove when
        # the record carries no repo id).
        if repo_id:
            # Hot side FIRST: if the hot rmtree fails (EACCES on a
            # root-owned/read-only hot volume — the same failure class
            # as the make-hot permission-denied reports), the COLD copy
            # is still intact and a later retry can succeed. The old
            # cold-then-hot order removed the cold copy and THEN failed,
            # destroying the only complete copy on a recoverable error.
            for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
                for d in hf_repo_dirs_on_disk(home, repo_id):
                    log.info("%s: removing cache dir %s", repo_id, d)
                    shutil.rmtree(d)
            # The repo's lock-file sidecar (hub/.locks/models--org--repo)
            # is part of 'delete everything': hf leaves per-file .lock
            # entries behind, and a same-repo re-import would share
            # stale locks with the deleted generation. Non-critical —
            # a failure here must not fail the delete.
            #
            # Tests #7 observation, fixed this round: that sentence now
            # covers the ENUMERATION itself, not just the rmtree under
            # it. Pre-fix os.listdir(locks_root) was unguarded (its
            # sibling hf_repo_dirs_on_disk has guarded its own listdir
            # since R10-H1), so one unreadable .locks raised out of
            # start_delete AFTER local_dir and the cache dirs were
            # already removed: the job settled status="error", the
            # record stayed hot, and every retry failed identically —
            # a failed delete for the cleanup the comment calls
            # non-critical. Degrade per-directory: an unreadable lock
            # root makes THAT home's sweep a no-op (the stale locks
            # survive, invisible to a sweep that cannot see them) while
            # the other home's sweep still runs. Pinned by
            # test_refused_not_crashed.
            # test_unreadable_locks_root_must_not_fail_the_delete.
            for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
                locks_root = os.path.join(home, "hub", ".locks")
                if not os.path.isdir(locks_root):
                    continue
                target = repo_dir_name(repo_id).lower()
                with contextlib.suppress(OSError):
                    for entry in os.listdir(locks_root):
                        if entry.lower() != target:
                            continue
                        p = os.path.join(locks_root, entry)
                        log.info("%s: removing lock dir %s", repo_id, p)
                        shutil.rmtree(p, ignore_errors=True)
        record["hot"] = False

    # -- size -------------------------------------------------------------

    def record_size(self, record: ModelRecord) -> int | None:
        """Size of the record's on-disk repo contents.

        R12-SecL4 + round-13 H-2: int | None, and EVERY path delegates
        to hf_repo_size() for the unmeasurable (falsy or non-sha) head
        answer. Pre-round-13 the case-variant branch below was a
        hand-rolled fork that returned 0 where hf_repo_size() returns
        None — the exact 'persisted 0 displays "0 B" forever' bug class
        R12-SecL4 fixed in the canonical path, still live in the fork
        (round-13 Ponytail S2: 'a live correctness inconsistency, not
        just duplication'). The fork is gone: both branches now share
        hf_repo_size() on the resolved on-disk dir."""
        repo_id = record["repo_id"]
        local_dir = record.get("local_dir")
        if local_dir and os.path.isdir(local_dir):
            return dir_size(local_dir)
        head = record.get("remote_sha") or hf_head_commit(repo_id)
        # R8-F4 (residual): the import route may have resolved a case-
        # VARIANT on-disk dir (original-case download on a case-sensitive
        # FS) while tracking the lowercased id — measure the actual
        # on-disk dir when the lowercased one is absent.
        cold_dir = hf_repo_cache_dir(config.HF_HOME_COLD, repo_id)
        if not os.path.isdir(cold_dir):
            on_disk = hf_repo_dir_on_disk(config.HF_HOME_COLD, repo_id)
            if on_disk is not None:
                cold_dir = on_disk
        return hf_repo_size(cold_dir, head)

    def hot_size(self, record: ModelRecord) -> int | None:
        """Hot-side size: the hot home's repo dir at the record's head.

        Round-13 (Arch Medium-1): moved here from the stats layer's
        `if src == "huggingface"` branch — the dispatch (sizes.hot_size)
        has no provider-specific branches anymore. R12-SecL4 semantics
        apply via hf_repo_size(): None for an unmeasurable head (never
        a persisted fake 0). A record with no repo_id at all
        (hand-edited state.json) is unmeasurable too — the old
        stats-layer fall-through reported a measured 0 there.

        local_dir records serve from the plain model dir at
        $HOT_MODEL_ROOT/<relpath> (or from their own dir when already
        under $HOT_MODEL_ROOT) — NOT an HF cache repo dir — so measure
        that dir instead. None when the hot copy does not exist
        (never made hot / unhot'd) or the local_dir is a poisoned
        outside-root value: the unmeasurable convention, never a fake
        0."""
        repo_id = record.get("repo_id")
        if not repo_id:
            return None
        local_dir = record.get("local_dir")
        # Security-LOW-2 (themed review, round 3): non-string
        # local_dir (hand-edited state.json) is unmeasurable, not a
        # 500 — the derivation helper also guards; the convention
        # here is the same as the sibling consumers.
        if isinstance(local_dir, str) and local_dir:
            hot_ld = hot_local_dir_for(local_dir)
            if hot_ld is None or not os.path.isdir(hot_ld):
                return None
            return dir_size(hot_ld)
        head = record.get("remote_sha") or hf_head_commit(repo_id)
        return hf_repo_size(hf_repo_cache_dir(config.HF_HOME_HOT, repo_id),
                            head)

    # ------------------------------------------------------------------
    # Discovery contract (Arch #3, themed review, Medium): the HF cache
    # layout — hub listing, 'models--' identity, refs head, per-head
    # size — answered behind the ABC. discovery.py used to import
    # hf_head_commit / hf_head_commit_dir / hf_repo_cache_dir /
    # hf_repo_dir_on_disk / hf_repo_size / remote_head_commit directly
    # (six of its seven concrete imports); a third provider now needs
    # only ModelSource, and these methods are where the poll/list/import
    # path reaches HF knowledge. `measure` / `services` are the
    # caller-supplied bags (base.py docstrings) — the TTL/patched seams
    # stay on the caller's side, the LAYOUT stays here.
    # ------------------------------------------------------------------

    def discover_roots(self) -> tuple[str, str] | None:
        # The two hub roots discover_untracked() lists (read from config
        # at call time — the same values the inline loop used).
        return (os.path.join(config.HF_HOME_COLD, "hub"),
                os.path.join(config.HF_HOME_HOT, "hub"))

    def owns_dir_entry(self, name: str) -> bool:
        return name.startswith("models--")

    def is_tracked_dir(self, name: str, tracked: dict) -> bool:
        # Review Arch m8 / Security L-4: match tracked record-ids FIRST.
        # The naive inverse ("--" -> "/") is lossy for repo names that
        # contain "--" themselves; reversing such a dir fabricates a
        # repo id that imports "successfully" as a permanently dead
        # record.
        # R10-H1: a case-variant on-disk dir (original-case download on
        # a case-sensitive FS, the flow R8-F4's import now enables)
        # would otherwise stay listed as discovered next to its tracked
        # twin forever — re-import -> 409, and a "deleted" model
        # resurrects on the next poll (ghost loop). tracked ids and
        # repo_ids are lowercase by construction -> lowercase the
        # on-disk side.
        if name[len("models--"):].lower() in tracked.get("ids", ()):
            return True
        repo_id = name[len("models--"):].replace("--", "/", 1)
        return repo_id.lower() in tracked.get("repo_ids", ())

    def discover_row(self, name: str, *, cold_root: str, hot: bool,
                     measure: DiscoverMeasure) -> dict:
        repo_id = name[len("models--"):].replace("--", "/", 1)
        # R6-P1: TTL-cached — re-reading every untracked repo's refs
        # head on every 5-15 s poll was the one uncached per-poll disk
        # access that scales with library size (NFS/SMB $MODEL_ROOT).
        head = measure.head_commit(repo_id)
        return {
            "source": "huggingface",
            "cache_dir": name,
            "repo_id": repo_id,
            # HP-3: TTL-cached so the 5 s poll does not re-walk
            # untracked repos every cycle.
            "size_bytes": measure.repo_size(config.HF_HOME_COLD,
                                            repo_id, head),
            # Round-13 Perf F-2: the flag rides in the cached tuple.
            "hot": hot,
        }

    def import_discovered(self, *, source: str, repo_id: str | None,
                          model_dir: str | None,
                          services: ImportServices,
                          ) -> tuple[dict | None, str | None,
                                     ImportRefusal | None]:
        """Cache-mode import: track a repo already present in the cold
        HF cache (import_one's destination-dir `local_dir` variant is a
        documented exception that stays in discovery.py — a local_dir
        record is an HF serving-mode schema feature, not a layout
        claim). import_one has already format-checked + lowercased
        `repo_id` for the local_dir dispatch; re-checked here so the
        hook is correct standalone."""
        if not repo_id or "/" not in repo_id:
            return None, None, ImportRefusal("repo_id 'org/repo' required",
                                             400)
        # R6-B5: HF repo ids are case-insensitive — canonicalize after
        # the format check so a client cannot fabricate a case-variant
        # twin of a tracked repo (record id + cache dir are
        # case-sensitive).
        repo_id = repo_id.lower()
        # Arch m10: verify the repo actually exists in the local cold
        # cache before tracking it — otherwise a client could fabricate
        # status="done" records for repos that are not on disk.
        cache_dir = hf_repo_cache_dir(config.HF_HOME_COLD, repo_id)
        if not os.path.isdir(cache_dir):
            # R8-F4: on a case-sensitive FS the on-disk dir keeps the
            # ORIGINAL case (a download outside hf-ui) — match it the
            # way discovery lists it, then track the canonical
            # (lowercased) id.
            cache_dir = hf_repo_dir_on_disk(config.HF_HOME_COLD, repo_id)
            if cache_dir is None:
                return None, None, ImportRefusal(
                    f"repo {repo_id} not found in the local HF "
                    f"cache", 400)
        mid = record_id_for("huggingface", repo_id=repo_id)
        if services.get_record(mid):
            return None, None, ImportRefusal(
                f"model already tracked: {mid}", 409)
        return (
            {"id": mid, "source": "huggingface", "name": repo_id,
             "repo_id": repo_id, "status": "done",
             "message": "imported (pre-existing model)",
             # R8-F4: read the refs head from the ACTUAL on-disk dir (the
             # lowercased path may not exist on a case-sensitive FS) —
             # through the caller's bag, whose binding of discovery's
             # hf_head_commit_dir is the green pins' monkeypatch point
             # (ImportServices docstring, base.py).
             "remote_sha": services.head_commit_at_dir(cache_dir)},
            f"HF model: {repo_id}",
            None,
        )

    # -- dispatcher surface ------------------------------------------------
    # Arch #3: discovery.py's five remaining hf_*/remote_head_commit
    # module-level NAMES are compatibility shims whose green pins
    # (tests/api/test_poll_perf.py, test_import_all.py,
    # tests/unit/test_round12_pins.py, test_dest_dirs.py — all patch
    # THOSE names on the discovery module) replace the SHIM, so the
    # unpatched path only reaches the functions above through these
    # methods + the registry. When those pins move onto hook-level
    # patches the shims and this surface retire together.

    def local_head_commit(self, repo_id: str) -> str | None:
        return hf_head_commit(repo_id)

    def local_head_commit_at_dir(self, repo_dir: str) -> str | None:
        return hf_head_commit_dir(repo_dir)

    def repo_cache_dir(self, home: str, repo_id: str) -> str:
        return hf_repo_cache_dir(home, repo_id)

    def repo_size_at(self, repo_dir: str,
                     head_commit: str | None) -> int | None:
        return hf_repo_size(repo_dir, head_commit)

    def remote_head(self, repo_id: str,
                    revision: str | None = None) -> str | None:
        return remote_head_commit(repo_id, revision)
