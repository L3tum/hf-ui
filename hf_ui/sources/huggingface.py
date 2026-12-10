"""Hugging Face source: snapshot_download into the cold cache, make-hot via
copytree + shared-blob repair + a hot-cache snapshot_download run
(destination-dir records seed the hot cache from their local_dir instead)."""
import logging
import os
import shutil
from collections.abc import Callable
from typing import TYPE_CHECKING

from .. import config
from ..local_dir import check_persisted_local_dir
from ..records import ModelRecord

# R6-Arch-1: now_iso() moved to util.py (leaf clock utility).
from ..util import SHA_RE, dir_size, iso_value, now_iso, scrub_error, scrub_secrets
from .base import ModelSource, repo_dir_name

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
    """Head commit of a repo in the cold cache (the local refs head)."""
    repo_dir = hf_repo_cache_dir(config.HF_HOME_COLD, repo_id)
    # R8-F4: a case-variant on-disk dir (a download outside hf-ui on a
    # case-sensitive FS) keeps the original case — the lowercased path
    # hf_repo_cache_dir() derives does not exist. Resolve it the same
    # way the import route does, so refs-based head lookup works for
    # case-variant repos too (not just the exact lowercased path).
    if not os.path.isdir(repo_dir):
        on_disk = hf_repo_dir_on_disk(config.HF_HOME_COLD, repo_id)
        if on_disk is None:
            return None
        repo_dir = on_disk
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
        """Populate the HOT cache for this repo.

        Mechanism (UI request: make-hot must behave like
        'HF_HOME=$HOT_MODEL_ROOT hf download <repo>'): copy the cold
        cache into the hot root as an instant base, then run a REAL
        snapshot_download against the hot cache — that pass HEAD-checks
        every file's etag and downloads anything missing or changed,
        exactly what `hf download` does; unchanged blobs are skipped by
        hf itself (a full re-download of terabytes would be pure waste).
        Only when the download pass fails (offline / rate-limited) does
        the make-hot settle on the copied files — with the failure said
        OUT LOUD in the record message instead of hiding in the log.

        local_dir records (lifts the Arch m4 refusal): the files live in
        the user's destination dir, not the cold cache, so the seed copy
        comes from THERE — real files copied under
        snapshots/<downloaded commit sha>/ + refs/<ref> written, which
        is a valid HF cache layout the verification pass then finds
        complete (it downloads nothing unless the remote head moved).
        The local_dir itself is never modified: unhot/delete keep their
        lossless semantics and updates keep their incremental
        HEAD-per-file re-run."""
        repo_id = record["repo_id"]
        hot = os.path.join(config.HF_HOME_HOT, "hub", repo_dir_name(repo_id))
        local_dir = record.get("local_dir")
        os.makedirs(os.path.dirname(hot), exist_ok=True)
        if local_dir:
            self._seed_hot_from_local_dir(record, local_dir, hot, on_progress)
            seed_label = "local_dir copy"
        else:
            cold = os.path.join(config.HF_HOME_COLD, "hub",
                                repo_dir_name(repo_id))
            if not os.path.isdir(cold):
                # R10-H1: a case-variant cold dir (original-case download on
                # a case-sensitive FS) used to make make_hot fail
                # permanently.
                on_disk = hf_repo_dir_on_disk(config.HF_HOME_COLD, repo_id)
                if on_disk is None:
                    raise RuntimeError(f"cold cache dir missing: {cold}")
                cold = on_disk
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

    def _seed_hot_from_local_dir(self, record: ModelRecord, local_dir: str,
                                 hot: str,
                                 on_progress: Callable[[str], None] | None) -> None:
        """Seed the hot cache from a local_dir record's destination dir.

        local_dir materialization writes REAL files under the repo's
        directory structure — no blobs/, no snapshot symlinks — so the
        seed copies them verbatim into snapshots/<sha>/ (the one slot
        cache resolution looks in) and writes refs/<ref> -> sha so
        OFFLINE consumers can resolve the cache at all. The verification
        pass in _verify_hot_cache then HEAD-checks the seeded files and
        downloads only what actually differs from the remote head — the
        same cheap-skip behavior the cold-path copy gets from hf's blob
        cache.

        The COPY is deliberate (never a move): unhot/delete keep their
        lossless semantics (the user's dir survives unhot) and updates
        keep their incremental HEAD-per-file re-run against the still-
        existing local_dir.

        The sha comes from the download-time capture (record.remote_sha
        — recorded precisely because local_dir mode leaves no resolvable
        refs in the cold cache). Without it there is no honest snapshot
        dir to seed, so the failure is loud instead of an empty hot copy.

        Re-validation mirrors start_download: a hand-edited state.json
        can carry a poisoned local_dir, and this copy would propagate it
        into the hot cache."""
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
            raise RuntimeError(f"local_dir missing: {local_dir}")
        sha = record.get("remote_sha") or ""
        if not SHA_RE.match(sha):
            raise RuntimeError("no downloaded commit sha on record; cannot "
                               "seed the hot cache from local_dir")
        snap_dir = os.path.join(hot, "snapshots", sha)
        if on_progress:
            on_progress("copying local_dir files into the hot cache...")
        log.info("%s: seeding hot cache from local_dir %s -> %s",
                 repo_id, local_dir, snap_dir)
        shutil.copytree(local_dir, snap_dir, symlinks=True, dirs_exist_ok=True)
        self._write_hot_refs(hot, record.get("revision"), sha)

    def _write_hot_refs(self, hot: str, revision: str | None,
                        sha: str) -> None:
        """Write refs/<ref> -> sha for the seeded snapshot.

        refs/main is the default resolution path for offline consumers;
        a revision-pinned record additionally gets refs/<revision> (hf
        resolves branch/tag refs through the same file). Existing ref
        files are never clobbered: another record of the same repo may
        already own the hot dir, and a successful verification pass
        re-points refs at the remote head anyway."""
        refs = ["main"]
        if revision and revision != "main":
            refs.append(revision)
        for ref in refs:
            # A ref name is '/'-joined path components under refs/;
            # refuse anything that would traverse out of it (hand-edited
            # state.json again — same paranoia class as the local_dir
            # re-validation above).
            parts = ref.split("/")
            if any(p in ("", ".", "..") or "\\" in p or "\x00" in p
                   for p in parts):
                log.warning("%s: refusing unsafe ref name %r",
                            os.path.basename(hot), ref)
                continue
            ref_path = os.path.join(hot, "refs", *parts)
            if os.path.exists(ref_path):
                continue
            os.makedirs(os.path.dirname(ref_path), exist_ok=True)
            with open(ref_path, "w", encoding="utf-8") as f:
                f.write(sha + "\n")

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
        if record.get("revision"):
            hot_kwargs["revision"] = record["revision"]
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
        repo_id = record["repo_id"]
        hot = os.path.join(config.HF_HOME_HOT, "hub", repo_dir_name(repo_id))
        if not os.path.isdir(hot):
            # R10-H1: same case-variant resolution as make_hot's cold
            # side (fall back to the lowercased path when nothing
            # exists).
            on_disk = hf_repo_dir_on_disk(config.HF_HOME_HOT, repo_id)
            if on_disk:
                hot = on_disk
        if os.path.isdir(hot):
            shutil.rmtree(hot)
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
            verdict = check_persisted_local_dir(local_dir)
            if not verdict.ok:
                if verdict.kind == "containment":
                    raise RuntimeError(
                        f"refusing to delete {local_dir}: not under MODEL_ROOT or HOT_MODEL_ROOT")
                raise RuntimeError(
                    f"refusing to delete {local_dir}: reserved hf-ui "
                    "infrastructure path")
            if os.path.isdir(local_dir):
                log.info("%s: deleting local_dir %s", repo_id or "?", local_dir)
                shutil.rmtree(local_dir)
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
            for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
                locks_root = os.path.join(home, "hub", ".locks")
                if not os.path.isdir(locks_root):
                    continue
                target = repo_dir_name(repo_id).lower()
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
        stats-layer fall-through reported a measured 0 there."""
        repo_id = record.get("repo_id")
        if not repo_id:
            return None
        head = record.get("remote_sha") or hf_head_commit(repo_id)
        return hf_repo_size(hf_repo_cache_dir(config.HF_HOME_HOT, repo_id),
                            head)
