"""Hugging Face source: snapshot_download into the cold cache, make-hot via
copytree + shared-blob repair + a hot-cache snapshot_download run."""
import logging
import os
import shutil

from .. import config
from ..records import ModelRecord

# R6-Arch-1: now_iso() moved to util.py (leaf clock utility).
from ..util import SHA_RE, dir_size, iso_value, now_iso, scrub_error, scrub_secrets
from .base import ModelSource, is_safe_model_path, repo_dir_name

log = logging.getLogger("hf_ui.huggingface")


# ---------------------------------------------------------------------------
# Cache-layout helpers
# (Arch Major 1: moved from stats.py — the HF cache layout is HF-source
# knowledge, not stats knowledge; stats.py re-exports them for now)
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


def hf_repo_size(home: str, repo_id: str, head_commit: str | None) -> int | None:
    """Size of the repo's current snapshot dir (the 'measured' size
    the UI shows).

    R11-BugsL4: a FALSY head_commit is 'unmeasurable', so this returns
    None (not 0) — the documented contract of stats.record_size()
    ('returns None -- not 0 -- when the size cannot be measured'); a
    stored/persisted 0 would be read as a *measured* zero and stop
    every future re-walk.

    Shared-blob symlinks count once: dedup by (st_dev, st_ino) --
    same semantics as util.dir_size(), which this now delegates to
    (review Simplify S1)."""
    if not head_commit:
        return None
    # L-1: refuse non-sha head values (see util.SHA_RE).
    if not SHA_RE.match(head_commit):
        log.warning("hf_repo_size: %r is not a git sha; refusing to "
                    "measure", head_commit)
        return 0
    return dir_size(os.path.join(hf_repo_cache_dir(home, repo_id),
                                "snapshots", head_commit))


# One HfApi client per process (Arch M2: check-all used to construct one
# per model). Lazy so importing this module does not import
# huggingface_hub.
_HF_API = None


def _hf_api():
    global _HF_API
    if _HF_API is None:
        from huggingface_hub import HfApi
        _HF_API = HfApi(token=config.HF_TOKEN or None)
    return _HF_API


def _downloaded_commit_sha(repo_id: str, result) -> str | None:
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

    def resolve(self, name) -> dict:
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

    def start_download(self, record: ModelRecord):
        from huggingface_hub import snapshot_download

        repo_id = record["repo_id"]
        local_dir = record.get("local_dir") or None
        if local_dir and not is_safe_model_path(local_dir):
            # L-3: the add-route validated this once; re-check at download
            # time so a record written/imported with a poisoned local_dir
            # cannot bypass the route check.
            raise RuntimeError(f"local_dir {local_dir} is not inside a "
                               "managed root")
        if local_dir and config.is_reserved_model_path(local_dir):
            # R8-ArchM2: the route check is bypassed by a poisoned
            # state.json — this is the job-time last line of defense
            # (L-3's containment re-check alone would pass a local_dir
            # INSIDE $MODEL_ROOT, e.g. hf-ui's own civitai root).
            # Fires BEFORE snapshot_download is invoked.
            raise RuntimeError(
                f"local_dir {local_dir} is a reserved hf-ui "
                "infrastructure path")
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
        result = snapshot_download(
            repo_id=dl_repo_id,
            token=config.HF_TOKEN or None,
            cache_dir=os.path.join(config.HF_HOME_COLD, "hub"),
            local_dir=local_dir,
            allow_patterns=record.get("include") or None,
        )
        info_sha = None
        try:
            # Perf P2: process-wide HfApi singleton — no fresh client
            # per download.
            info = _hf_api().repo_info(repo_id)
            info_sha = getattr(info, "sha", None)
            record["publish_date"] = iso_value(getattr(info, "created_at", None))
            record["remote_last_modified"] = iso_value(getattr(info, "last_modified", None))
        except Exception:
            log.warning("%s: repo_info() failed, publish_date unknown", repo_id)
        # Prefer the local refs/main (authoritative for what we have on disk);
        # in local_dir mode the cache may lack refs, so fall back to the
        # remote head sha captured at download time, then the return value.
        record["remote_sha"] = (
            _downloaded_commit_sha(repo_id, result) or info_sha
        )
        record["status"] = "done"
        record["downloaded_at"] = now_iso()   # R6-Arch-1: util clock
        record["message"] = ""
        log.info("%s: download done (commit %s)", repo_id, record["remote_sha"])

    # -- update check (Arch Major 1/3: moved from stats._check_hf) -------

    def check_for_updates(self, record: ModelRecord):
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
            info = _hf_api().repo_info(repo_id)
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
        record["update_available"] = (info.sha != baseline) if baseline else None

    # -- make hot ---------------------------------------------------------

    def make_hot(self, record: ModelRecord):
        repo_id = record["repo_id"]
        cold = os.path.join(config.HF_HOME_COLD, "hub", repo_dir_name(repo_id))
        hot = os.path.join(config.HF_HOME_HOT, "hub", repo_dir_name(repo_id))
        if not os.path.isdir(cold):
            # R10-H1: a case-variant cold dir (original-case download on
            # a case-sensitive FS) used to make make_hot fail
            # permanently.
            on_disk = hf_repo_dir_on_disk(config.HF_HOME_COLD, repo_id)
            if on_disk is None:
                raise RuntimeError(f"cold cache dir missing: {cold}")
            cold = on_disk
        os.makedirs(os.path.dirname(hot), exist_ok=True)
        log.info("%s: copying %s -> %s", repo_id, cold, hot)
        shutil.copytree(cold, hot, symlinks=True, dirs_exist_ok=True)
        self._fix_shared_blob_links(hot)
        log.info("%s: verifying hot cache (snapshot_download with cache_dir=%s)",
                 repo_id, os.path.join(config.HF_HOME_HOT, "hub"))
        # Re-run snapshot_download against the HOT cache so anything missing
        # or corrupt gets (re)downloaded there. cache_dir= pins the cache
        # root per call (Arch Minor 4: no process-wide HF_HOME env
        # mutation), so this works in-process — no subprocess needed.
        from huggingface_hub import snapshot_download

        # R6-Arch-4: this validation pass is network-bound — offline or
        # rate-limited runs raise here even though the copytree above
        # already produced a complete local copy (asymmetric failure vs
        # the purely-local Civitai make-hot). The networked repair run
        # happens first; only ITS failure degrades to a warning, and
        # make-hot still settles done — not error — on the local copy.
        try:
            snapshot_download(
                repo_id=repo_id,
                token=config.HF_TOKEN or None,
                cache_dir=os.path.join(config.HF_HOME_HOT, "hub"),
                # F2: honor the record's include filter on the hot side too —
                # without it this run pulled the ENTIRE repo into the hot
                # cache, including files the user excluded from the cold copy.
                # Same expression as start_download.
                allow_patterns=record.get("include") or None,
            )
        except Exception as e:
            # HF exceptions can embed the token — scrub before logging.
            log.warning("%s: hot-cache validation failed (offline? rate "
                        "limit?); settling done on the local copy: %s",
                        repo_id, scrub_secrets(str(e), (config.HF_TOKEN,)))
        record["hot"] = True
        record["status"] = "done"
        record["message"] = ""
        log.info("%s: hot copy complete", repo_id)

    def _fix_shared_blob_links(self, hot_repo_dir: str):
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

    def unhot(self, record: ModelRecord):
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

    def start_delete(self, record: ModelRecord):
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
            if not is_safe_model_path(local_dir):
                raise RuntimeError(
                    f"refusing to delete {local_dir}: not under MODEL_ROOT or HOT_MODEL_ROOT")
            if config.is_reserved_model_path(local_dir):
                # R8-ArchM2: a poisoned state.json record could otherwise
                # rmtree hf-ui's own infrastructure dirs — a local_dir
                # INSIDE $MODEL_ROOT passes the containment check above.
                # Containment-first keeps the existing error message for
                # outside-root paths unchanged.
                raise RuntimeError(
                    f"refusing to delete {local_dir}: reserved hf-ui "
                    "infrastructure path")
            if os.path.isdir(local_dir):
                shutil.rmtree(local_dir)
        # R10-H1: remove EVERY case variant on both sides — the
        # lowercased-only rmtree left orphaned bytes next to the
        # removed record. R11-BugsL1: only run this when repo_id is
        # truthy (repo_dir_name(None) raises; nothing to remove when
        # the record carries no repo id).
        if repo_id:
            for home in (config.HF_HOME_COLD, config.HF_HOME_HOT):
                for d in hf_repo_dirs_on_disk(home, repo_id):
                    shutil.rmtree(d)
        record["hot"] = False

    # -- size -------------------------------------------------------------

    def record_size(self, record: ModelRecord) -> int:
        repo_id = record["repo_id"]
        local_dir = record.get("local_dir")
        if local_dir and os.path.isdir(local_dir):
            return dir_size(local_dir)
        head = record.get("remote_sha") or hf_head_commit(repo_id)
        # R8-F4 (residual): the import route may have resolved a case-
        # VARIANT on-disk dir (original-case download on a case-sensitive
        # FS) while tracking the lowercased id — the lowercased path
        # hf_repo_size() derives does not exist, so it would report 0
        # bytes for a repo that is fully on disk. Measure the actual
        # on-disk dir when the lowercased one is absent.
        cold_dir = hf_repo_cache_dir(config.HF_HOME_COLD, repo_id)
        if not os.path.isdir(cold_dir):
            on_disk = hf_repo_dir_on_disk(config.HF_HOME_COLD, repo_id)
            if on_disk is not None and head and SHA_RE.match(head):
                return dir_size(os.path.join(on_disk, "snapshots", head))
            return 0
        return hf_repo_size(config.HF_HOME_COLD, repo_id, head)
