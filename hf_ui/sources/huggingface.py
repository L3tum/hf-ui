"""Hugging Face source: snapshot_download into the cold cache, make-hot via
copytree + shared-blob repair + a hot-cache snapshot_download run."""
import logging
import os
import shutil

from .. import config, state, stats
from ..util import SHA_RE, dir_size, iso_value
from .base import ModelSource, is_safe_model_path, repo_dir_name

log = logging.getLogger("hf_ui.huggingface")


def _downloaded_commit_sha(repo_id: str, result) -> str | None:
    """Commit sha of what snapshot_download just wrote.

    Prefer the local refs/main (authoritative for what we have on disk),
    fall back to extracting the sha from the return value (huggingface-hub
    ==1.31.0 returns the snapshot dir path in cache-only mode).
    """
    sha = stats.hf_head_commit(repo_id)
    # S2: shared validator (util.SHA_RE), not a local copy.
    if sha and SHA_RE.match(sha):
        return sha
    base = os.path.basename(os.path.normpath(str(result or "")))
    return base if SHA_RE.match(base) else None


class HuggingFaceSource(ModelSource):

    # -- resolution ------------------------------------------------------

    def resolve(self, name, local_dir=None, include=None) -> dict:
        name = (name or "").strip()
        parts = name.split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError("expected '<org>/<repo>' for Hugging Face models")
        return {"repo_id": name, "name": name}

    # -- download ---------------------------------------------------------

    def start_download(self, record: dict):
        from huggingface_hub import HfApi, snapshot_download

        repo_id = record["repo_id"]
        local_dir = record.get("local_dir") or None
        if local_dir and not is_safe_model_path(local_dir):
            # L-3: the add-route validated this once; re-check at download
            # time so a record written/imported with a poisoned local_dir
            # cannot bypass the route check.
            raise RuntimeError(f"local_dir {local_dir} is not inside a "
                               "managed root")
        log.info("%s: starting snapshot_download (local_dir=%s include=%s)",
                 repo_id, local_dir, record.get("include"))
        result = snapshot_download(
            repo_id=repo_id,
            token=config.HF_TOKEN or None,
            local_dir=local_dir,
            allow_patterns=record.get("include") or None,
        )
        info_sha = None
        try:
            api = HfApi(token=config.HF_TOKEN or None)
            info = api.repo_info(repo_id)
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
        record["downloaded_at"] = state.now_iso()
        record["message"] = ""
        log.info("%s: download done (commit %s)", repo_id, record["remote_sha"])

    # -- make hot ---------------------------------------------------------

    def make_hot(self, record: dict):
        repo_id = record["repo_id"]
        cold = os.path.join(config.HF_HOME_COLD, "hub", repo_dir_name(repo_id))
        hot = os.path.join(config.HF_HOME_HOT, "hub", repo_dir_name(repo_id))
        if not os.path.isdir(cold):
            raise RuntimeError(f"cold cache dir missing: {cold}")
        os.makedirs(os.path.dirname(hot), exist_ok=True)
        log.info("%s: copying %s -> %s", repo_id, cold, hot)
        shutil.copytree(cold, hot, symlinks=True, dirs_exist_ok=True)
        self._fix_shared_blob_links(hot)
        log.info("%s: verifying hot cache (snapshot_download with cache_dir=%s)",
                 repo_id, os.path.join(config.HF_HOME_HOT, "hub"))
        # Re-run snapshot_download against the HOT cache so anything missing
        # or corrupt gets (re)downloaded there. cache_dir= overrides the
        # process-wide HF_HOME (= cold cache) set at import time, so this
        # works in-process — no subprocess needed.
        from huggingface_hub import snapshot_download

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

    def unhot(self, record: dict):
        hot = os.path.join(config.HF_HOME_HOT, "hub", repo_dir_name(record["repo_id"]))
        if os.path.isdir(hot):
            shutil.rmtree(hot)
        record["hot"] = False
        # Arch Minor 9: same bookkeeping as CivitaiSource.unhot — a stale
        # hot_size_bytes would keep _enrich() re-walking the (removed)
        # hot dir or show a ghost size.
        record["hot_size_bytes"] = 0

    # -- delete -----------------------------------------------------------

    def start_delete(self, record: dict):
        repo_id = record["repo_id"]
        local_dir = record.get("local_dir")
        if local_dir:
            if not is_safe_model_path(local_dir):
                raise RuntimeError(
                    f"refusing to delete {local_dir}: not under MODEL_ROOT or HOT_MODEL_ROOT")
            if os.path.isdir(local_dir):
                shutil.rmtree(local_dir)
        for home in (config.HF_HOME_COLD, config.HF_HOME_HOT):
            d = os.path.join(home, "hub", repo_dir_name(repo_id))
            if os.path.isdir(d):
                shutil.rmtree(d)
        record["hot"] = False

    # -- size -------------------------------------------------------------

    def record_size(self, record: dict) -> int:
        repo_id = record["repo_id"]
        local_dir = record.get("local_dir")
        if local_dir and os.path.isdir(local_dir):
            return dir_size(local_dir)
        head = record.get("remote_sha") or stats.hf_head_commit(repo_id)
        return stats.hf_repo_size(config.HF_HOME_COLD, repo_id, head)
