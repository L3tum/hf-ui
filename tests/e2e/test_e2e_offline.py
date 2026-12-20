"""S-5: offline end-to-end bridge test.

Drives the WHOLE model lifecycle through the real API routes, the real
job wrappers, and the real source code — monkeypatching only the network
boundaries: `huggingface_hub.snapshot_download` (the downloader),
`huggingface_hub.HfApi` at module level (the download job's repo_info
lookup imports it at call time, LOW-1), and the `sources.huggingface._HF_API`
instance used by the update check (Arch Major 1: the lazy holder moved
from stats.py to sources/huggingface.py).
This is the offline counterpart of scripts/smoke_test.sh (which does
the same against a live server + real repos):

    add -> download job -> files on disk -> make-hot job -> hot files
    -> check-updates (up-to-date) -> delete job -> full cleanup

Any regression in the add/download/hot/delete wiring — or in the
record bookkeeping those jobs must maintain — fails here.
"""
import hashlib
import json
import os
import time
from types import SimpleNamespace

import huggingface_hub
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled

# Arch Major-3 + Ponytail D1 (themed project-wide review): the runner
# is lifespan-scoped — read it at CALL time via server.runner (the
# import-time slot is None).
import hf_ui.server as server
import hf_ui.sources.huggingface as hf_src
from hf_ui import config
from hf_ui import state as state_mod

REPO = "org/e2e"
SHA = "a" * 40


def _fake_snapshot_download(repo_id, token=None, local_dir=None,
                            allow_patterns=None, cache_dir=None,
                            tqdm_class=None):
    """Creates a minimal valid HF cache layout under `cache_dir` (the
    hot-cache validation path) or under the cold home (default)."""
    hub = cache_dir if cache_dir else os.path.join(config.HF_HOME_COLD, "hub")
    repo_dir = os.path.join(hub, "models--" + repo_id.replace("/", "--"))
    snap = os.path.join(repo_dir, "snapshots", SHA)
    os.makedirs(snap, exist_ok=True)
    with open(os.path.join(snap, "model.bin"), "wb") as f:
        f.write(b"weights" * 100)
    os.makedirs(os.path.join(repo_dir, "refs"), exist_ok=True)
    with open(os.path.join(repo_dir, "refs", "main"), "w") as f:
        f.write(SHA + "\n")
    return snap


class _FakeHfApi:
    """Up-to-date remote: same sha as what we just 'downloaded'."""

    def __init__(self, token=None):
        pass

    def repo_info(self, repo_id, timeout=None):
        # timeout kwarg: R12-SecM1 — the sources pass timeout=30.
        return SimpleNamespace(sha=SHA, created_at=None, last_modified=None)


def _wait_status(mid, want=("done", "error"), timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        rec = state_mod.store().get(mid)
        if rec and rec["status"] in want:
            return rec
        time.sleep(0.05)
    raise AssertionError(f"{mid} never reached {want}; "
                         f"last state: {state_mod.store().get(mid)}")


def _wait_runner_settled(mid, timeout=10):
    """Race guard before RE-USING mid as a submit key (CI failure
    2026-12-06): both the download and the make-hot job are submitted
    under key=mid (_queue_model_job), and runner.submit() refuses while
    that key's Future is not done. The job thread persists
    status=done a few statements BEFORE set_result fires, so a make-hot
    POST that lands in that window gets 202 {"queued": false, "reason":
    "job already running"} — the make-hot job silently never runs and
    _wait_make_hot_ran() times out with done/hot=False. A machine where
    the 50 ms poll fires early enough (CI under load) hits it; a fast
    local run may never see it. Waiting for the Future to finish closes
    the window deterministically; the queued-True asserts at the call
    sites turn any residual drop into a loud failure instead of a slow
    timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if mid not in server.runner.running_keys():
            return
        time.sleep(0.02)
    raise AssertionError(f"{mid}: runner still holds an in-flight job "
                         f"({server.runner.running_keys()})")


def _wait_make_hot_ran(mid, timeout=10):
    """R12-TestsM1 (Tests Major-1): wait until the queued make-hot job
    has ACTUALLY RUN before _wait_status() is asked for the terminal
    status. Pre-fix, _wait_status(mid) with the default want=('done',
    'error') matched the STALE pre-job 'done' (the download job's
    settle) before the make-hot worker thread even started — the
    subsequent 'rec[\"hot\"] is True' assert then failed against a
    record the job had not touched yet (a latent flake that depends
    on worker-thread scheduling vs the 50 ms poll interval).

    'It ran' = any of:
    - status is the transient 'making_hot' (the job body's first
      store write) — job in flight;
    - status is 'error' — the job ran and failed (terminal, the test
     's next assert fails fast with the real message);
    - hot is True — the job's persistent EFFECT. Unlike the transient
      status, the effect CANNOT be missed on a fast machine where the
      job settles between two polls (hot=True can only be written by
      the job itself; the route short-circuits with 200 — not the
      202 these tests assert — for already-hot records, so no
      pre-existing hot=True can fake it)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        rec = state_mod.store().get(mid)
        if rec and (rec["status"] in ("making_hot", "error")
                    or rec.get("hot")):
            return
        time.sleep(0.02)
    raise AssertionError(f"{mid}: make-hot job never ran; "
                         f"last state: {state_mod.store().get(mid)}")


# ---------------------------------------------------------------------------
# R6-B1 pins: updating a HOT model must re-sync the hot copy
# ---------------------------------------------------------------------------

V2_SHA = "b" * 40
V2_CONTENT = b"weights-v2" * 100


def _install_versioned_remote(monkeypatch):
    """Version-aware fakes driven by a TEST-LOCAL mutable holder — the
    test flips v1 -> v2 between steps (a module-global holder would
    leak the flip into test_full_lifecycle_offline).

    Returns the holder dict {"sha", "content"}.
    """
    remote = {"sha": SHA, "content": b"weights" * 100}

    def _snapshot_download(repo_id, token=None, local_dir=None,
                           allow_patterns=None, cache_dir=None,
                           tqdm_class=None):
        """Writes the snapshot dir named by `remote["sha"]` + refs/main
        pointing at it, under `cache_dir` (hot-cache validation path)
        or the cold home (default)."""
        hub = cache_dir if cache_dir else os.path.join(config.HF_HOME_COLD, "hub")
        repo_dir = os.path.join(hub, "models--" + repo_id.replace("/", "--"))
        snap = os.path.join(repo_dir, "snapshots", remote["sha"])
        os.makedirs(snap, exist_ok=True)
        with open(os.path.join(snap, "model.bin"), "wb") as f:
            f.write(remote["content"])
        os.makedirs(os.path.join(repo_dir, "refs"), exist_ok=True)
        with open(os.path.join(repo_dir, "refs", "main"), "w") as f:
            f.write(remote["sha"] + "\n")
        return snap

    class _HfApi:
        def __init__(self, token=None):
            pass

        def repo_info(self, repo_id, timeout=None):
            # timeout kwarg: R12-SecM1 — the sources pass timeout=30.
            return SimpleNamespace(sha=remote["sha"], created_at=None,
                                   last_modified=None)

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        _snapshot_download)
    monkeypatch.setattr(huggingface_hub, "HfApi",
                        lambda token=None: _HfApi(token))
    monkeypatch.setattr(hf_src, "_HF_API", _HfApi())
    return remote


def _add_download_make_hot_v1(client, mid_want="org--e2e"):
    """Shared first half of the R6-B1 tests: add -> download v1 -> make
    hot; returns the model id once the hot copy holds v1."""
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": REPO})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == mid_want
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"download failed: {rec['message']}"
    _wait_runner_settled(mid)
    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    assert r.json()["queued"] is True, r.text
    _wait_make_hot_ran(mid)
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"make-hot failed: {rec['message']}"
    rec = state_mod.store().get(mid)
    assert rec["hot"] is True
    return mid


def test_full_lifecycle_offline(client, monkeypatch):
    # ---- the network boundaries, faked -----------------------------
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        _fake_snapshot_download)
    # LOW-1: HuggingFaceSource.start_download imports HfApi from
    # huggingface_hub at call time — patch the module attribute so the
    # download job's repo_info lookup hits _FakeHfApi, not the network.
    monkeypatch.setattr(huggingface_hub, "HfApi",
                        lambda token=None: _FakeHfApi(token))
    # Arch Major 1: the update check's HfApi instance now lives in
    # sources/huggingface.py (the lazy _hf_api() holder).
    monkeypatch.setattr(hf_src, "_HF_API", _FakeHfApi())

    # 1. ADD ---------------------------------------------------------
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": REPO})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "org--e2e"

    # 2. DOWNLOAD (queued -> job pool -> start_download -> fake) -----
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"download failed: {rec['message']}"
    cold = os.path.join(config.HF_HOME_COLD, "hub", "models--org--e2e")
    assert os.path.isfile(os.path.join(cold, "snapshots", SHA, "model.bin"))
    rec = state_mod.store().get(mid)
    assert rec["remote_sha"] == SHA, "the head sha must be recorded"
    assert rec["size_bytes"] and rec["size_bytes"] > 0, \
        "size must be measured + persisted on success"

    # 3. MAKE HOT -----------------------------------------------------
    _wait_runner_settled(mid)
    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    assert r.json()["queued"] is True, r.text
    _wait_make_hot_ran(mid)
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"make-hot failed: {rec['message']}"
    rec = state_mod.store().get(mid)
    assert rec["hot"] is True
    hot = os.path.join(config.HF_HOME_HOT, "hub", "models--org--e2e")
    assert os.path.isfile(os.path.join(hot, "snapshots", SHA, "model.bin"))
    assert rec["hot_size_bytes"] and rec["hot_size_bytes"] > 0

    # 4. CHECK-UPDATES (synchronous by design; remote == local head) --
    r = client.post(f"/api/models/{mid}/check-updates")
    assert r.status_code == 200, r.text
    rec = state_mod.store().get(mid)
    assert rec["update_available"] is False, \
        "same sha on both sides -> no update available"
    assert rec["last_update_check"], "a successful check must stamp the clock"

    # 5. DELETE -------------------------------------------------------
    r = client.delete(f"/api/models/{mid}")
    assert r.status_code == 202, r.text
    deadline = time.time() + 10
    while time.time() < deadline and state_mod.store().get(mid) is not None:
        time.sleep(0.05)
    assert state_mod.store().get(mid) is None, "record must be removed"
    assert not os.path.exists(cold), "cold cache must be removed"
    assert not os.path.exists(hot), "hot cache must be removed"
    assert os.path.isdir(config.MODEL_ROOT), \
        "the model root itself must survive the delete"


# ---------------------------------------------------------------------------
# R6-B1: updating a HOT model must re-sync the hot copy
# ---------------------------------------------------------------------------

def test_update_of_hot_model_resyncs_hot_copy(client, monkeypatch):
    """R6-B1 success path: updating a HOT model re-downloads into the
    COLD root — without the re-sync the hot copy (what consumers load)
    silently keeps serving the old version while status=done +
    update_available=False affirms 'HOT and up to date'. The hot
    snapshot dir must end up holding the NEW version's bytes."""
    remote = _install_versioned_remote(monkeypatch)
    mid = _add_download_make_hot_v1(client)

    # ADVANCE the fake remote to v2 (new sha, new bytes) ---------------
    remote["sha"] = V2_SHA
    remote["content"] = V2_CONTENT

    # UPDATE (re-download cold + re-sync hot) ---------------------------
    r = client.post(f"/api/models/{mid}/update")
    assert r.status_code == 202, r.text

    # Effect-based wait (review Tests HIGH-1 / CRITICAL fix): the
    # record STARTS at status="done" (its own make-hot settle), so
    # polling for the TRANSIENT "updating" the job writes at start
    # can be raced past — on the fake remote the whole job
    # (download + resync + settle) completes in ~3 ms, inside one
    # 20 ms poll interval, and the transient status is never
    # observed (the guaranteed 10 s timeout on fast machines). Wait
    # on the job's OWN observable effect instead — the established
    # idiom from tests/api/test_redownload.py et al.: hot refs/main
    # tracking V2_SHA can only be written by THIS job's final
    # resync step (pre-job value = SHA), so a stale pre-job "done"
    # can never pair with the effect; a failed settle ("error")
    # surfaces immediately and the next assert fails fast with the
    # real message.
    hot = os.path.join(config.HF_HOME_HOT, "hub", "models--org--e2e")
    hot_refs = os.path.join(hot, "refs", "main")
    deadline = time.time() + 10
    while time.time() < deadline:
        rec = state_mod.store().get(mid)
        refs_now = None
        if os.path.isfile(hot_refs):
            with open(hot_refs, encoding="utf-8") as f:
                refs_now = f.read().strip()
        if rec and rec["status"] in ("done", "error") and refs_now == V2_SHA:
            break
        time.sleep(0.02)
    rec = state_mod.store().get(mid)
    assert rec["status"] == "done", f"update failed: {rec.get('message')}"

    # The record bookkeeping --------------------------------------------
    rec = state_mod.store().get(mid)
    assert rec["hot"] is True, "record must stay hot after the update"
    assert rec["update_available"] is False, \
        "a successful update must clear the badge"
    assert rec["hot_size_bytes"] and rec["hot_size_bytes"] > 0, \
        "hot size must be re-measured against the NEW hot copy"

    # The HOT snapshot dir serves v2, not v1 -----------------------------
    v2_path = os.path.join(hot, "snapshots", V2_SHA, "model.bin")
    assert os.path.isfile(v2_path), \
        "hot cache must contain the NEW version's snapshot dir"
    with open(v2_path, "rb") as f:
        assert f.read() == V2_CONTENT, \
            "hot copy must serve v2 bytes, not the old v1 bytes"
    with open(hot_refs) as f:
        assert f.read().strip() == V2_SHA, \
            "hot refs/main must track the new head"


def test_update_hot_resync_failure_keeps_hot_and_settles_error(client,
                                                               monkeypatch):
    """R6-B1 failure path: make_hot raising during the update re-sync must
    settle status='error' (message citing the hot resync failure) while
    KEEPING hot=True — the stale hot copy is the last working copy and
    must survive intact; the cold side DID receive the new version."""
    remote = _install_versioned_remote(monkeypatch)
    mid = _add_download_make_hot_v1(client)

    hot = os.path.join(config.HF_HOME_HOT, "hub", "models--org--e2e")
    v1_hot = os.path.join(hot, "snapshots", SHA, "model.bin")
    with open(v1_hot, "rb") as f:
        old_bytes = f.read()

    # The remote moves to v2; the re-sync's make_hot blows up -----------
    remote["sha"] = V2_SHA
    remote["content"] = V2_CONTENT

    def _boom(self, record, on_progress=None):
        raise RuntimeError("hot resync boom")

    monkeypatch.setattr(hf_src.HuggingFaceSource, "make_hot", _boom)

    r = client.post(f"/api/models/{mid}/update")
    assert r.status_code == 202, r.text

    # Effect-based wait (review Tests HIGH-1 / CRITICAL fix): the
    # expected outcome IS the record's own terminal state —
    # status="error" can only be written by THIS job (pre-job status
    # = "done", the make-hot settle; the route refuses a second
    # update while one is busy), so waiting on it directly cannot
    # race the ~3 ms fake-remote settle that the old transient-
    # "updating" poll timed out on.
    deadline = time.time() + 10
    while time.time() < deadline:
        rec = state_mod.store().get(mid)
        if rec and rec["status"] == "error":
            break
        time.sleep(0.02)
    rec = state_mod.store().get(mid)

    # Settled to error, hot kept True, message cites the resync failure -
    assert rec["status"] == "error", \
        f"resync failure must settle status=error, got: {rec}"
    assert rec["hot"] is True, \
        "hot must stay True — the stale hot copy is the last working copy"
    assert "hot resync failed" in rec["message"], rec["message"]
    assert "hot resync boom" in rec["message"], rec["message"]
    assert "hot resync failed" in (rec["error"] or ""), rec["error"]
    with open(v1_hot, "rb") as f:
        assert f.read() == old_bytes, \
            "the old-version hot copy must survive intact"

    # The cold side DID receive the new version (update applied) --------
    cold = os.path.join(config.HF_HOME_COLD, "hub", "models--org--e2e")
    with open(os.path.join(cold, "refs", "main")) as f:
        assert f.read().strip() == V2_SHA


# ---------------------------------------------------------------------------
# local_dir records: the hot side is a PLAIN model dir under
# $HOT_MODEL_ROOT (NOT the HF cache) + the cold repo cache subtree
# mirrored into the hot home (carries refs/main, which branch-name
# offline resolution needs). The make-hot verification runs
# snapshot_download IN LOCAL_DIR MODE against that hot copy, pinned to
# the RECORD'S COMMIT SHA — the mode whose per-file check has teeth.
#
# Per-file decision (huggingface_hub 1.31.0 local_dir mode): the
# zero-work fast path requires ALL of (revision is a commit sha +
# file present + readable metadata + metadata.commit_hash ==
# revision), where 'readable metadata' means the per-file .metadata
# file (.cache/huggingface/download/<file>.metadata) is present AND
# the file's mtime is within 1 s of the metadata timestamp. The seed
# copy is shutil.copytree with the DEFAULT copy_function (copy2),
# which PRESERVES mtimes — so mtime preservation is NOT what forces
# full verification. What forces it is the seed step REMOVING the
# per-file download metadata from the artifact
# (artifact/.cache/huggingface/download/*.metadata): with the
# .metadata files gone, every file counts as 'metadata outdated', the
# fast path is impossible at all, and every file takes the full check
# (HEAD per file, LFS files fully sha256-hashed locally and compared
# against the remote etag, missing files downloaded).
# ---------------------------------------------------------------------------

LD_REPO = "org/ld-e2e"
LD_SHA = "1" * 40
LD_FILES = {
    "model.safetensors": b"L" * 4096,
    "config.json": b'{"arch": "e2e"}',
    "sub/merges.txt": b"merge\n",
}


def _install_local_dir_remote(monkeypatch):
    """Fake snapshot_download emulating hf's LOCAL_DIR MODE against the
    fake remote tree LD_FILES — the SHA-PINNED verification path
    (semantics verified against real huggingface_hub 1.31.0):

    cold download call (cache_dir=<cold hub>, local_dir=<user dir>):
      writes the remote tree into local_dir + refs/main into the COLD
      repo dir WITHOUT a trailing newline (real hf writes
      write_text(commit_hash)) + the commit's tree listing into
      local_dir/.cache/huggingface/trees/<sha>.json in the REAL
      TreeCacheEntry shape (size + blob_id per entry; lfs_sha256 +
      lfs_size on LFS files) — what real local_dir mode leaves
      behind.

    verification call (cache_dir=<hot hub>, local_dir=<hot model dir>,
    revision=<record's sha>):
      ONLINE: every remote file is content-verified against the hot
      dir — missing -> "downloaded" (written), present but
      content-differing -> "re-downloaded" (rewritten), matching ->
      skipped. This is the 'actual full verification'.
      OFFLINE (holder["offline"]): the sha pins the commit directly
      (no refs lookup), and the presence check reads the commit's tree
      listing from the local_dir's OWN .cache (carried by the seed
      copy); every listed file must exist in the hot dir (present
      files are accepted as-is — content UNVERIFIABLE offline), else
      LocalEntryNotFoundError with the GENERIC message that does NOT
      name the file. No tree listing -> snapshot_download cannot
      enumerate the commit's files without the Hub ->
      OfflineModeIsEnabled (a ConnectionError subclass) — NOT a
      silent pass.

    NOT emulated: the BRANCH-NAME offline path. With a branch-name
    revision hf looks for refs/<branch> in the HOT repo dir and reads
    it with f.read() WITHOUT stripping (a trailing newline would
    poison the value and fail the sha regex); resolution failing or
    the ref absent -> the existing dir is returned AS-IS, nothing
    checked (hf's 'cannot tell, so do nothing' silent pass); refs
    resolving cleanly -> IncompleteSnapshotError naming up to 3
    missing files, but only when the tree listing is cached."""
    holder = {"offline": False, "missing": set()}

    def _snapshot_download(repo_id, token=None, local_dir=None,
                           allow_patterns=None, cache_dir=None,
                           tqdm_class=None, revision=None):
        hot_hub = os.path.join(config.HF_HOME_HOT, "hub")
        # n2 (themed review): renamed from `repo_dir_name` — that name
        # is the well-known helper used across the codebase; shadowing
        # it here reads as a call.
        repo_dir = "models--" + repo_id.replace("/", "--")
        if not (cache_dir == hot_hub and local_dir is not None):
            # COLD local_dir download: tree into local_dir + refs/main
            # into the cold repo dir + tree listing into local_dir's
            # own .cache (real local_dir mode leaves it there).
            for rel, content in LD_FILES.items():
                if rel in holder["missing"]:
                    continue
                p = os.path.join(local_dir, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as f:
                    f.write(content)
            refs = os.path.join(config.HF_HOME_COLD, "hub",
                                repo_dir, "refs")
            os.makedirs(refs, exist_ok=True)
            # Real hf writes refs WITHOUT a trailing newline
            # (write_text(commit_hash)); huggingface_hub reads that
            # file with f.read() WITHOUT stripping, so a trailing
            # newline would poison the value ("sha\n" fails the sha
            # regex).
            with open(os.path.join(refs, "main"), "w") as f:
                f.write(LD_SHA)
            trees = os.path.join(local_dir, ".cache", "huggingface",
                                 "trees")
            os.makedirs(trees, exist_ok=True)
            # Real 1.31.0 listing shape: TreeCacheEntry.from_json
            # REQUIRES size + blob_id per entry — a missing key is a
            # KeyError that makes the WHOLE listing count as ABSENT.
            # lfs_sha256 + lfs_size ride along on LFS files only
            # (model.safetensors is this fake's LFS-ish file).
            files = {}
            for rel, content in LD_FILES.items():
                entry = {"size": len(content),
                         "blob_id":
                             hashlib.sha256(content).hexdigest()[:40]}
                if rel == "model.safetensors":
                    entry["lfs_sha256"] = hashlib.sha256(content).hexdigest()
                    entry["lfs_size"] = len(content)
                files[rel] = entry
            with open(os.path.join(trees, LD_SHA + ".json"), "w") as f:
                json.dump({"format_version": 1, "files": files}, f)
            return local_dir
        # HOT verification (local_dir mode).
        if holder["offline"]:
            # The sha pins the commit directly (no refs lookup at
            # all): the presence check reads the commit's tree
            # listing from the local_dir's own .cache (carried by
            # the seed copy). (A BRANCH-NAME revision would take the
            # other path instead: refs/<branch> in the HOT repo dir,
            # read with f.read() WITHOUT stripping — a trailing
            # newline would poison it — then either silently return
            # the existing dir as-is (nothing checked) or raise
            # IncompleteSnapshotError naming up to 3 missing files
            # if the tree listing is cached. Not emulated here.)
            trees_json = os.path.join(local_dir, ".cache", "huggingface",
                                      "trees", (revision or "") + ".json")
            if not os.path.isfile(trees_json):
                # Real sha-pinned offline path with NO listing:
                # enumerating the commit's files would call
                # api.list_repo_tree, and any Hub request while
                # offline raises OfflineModeIsEnabled (a
                # ConnectionError subclass) which PROPAGATES out of
                # snapshot_download — NOT a silent pass (the silent
                # pass belongs to the branch-name path above).
                raise OfflineModeIsEnabled(
                    f"Cannot reach https://huggingface.co/api/models/"
                    f"{repo_id}/tree/{revision}: offline mode is "
                    "enabled. To disable it, please unset the "
                    "`HF_HUB_OFFLINE` environment variable.")
            # Every listed file must exist in the hot dir; present
            # files are accepted as-is (content UNVERIFIABLE
            # offline).
            with open(trees_json) as f:
                listed = json.load(f)["files"]
            missing = [rel for rel in listed
                       if not os.path.isfile(os.path.join(local_dir, rel))]
            if missing:
                # Real sha-pinned offline path, listed file missing:
                # LocalEntryNotFoundError with a GENERIC message
                # that does NOT name the file (the filename-naming
                # IncompleteSnapshotError wording is the branch-name
                # offline path's, not this one's).
                raise LocalEntryNotFoundError(
                    "An error happened while trying to locate the "
                    "file on the Hub and we cannot find the requested "
                    "files in the local cache. Please check your "
                    "connection and try again or make sure your "
                    "Internet connection is on.")
            return local_dir
        # ONLINE full verification: content-check every remote file
        # against the hot dir; repair missing/corrupt files.
        for rel, content in LD_FILES.items():
            p = os.path.join(local_dir, rel)
            ok = False
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    ok = f.read() == content  # the "full hash vs etag"
            if not ok:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as f:
                    f.write(content)
        return local_dir

    class _HfApi:
        def __init__(self, token=None):
            pass

        def repo_info(self, repo_id, timeout=None):
            return SimpleNamespace(sha=LD_SHA, created_at=None,
                                   last_modified=None)

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        _snapshot_download)
    monkeypatch.setattr(huggingface_hub, "HfApi",
                        lambda token=None: _HfApi(token))
    monkeypatch.setattr(hf_src, "_HF_API", _HfApi())
    return holder


def test_local_dir_lifecycle_offline(client, monkeypatch):
    """local_dir record end to end (offline): download into the user's
    destination dir -> make-hot copies the PLAIN model dir to
    $HOT_MODEL_ROOT/<relpath> + mirrors refs/main from the cold repo
    cache -> the local_dir-mode verification content-checks every file
    against the hot copy. Nothing lands under the hot HF cache's
    snapshots/ (the 'NOT CACHE' guarantee), and unhot removes the
    hot-side artifacts but never the user's dir; DELETE then removes
    EVERYTHING — the record itself, the record's own local_dir (the
    user's dir, which unhot leaves alone), and any hot-side
    artifacts (Tests m1)."""
    _install_local_dir_remote(monkeypatch)

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": LD_REPO,
                          "local_dir": "ld/ld-e2e"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"download failed: {rec['message']}"
    _wait_runner_settled(mid)

    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    assert r.json()["queued"] is True, r.text
    _wait_make_hot_ran(mid)
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"make-hot failed: {rec['message']}"

    hot_ld = os.path.join(config.HOT_MODEL_ROOT, "ld", "ld-e2e")
    for rel, content in LD_FILES.items():
        with open(os.path.join(hot_ld, rel), "rb") as f:
            assert f.read() == content, \
                f"the hot model dir must serve {rel} byte-identical"
    hot_repo = os.path.join(config.HF_HOME_HOT, "hub", "models--org--ld-e2e")
    with open(os.path.join(hot_repo, "refs", "main")) as f:
        assert f.read().strip() == LD_SHA, \
            "the mirrored refs/main must resolve the recorded sha offline"
    assert not os.path.exists(os.path.join(hot_repo, "snapshots")), \
        "local_dir records must NOT populate the hot HF cache layout"
    rec = state_mod.store().get(mid)
    assert rec["hot"] is True
    assert rec["hot_size_bytes"] and rec["hot_size_bytes"] > 0, \
        "hot size must measure the hot model dir"

    # unhot: hot-side artifacts gone, user's dir survives --------------
    r = client.post(f"/api/models/{mid}/unhot")
    assert r.status_code == 200, r.text
    assert not os.path.isdir(hot_ld), \
        "unhot must remove the make-hot artifact"
    assert not os.path.isdir(hot_repo), \
        "unhot must remove the mirrored hot cache repo dir"
    assert os.path.isfile(os.path.join(config.MODEL_ROOT, "ld", "ld-e2e",
                                      "model.safetensors")), \
        "unhot must never remove the user's local_dir"

    # DELETE (Tests m1): 'delete everything' — unlike unhot, the
    # record's OWN local_dir (the user's dir) is removed too -------
    r = client.delete(f"/api/models/{mid}")
    assert r.status_code == 202, r.text
    deadline = time.time() + 10
    while time.time() < deadline and state_mod.store().get(mid) is not None:
        time.sleep(0.05)
    assert state_mod.store().get(mid) is None, "record must be removed"
    user_ld = os.path.join(config.MODEL_ROOT, "ld", "ld-e2e")
    assert not os.path.exists(user_ld), \
        "delete is 'delete everything': the record's own local_dir " \
        "is removed (unhot never does this)"
    assert not os.path.isdir(hot_ld), \
        "delete must leave no hot artifact dir"
    assert not os.path.isdir(hot_repo), \
        "delete must leave no hot cache repo dir"


def test_local_dir_make_hot_offline_missing_file_fails_explicitly(
        client, monkeypatch):
    """The 'actual full verification' failure path (offline): a hot copy
    missing a file must NOT settle done — the job settles
    status='error'. The sha-pinned offline verification reads the
    commit's tree listing from the hot dir's own .cache (carried by
    the seed copy) and raises LocalEntryNotFoundError for a missing
    file WITHOUT naming it (the GENERIC message) — this is the
    failure the old cache-mode pass hid (offline there was a silent
    no-op). The IncompleteSnapshotError-with-filename semantics
    belong to the BRANCH-NAME offline path (refs/<branch> resolution
    + cached listing), which this fake does not emulate; without the
    listing at all, the sha-pinned offline path raises
    OfflineModeIsEnabled instead (it cannot enumerate the commit's
    files offline) — not a silent pass."""
    holder = _install_local_dir_remote(monkeypatch)
    holder["missing"] = {"sub/merges.txt"}   # partial cold download

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": LD_REPO,
                          "local_dir": "ld/ld-e2e"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"download failed: {rec['message']}"
    _wait_runner_settled(mid)

    holder["offline"] = True
    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    _wait_make_hot_ran(mid)
    rec = _wait_status(mid)

    assert rec["status"] == "error", \
        f"offline verification failure must settle status=error, got: {rec}"
    assert rec["hot"] is False, \
        "a record whose hot copy failed verification must not claim hot=True"
    # LocalEntryNotFoundError carries the GENERIC message — the missing
    # filename is NOT in it (the filename-naming
    # IncompleteSnapshotError wording belongs to the branch-name
    # offline path, not the sha-pinned one emulated here).
    assert "cannot find the requested files in the local cache" in \
        (rec["message"] or ""), rec["message"]
    assert "make hot failed" in (rec["message"] or ""), rec["message"]
    assert "cannot find the requested files in the local cache" in \
        (rec["error"] or ""), rec["error"]
    assert "sub/merges.txt" not in (rec["message"] or ""), \
        "the sha-pinned offline failure must NOT name the missing file"


def test_local_dir_already_under_hot_root_repairs_in_place(client, monkeypatch):
    """Approved design item 1 + item 4: a local_dir that is ALREADY
    under $HOT_MODEL_ROOT serves from its own dir — make-hot makes NO
    copy, and the local_dir-mode verification runs against it IN PLACE
    with teeth: a corrupt file (content-hash mismatch) is re-downloaded
    and a missing file is downloaded. The dir ends byte-identical to
    the remote tree."""
    _install_local_dir_remote(monkeypatch)
    hot_own = os.path.join(config.HOT_MODEL_ROOT, "ld-e2e-own")

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": LD_REPO,
                          "local_dir": hot_own})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"download failed: {rec['message']}"
    _wait_runner_settled(mid)

    # Corrupt one file, delete another ---------------------------------
    with open(os.path.join(hot_own, "config.json"), "wb") as f:
        f.write(b"CORRUPT")
    os.remove(os.path.join(hot_own, "sub", "merges.txt"))

    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    assert r.json()["queued"] is True, r.text
    _wait_make_hot_ran(mid)
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"make-hot failed: {rec['message']}"

    for rel, content in LD_FILES.items():
        with open(os.path.join(hot_own, rel), "rb") as f:
            assert f.read() == content, \
                f"the in-place verification must have repaired {rel}"
    rec = state_mod.store().get(mid)
    assert rec["hot"] is True
    # No duplicate copy of the user's dir anywhere else.
    assert not os.path.exists(os.path.join(config.MODEL_ROOT, "ld-e2e-own")), \
        "an already-hot local_dir must NOT be copied anywhere"



def test_local_dir_cross_record_artifact_collision_refused(client,
                                                           monkeypatch):
    """C1 (themed review): the cross-record artifact destruction
    scenario, pinned end-to-end through the real routes + job
    wrappers. Record B claims local_dir=$HOT_MODEL_ROOT/foo (the
    approved 'already hot' class: its own dir IS its hot copy);
    record A's local_dir is $MODEL_ROOT/foo, so A's derived make-hot
    artifact is $HOT_MODEL_ROOT/foo — EXACTLY B's local_dir. Without
    the gate, A's make_hot would have merged A's files INTO B's user
    dir (copytree dirs_exist_ok=True — path 1) and A's unhot/delete
    would have rmtree'd B's user files (path 2). Now every mutation
    entry point refuses, naming B's record id: make_hot settles
    status=error (retryable once the collision is resolved), the
    synchronous unhot route answers 409, delete settles error keeping
    record A — and B's files stay byte-identical at every step.

    ARM Y (themed review round 3, Security M-1): the cross-record
    scan is now CONTAINMENT-AWARE (equals / under / containing) and
    the refusal renders the new stable substring 'overlaps the
    local_dir of record {owner}' (was round 2's equality-only
    'already the local_dir of record {owner}') — the assertions
    below pin the round-3 wording."""
    _install_local_dir_remote(monkeypatch)

    b_ld = os.path.join(config.HOT_MODEL_ROOT, "foo")

    # Record B: the 'already hot' class -------------------------------
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/ld-e2e-b",
                          "local_dir": b_ld})
    assert r.status_code == 202, r.text
    mid_b = r.json()["id"]
    rec = _wait_status(mid_b)
    assert rec["status"] == "done", f"B's download failed: {rec['message']}"
    _wait_runner_settled(mid_b)

    # Record A: artifact == B's local_dir ------------------------------
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/ld-e2e-a",
                          "local_dir": "foo"})
    assert r.status_code == 202, r.text
    mid_a = r.json()["id"]
    rec = _wait_status(mid_a)
    assert rec["status"] == "done", f"A's download failed: {rec['message']}"
    _wait_runner_settled(mid_a)

    # A's make-hot -> refusal settles status=error, naming B ----------
    r = client.post(f"/api/models/{mid_a}/hot")
    assert r.status_code == 202, r.text
    assert r.json()["queued"] is True, r.text
    _wait_make_hot_ran(mid_a)
    rec = _wait_status(mid_a)
    assert rec["status"] == "error", \
        f"the collided make-hot must settle error: {rec}"
    assert "make hot failed" in (rec["message"] or ""), rec["message"]
    assert "overlaps the local_dir of record" in (rec["message"] or ""), \
        rec["message"]
    assert mid_b in (rec["message"] or ""), \
        f"the refusal must name B's record id {mid_b!r}: {rec['message']!r}"
    assert rec["hot"] is False, \
        "a refused make-hot must not claim hot=True"

    # B untouched: byte-identical files, still done --------------------
    for rel, content in LD_FILES.items():
        with open(os.path.join(b_ld, rel), "rb") as f:
            assert f.read() == content, \
                f"B's {rel} must be byte-identical after A's refused " \
                f"make-hot (no merge into B's user dir)"
    rec_b = state_mod.store().get(mid_b)
    assert rec_b["status"] == "done"

    # A's unhot -> 409 'unhot refused' (synchronous route gate) --------
    r = client.post(f"/api/models/{mid_a}/unhot")
    assert r.status_code == 409, r.text
    err = r.json()["error"]
    assert "unhot refused" in err, err
    assert "overlaps the local_dir of record" in err, err

    # A's DELETE -> settles error, record A stays (retryable) ----------
    r = client.delete(f"/api/models/{mid_a}")
    assert r.status_code == 202, r.text
    rec = _wait_status(mid_a)
    assert rec["status"] == "error", \
        f"the collided delete must settle error: {rec}"
    assert "delete failed" in (rec["message"] or ""), rec["message"]
    assert "overlaps the local_dir of record" in (rec["message"] or ""), \
        rec["message"]
    assert state_mod.store().get(mid_a) is not None, \
        "a refused delete must keep the record (retryable)"

    # B STILL untouched after the refused unhot + delete ---------------
    for rel, content in LD_FILES.items():
        with open(os.path.join(b_ld, rel), "rb") as f:
            assert f.read() == content, \
                f"B's {rel} must be byte-identical after A's refused " \
                f"unhot + delete (no rmtree of B's user files)"


def test_nested_cross_record_artifact_collision_refused(client,
                                                        monkeypatch):
    """ARM Y (themed review round 3, Security M-1), containment
    direction 1, pinned end-to-end: record B claims
    local_dir=$HOT_MODEL_ROOT/foo (the approved 'already hot' class)
    and record A's local_dir is 'foo/sub' (relative ->
    $MODEL_ROOT/foo/sub), so A's derived make-hot artifact is
    $HOT_MODEL_ROOT/foo/sub — NESTED INSIDE B's local_dir. The
    round-2 equality-only scan missed this configuration (artifact
    != B's local_dir); the containment-aware scan must refuse A's
    make-hot at the job layer — settling status=error naming B's
    record id — with B's files byte-identical at the end (no merge
    into B's user dir)."""
    _install_local_dir_remote(monkeypatch)

    b_ld = os.path.join(config.HOT_MODEL_ROOT, "foo")

    # Record B: the 'already hot' class -------------------------------
    r = client.post("/api/models",
                    json={"source": "huggingface",
                          "name": "org/ld-e2e-nest-b",
                          "local_dir": b_ld})
    assert r.status_code == 202, r.text
    mid_b = r.json()["id"]
    rec = _wait_status(mid_b)
    assert rec["status"] == "done", f"B's download failed: {rec['message']}"
    _wait_runner_settled(mid_b)

    # Record A: artifact NESTED INSIDE B's local_dir -------------------
    r = client.post("/api/models",
                    json={"source": "huggingface",
                          "name": "org/ld-e2e-nest-a",
                          "local_dir": "foo/sub"})
    assert r.status_code == 202, r.text
    mid_a = r.json()["id"]
    rec = _wait_status(mid_a)
    assert rec["status"] == "done", f"A's download failed: {rec['message']}"
    _wait_runner_settled(mid_a)

    # A's make-hot -> the containment-aware scan refuses, naming B ----
    r = client.post(f"/api/models/{mid_a}/hot")
    assert r.status_code == 202, r.text
    assert r.json()["queued"] is True, r.text
    _wait_make_hot_ran(mid_a)
    rec = _wait_status(mid_a)
    assert rec["status"] == "error", \
        f"the nested-collision make-hot must settle error: {rec}"
    assert "make hot failed" in (rec["message"] or ""), rec["message"]
    assert "overlaps the local_dir of record" in (rec["message"] or ""), \
        rec["message"]
    assert mid_b in (rec["message"] or ""), \
        f"the refusal must name B's record id {mid_b!r}: {rec['message']!r}"
    assert rec["hot"] is False, \
        "a refused make-hot must not claim hot=True"

    # B untouched: byte-identical files, still done --------------------
    for rel, content in LD_FILES.items():
        with open(os.path.join(b_ld, rel), "rb") as f:
            assert f.read() == content, \
                f"B's {rel} must be byte-identical after A's refused " \
                f"make-hot (no merge into B's user dir)"
    rec_b = state_mod.store().get(mid_b)
    assert rec_b["status"] == "done"


# ---------------------------------------------------------------------------
# F1 (themed review, round 2): ancestor-of-reserved entry refusal
# ---------------------------------------------------------------------------

def test_local_dir_ancestor_of_custom_hf_home_cold_refused_at_entry(
        client, monkeypatch):
    """F1 (themed review, round 2), API-level entry-refusal pin: the
    documented custom-layout probe scenario END TO END —
    HF_HOME_COLD=$MODEL_ROOT/store/hf-cache (a documented custom cold
    cache nested inside an ordinary user dir; config is read at CALL
    TIME by reserved_model_paths(), so the monkeypatch is effective
    for the route's check_local_dir call) + local_dir=
    $MODEL_ROOT/store. Pre-F1 the value passed every entry check
    (strict containment OK, not itself reserved), and the subsequent
    delete job would have rmtree'd the shared cold HF home (now
    refused by start_delete's F1 inverse predicate — pinned in
    tests/unit/test_hf_source.py). The add route must refuse it with
    the reserved-path 400 — Arch Minor 6 (themed review, round 3):
    the ancestor check now yields kind='reserved_ancestor', which
    the route renders with the direction-honest 'must not contain
    ...' wording (distinct from the under-direction 'must not be
    under ...' arm) — create NO record, and leave the cold home's
    content intact."""
    custom_cold = os.path.join(config.MODEL_ROOT, "store", "hf-cache")
    monkeypatch.setattr(config, "HF_HOME_COLD", custom_cold)
    os.makedirs(custom_cold, exist_ok=True)
    sentinel = os.path.join(custom_cold, "hub", "other-record.bin")
    os.makedirs(os.path.dirname(sentinel), exist_ok=True)
    with open(sentinel, "wb") as f:
        f.write(b"another record's cold cache content")

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/f1api",
                          "local_dir": os.path.join(config.MODEL_ROOT,
                                                    "store")})
    assert r.status_code == 400, \
        f"the ancestor-of-reserved local_dir must be refused at entry: " \
        f"{r.text}"
    err = r.json()["error"]
    assert "local_dir must not contain hf-ui's own " \
           "state/civitai/cache sub-paths" in err, err
    assert state_mod.store().get("org--f1api") is None, \
        "a refused add must not create a record"
    assert os.path.isfile(sentinel), \
        "the shared cold HF home's content must survive"


# ---------------------------------------------------------------------------
# C1 (themed review): unhot route's reserved-ancestor artifact gate
# ---------------------------------------------------------------------------

def test_unhot_reserved_ancestor_artifact_409(client):
    """C1 (themed review), ARM X' (unchanged in round 3), pinned
    end-to-end on the SYNCHRONOUS unhot route: a record whose
    local_dir is $MODEL_ROOT/huggingface (entry-legal before F1 —
    refused at entry now, but persistable via a hand-edited
    state.json) derives the make-hot artifact
    $HOT_MODEL_ROOT/huggingface — the PARENT of the default
    HF_HOME_HOT ($HOT_MODEL_ROOT/huggingface/.cache). Unhot is
    deliberately synchronous (a local rmtree of the hot side), so
    the route validates the artifact destination BEFORE any rmtree
    via check_hot_artifact_destination: ARM X' (rmtree of the
    artifact would DESTROY the reserved path) refuses with 409
    'unhot refused: ... would destroy the reserved infrastructure
    path ...' — the destructive site is never reached, and the
    record stays untouched (still hot=True, status=done)."""
    rec = state_mod.new_record(id="org--ldreserved-e2e",
                               source="huggingface",
                               name="org/ldreserved-e2e",
                               repo_id="org/ldreserved-e2e",
                               status="done",
                               local_dir=os.path.join(config.MODEL_ROOT,
                                                      "huggingface"),
                               remote_sha="a" * 40)
    rec["hot"] = True
    state_mod.store().upsert(rec)

    r = client.post("/api/models/org--ldreserved-e2e/unhot")
    assert r.status_code == 409, r.text
    err = r.json()["error"]
    assert "unhot refused" in err, err
    assert "would destroy the reserved infrastructure path" in err, \
        f"ARM X' must name the reserved-destroy direction: {err!r}"

    # The record is untouched by the refused unhot --------------------
    rec = state_mod.store().get("org--ldreserved-e2e")
    assert rec["hot"] is True, \
        "a refused unhot must not settle hot=False"
    assert rec["status"] == "done"


def test_delete_already_hot_self_serving_record_removes_dir(client):
    """Tests m2 (themed review, round 4): DELETE of a record whose
    local_dir is ALREADY under $HOT_MODEL_ROOT — the approved
    'already hot' class (its own dir IS its hot copy; make-hot makes
    no copy) — removes the record's own dir: delete is 'delete
    everything' (the record + its local_dir + any hot-side
    artifact), and for this record class the local_dir IS the
    hot-side destination. No separate artifact exists to survive:
    hot_local_dir_copy() returns None for already-hot values, so
    start_delete's source-dir rmtree is the only removal and
    remove_hot_local_dir_artifact no-ops."""
    ld = os.path.join(config.HOT_MODEL_ROOT, "self-del")
    os.makedirs(ld, exist_ok=True)
    with open(os.path.join(ld, "model.safetensors"), "wb") as f:
        f.write(b"weights" * 100)

    rec = state_mod.new_record(
        id="org--selfdel", source="huggingface", name="org/selfdel",
        repo_id="org/selfdel", status="done", local_dir=ld,
        remote_sha=SHA)
    rec["hot"] = True
    state_mod.store().upsert(rec)

    r = client.delete("/api/models/org--selfdel")
    assert r.status_code == 202, r.text

    # The delete job removes the record from the store on success —
    # wait for the runner to release the key (the Future completes
    # after st.remove), then assert the removals.
    _wait_runner_settled("org--selfdel")

    assert state_mod.store().get("org--selfdel") is None, \
        "the record must be removed (settled, not stuck in error)"
    assert not os.path.exists(ld), \
        "delete is 'delete everything': the record's own local_dir " \
        "(its own hot copy) is removed"
