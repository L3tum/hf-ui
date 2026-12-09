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
import os
import time
from types import SimpleNamespace

import huggingface_hub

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


def _wait_job_started(mid, timeout=10):
    """Wait until the queued update job flipped the record off its
    pre-job status ('done' -> 'updating'). Without this, _wait_status()
    can return the STALE pre-job 'done' before the worker thread even
    starts (the route returns 202 the moment the job is submitted,
    not when it runs)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        rec = state_mod.store().get(mid)
        if rec and rec["status"] in ("updating", "error"):
            return
        time.sleep(0.02)
    raise AssertionError(f"{mid}: update job never started; "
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
    _wait_job_started(mid)
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"update failed: {rec.get('message')}"

    # The record bookkeeping --------------------------------------------
    rec = state_mod.store().get(mid)
    assert rec["hot"] is True, "record must stay hot after the update"
    assert rec["update_available"] is False, \
        "a successful update must clear the badge"
    assert rec["hot_size_bytes"] and rec["hot_size_bytes"] > 0, \
        "hot size must be re-measured against the NEW hot copy"

    # The HOT snapshot dir serves v2, not v1 -----------------------------
    hot = os.path.join(config.HF_HOME_HOT, "hub", "models--org--e2e")
    v2_path = os.path.join(hot, "snapshots", V2_SHA, "model.bin")
    assert os.path.isfile(v2_path), \
        "hot cache must contain the NEW version's snapshot dir"
    with open(v2_path, "rb") as f:
        assert f.read() == V2_CONTENT, \
            "hot copy must serve v2 bytes, not the old v1 bytes"
    with open(os.path.join(hot, "refs", "main")) as f:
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

    def _boom(self, record):
        raise RuntimeError("hot resync boom")

    monkeypatch.setattr(hf_src.HuggingFaceSource, "make_hot", _boom)

    r = client.post(f"/api/models/{mid}/update")
    assert r.status_code == 202, r.text
    _wait_job_started(mid)
    rec = _wait_status(mid)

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
