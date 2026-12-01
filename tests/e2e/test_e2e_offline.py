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

import hf_ui.sources.huggingface as hf_src
from hf_ui import config
from hf_ui import state as state_mod

REPO = "org/e2e"
SHA = "a" * 40


def _fake_snapshot_download(repo_id, token=None, local_dir=None,
                            allow_patterns=None, cache_dir=None):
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

    def repo_info(self, repo_id):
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
    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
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
