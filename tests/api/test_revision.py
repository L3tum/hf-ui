"""Round-14 review (script parity): HF revision tracking.

The old download script used `--revision` for branch downloads (e.g.
`hf_dl repo --revision main-gs128`). Pins:

- the add route stores `revision` on the record AND the cold
  snapshot_download honors it (offline: huggingface_hub is monkeypatched
  at module level, wait pattern from tests/api/test_include_filter.py);
- the update check queries that revision's head;
- a revision sent with a non-HF source is refused with 400 BEFORE any
  remote lookup (fully offline, same class as local_dir/include);
- an over-cap revision fails pydantic validation with 422.
"""
import os
import time
from types import SimpleNamespace

import huggingface_hub

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.sources import huggingface as hf_src

REPO = "org/revtest"
REV = "main-gs128"
SHA = "d" * 40


def _make_fakes(calls):
    """Recording snapshot_download (writes refs/<revision>) + fake HfApi
    whose repo_info records its kwargs and returns the revision's sha."""

    def fake_snapshot_download(**kwargs):
        calls.append(dict(kwargs))
        repo_id = kwargs["repo_id"]
        hub = kwargs.get("cache_dir") or os.path.join(config.HF_HOME_COLD, "hub")
        repo_dir = os.path.join(hub, "models--" + repo_id.replace("/", "--"))
        snap = os.path.join(repo_dir, "snapshots", SHA)
        os.makedirs(snap, exist_ok=True)
        with open(os.path.join(snap, "model.safetensors"), "wb") as f:
            f.write(b"w" * 64)
        os.makedirs(os.path.join(repo_dir, "refs"), exist_ok=True)
        revision = kwargs.get("revision") or "main"
        with open(os.path.join(repo_dir, "refs", revision), "w") as f:
            f.write(SHA + "\n")
        return snap

    class _FakeHfApi:
        def __init__(self, token=None):
            pass

        def repo_info(self, repo_id, timeout=None, revision=None):
            calls.append({"_info": repo_id, "revision": revision})
            return SimpleNamespace(sha=SHA, created_at=None,
                                   last_modified=None)

    return fake_snapshot_download, _FakeHfApi


def _wait_status(mid, want=("done", "error"), timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        rec = state_mod.store().get(mid)
        if rec and rec["status"] in want:
            return rec
        time.sleep(0.05)
    raise AssertionError(f"{mid} never reached {want}; "
                         f"last state: {state_mod.store().get(mid)}")


def test_revision_flows_from_add_route_through_download(client, monkeypatch):
    calls = []
    fake_dl, fake_api = _make_fakes(calls)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_dl)
    monkeypatch.setattr(huggingface_hub, "HfApi",
                        lambda token=None: fake_api(token))
    # R10-P2: reset the cached client singleton — a prior test's fake may
    # still be cached in hf_src._HF_API and would never see our recording
    # fake (its closure points at a dead calls list).
    monkeypatch.setattr(hf_src, "_HF_API", None)

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": REPO,
                          "revision": REV})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "org--revtest"

    rec = _wait_status(mid)
    assert rec["status"] == "done", f"download failed: {rec['message']}"
    rec = state_mod.store().get(mid)
    assert rec["revision"] == REV, "the record must store the revision"

    dl = [c for c in calls if "_info" not in c]
    assert dl and dl[0]["revision"] == REV, \
        "the cold snapshot_download must receive revision="
    info = [c for c in calls if "_info" in c]
    assert info and info[0]["revision"] == REV, \
        "repo_info must be queried at the revision"
    assert rec["remote_sha"] == SHA, \
        "the revision's head sha is the update-check baseline"


def test_update_check_uses_record_revision(client, monkeypatch):
    calls = []
    fake_dl, fake_api = _make_fakes(calls)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_dl)
    monkeypatch.setattr(huggingface_hub, "HfApi",
                        lambda token=None: fake_api(token))
    # R10-P2: reset the cached client singleton (see the first test).
    monkeypatch.setattr(hf_src, "_HF_API", None)

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": REPO,
                          "revision": REV})
    mid = r.json()["id"]
    rec = _wait_status(mid)
    assert rec["status"] == "done"
    calls.clear()

    r = client.post(f"/api/models/{mid}/check-updates")
    assert r.status_code == 200, r.text
    info = [c for c in calls if "_info" in c]
    assert info and info[0]["revision"] == REV, \
        "the one-model check must query the record's revision"
    body = r.json()
    assert body["update_available"] is False


def test_revision_with_civitai_source_is_400(client):
    """Same refusal class as local_dir/include: Civitai has no revision
    concept — 400 BEFORE any remote lookup."""
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "Some Model",
                          "revision": REV})
    assert r.status_code == 400, r.text
    assert "revision is only supported for Hugging Face" in r.json()["error"]


def test_revision_over_cap_is_422(client):
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": REPO,
                          "revision": "r" * 300})
    assert r.status_code == 422, r.text
    assert "revision" in r.text
