"""Round-12 review pins (API level).

- R12-BugsL1 (Bugs LOW-1): include patterns reach ONLY
  HuggingFaceSource.start_download's allow_patterns —
  CivitaiSource.start_download never reads them, so a non-HF source
  sent with `include` used to be silently ignored (the record claimed
  a filter was in effect when nothing was filtered). Now refused with
  400 before any remote lookup — the same treatment R11-BugsL3 gave
  local_dir.
"""
import time

import huggingface_hub

from hf_ui import state as state_mod


def test_add_model_civitai_with_include_is_400(client):
    """R12-BugsL1: include sent with source='civitai.com' was silently
    ignored (CivitaiSource.start_download never reads include) — the
    record would track a model whose full file set lands in
    $CIVITAI_DIR_COLD regardless. Now refused with 400 BEFORE any
    remote lookup (offline by design — no network fake needed)."""
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "x",
                          "include": "*.safetensors"})
    assert r.status_code == 400, r.text
    assert r.json()["error"] == \
        "include is only supported for Hugging Face models"


def test_add_model_civitai_red_with_include_is_400(client):
    """R12-BugsL1: the check fires for EVERY non-HF source id —
    civitai.red included (not just civitai.com)."""
    r = client.post("/api/models",
                    json={"source": "civitai.red", "name": "x",
                          "include": "*.safetensors"})
    assert r.status_code == 400, r.text
    assert r.json()["error"] == \
        "include is only supported for Hugging Face models"


def test_add_model_hf_with_include_still_accepted(client, monkeypatch):
    """R12-BugsL1 control: Hugging Face is the ONLY source that accepts
    include — the accepted path (202 + record carries include
    verbatim) must still work for source='huggingface'. The raising
    snapshot_download fake (R6-T3 pattern) settles the queued job to
    'error' deterministically and the wait below runs it to TERMINAL
    state so no live job outlives the test."""

    def fake_snapshot_download(*args, **kwargs):
        raise RuntimeError("offline pin: the test network is closed")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    r = client.post("/api/models",
                    json={"source": "huggingface",
                          "name": "org/r12-include",
                          "include": "*.safetensors"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "org--r12-include"
    rec = state_mod.store().get(mid)
    assert rec is not None and rec["include"] == ["*.safetensors"]

    # Drain the job to a terminal state (the fake raises -> 'error').
    st = state_mod.store()
    deadline = time.time() + 10
    while time.time() < deadline:
        rec = st.get(mid)
        if rec and rec["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert rec and rec["status"] == "error", \
        "the raising fake must settle the job to 'error'"
    assert st.get(mid)["include"] == ["*.safetensors"]
