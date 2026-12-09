"""F2 + Tests H-2: the `include` file filter had ZERO tests and the
make-hot step ignored it (snapshot_download with no allow_patterns
pulled the ENTIRE repo into the hot cache, including files the user
explicitly excluded from the cold copy).

Pin: POST /api/models with include -> the record stores the filter AND
the cold snapshot_download honors it; then POST /api/models/{id}/hot ->
the hot-side snapshot_download run honors it too (the F2 regression
pin). Fully offline: `huggingface_hub.snapshot_download` / `HfApi` are
monkeypatched at module level (start_download / make_hot import them at
call time), and the 2-worker background jobs are awaited by polling the
state store until status settles (bounded timeout) — the wait pattern
from tests/e2e/test_e2e_offline.py.
"""
import os
import time
from types import SimpleNamespace

import huggingface_hub

# Arch Major-3 + Ponytail D1 (themed project-wide review): the runner
# is lifespan-scoped — read it at CALL time via server.runner (the
# import-time slot is None).
import hf_ui.server as server
from hf_ui import config
from hf_ui import state as state_mod

REPO = "org/inc"
SHA = "c" * 40


def _make_fakes(calls):
    """A recording snapshot_download (fake HF cache layout) + fake HfApi
    (up-to-date remote: same sha as what we just 'downloaded')."""

    def fake_snapshot_download(repo_id, token=None, local_dir=None,
                               allow_patterns=None, cache_dir=None,
                               tqdm_class=None):
        calls.append({"repo_id": repo_id,
                      "allow_patterns": allow_patterns,
                      "cache_dir": cache_dir})
        hub = cache_dir if cache_dir else os.path.join(config.HF_HOME_COLD, "hub")
        repo_dir = os.path.join(hub, "models--" + repo_id.replace("/", "--"))
        snap = os.path.join(repo_dir, "snapshots", SHA)
        os.makedirs(snap, exist_ok=True)
        with open(os.path.join(snap, "model.safetensors"), "wb") as f:
            f.write(b"w" * 64)
        os.makedirs(os.path.join(repo_dir, "refs"), exist_ok=True)
        with open(os.path.join(repo_dir, "refs", "main"), "w") as f:
            f.write(SHA + "\n")
        return snap

    class _FakeHfApi:
        def __init__(self, token=None):
            pass

        def repo_info(self, repo_id, timeout=None):
            # timeout kwarg: R12-SecM1 — the sources pass timeout=30.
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
    the window deterministically; the queued-True assert below turns
    any residual drop into a loud failure instead of a slow timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if mid not in server.runner.running_keys():
            return
        time.sleep(0.02)
    raise AssertionError(f"{mid}: runner still holds an in-flight job "
                         f"({server.runner.running_keys()})")


def _wait_make_hot_ran(mid, timeout=10):
    """R12-TestsM1 (Tests Major-1): same latent flake as
    tests/e2e/test_e2e_offline.py's copy — _wait_status() with the
    default want=('done', 'error') matches the STALE pre-job 'done'
    before the make-hot worker thread starts. Wait until the job has
    actually run: transient 'making_hot' status (job in flight),
    terminal 'error' (job failed — the test's next assert fails fast),
    or the job's persistent effect hot=True (cannot be missed on a
    fast machine where the job settles between polls; only the job
    itself can write it — the route short-circuits with 200, not the
    202 these tests assert, for already-hot records)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        rec = state_mod.store().get(mid)
        if rec and (rec["status"] in ("making_hot", "error")
                    or rec.get("hot")):
            return
        time.sleep(0.02)
    raise AssertionError(f"{mid}: make-hot job never ran; "
                         f"last state: {state_mod.store().get(mid)}")


def test_include_flows_from_add_route_through_make_hot(client, monkeypatch):
    """F2 regression pin: the add route stores the include filter on the
    record, the cold download honors it, AND the make-hot
    snapshot_download run honors it too (previously the hot step ran
    with NO allow_patterns and pulled the entire repo)."""
    calls = []
    fake_dl, fake_api = _make_fakes(calls)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_dl)
    monkeypatch.setattr(huggingface_hub, "HfApi",
                        lambda token=None: fake_api(token))

    # 1. ADD with an include filter --------------------------------
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": REPO,
                          "include": "*.safetensors"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "org--inc"

    # 2. Wait for the cold download job to settle -------------------
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"download failed: {rec['message']}"
    rec = state_mod.store().get(mid)
    assert rec["include"] == ["*.safetensors"], \
        "the record must store the include filter verbatim"

    # Arch Minor 4: the cold download now pins its cache root explicitly
    # (cache_dir=<HF_HOME_COLD>/hub, behavior-identical to the old
    # HF_HOME-env default), so "cold" is no longer "cache_dir is None".
    cold_hub = os.path.join(config.HF_HOME_COLD, "hub")
    cold_calls = [c for c in calls if c["cache_dir"] in (None, cold_hub)]
    assert len(cold_calls) == 1, f"exactly one cold download, got {calls}"
    assert cold_calls[0]["allow_patterns"] == ["*.safetensors"], \
        "the cold snapshot_download must honor the include filter"

    # 3. MAKE HOT (queued -> job pool -> make_hot -> fake) -----------
    _wait_runner_settled(mid)
    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    assert r.json()["queued"] is True, r.text
    _wait_make_hot_ran(mid)
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"make-hot failed: {rec['message']}"
    rec = state_mod.store().get(mid)
    assert rec["hot"] is True

    hot_hub = os.path.join(config.HF_HOME_HOT, "hub")
    hot_calls = [c for c in calls if c["cache_dir"] == hot_hub]
    assert len(hot_calls) == 1, f"exactly one hot-side run, got {calls}"
    assert hot_calls[0]["allow_patterns"] == ["*.safetensors"], \
        "F2: the hot-side snapshot_download must honor the include filter too"


def test_add_without_include_passes_no_allow_patterns(client, monkeypatch):
    """No include filter -> allow_patterns=None (the full repo) for BOTH
    the cold download and the make-hot run."""
    calls = []
    fake_dl, fake_api = _make_fakes(calls)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_dl)
    monkeypatch.setattr(huggingface_hub, "HfApi",
                        lambda token=None: fake_api(token))

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/plain"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]

    rec = _wait_status(mid)
    assert rec["status"] == "done", f"download failed: {rec['message']}"
    assert state_mod.store().get(mid)["include"] is None

    _wait_runner_settled(mid)
    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    assert r.json()["queued"] is True, r.text
    _wait_make_hot_ran(mid)
    rec = _wait_status(mid)
    assert rec["status"] == "done", f"make-hot failed: {rec['message']}"

    assert len(calls) == 2, f"one cold + one hot call, got {calls}"
    assert all(c["allow_patterns"] is None for c in calls), \
        f"no include -> no allow_patterns, got {calls}"
