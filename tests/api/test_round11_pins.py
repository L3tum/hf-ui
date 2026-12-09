"""Round-11 review pins (API level).

- R11-SecL4: AddModelRequest field length caps (name 256 / local_dir
  1024) -> pydantic 422, earlier failure than the 1 MB body cap.
- R11-BugsL3: a local_dir sent with a non-Hugging-Face source is
  refused with 400 (it used to be silently ignored — Civitai's
  start_download never reads local_dir).
- R11-BugsI1: cross-host Civitai dedup — the same civitai_model_id
  tracked under civitai.com must 409 when added via civitai.red
  (and vice versa); the dedup scan now matches ANY Civitai host.
"""
import os
import time

# Arch Major-3 + Ponytail D1 (themed project-wide review): the runner
# is lifespan-scoped — read it at CALL time via server.runner (the
# import-time slot is None).
import hf_ui.server as server
from hf_ui import config
from hf_ui import state as state_mod

# ---------------------------------------------------------------------------
# R11-SecL4: pydantic length caps on AddModelRequest
# ---------------------------------------------------------------------------

def test_add_model_name_over_256_chars_is_422(client):
    """R11-SecL4: name is capped at 256 chars — a 300-char name fails
    pydantic validation with 422 (the caps document intent and fail
    earlier than the 1 MB body cap would)."""
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "a" * 300})
    assert r.status_code == 422, r.text
    assert "name" in r.text, \
        "the 422 detail must name the offending field"


def test_add_model_local_dir_over_1024_chars_is_422(client):
    """R11-SecL4: local_dir is capped at 1024 chars — a 2000-char
    local_dir fails pydantic validation with 422."""
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/ok",
                          "local_dir": "x" * 2000})
    assert r.status_code == 422, r.text
    assert "local_dir" in r.text, \
        "the 422 detail must name the offending field"


def test_add_model_at_cap_lengths_is_not_rejected_by_caps(client):
    """R11-SecL4 control: EXACT-cap values (256-char name, 1024-char
    local_dir) must pass the caps themselves — the 400 comes from the
    route-level containment check, NOT from a 422.

    (The local_dir fixture is ABSOLUTE + outside the managed roots:
    a relative path is resolved against $MODEL_ROOT before the
    containment check, so a bare 1024-char relative name would now land
    INSIDE $MODEL_ROOT and pass containment — the refusal this pin
    guards moved to genuinely-out-of-root paths.)"""
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "a" * 256,
                          "local_dir": "/" + "y" * 1023})
    assert r.status_code == 400, r.text
    assert "local_dir must resolve" in r.json()["error"]


# ---------------------------------------------------------------------------
# ImportRequest field length caps (round-14 review: the same R11-SecL4
# hardening applied to the LAST unbounded request schema — pre-fix,
# `source` / `repo_id` / `model_dir` had no per-field caps)
# ---------------------------------------------------------------------------

def test_import_request_over_cap_fields_are_422(client):
    """Round-14 review: ImportRequest carries the same per-field caps as
    AddModelRequest — a multi-KB repo_id / model_dir / source fails
    pydantic validation with 422 (and the 422 detail must name the
    offending field)."""
    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "a" * 300})
    assert r.status_code == 422, r.text
    assert "repo_id" in r.text

    r = client.post("/api/discovered/import",
                    json={"source": "civitai.com", "model_dir": "b" * 300})
    assert r.status_code == 422, r.text
    assert "model_dir" in r.text


def test_import_request_at_cap_lengths_passes_caps(client):
    """Round-14 review control: EXACT-cap values pass the caps themselves
    — the failure (if any) comes from the route-level checks, not a 422."""
    r = client.post("/api/discovered/import",
                    json={"source": "huggingface",
                          "repo_id": "a" * 256})
    assert r.status_code == 400, r.text   # 'org/repo' format check, not 422
    assert "repo_id" in r.json()["error"]


# ---------------------------------------------------------------------------
# R11-BugsL3: local_dir with a non-HF source is refused, not ignored
# ---------------------------------------------------------------------------

def test_add_model_civitai_with_local_dir_is_400(client):
    """R11-BugsL3: a local_dir sent with source='civitai.com' was
    silently ignored (CivitaiSource.start_download never reads
    local_dir) — the record would track a model whose files land in
    $CIVITAI_DIR_COLD, not where the client pointed. Now refused with
    400 BEFORE any remote lookup (offline by design)."""
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "x",
                          "local_dir": "/models/somewhere"})
    assert r.status_code == 400, r.text
    assert r.json()["error"] == \
        "local_dir is only supported for Hugging Face models"


def test_add_model_civitai_red_with_local_dir_is_400(client):
    """R11-BugsL3: the check fires for EVERY non-HF source id —
    civitai.red included (not just civitai.com)."""
    r = client.post("/api/models",
                    json={"source": "civitai.red", "name": "x",
                          "local_dir": os.path.join(config.MODEL_ROOT,
                                                    "civitai-target")})
    assert r.status_code == 400, r.text
    assert r.json()["error"] == \
        "local_dir is only supported for Hugging Face models"


def test_add_model_civitai_with_safe_local_dir_is_400(client):
    """R11-BugsL3 fires even when the path WOULD pass the containment
    check — a safe dir under $MODEL_ROOT sent with a Civitai source is
    still refused (source mismatch is checked before path validation)."""
    local_dir = os.path.join(config.MODEL_ROOT, "civitai-target")
    os.makedirs(local_dir, exist_ok=True)
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "x",
                          "local_dir": local_dir})
    assert r.status_code == 400, r.text
    assert r.json()["error"] == \
        "local_dir is only supported for Hugging Face models"


def test_add_model_hf_with_local_dir_still_accepted(client, monkeypatch):
    """R11-BugsL3 control: Hugging Face is the ONLY source that accepts
    local_dir — the accepted path (202 + record carries local_dir
    verbatim) must still work for source='huggingface'. The raising
    snapshot_download fake (R6-T3 pattern) settles the queued job to
    'error' deterministically and the wait below runs it to TERMINAL
    state so no live job outlives the test."""
    import time

    import huggingface_hub

    def fake_snapshot_download(*args, **kwargs):
        raise RuntimeError("offline pin: the test network is closed")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    local_dir = os.path.join(config.MODEL_ROOT, "models", "r11-hf-dir")
    os.makedirs(local_dir, exist_ok=True)

    r = client.post("/api/models",
                    json={"source": "huggingface",
                          "name": "org/r11-hf-dir",
                          "local_dir": local_dir})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "org--r11-hf-dir"
    rec = state_mod.store().get(mid)
    assert rec is not None and rec["local_dir"] == local_dir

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
    assert st.get(mid)["local_dir"] == local_dir


# ---------------------------------------------------------------------------
# R11-BugsI1: cross-host Civitai dedup
# ---------------------------------------------------------------------------

def test_add_civitai_red_dup_of_tracked_civitai_com_model_is_409(client,
                                                                monkeypatch):
    """R11-BugsI1: the same civitai_model_id tracked under civitai.com
    must 409 when added via civitai.red — the dedup scan now matches
    records whose source is ANY Civitai host (CIVITAI_BASES) instead
    of the exact request source. The seeded record uses a DIFFERENT
    slug so the hit comes from the civitai_model_id scan, not from
    st.get(mid) (record ids are host-agnostic: civitai-42-<slug>)."""
    from hf_ui.sources.civitai import CivitaiSource

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="civitai-42-old-name", source="civitai.com", name="Old Name",
        civitai_model_id=42, civitai_dir="42-old-name", status="done"))

    # The remote model was renamed -> same id, new slug (the R6-B5
    # scenario, but now crossing the civitai.com -> civitai.red host
    # boundary).
    monkeypatch.setattr(
        CivitaiSource, "resolve",
        lambda self, name: {"name": "New Name", "civitai_model_id": 42,
                            "civitai_dir": "42-new-name"})

    r = client.post("/api/models",
                    json={"source": "civitai.red", "name": "anything"})
    assert r.status_code == 409, r.text
    assert r.json()["error"] == \
        "model already tracked (civitai model id 42)"
    assert st.get("civitai-42-new-name") is None, \
        "the cross-host twin must not be tracked"


def test_add_civitai_com_dup_of_tracked_civitai_red_model_is_409(client,
                                                                monkeypatch):
    """R11-BugsI1 (vice versa): tracked under civitai.red, re-added via
    civitai.com -> the SAME 409 from the cross-host scan."""
    from hf_ui.sources.civitai import CivitaiSource

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="civitai-43-old-name", source="civitai.red", name="Old Name",
        civitai_model_id=43, civitai_dir="43-old-name", status="done"))

    monkeypatch.setattr(
        CivitaiSource, "resolve",
        lambda self, name: {"name": "New Name", "civitai_model_id": 43,
                            "civitai_dir": "43-new-name"})

    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "anything"})
    assert r.status_code == 409, r.text
    assert r.json()["error"] == \
        "model already tracked (civitai model id 43)"
    assert st.get("civitai-43-new-name") is None


def _wait_runner_settled(mid, timeout=10):
    """P1 (themed project-wide review): the worker thread does
    post-status work (_persist_job_success / size persistence) after
    the status wait returns — wait for the runner to settle so no
    thread outlives the test and touches state after fixture teardown.

    A Future completes exactly when the job-wrapper function has fully
    returned (hf_ui/jobs.py), so `mid not in runner.running_keys()` is
    the "worker settled" condition (same idiom as
    tests/e2e/test_e2e_offline.py::_wait_runner_settled)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if mid not in server.runner.running_keys():
            return
        time.sleep(0.02)
    raise AssertionError(f"{mid}: runner still holds an in-flight job "
                         f"({server.runner.running_keys()})")


def test_add_hf_record_does_not_trigger_civitai_dedup_scan(client, monkeypatch):
    """R11-BugsI1 control: an HF record is never in CIVITAI_BASES, so
    the widened scan condition must not treat HF records as civitai
    duplicates (and a fresh civitai add with an id that no civitai
    record carries must pass the scan and reach the queued-download
    path — 202)."""
    import hf_ui.sources.civitai as civ

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--r11-ctl", source="huggingface", name="org/r11-ctl",
        repo_id="org/r11-ctl", status="done"))

    monkeypatch.setattr(
        civ.CivitaiSource, "resolve",
        lambda self, name: {"name": "Ctl Model", "civitai_model_id": 44,
                            "civitai_dir": "44-ctl-model"})

    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(civ.CivitaiSource, "start_download",
                        fake_start_download)

    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "anything"})
    assert r.status_code == 202, r.text
    assert r.json()["id"] == "civitai-44-ctl-model"
    # P1 (themed project-wide review): the worker thread does
    # post-status work (_persist_job_success / size persistence) after
    # the status wait returns — wait for the runner to settle so no
    # thread outlives the test and touches state after fixture
    # teardown. The 202 above proves the job was QUEUED, not that it
    # ran — without this wait the test ended with the download job
    # still in flight in the runner's worker pool.
    _wait_runner_settled(r.json()["id"])
