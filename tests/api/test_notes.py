"""Model notes: free-form user metadata on a record, editable at any
time (even while a job is running — the PUT endpoint has no busy
guard by design, the documented-exception class of unhot's
synchronous write).

HF path only (offline-safe: HuggingFaceSource.resolve() is a pure
local name parse, and the background download job's network boundary
is faked the way tests/api/test_api_paths.py does it).
"""
import time

# Arch Major-3 + Ponytail D1 (themed project-wide review): the runner
# is lifespan-scoped — read it at CALL time via server.runner (the
# import-time slot is None).
import hf_ui.server as server
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import HuggingFaceSource


def _fake_offline_download(monkeypatch):
    """The job's network boundary, faked: the download 'succeeds'
    without touching huggingface.co (fully offline test)."""
    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)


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


def test_add_model_with_note_persists_it(client, monkeypatch):
    """POST /api/models carries `note` -> the persisted record has it
    (note is source-agnostic; this pins the HF side)."""
    _fake_offline_download(monkeypatch)

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/notes",
                          "note": "7B LoRA tuned for character RP"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "org--notes"
    assert state_mod.store().get(mid)["note"] == \
        "7B LoRA tuned for character RP"
    # P1 (themed project-wide review): the worker thread does
    # post-status work (_persist_job_success / size persistence) after
    # the status wait returns — wait for the runner to settle so no
    # thread outlives the test and touches state after fixture
    # teardown. The 202 above proves the job was QUEUED, not that it
    # ran — without this wait the test ended with the download job
    # still in flight in the runner's worker pool.
    _wait_runner_settled(mid)


def test_add_model_without_note_defaults_to_none(client, monkeypatch):
    _fake_offline_download(monkeypatch)

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/plain"})
    assert r.status_code == 202, r.text
    assert state_mod.store().get("org--plain")["note"] is None


def test_note_flows_into_list_and_detail_responses(client):
    """Records are serialized whole, so `note` lands in both GET
    responses with no special handling (spec: verify, don't add)."""
    state_mod.store().upsert(state_mod.new_record(
        id="org--noted", source="huggingface", name="org/noted",
        repo_id="org/noted", status="done", note="the good one"))

    r = client.get("/api/models")
    assert r.status_code == 200, r.text
    models = {m["id"]: m for m in r.json()["models"]}
    assert models["org--noted"]["note"] == "the good one"

    r2 = client.get("/api/models/org--noted")
    assert r2.status_code == 200, r2.text
    assert r2.json()["note"] == "the good one"


def test_put_note_set_overwrite_clear_null_and_empty(client):
    """PUT /api/models/{id}/note: set, overwrite, clear via
    {"note": null} and clear via {"note": ""} (the stored value is
    null either way)."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--pn", source="huggingface", name="org/pn",
        repo_id="org/pn", status="done"))

    r = client.put("/api/models/org--pn/note", json={"note": "first"})
    assert r.status_code == 200, r.text
    assert r.json() == {"id": "org--pn", "note": "first"}
    assert st.get("org--pn")["note"] == "first"

    r = client.put("/api/models/org--pn/note", json={"note": "second"})
    assert r.status_code == 200, r.text
    assert r.json() == {"id": "org--pn", "note": "second"}
    assert st.get("org--pn")["note"] == "second"

    r = client.put("/api/models/org--pn/note", json={"note": None})
    assert r.status_code == 200, r.text
    assert r.json() == {"id": "org--pn", "note": None}
    assert st.get("org--pn")["note"] is None

    client.put("/api/models/org--pn/note", json={"note": "again"})
    assert st.get("org--pn")["note"] == "again"
    r = client.put("/api/models/org--pn/note", json={"note": ""})
    assert r.status_code == 200, r.text
    assert r.json() == {"id": "org--pn", "note": None}
    assert st.get("org--pn")["note"] is None, \
        "empty string must clear: the stored value is null"


def test_put_note_unknown_model_is_404(client):
    r = client.put("/api/models/ghost--ghost/note", json={"note": "x"})
    assert r.status_code == 404, r.text
    assert r.json() == {"error": "model not found"}


def test_put_note_over_length_is_422_with_error_envelope(client):
    """max_length=1024 -> pydantic 422, rendered through the single
    {"error": ...} envelope (never {"detail"})."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--long", source="huggingface", name="org/long",
        repo_id="org/long", status="done"))

    r = client.put("/api/models/org--long/note", json={"note": "x" * 1025})
    assert r.status_code == 422, r.text
    body = r.json()
    assert "error" in body and "detail" not in body, \
        "the single {'error': ...} envelope must be used, not {'detail'}"
    assert "note" in body["error"], \
        f"the flattened message should name the offending field: {body['error']!r}"
    # The rejection must not have stored anything.
    assert st.get("org--long")["note"] is None


def test_busy_pending_record_still_accepts_note_update(client):
    """The 'editable while downloading' contract: 'pending' is a busy
    status (BUSY_STATUSES), yet the note route has NO busy guard
    (metadata write, not a file mutation) — the PUT succeeds on a
    busy record and leaves the job status untouched."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--busynote", source="huggingface", name="org/busynote",
        repo_id="org/busynote", status="pending"))

    r = client.put("/api/models/org--busynote/note",
                   json={"note": "downloading now"})
    assert r.status_code == 200, r.text
    assert r.json() == {"id": "org--busynote", "note": "downloading now"}
    assert st.get("org--busynote")["note"] == "downloading now"
    assert st.get("org--busynote")["status"] == "pending", \
        "the note write must not disturb the record's job status"
