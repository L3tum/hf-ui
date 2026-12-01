"""F3: two concurrent POST /api/models for the same NEW model used to
both pass the `st.get(mid)` 409 check before either upserted; the
second then hit `runner.submit()` returning False — which the add
route mistook for "server shutting down" and answered 503 + record
settled to status='error', even though the first request's job was
about to download the model.

Pin: submit() False with `mid in runner.running_keys()` (the
same-key-already-running semantics the runner itself provides — see
test_make_hot_busy_says_job_already_running in test_review_api_fixes.py)
must yield 202 {"id": mid} and must NOT settle the record to error.
The truly-closed-runner case (503 + record settled to error) stays
pinned by test_add_model_runner_closed_503_settles_record_to_error.
"""
from hf_ui import server
from hf_ui import state as state_mod


def test_concurrent_add_same_model_is_202_not_503(client, monkeypatch):
    """F3: submit() False because a job with the SAME KEY IS ALREADY
    RUNNING (not because the runner is closed) -> 202 {"id": mid}, and
    the record is left untouched (status stays 'pending', NOT settled
    to 'error') — the concurrent request's job will run the download."""
    mid = "org--f3"

    def refused_submit(key, fn, *args):
        return False   # runner.submit(): "a job with the same key is already running"

    monkeypatch.setattr(server.runner, "submit", refused_submit)
    monkeypatch.setattr(server.runner, "running_keys", lambda: [mid])

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/f3"})
    assert r.status_code == 202, r.text
    assert r.json() == {"id": mid}

    rec = state_mod.store().get(mid)
    assert rec is not None, "the record must still exist"
    assert rec["status"] == "pending", \
        (f"F3: the same-key-in-flight refusal must NOT settle the record, "
         f"got status={rec['status']!r} message={rec['message']!r}")
    assert rec["error"] is None, \
        "F3: the record must not carry a terminal error"


def test_closed_runner_still_503_when_nothing_in_flight(client, monkeypatch):
    """F3's disambiguation must not swallow the genuinely-closed case:
    submit() False AND the key is NOT in flight -> the existing 503
    branch runs (record settled to error, 'job queue closed')."""
    mid = "org--f3c"

    def refused_submit(key, fn, *args):
        return False

    monkeypatch.setattr(server.runner, "submit", refused_submit)
    monkeypatch.setattr(server.runner, "running_keys", lambda: [])

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/f3c"})
    assert r.status_code == 503, r.text
    assert "shutting down" in r.json()["error"]

    rec = state_mod.store().get(mid)
    assert rec is not None and rec["status"] == "error", \
        "a truly closed runner must still settle the record to error"
