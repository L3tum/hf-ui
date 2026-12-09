"""Round-9 themed-review pins. Uses the shared client fixture from
tests/conftest.py.

- Bugs MEDIUM-1: make-hot on a status="error" record is refused (409)
  instead of settling the record to "done" and erasing the failure.
- Security M-2: the last-resort 500 handler logs a SCRUBBED traceback
  (paths -> $VAR names, secrets -> [REDACTED]).
"""
import logging
from types import SimpleNamespace

from hf_ui import config, server
from hf_ui import state as state_mod

# ---------------------------------------------------------------------------
# Bugs MEDIUM-1: make-hot on a status="error" record is refused (409)
# ---------------------------------------------------------------------------

def test_make_hot_error_record_refused_409(client):
    """Bugs MEDIUM-1: a Civitai record whose download failed
    (status="error") must NOT be make-hottable — job_make_hot ends in
    _persist_job_success, which unconditionally writes status="done" +
    hot=True and would erase the failure signal (Civitai make-hot is a
    pure local copytree with no repair pass, so a partial download
    would be served "complete" from the hot location). The route
    refuses with 409 and the record keeps its error state verbatim."""
    state_mod.store().upsert(
        state_mod.new_record(id="civitai-42-failed", source="civitai.com",
                             name="failed-model", civitai_model_id=42,
                             civitai_dir="42-failed", status="error",
                             message="download failed: connection reset",
                             error="download failed: connection reset"))

    r = client.post("/api/models/civitai-42-failed/hot")
    assert r.status_code == 409, r.text
    assert "error state" in r.json()["error"], \
        "the refusal must say the record is in an error state"
    assert "download failed: connection reset" in r.json()["error"], \
        "the refusal must carry the record's failure text"

    rec = state_mod.store().get("civitai-42-failed")
    assert rec["status"] == "error", \
        "a refused make-hot must not settle the record to done"
    assert rec["hot"] is False, "a refused make-hot must not mark hot"
    assert rec["message"] == "download failed: connection reset", \
        "the failure message must survive verbatim"
    assert rec["error"] == "download failed: connection reset"


def test_make_hot_retry_allowed_after_make_hot_failure(client, monkeypatch):
    """Regression (error_op tag): a record whose last failure was
    MAKE-HOT itself (error_op="make_hot" — e.g. the hot volume was
    read-only / wrongly owned at the time) is allowed to retry
    make-hot. The old guard 409'd every status="error" record with
    'retry the download before making it hot', dead-ending an already-
    downloaded model whose download had succeeded. The retry is safe:
    the sources re-validate the cold copy inside make_hot."""
    state_mod.store().upsert(
        state_mod.new_record(id="civitai-45-hotfail", source="civitai.com",
                             name="hotfail", civitai_model_id=45,
                             civitai_dir="45-hotfail", status="error",
                             error_op="make_hot",
                             message="make hot failed: permission denied",
                             error="make hot failed: permission denied"))

    captured = {"fn": None}
    real_submit = server.runner.submit

    def capturing_submit(key, fn, *args, **kwargs):
        captured["fn"] = fn
        return real_submit(key, fn, *args, **kwargs)

    monkeypatch.setattr(server.runner, "submit", capturing_submit)

    r = client.post("/api/models/civitai-45-hotfail/hot")
    assert r.status_code == 202, r.text
    assert r.json().get("queued") is True, r.text
    from hf_ui.workflows import job_make_hot
    assert captured["fn"] is job_make_hot, \
        "the retry must queue the make-hot job, not something else"


def test_make_hot_error_refusal_scrubs_poisoned_record_text(client):
    """Bugs MEDIUM-1 (defense depth): a hand-edited state.json can put
    anything in error/message — the refusal text is re-scrubbed (the
    unhot-route idiom), so a poisoned record cannot smuggle a raw
    container path into the HTTP response."""
    state_mod.store().upsert(
        state_mod.new_record(id="civitai-43-poisoned", source="civitai.com",
                             name="poisoned", civitai_model_id=43,
                             civitai_dir="43-poisoned", status="error",
                             message=f"boom at {config.MODEL_ROOT}/w.bin"))

    r = client.post("/api/models/civitai-43-poisoned/hot")
    assert r.status_code == 409, r.text
    assert config.MODEL_ROOT not in r.json()["error"], \
        "the raw container path must not reach the HTTP response"
    assert "$MODEL_ROOT" in r.json()["error"], \
        "the path must be scrubbed to its $VAR name in the refusal"


def test_make_hot_already_hot_record_unaffected(client, monkeypatch):
    """Bugs MEDIUM-1 control: the guard sits AFTER the Perf M3
    idempotency check — an already-hot record still answers
    {"hot": True} (202) immediately without queueing a job."""
    state_mod.store().upsert(state_mod.new_record(
        id="civitai-44-already", source="civitai.com", name="already",
        civitai_model_id=44, civitai_dir="44-already",
        status="done", hot=True, hot_size_bytes=10))

    queued = {"n": 0}
    real_submit = server.runner.submit

    def counting_submit(key, fn, *args, **kwargs):
        queued["n"] += 1
        return real_submit(key, fn, *args, **kwargs)

    monkeypatch.setattr(server.runner, "submit", counting_submit)

    r = client.post("/api/models/civitai-44-already/hot")
    assert r.status_code == 202, r.text
    assert r.json() == {"hot": True}, r.text
    assert queued["n"] == 0, \
        "the idempotency path must still take no job"


# ---------------------------------------------------------------------------
# Security M-2: last-resort 500 handler logs a scrubbed traceback
# ---------------------------------------------------------------------------

def test_unhandled_exception_handler_logs_scrubbed_traceback(caplog,
                                                            monkeypatch):
    """Security M-2: the last-resort 500 handler used to dump the
    unscrubbed traceback via exc_info=exc — exception text can embed
    container paths / the Civitai API key / HF token. The handler now
    logs the scrubbed traceback text ($VAR names + [REDACTED]); the
    client response stays the generic envelope."""
    monkeypatch.setattr(config, "CIVITAI_API_KEY", "civ-secret-key-xyz123")

    request = SimpleNamespace(
        method="POST", url=SimpleNamespace(path="/api/models/x/hot"))
    try:
        raise RuntimeError(f"boom at {config.MODEL_ROOT}/weights.bin "
                           "key=civ-secret-key-xyz123")
    except RuntimeError as e:
        exc = e

    with caplog.at_level(logging.ERROR, logger="hf_ui.server"):
        resp = server._unhandled_exception_handler(request, exc)

    # Client side: unchanged generic envelope, no internals.
    assert resp.status_code == 500
    body = resp.body.decode()
    assert "internal server error" in body
    assert config.MODEL_ROOT not in body
    assert "civ-secret-key-xyz123" not in body

    # Log side: the handler's record is scrubbed but still a traceback.
    records = [rec for rec in caplog.records
               if rec.name == "hf_ui.server" and rec.levelno == logging.ERROR]
    assert records, "the handler must log the traceback"
    msg = records[-1].getMessage()
    assert "$MODEL_ROOT" in msg, \
        "the path must be scrubbed to its $VAR name in the log"
    assert "[REDACTED]" in msg, "the Civitai key must be redacted in the log"
    assert config.MODEL_ROOT not in msg
    assert "civ-secret-key-xyz123" not in msg
    assert "Traceback" in msg, \
        "the round-7 intent (real traceback in the server log) is preserved"
