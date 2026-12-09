"""Arch M5 / Linting Major 1: the API used to ship TWO error envelope
shapes — HTTPException rendered {"detail"} (FastAPI's default) while
every app-returned JSONResponse used {"error"}. An app-level
HTTPException handler now re-renders every HTTPException as
{"error": ...}, making {"error"} the single envelope. R12-TestsM3
(round-12 review): pydantic validation 422s get the envelope too —
pre-R12 they kept FastAPI's built-in {"detail"} shape ('framework-level,
out of scope'), so a non-object JSON body (POST /api/models with
[1,2,3]) was the ONLY error shape in the app without {"error"}.
"""
from fastapi.testclient import TestClient

from hf_ui import server
from hf_ui import state as state_mod
from hf_ui.server import app
from hf_ui.sources.huggingface import HuggingFaceSource


def test_record_404_uses_error_envelope(client):
    """_record_or_404's HTTPException(404) must now render
    {"error": "model not found"} instead of {"detail": ...}."""
    r = client.get("/api/models/does-not-exist")
    assert r.status_code == 404
    assert r.json() == {"error": "model not found"}, r.text


def test_unhot_failure_uses_error_envelope(client, monkeypatch):
    """unhot's HTTPException(400, 'unhot failed: ...') must render
    {"error": ...} containing 'unhot failed' — no legacy "detail" key."""
    def boom(_self, record):
        raise RuntimeError("boom")

    monkeypatch.setattr(HuggingFaceSource, "unhot", boom)

    state_mod.store().upsert(
        state_mod.new_record(id="org--env", source="huggingface",
                             name="org/env", repo_id="org/env",
                             status="done", hot=True))

    r = client.post("/api/models/org--env/unhot")
    assert r.status_code == 400, r.text
    body = r.json()
    assert "detail" not in body, \
        f"the legacy FastAPI {{'detail'}} envelope must be gone: {body}"
    assert "unhot failed" in body["error"], r.text


def test_unhandled_exception_uses_error_envelope(monkeypatch):
    """Round-7 Arch m-1: an unhandled (non-HTTPException) error used to
    fall through to Starlette's ServerErrorMiddleware default — a
    PLAIN-TEXT 'Internal Server Error' body that broke the single
    {"error": ...} envelope (this pin fails on that old plain-text
    response). Force a real route (check-updates -> check_record in the server
    namespace)
    to raise: the client gets 500 + {"error": "internal server error"}
    (no internals leaked); the real traceback stays in the server log.

    Note: starlette (1.10) routes an app-level Exception handler to the
    ServerErrorMiddleware, which ALWAYS re-raises the exception after
    sending the response ('allows test clients to optionally raise the
    error within the test case') — so this test uses a local TestClient
    with raise_server_exceptions=False to observe the response the
    client actually receives (the shared `client` fixture would
    re-raise the RuntimeError in-test)."""

    def boom(record):
        raise RuntimeError("boom")

    monkeypatch.setattr(server, "check_record", boom)

    state_mod.store().upsert(
        state_mod.new_record(id="org--500", source="huggingface",
                             name="org/500", repo_id="org/500",
                             status="done"))

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/api/models/org--500/check-updates")
    assert r.status_code == 500, \
        (f"Round-7 Arch m-1: expected the handled 500, got "
         f"{r.status_code}: {r.text!r}")
    body = r.json()
    assert body == {"error": "internal server error"}, \
        f"the envelope must be exactly {{'error': ...}}: {body}"


def test_non_object_json_body_422_uses_error_envelope(client):
    """R12-TestsM3 (round-12 review, Tests Major-3): a NON-OBJECT JSON
    body (POST /api/models with [1,2,3]) fails pydantic's model
    validation. Pre-R12 this fell through to FastAPI's DEFAULT 422
    rendering — {"detail": [...]}, the only error shape in the app
    without the {"error"} envelope. Now an app-level
    RequestValidationError handler re-renders it as
    {"error": <flattened pydantic message>} with status 422."""
    r = client.post("/api/models",
                    content="[1,2,3]",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422, r.text
    body = r.json()
    assert "detail" not in body, \
        f"FastAPI's default 422 shape must be gone: {body}"
    assert set(body) == {"error"}, \
        f"the envelope must be exactly {{'error': ...}}: {body}"
    assert "valid dictionary or object" in body["error"], r.text


def test_non_object_json_string_body_422_uses_error_envelope(client):
    """R12-TestsM3: a JSON *string* body (not an array) is the same
    non-object class — pin the shape a second way so a fix that only
    special-cases arrays cannot pass."""
    r = client.post("/api/models",
                    content="\"str\"",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422, r.text
    body = r.json()
    assert set(body) == {"error"}, f"the envelope must be exactly {{'error': ...}}: {body}"
