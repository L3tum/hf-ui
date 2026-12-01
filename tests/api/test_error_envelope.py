"""Arch M5 / Linting Major 1: the API used to ship TWO error envelope
shapes — HTTPException rendered {"detail"} (FastAPI's default) while
every app-returned JSONResponse used {"error"}. An app-level
HTTPException handler now re-renders every HTTPException as
{"error": ...}, making {"error"} the single envelope. Pydantic
validation 422s keep FastAPI's built-in shape (framework-level, out of
scope).
"""
from hf_ui import state as state_mod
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
