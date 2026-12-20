"""Round-14 review: POST /api/normalize-gguf (the script-parity GGUF
linker). API-level pin: the route returns the summary dict and the
links land on disk under $MODEL_ROOT/gguf (conftest wipes the roots
per test)."""
import os

from hf_ui import config


def test_normalize_gguf_endpoint_links_folders(client):
    """POST /api/normalize-gguf links a folder that holds a main quant:
    200 + a summary reporting one link, the model.gguf symlink really on
    disk and RELATIVE, and the run is idempotent (a second call reports
    unchanged, never a second link)."""
    gguf_root = os.path.join(config.MODEL_ROOT, "gguf")
    d = os.path.join(gguf_root, "Qwen-27B")
    os.makedirs(d)
    with open(os.path.join(d, "Qwen-Q8_0.gguf"), "wb") as f:
        f.write(b"x")

    r = client.post("/api/normalize-gguf")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["linked"] == 1
    assert body["dirs"][0]["dir"] == "Qwen-27B"
    assert os.readlink(os.path.join(d, "model.gguf")) == "Qwen-Q8_0.gguf"

    # Idempotent re-run.
    r2 = client.post("/api/normalize-gguf")
    assert r2.status_code == 200
    assert r2.json()["linked"] == 0
    assert r2.json()["unchanged"] == 1


def test_normalize_gguf_endpoint_without_gguf_dir(client):
    """With no $MODEL_ROOT/gguf at all the route still answers 200 with an
    empty summary (nothing to normalize is not an error — the UI can
    offer the action on a fresh container)."""
    r = client.post("/api/normalize-gguf")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dirs"] == [] and body["linked"] == 0


def _gguf_lines():
    from hf_ui import audit
    entries, _last = audit.snapshot(0)
    return [e for e in entries
            if e["kind"] == "api-call" and e["action"] == "gguf.normalize"]


def test_normalize_gguf_success_writes_exactly_one_audit_line(client):
    """Finding 4 (audit coverage): the success branch of POST
    /api/normalize-gguf owes exactly ONE api-call line (result=ok, the
    counters as params). This file pinned the LINKING behavior but never
    the audit trail — the same coverage hole finding 4 names, closed
    from this file (test_audit.py owns the record() primitives, not the
    route-level lines)."""
    gguf_root = os.path.join(config.MODEL_ROOT, "gguf")
    d = os.path.join(gguf_root, "Qwen-27B")
    os.makedirs(d)
    with open(os.path.join(d, "Qwen-Q8_0.gguf"), "wb") as f:
        f.write(b"x")

    r = client.post("/api/normalize-gguf")
    assert r.status_code == 200, r.text

    lines = _gguf_lines()
    assert len(lines) == 1, f"one command, one line: {lines}"
    assert lines[0]["result"] == "ok"
    # audit._value stringifies params (True -> "true", 1 -> "1").
    assert lines[0]["params"]["linked"] == "1"
    assert lines[0]["actor"] == "anonymous"  # open mode


def test_normalize_gguf_failure_writes_audit_error_and_500(monkeypatch):
    """Finding 4: the FAILURE branch (an escaping walk error -> the route
    records result=error + re-raises for the standard 500 envelope) was
    entirely untested. raise_server_exceptions=False + the app's
    Exception handler give the client-side view of the bug path
    (test_error_envelope.py's idiom): 500 + the single envelope, and
    exactly one audit line carrying the scrubbed reason."""
    from fastapi.testclient import TestClient

    from hf_ui import server
    from hf_ui.server import app

    def boom():
        raise OSError(5, "walk exploded at /secret/path")

    monkeypatch.setattr(server.gguf, "normalize_gguf_folders", boom)

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/api/normalize-gguf")

    assert r.status_code == 500, r.text
    assert r.json() == {"error": "internal server error"}, \
        "the failure branch keeps the single envelope, no internals leak"

    lines = _gguf_lines()
    assert len(lines) == 1, f"one command, one line: {lines}"
    assert lines[0]["result"] == "error"
    assert "walk exploded" in (lines[0].get("error") or ""), lines[0]
