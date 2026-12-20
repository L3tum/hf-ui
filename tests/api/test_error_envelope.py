"""Arch M5 / Linting Major 1: the API used to ship TWO error envelope
shapes — HTTPException rendered {"detail"} (FastAPI's default) while
every app-returned JSONResponse used {"error"}. An app-level
HTTPException handler now re-renders every HTTPException as
{"error": ...}, making {"error"} the single envelope. R12-TestsM3
(round-12 review): pydantic validation 422s get the envelope too —
pre-R12 they kept FastAPI's built-in {"detail"} shape ('framework-level,
out of scope'), so a non-object JSON body (POST /api/models with
[1,2,3]) was the ONLY error shape in the app without {"error"}.

Arch #8 (themed review, Medium) adds the runner-slot states at the
bottom: the 503 typed-refusal envelope and the shutdown-window
refusals — which the themed review's FINDING 2 moved from
202 {"queued": false} to the single 503 {"error": ...} "not accepting
work" contract (decision note on the shutdown test below).

Arch #7 (c) — the "never a 500" posture reconciled: several pins in
this file assert CLIENT-TRIGGERABLE errors stay 4xx, and that promise
means exactly that: a client-triggerable condition must never collapse
into a generic 500. It was never a promise to relabel OUR OWN BUGS as
client errors — a KeyError/TypeError/AttributeError out of our code
keeps an honest 500 (test_unhot_internal_bug_surfaces_500_not_400),
and the taxonomy table in server.py + tests/api/test_error_taxonomy.py
own the policy.
"""
import pytest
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
    {"error": ...} containing 'unhot failed' — no legacy "detail" key.

    FINDING 1(c) decision note (why this stays 400 while a KeyError
    now 500s, see test_unhot_internal_bug_surfaces_500_not_400):
    RuntimeError/OSError out of a SOURCE's unhot is an operational
    failure of the operation (EACCES on the rmtree, a source refusing
    the op) — the pinned Review-High-#3-era contract reports it to the
    client with the scrubbed reason and the traceback goes to the log;
    the client's lever (fix paths/record, retry) makes it a legitimate
    4xx-adjacent outcome. The bug-class exception types (our code, not
    the operation) deliberately do NOT ride this arm. Re-pinned
    deliberately in this round: the arm was `except Exception`-wide and
    swept bug classes into the 400 disguise."""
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


# ---------------------------------------------------------------------------
# Arch #8 (themed review, Medium): the three runner-slot states meet the
# single {"error": ...} envelope. Before Arch #8 the routes read the
# module-level Optional `runner` slot directly, so a request that beat
# the lifespan startup produced AttributeError-on-None -> the catch-all
# 500 "internal server error" (a fake server bug) instead of a
# deliberate refusal. get_runner() now raises the typed
# RunnerUnavailableError, rendered 503; the shutdown-window state keeps
# its pre-existing 202 refusals (submit() on the closed runner).
# ---------------------------------------------------------------------------

def test_get_runner_returns_live_slot_and_raises_typed_when_empty(client):
    """State (a), NORMAL: get_runner() is the identity accessor on the
    live slot (instance-level monkeypatching of server.runner keeps
    working — tests/api/test_import_all.py pins that seam). Slot
    emptied (what a never-booted process holds): the accessor raises
    the DEDICATED typed error carrying the exact route-visible
    message."""
    assert server.get_runner() is server.runner, \
        "the accessor must hand out the live slot object unchanged"
    # Manual swap-back, NOT monkeypatch: the client fixture's lifespan
    # teardown can run BEFORE a monkeypatch undo, and shutdown reads
    # the slot (server.py _lifespan) — it must never see None here.
    prev = server.runner
    server.runner = None
    try:
        with pytest.raises(server.RunnerUnavailableError) as ei:
            server.get_runner()
        assert str(ei.value) == server.RUNNER_UNAVAILABLE_MESSAGE
    finally:
        server.runner = prev


def test_routes_before_startup_render_503_error_envelope(monkeypatch):
    """State (b), BEFORE STARTUP (the slot is None — in-process we
    simulate the fresh interpreter by emptying the slot): every
    runner-consuming route renders the typed error as a 503 +
    {"error": RUNNER_UNAVAILABLE_MESSAGE} envelope, NOT the catch-all
    500, and NONE of them strands state: the claim write in
    _queue_model_job sits behind the accessor read, so the record was
    never touched, and add-model's 503 leaves no record at all.
    TestClient WITHOUT entering its context = lifespan never ran,
    requests still dispatch (GET /api/models 200 is the control)."""
    monkeypatch.setattr(server, "runner", None)
    state_mod.store().upsert(
        state_mod.new_record(id="org--pre", source="huggingface",
                             name="org/pre", repo_id="org/pre",
                             status="done"))
    c = TestClient(app)  # deliberately NOT `with`: no lifespan

    assert c.get("/api/models").status_code == 200, \
        "runner-free routes must still work pre-startup"
    calls = [
        ("post", "/api/models/org--pre/hot", None),
        ("post", "/api/models/org--pre/redownload", None),
        ("delete", "/api/models/org--pre", None),
        ("post", "/api/models", {"source": "huggingface", "name": "org/pre2"}),
        ("post", "/api/models/check-updates", {"force": False}),
        ("post", "/api/discovered/import-all", None),
    ]
    for method, path, body in calls:
        r = getattr(c, method)(path, json=body) if body is not None \
            else getattr(c, method)(path)
        assert r.status_code == 503, \
            f"{method.upper()} {path}: expected the deliberate 503 " \
            f"refusal, got {r.status_code}: {r.text!r}"
        assert r.json() == {"error": server.RUNNER_UNAVAILABLE_MESSAGE}, \
            f"{method.upper()} {path}: envelope must be exactly {{'error': ...}}"
    assert state_mod.store().get("org--pre2") is None, \
        "add-model must not write state when the runner is unavailable"
    assert state_mod.store().get("org--pre")["status"] == "done", \
        "the refusal must not strand the 'pending' admission claim"


def test_unhot_internal_bug_surfaces_500_not_400(monkeypatch):
    """FINDING 1(c) (Arch #7): an internal bug out of OUR code must not
    masquerade as a client error. KeyError/TypeError/AttributeError from
    the unhot path used to be swept into 400 "unhot failed: <KeyError
    text>" by the catch-all — telling the user their valid click was
    invalid, and HIDING the bug from monitoring that alerts on 5xx.
    The route now lets the three bug classes re-raise: the catch-all
    renders the honest 500 + {"error": "internal server error"} (still
    the single envelope, no internals leaked) and logs the real
    traceback. Decision note in server.py's taxonomy block; the
    reconciliation of this file's 'never a 500' posture is in the
    module docstring."""
    def bug(_self, record):
        raise KeyError("repo_id")  # the exact shape of OUR-code bugs

    monkeypatch.setattr(HuggingFaceSource, "unhot", bug)

    state_mod.store().upsert(
        state_mod.new_record(id="org--bug", source="huggingface",
                             name="org/bug", repo_id="org/bug",
                             status="done", hot=True))

    # raise_server_exceptions=False + the registered Exception handler:
    # the client-side view of the bug (test_unhandled_exception uses the
    # same idiom — TestClient otherwise re-raises instead of returning
    # the handler's response).
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/api/models/org--bug/unhot")
    assert r.status_code == 500, \
        f"an internal bug must surface as 500, not {r.status_code}: {r.text}"
    assert r.json() == {"error": "internal server error"}, \
        "the 500 keeps the single envelope and leaks nothing"


def test_routes_after_lifespan_shutdown_answer_503():
    """State (c), AFTER A SHUTDOWN: the slot keeps the LAST (closed)
    runner by design (see the server.py slot note), so get_runner()
    returns it and submit() refuses — and per FINDING 2 (Arch nit) the
    shutdown-window contract is now 503 + {"error": "server is shutting
    down"}, the SAME contract add_one already used for "not accepting
    work" (and the get_runner accessor for a closed runner).

    DECISION NOTE (re-pinned deliberately — old pin asserted 202 +
    {"queued": false, "reason": "server is shutting down"}): a 5xx
    condition must not wear a 2xx status. A retry-aware client read 202
    as success and never learned the work would never run; add_one's
    terminal 503 for the identical condition made the app self-
    inconsistent (the two contracts had to converge — 503 wins because
    the condition is server-side + retry-against-a-dead-runner is
    pointless either way, and 503 + {"error"} keeps Arch M5's single
    non-2xx envelope while the bundled UI's body.error toast renders
    it). The 202 + {queued, reason} shape REMAINS for the (e)-class
    duplicate admission ("job already running") — pinned in
    tests/api/test_queue_admission.py and test_error_taxonomy.py.
    The claim is released back to "done", and runner-free routes keep
    serving. This is the REAL closed runner (a full lifespan cycle),
    not the monkeypatched _closed of test_review_api_fixes.py's
    shutdown pin."""
    with TestClient(app):  # one full startup + shutdown cycle
        pass
    assert server.runner is not None and server.runner.closed, \
        "shutdown must leave the CLOSED runner in the slot (by design)"
    state_mod.store().upsert(
        state_mod.new_record(id="org--post", source="huggingface",
                             name="org/post", repo_id="org/post",
                             status="done"))
    c = TestClient(app)  # no second lifespan: requests hit the closed runner
    assert c.get("/api/models").status_code == 200
    r = c.post("/api/models/org--post/hot")
    assert r.status_code == 503, r.text
    assert r.json() == {"error": "server is shutting down"}, \
        "the closed-runner refusal is the unified 503 + single-envelope contract"
    assert state_mod.store().get("org--post")["status"] == "done", \
        "the refused claim must be released back to the pre-claim status"
