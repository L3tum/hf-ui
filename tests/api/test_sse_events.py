"""SSE live-update stream API tests — docs/research-sse.md §6 scenario
plan (the HTTP-layer scenarios; the bus-level mechanics live in
tests/unit/test_events_bus.py):

1. Wire format + live delivery: a record mutation arrives on the
   stream as a ``data: {"type":"model",...}`` frame;
2. Auth gate: with basic auth configured, an unauthenticated stream
   401s (EventSource cannot carry the Authorization header — the
   browser then falls back to polling permanently); an authenticated
   stream works;
3. Disconnect cleanup: closing the stream returns
   ``subscriber_count()`` to 0 (empirical) — plus the deterministic
   variant driving the generator directly with a disconnected request;
3b. Bugs HIGH-1 (slot-leak regressions): a stream aborted BEFORE its
    generator ever starts leaks no slot, and MAX_SUBSCRIBERS+ aborted
    connects cannot exhaust the pool;
4. Subscriber cap: with MAX_SUBSCRIBERS=1, the second concurrent
   stream gets the 503 envelope;
4b. the cap race (route pre-check passes, the in-generator
    ``subscribe()`` still refuses) opens the stream and ends it right
    after the retry field + one comment;
5. Log batches carry the SAME seq values GET /api/logs serves (the
   client cursor dedupes) and only cover what arrived since the
   cursor.
"""
import asyncio
import base64
import json
import logging
import time
import types

import pytest
from starlette.responses import StreamingResponse

import hf_ui.server as server
from hf_ui import config, events
from hf_ui import state as state_mod


@pytest.fixture(autouse=True)
def _fresh_sse_bus(monkeypatch):
    """The bus is module-global state that outlives any single
    TestClient (the ASGI portal loop dies on context exit; the dicts
    don't). Reset per test so counters/subscribers start clean."""
    events.unbind()
    monkeypatch.setattr(events, "_subscribers", {})
    monkeypatch.setattr(events, "_log_pending", {})
    monkeypatch.setattr(events, "_drops", 0)
    monkeypatch.setattr(events, "_drop_logged", False)
    monkeypatch.setattr(events, "_flush_scheduled", False)
    yield
    events.unbind()


def _minimal_record(mid: str, status: str) -> dict:
    # Arch #4 (themed review): this helper used to carry `created_at`
    # and `updated_at`, which are NOT record fields (the real timestamp
    # fields are `added_at` / `downloaded_at`) — nothing ever read them,
    # and `upsert` now refuses any key hf_ui/schema.py does not name,
    # so the phantom fields go rather than being silently dropped.
    return {"id": mid, "source": "huggingface", "repo_id": "org/repo",
            "name": "repo", "files": [], "status": status,
            "message": "", "added_at": "2025-01-01T00:00:00"}


def _next_data_event(lines, timeout=10.0) -> dict:
    """Read SSE frames from the stream's line iterator until a
    ``data:`` line arrives (skipping the retry field / keepalive
    comments / blanks) and return the parsed event. httpx allows
    exactly ONE iterator per streamed response, so callers create
    ``lines = r.iter_lines()`` once and pass it around."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        for line in lines:
            if line.startswith("data: "):
                return json.loads(line[len("data: "):])
    raise AssertionError("no data: frame arrived within the timeout")


def test_sse_headers_and_opening_frames(client):
    """Content-Type, no-cache, the anti-buffering header, and the
    opening frames: the ``retry: 3000`` field (the browser's
    reconnection delay) + the opening comment line (research-sse §4
    event catalog's "(initial)")."""
    with client.stream("GET", "/api/events") as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["cache-control"] == "no-cache"
        assert r.headers["x-accel-buffering"] == "no"
        lines = r.iter_lines()
        assert next(lines) == "retry: 3000"
        for line in lines:
            if line:
                assert line == ": hf-ui live update stream"
                return


def test_sse_model_event_on_mutation(client):
    """Spec scenario 1: a record mutation (upsert) arrives on the
    stream as ``{"type":"model","id":...,"status":...}`` — the
    "state changed, refetch" notification (no payload duplication)."""
    with client.stream("GET", "/api/events") as r:
        lines = r.iter_lines()
        next(lines)   # retry frame
        state_mod.store().upsert(_minimal_record("org--sse", "downloading"))
        ev = _next_data_event(lines)
        assert ev == {"type": "model", "id": "org--sse",
                      "status": "downloading"}


def test_sse_update_and_remove_events(client):
    """update() emits the NEW status; remove() emits status null (the
    UI's next refresh() re-renders without the record)."""
    store = state_mod.store()
    with client.stream("GET", "/api/events") as r:
        lines = r.iter_lines()
        next(lines)   # retry frame
        store.upsert(_minimal_record("org--rm", "done"))
        assert _next_data_event(lines) == {
            "type": "model", "id": "org--rm", "status": "done"}
        store.update("org--rm", status="error", message="boom")
        assert _next_data_event(lines) == {
            "type": "model", "id": "org--rm", "status": "error"}
        store.remove("org--rm")
        assert _next_data_event(lines) == {
            "type": "model", "id": "org--rm", "status": None}


def test_sse_log_batch_matches_api_logs_cursor(client, monkeypatch):
    """Spec scenarios 1+5: a server log line arrives as a `logs` batch
    carrying the SAME seq values GET /api/logs serves — so the client
    cursor (lastLogSeq) dedupes against the poll path by construction."""
    monkeypatch.setattr(events, "LOG_FLUSH_SECONDS", 0.1)
    with client.stream("GET", "/api/events") as r:
        lines = r.iter_lines()
        next(lines)   # retry frame

        before = client.get("/api/logs").json()["last"]
        logging.getLogger("hf_ui.test_sse").info("sse-probe-line")

        ev = _next_data_event(lines, timeout=10)
        assert ev["type"] == "logs"
        assert [e["msg"] for e in ev["entries"]] == ["sse-probe-line"]

        # Cursor parity: everything /api/logs serves AFTER the old
        # cursor is exactly the batch the stream delivered.
        body = client.get(f"/api/logs?after={before}").json()
        assert [e["seq"] for e in body["entries"]] == \
            [e["seq"] for e in ev["entries"]]


def test_sse_requires_basic_auth_when_configured(client, monkeypatch):
    """Spec scenario 2: the stream is NOT auth-exempt (log lines can
    carry sensitive paths). Unauthenticated -> 401; with valid basic
    credentials the stream opens. (In a real browser the 401 means the
    EventSource closes PERMANENTLY -> the UI stays on polling — today's
    behavior.)"""
    monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
    monkeypatch.setattr(config, "HF_UI_PASSWORD", "hunter2")

    r = client.get("/api/events")
    assert r.status_code == 401
    assert r.json() == {"error": "authentication required"}
    assert r.headers["www-authenticate"] == 'Basic realm="hf-ui"'

    creds = base64.b64encode(b"tom:hunter2").decode()
    with client.stream("GET", "/api/events",
                       headers={"Authorization": f"Basic {creds}"}) as r2:
        assert r2.status_code == 200
        assert next(r2.iter_lines()) == "retry: 3000"


def test_sse_unsubscribes_on_stream_close(client):
    """Spec scenario 3 (empirical): closing the stream releases the
    subscriber — subscriber_count() returns to 0."""
    assert events.subscriber_count() == 0
    with client.stream("GET", "/api/events") as r:
        next(r.iter_lines())   # stream started
        assert events.subscriber_count() == 1
    # Context exit closes the stream; the generator's finally
    # unsubscribes. Give the ASGI transport a few ticks.
    deadline = time.time() + 5
    while time.time() < deadline and events.subscriber_count() != 0:
        time.sleep(0.02)
    assert events.subscriber_count() == 0


def _disconnected_request() -> types.SimpleNamespace:
    """A request whose client is already gone. The Bugs HIGH-1 tests
    below drive the route DIRECTLY (no ASGI transport), so the fate of
    the body generator is fully deterministic."""
    async def already_gone() -> bool:
        return True

    return types.SimpleNamespace(is_disconnected=already_gone)


def test_sse_generator_unsubscribes_on_disconnect(monkeypatch):
    """Spec scenario 3 (deterministic variant): drive the route's
    generator directly with a fake request whose is_disconnected() is
    True — the loop breaks on the first iteration and the finally must
    unsubscribe. This pins the cleanup regardless of how the ASGI
    transport signals a client disconnect."""
    async def fake_is_disconnected() -> bool:
        return True

    fake_request = types.SimpleNamespace(is_disconnected=fake_is_disconnected)

    async def drive() -> int:
        resp = await server.sse_events(fake_request)
        agen = resp.body_iterator
        assert await agen.__anext__() == "retry: 3000\n\n"
        assert await agen.__anext__() == ": hf-ui live update stream\n\n"
        with pytest.raises(StopAsyncIteration):
            await agen.__anext__()   # break -> finally -> unsubscribe
        return events.subscriber_count()

    assert asyncio.run(drive()) == 0


def test_sse_unstarted_stream_leaks_no_slot():
    """Bugs HIGH-1 (the leak the two tests above cannot see): a client
    that disconnects AFTER the route returned its StreamingResponse
    but BEFORE the body stream's first chunk gets that never-started
    generator closed — and an UNSTARTED async generator's ``finally``
    never runs. So acquiring the slot at route level burned it for
    good; acquiring it as the generator's first statement means an
    aborted-before-start stream leaves ``subscriber_count()`` exactly
    where it was."""
    baseline = events.subscriber_count()

    async def abort() -> None:
        resp = await server.sse_events(_disconnected_request())
        assert isinstance(resp, StreamingResponse)
        # The transport never reaches the first __anext__(): it closes
        # the body stream straight away (client gone).
        await resp.body_iterator.aclose()

    asyncio.run(abort())
    assert events.subscriber_count() == baseline


def test_sse_aborted_connects_cannot_exhaust_the_cap(client):
    """Bugs HIGH-1 leak reproduction at pool level: MAX_SUBSCRIBERS + 4
    aborted connects must not exhaust the pool. In the default open
    mode these cost no credentials, so any host on the LAN can run the
    loop; before the fix each aborted connect kept its slot, so the
    request after the cap was filled got the 503 envelope (and so did
    every later one, until a process restart)."""
    baseline = events.subscriber_count()

    async def abort_all() -> None:
        for _ in range(events.MAX_SUBSCRIBERS + 4):
            resp = await server.sse_events(_disconnected_request())
            assert isinstance(resp, StreamingResponse), \
                "aborted connects exhausted the subscriber pool"
            await resp.body_iterator.aclose()

    asyncio.run(abort_all())
    assert events.subscriber_count() == baseline

    # The pool is still usable: a real stream opens (200 + the SSE
    # media type + the retry field) instead of 503ing.
    with client.stream("GET", "/api/events") as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert next(r.iter_lines()) == "retry: 3000"


def test_sse_keepalive_comment_when_idle(client, monkeypatch):
    """Idle streams yield a ``: keepalive`` SSE comment every
    HEARTBEAT_SECONDS (kept under nginx's default 60 s
    proxy_read_timeout so proxies don't close the stream —
    research-sse §7 risk 1)."""
    monkeypatch.setattr(events, "HEARTBEAT_SECONDS", 0.1)
    with client.stream("GET", "/api/events") as r:
        lines = r.iter_lines()
        assert next(lines) == "retry: 3000"
        # Opening comment line first (research-sse §4 "(initial)").
        for line in lines:
            if line:
                assert line == ": hf-ui live update stream"
                break
        # No events pending -> the wait times out -> the keepalive
        # comment. The frame's terminating blank line may be yielded
        # first — skip blanks (SSE frames end in a double newline).
        for line in lines:
            if line:
                assert line == ": keepalive"
                return


def test_sse_subscriber_cap_503(client, monkeypatch):
    """Spec scenario 6 (HTTP variant): past MAX_SUBSCRIBERS the route
    answers the 503 envelope INSTEAD of opening a stream (the browser's
    EventSource then closes permanently -> polling fallback)."""
    monkeypatch.setattr(events, "MAX_SUBSCRIBERS", 1)
    with client.stream("GET", "/api/events") as r:
        next(r.iter_lines())   # first stream holds the only slot
        r2 = client.get("/api/events")
        assert r2.status_code == 503
        assert "error" in r2.json()


def test_sse_cap_race_emits_retry_then_ends(monkeypatch):
    """Pin for the narrow race the Bugs HIGH-1 fix leaves behind: the
    route pre-check passes but the in-generator ``subscribe()`` still
    hits the cap (it filled in between). Chosen behaviour: answer with
    a VALID 200 text/event-stream that ends right after the ``retry:
    3000`` field plus one comment naming the retry. Per the WHATWG
    processing model a status other than 200 (or a foreign
    Content-Type) FAILS THE CONNECTION permanently — readyState CLOSED,
    which index.html's sseErrorDecision turns into permanent polling
    fallback — while an ENDED stream puts the browser back in
    CONNECTING, waiting the reconnection time (the ``retry`` field,
    since the spec's own default is implementation-defined) before
    dialling again. So a transient cap collision self-heals at the
    normal 3 s cadence instead of costing the tab live updates for the
    session. Simulated by holding every slot and lying to the
    pre-check's ``subscriber_count()``."""
    held = [events.subscribe() for _ in range(events.MAX_SUBSCRIBERS)]
    assert all(h is not None for h in held)
    assert events.subscribe() is None   # the cap really is reached
    monkeypatch.setattr(events, "subscriber_count", lambda: 0)

    async def drive() -> list[str]:
        resp = await server.sse_events(_disconnected_request())
        assert isinstance(resp, StreamingResponse)   # not the 503 JSON
        assert resp.media_type == "text/event-stream"
        agen = resp.body_iterator
        frames: list[str] = []
        while True:
            try:
                frames.append(await agen.__anext__())
            except StopAsyncIteration:
                return frames

    assert asyncio.run(drive()) == [
        "retry: 3000\n\n",
        ": too many live-update streams; retry later "
        "(reconnecting in 3000 ms)\n\n",
    ]
