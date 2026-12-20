"""Persistent task/audit log API tests (the research handoff's event
sites): GET /api/audit's shape + the audit events each user command
and background job emits, with actor attribution per auth mode.

The autouse ``_clean_state`` fixture wipes $MODEL_ROOT per test, so
``config.AUDIT_FILE`` ($MODEL_ROOT/.hf-ui/audit.jsonl) starts empty for
every test here — no isolation workarounds needed.
"""
import base64
import time
import uuid

# Arch Major-3 + Ponytail D1: the runner is lifespan-scoped — read it
# at CALL time via server.runner (the import-time slot is None).
import hf_ui.server as server
from hf_ui import audit, config
from hf_ui.sources.huggingface import HuggingFaceSource


def _fake_offline_download(monkeypatch):
    """The job's network boundary, faked (tests/api/test_notes.py's
    idiom). The fake ALSO flips a non-status field (note) so the
    job's _apply_job_changes persists a real before/after delta —
    the state-change audit events the job settle is supposed to emit."""
    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"
        record["message"] = ""
        record["note"] = "downloaded"

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)


def _wait_runner_settled(mid, timeout=10):
    """Same idiom as tests/api/test_notes.py::_wait_runner_settled."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if mid not in server.runner.running_keys():
            return
        time.sleep(0.02)
    raise AssertionError(f"{mid}: runner still holds an in-flight job "
                         f"({server.runner.running_keys()})")


def _entries():
    entries, _last = audit.snapshot(0)
    return entries


def test_activity_endpoint_shape_open_mode(client):
    """GET /api/audit: the cursor protocol — `entries` (events with
    seq > after, oldest-first) + `last` (current-generation high-water),
    exactly like /api/logs but over the persistent file."""
    r = client.get("/api/audit")
    assert r.status_code == 200
    body = r.json()
    assert body["entries"] == []
    assert body["last"] == 0


def test_add_and_note_emit_audit_events_anonymous_actor(client, monkeypatch):
    """Open mode: every event carries actor="anonymous"; the add route
    emits an api-call event, the note route emits before/after changes."""
    _fake_offline_download(monkeypatch)
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/audit"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "org--audit"
    _wait_runner_settled(mid)

    r = client.put(f"/api/models/{mid}/note", json={"note": "hello"})
    assert r.status_code == 200, r.text

    entries = _entries()
    actions = [e["action"] for e in entries]
    assert "model.add" in actions
    assert "model.note.set" in actions, actions

    add_event = next(e for e in entries if e["action"] == "model.add")
    assert add_event["actor"] == "anonymous"
    assert add_event["kind"] == "api-call"
    assert add_event["result"] == "ok"
    assert add_event["model"]["id"] == mid

    note_event = next(e for e in entries
                      if e["action"] == "model.note.set")
    assert note_event["actor"] == "anonymous"
    assert note_event["model"]["id"] == mid
    # The fake download already set note="downloaded" (persisted by the
    # job's _apply_job_changes), so the route's before value is that
    # persisted one.
    assert note_event["changes"]["note"] == \
        {"before": "downloaded", "after": "hello"}


def test_download_job_emits_lifecycle_and_state_change_events(
        client, monkeypatch):
    """The job-lifecycle triplet (queued/started/finished) rides the
    runner's submit path with the enqueuer's actor; the settle persists
    + emits state-change events (note delta from the fake download,
    status fields from _persist_job_success)."""
    _fake_offline_download(monkeypatch)
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/job"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    _wait_runner_settled(mid)

    entries = _entries()
    actions = [e["action"] for e in entries]
    for a in ("model.download.queued", "model.download.started",
              "model.download.finished"):
        assert a in actions, (a, actions)

    finished = next(e for e in entries
                    if e["action"] == "model.download.finished")
    assert finished["kind"] == "job-lifecycle"
    assert finished["job"] == mid
    assert finished["actor"] == "anonymous"

    state_changes = [e for e in entries if e["kind"] == "state-change"]
    assert state_changes, entries
    note_change = [e for e in state_changes
                   if "note" in (e.get("changes") or {})]
    assert note_change, entries
    assert note_change[0]["changes"]["note"]["after"] == "downloaded"


def test_failed_download_settles_with_scrubbed_state_change_event(
        client, monkeypatch):
    """job_download catches its OWN exceptions (settles status=error
    and returns normally) — so a failed download's audit trail is the
    state-change event the settle emits (status -> error + scrubbed
    error text), NOT a job-lifecycle `.failed` event (that one fires
    only for exceptions that escape the job function itself, caught
    in JobRunner._worker)."""
    def boom_start_download(_self, record, on_progress=None):
        raise RuntimeError("kaboom token=sekrit-key-123")

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        boom_start_download)
    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-key-123")

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/fail"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    _wait_runner_settled(mid)

    from hf_ui import state as state_mod
    rec = state_mod.store().get(mid)
    assert rec["status"] == "error"

    entries = _entries()
    status_events = [e for e in entries
                     if e.get("kind") == "state-change"
                     and (e.get("changes") or {}).get("status", {}).get("after") == "error"]
    assert status_events, entries
    ev = status_events[0]
    assert ev["changes"]["error"]["after"].startswith("kaboom")
    assert ev["actor"] == "anonymous"
    # The Civitai key must never land in the audit file.
    assert "sekrit-key-123" not in str(entries)


def test_basic_mode_attributes_events_to_username(client, monkeypatch):
    """Basic mode: the auth gate stashes HF_UI_USERNAME on
    request.state.actor — the add event carries it."""
    _fake_offline_download(monkeypatch)
    monkeypatch.setattr(config, "HF_UI_USERNAME", "alice")
    monkeypatch.setattr(config, "HF_UI_PASSWORD", "wonderland")
    headers = {"Authorization":
               "Basic " + base64.b64encode(b"alice:wonderland").decode()}

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/auth"},
                    headers=headers)
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    _wait_runner_settled(mid)

    entries = _entries()
    add_event = next(e for e in entries if e["action"] == "model.add")
    assert add_event["actor"] == "alice"

    # The download job was enqueued BY this request -> its lifecycle
    # events carry the same actor.
    started = next(e for e in entries
                   if e["action"] == "model.download.started")
    assert started["actor"] == "alice"


def test_unhot_emits_state_change_event_with_before_after(client):
    """The synchronous unhot route's direct field writes (hot -> False,
    hot_size_bytes -> 0) emit a state-change audit event with
    before/after values — no job events can observe the synchronous
    route's writes, so the route records them itself. Offline:
    a cache-mode record (no local_dir) has no make-hot artifact, and
    unhot on a record whose hot artifacts are absent is a no-op.
    (review item Tests Moderate-3: representative event-CONTENT
    coverage for an emission site)."""
    from hf_ui import state as state_mod
    rec = {"id": "org--unhot", "source": "huggingface",
           "repo_id": "org/unhot", "name": "org/unhot", "files": [],
           "status": "done", "message": "", "hot": True,
           "hot_size_bytes": 4096,
           # Arch #4: `created_at`/`updated_at` here were never persisted
           # fields (nothing reads them) and the state schema's save gate
           # refuses unknown keys, so the real one, `added_at`, is used.
           "added_at": "2025-01-01T00:00:00"}
    state_mod.store().upsert(rec)

    r = client.post("/api/models/org--unhot/unhot")
    assert r.status_code == 200, r.text
    assert r.json() == {"hot": False}

    entries = _entries()
    ev = next((e for e in entries if e["action"] == "model.unhot"), None)
    assert ev, entries
    assert ev["kind"] == "api-call"
    assert ev["actor"] == "anonymous"
    assert ev["result"] == "ok"
    assert ev["model"] == {"id": "org--unhot", "name": "org/unhot"}
    # PINS THE FIXED pre-op before VALUES: the route captures
    # rec.get("hot") / rec.get("hot_size_bytes") BEFORE calling
    # src.unhot(rec) — HuggingFaceSource.unhot mutates the dict in
    # place (record["hot"] = False; record["hot_size_bytes"] = 0) —
    # so the audit event's before side reflects the PRE-op state
    # (hot true -> false, hot_size_bytes 4096 -> 0). The values are
    # stringified by audit._value (JSON-encoded: True -> "true").
    assert ev["changes"]["hot"] == {"before": "true", "after": "false"}
    assert ev["changes"]["hot_size_bytes"] == {
        "before": "4096", "after": "0"}


def test_refused_import_emits_audit_event_with_result_refused(client):
    """Entry-time validation refusal (a malformed repo_id shape -> 400
    before any remote lookup) emits the api-call event with
    result="refused" + the refusal reason in error — distinct from a
    mid-command "error". Offline: the format check refuses before
    the cache-existence check, so nothing touches disk or network.
    (review item Tests Moderate-3: the result="refused" arm of the
    import emission site)."""
    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "no-slash"})
    assert r.status_code == 400, r.text
    assert r.json()["error"] == "repo_id 'org/repo' required"

    entries = _entries()
    ev = next((e for e in entries if e["action"] == "model.import"), None)
    assert ev, entries
    assert ev["kind"] == "api-call"
    assert ev["actor"] == "anonymous"
    assert ev["result"] == "refused"
    assert ev["error"] == "repo_id 'org/repo' required"
    assert ev["params"]["source"] == "huggingface"
    assert ev["params"]["repo_id"] == "no-slash"
    # The same reason text the client sees lands in the audit line.
    assert ev["error"] == r.json()["error"]


def test_audit_requires_basic_auth_when_configured(client, monkeypatch):
    """GET /api/audit is NOT auth-exempt (event lines carry model paths
    + user-supplied names). Unauthenticated -> the 401 envelope + the
    WWW-Authenticate challenge (the browser's Basic prompt flow);
    with valid credentials the cursor protocol works as in open mode.
    (review item Tests Moderate-3: the basic-mode 401 pin, mirroring
    tests/api/test_sse_events.py's SSE auth-gate setup.)"""
    monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
    monkeypatch.setattr(config, "HF_UI_PASSWORD", "hunter2")

    r = client.get("/api/audit")
    assert r.status_code == 401
    assert r.json() == {"error": "authentication required"}
    assert r.headers["www-authenticate"] == 'Basic realm="hf-ui"'

    creds = base64.b64encode(b"tom:hunter2").decode()
    r = client.get("/api/audit",
                   headers={"Authorization": f"Basic {creds}"})
    assert r.status_code == 200
    assert r.json() == {"entries": [], "last": 0}


def test_activity_cursor_advances_over_events(client, monkeypatch):
    """The endpoint's `after` cursor: events are returned once, then
    the cursor sits at `last` until new events land. (review item
    Tests Minor-5 c: the model id is GENERATED per run — a fixed
    "org--cur" could collide with a record left by a crashed prior
    run, and the cursor arithmetic would then read a stale
    generation's tail.)"""
    _fake_offline_download(monkeypatch)
    suffix = uuid.uuid4().hex[:8]
    name = f"org/cur-{suffix}"
    mid = f"org--cur-{suffix}"
    r = client.post("/api/models", json={"source": "huggingface",
                                         "name": name})
    assert r.status_code == 202, r.text
    assert r.json()["id"] == mid
    _wait_runner_settled(mid)

    first = client.get("/api/audit?after=0").json()
    assert first["entries"], first
    last = first["last"]
    assert first["entries"][-1]["seq"] == last

    # Same cursor again -> nothing new.
    second = client.get(f"/api/audit?after={last}").json()
    assert second["entries"] == []
    assert second["last"] == last

    # A new event (note set) advances the cursor exactly one event.
    client.put(f"/api/models/{mid}/note", json={"note": "x"})
    third = client.get(f"/api/audit?after={last}").json()
    assert [e["action"] for e in third["entries"]] == ["model.note.set"]
    assert third["last"] == last + 1
