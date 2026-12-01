"""Round-5 themed-review fixes, pinned at the API surface.

Companion to tests/unit/test_round5_pins.py: these pins exercise the
FIXED behavior through HTTP (the TestClient). One test per finding:
Security M-1 (chunked 411), Security L-2 (middleware order),
Security M-3 (check-one semaphore cap), Perf M3 (make-hot idempotency),
Perf H1 (single deep-copy), Arch Minor 3 (RemoteLookupError -> 400),
and the route gaps m1/m2/m4 from the round-5 task list.
"""
import base64
import hashlib
import json
import os
import threading
import time
import types

from hf_ui import config, server
from hf_ui import state as state_mod


class _FakeStreamResponse:
    """Mimics a requests streaming response (ctx manager + iter_content)
    — deliberately re-implemented here (the two test directories have
    no shared import path)."""

    def __init__(self, chunks, status_code=200, url=None):
        self._chunks = list(chunks)
        self.status_code = status_code
        self.history = []
        self.url = url or "https://civitai.red/api/download/models/10"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        yield from self._chunks


# ---------------------------------------------------------------------------
# Security M-1: chunked Transfer-Encoding rejected with 411
# ---------------------------------------------------------------------------

def test_chunked_transfer_encoding_rejected_411(client):
    """Security M-1: a chunked body carries no Content-Length, so it
    BYPASSED the 1 MB body cap and Starlette would accumulate the
    ENTIRE body in memory before JSON parsing (unbounded growth -> OOM
    -> all in-flight downloads abandoned). Any Transfer-Encoding
    request is now rejected with 411 BEFORE anything is read, and the
    error text points at the fix (send Content-Length)."""
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/chunked"},
                    headers={"Transfer-Encoding": "chunked"})
    assert r.status_code == 411, r.text
    assert "Content-Length" in r.json()["error"]


# ---------------------------------------------------------------------------
# Security L-2: middleware order (auth runs before the body cap)
# ---------------------------------------------------------------------------

def test_unauthenticated_oversized_body_is_401_not_413(client, monkeypatch):
    """Security L-2: middleware ORDER is load-bearing — Starlette runs
    the last-registered middleware FIRST (outermost), and auth is
    registered after the body cap, so auth runs BEFORE it: an
    unauthenticated oversized body gets 401 (no authentication
    side-channels), while the SAME body WITH credentials gets 413
    (the cap still applies to authenticated clients)."""
    from hf_ui import config as cfg

    monkeypatch.setattr(cfg, "HF_UI_USERNAME", "tom")
    monkeypatch.setattr(cfg, "HF_UI_PASSWORD", "s3cret")
    body = json.dumps({"source": "huggingface",
                       "name": "x" * (server.MAX_BODY_BYTES + 1)}).encode()
    headers = {"Content-Type": "application/json"}

    r = client.post("/api/models", content=body, headers=headers)
    assert r.status_code == 401, \
        (f"Security L-2: auth must run before the body cap "
         f"(got {r.status_code}): {r.text}")

    creds = base64.b64encode(b"tom:s3cret").decode()
    headers["Authorization"] = f"Basic {creds}"
    r = client.post("/api/models", content=body, headers=headers)
    assert r.status_code == 413, r.text
    assert "too large" in r.json()["error"]


# ---------------------------------------------------------------------------
# Perf M3: make-hot on an already-hot record is a no-op success
# ---------------------------------------------------------------------------

def test_make_hot_already_hot_returns_immediately_without_job(client,
                                                             monkeypatch):
    """Perf M3: make-hot on an already-hot record must answer
    {"hot": true} (202, the route's status) immediately WITHOUT
    queueing a job — pre-fix a duplicate click re-ran the whole
    model-sized copy. Pinned with a submit() call counter on the
    global runner."""
    state_mod.store().upsert(state_mod.new_record(
        id="civitai-42-already", source="civitai.com", name="already",
        civitai_model_id=42, civitai_dir="42-already",
        status="done", hot=True, hot_size_bytes=10))

    queued = {"n": 0}
    real_submit = server.runner.submit

    def counting_submit(key, fn, *args, **kwargs):
        queued["n"] += 1
        return real_submit(key, fn, *args, **kwargs)

    monkeypatch.setattr(server.runner, "submit", counting_submit)

    r = client.post("/api/models/civitai-42-already/hot")
    assert r.status_code == 202, r.text
    assert r.json() == {"hot": True}, r.text
    assert queued["n"] == 0, \
        "Perf M3: an already-hot record must not queue a job"
    rec = state_mod.store().get("civitai-42-already")
    assert rec["hot"] is True
    assert rec["status"] == "done"


# ---------------------------------------------------------------------------
# Perf H1: list_models deep-copies the store exactly once
# ---------------------------------------------------------------------------

def test_list_models_calls_models_exactly_once(client, monkeypatch):
    """Perf H1: st.models() deep-copies EVERY record on each call —
    list_models used to call it twice per request (once for the
    tracked_ids set, once for the enrichment loop). Pinned with a call
    counter on StateStore.models: one GET /api/models must invoke the
    full copy path exactly once."""
    orig = state_mod.StateStore.models
    calls = {"n": 0}

    def counting(self):
        calls["n"] += 1
        return orig(self)

    monkeypatch.setattr(state_mod.StateStore, "models", counting)

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--once", source="huggingface", name="org/once",
        repo_id="org/once", status="done", size_bytes=1234,
        hot_size_bytes=0))

    r = client.get("/api/models")
    assert r.status_code == 200
    assert calls["n"] == 1, \
        (f"Perf H1: list_models must deep-copy the store ONCE per "
         f"request, got {calls['n']}")


# ---------------------------------------------------------------------------
# Security M-3: check-one semaphore cap -> 429 when saturated
# ---------------------------------------------------------------------------

def test_check_one_429_when_concurrent_checks_saturated(client, monkeypatch):
    """Security M-3: check_one performs a synchronous ~30 s remote call
    ON THE REQUEST PATH — N parallel calls would pin all ~40 anyio
    worker threads. In-flight checks are now bounded by _CHECK_SEM
    (width _MAX_CONCURRENT_CHECKS); saturating all slots must yield a
    clean 429, and releasing them must let the same call proceed."""
    import hf_ui.sources.huggingface as hf_src

    sha = "a" * 40
    monkeypatch.setattr(hf_src, "_HF_API", types.SimpleNamespace(
        repo_info=lambda repo_id, **kw: types.SimpleNamespace(
            sha=sha, created_at=None, last_modified=None)))

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--sem", source="huggingface", name="org/sem",
        repo_id="org/sem", status="done", remote_sha=sha))

    sem = server._CHECK_SEM
    for _ in range(server._MAX_CONCURRENT_CHECKS):
        assert sem.acquire(blocking=False)
    try:
        r = client.post("/api/models/org--sem/check-updates")
        assert r.status_code == 429, r.text
        assert "too many update checks" in r.json()["error"]
    finally:
        for _ in range(server._MAX_CONCURRENT_CHECKS):
            sem.release()

    r = client.post("/api/models/org--sem/check-updates")
    assert r.status_code == 200, r.text
    rec = st.get("org--sem")
    assert rec["update_available"] is False


# ---------------------------------------------------------------------------
# Arch Minor 3: RemoteLookupError maps to a clean 400 on the add route
# ---------------------------------------------------------------------------

def test_add_model_remote_lookup_error_maps_to_400(client, monkeypatch):
    """Arch Minor 3 / Tests M5: transport/HTTP failures from the
    Civitai API surface as RemoteLookupError (the source's domain
    exception — one type, library-agnostic) and the add route maps
    them to a clean 400 whose message starts with 'remote lookup
    failed'. Pre-fix this branch was effectively unreachable in tests
    (raw requests exceptions carried transport detail and fell through
    to a 500)."""
    from hf_ui.sources.base import RemoteLookupError
    from hf_ui.sources.civitai import CivitaiSource

    def boom(self, path, params=None):
        raise RemoteLookupError("simulated network failure")

    monkeypatch.setattr(CivitaiSource, "_api_get", boom)

    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "Some Model"})
    assert r.status_code == 400, r.text
    assert r.json()["error"].startswith("remote lookup failed")
    assert "simulated network failure" in r.json()["error"]


# ---------------------------------------------------------------------------
# m1: check-all says WHY when refused (already running)
# ---------------------------------------------------------------------------

def test_check_all_already_running_says_why(client):
    """m1: POST /api/models/check-updates while a check-all job is
    already running must answer 202 + {"queued": false} + a reason that
    says WHY — pre-fix the route just answered 202 + queued, so the UI
    could not distinguish 'queued' from 'already running'. The test's
    blocker job is removed from the global runner before completion so
    the suite stays independent."""
    gate = threading.Event()

    def _blocker():
        gate.wait(10)

    assert server.runner.submit("check-all", _blocker), \
        "the test's own blocker job must queue"
    try:
        r = client.post("/api/models/check-updates", json={"force": False})
        assert r.status_code == 202, r.text
        assert r.json()["queued"] is False
        assert "already running" in r.json()["reason"]
    finally:
        gate.set()
    deadline = time.time() + 10
    while ("check-all" in server.runner.running_keys()
           and time.time() < deadline):
        time.sleep(0.05)
    assert "check-all" not in server.runner.running_keys(), \
        "the test's blocker job must have drained the global runner"


# ---------------------------------------------------------------------------
# m2: import-route contract pins (409 duplicate / 400 unknown source)
# ---------------------------------------------------------------------------

def test_import_civitai_already_tracked_is_409(client):
    """m2: importing a civitai dir whose record already exists must be
    a 409 'already tracked' (same contract as the add route) — no
    double-tracking under a second record id."""
    d = os.path.join(config.CIVITAI_DIR_COLD, "42-existing")
    os.makedirs(d, exist_ok=True)
    state_mod.store().upsert(state_mod.new_record(
        id="civitai-42-existing", source="civitai.com", name="existing",
        civitai_model_id=42, civitai_dir="42-existing", status="done"))

    r = client.post("/api/discovered/import",
                    json={"source": "civitai.com", "model_dir": "42-existing"})
    assert r.status_code == 409, r.text
    assert "already tracked" in r.json()["error"]


def test_import_unknown_source_is_400_cannot_import(client):
    """m2: a source value that is neither huggingface nor
    civitai.com/civitai.red falls through the import route to the
    final 400 'cannot import source: <src>'."""
    r = client.post("/api/discovered/import", json={"source": "bogus"})
    assert r.status_code == 400, r.text
    assert "cannot import source" in r.json()["error"]


# ---------------------------------------------------------------------------
# m4: source="civitai.red" end-to-end (the registry has one instance
# per host — the UI sends the source value verbatim)
# ---------------------------------------------------------------------------

def test_civitai_red_add_route_records_red_source(client, monkeypatch):
    """m4: source='civitai.red' end-to-end — resolve + the queued
    download run through the civitai.red instance (base host
    civitai.red, first-party download URL on that host), and the
    PERSISTED record carries source == 'civitai.red' (the value the
    client sent must survive the round trip). Modeled on the round-4
    api H-4 pin (same fake shape, red host)."""
    import hf_ui.sources.civitai as civ
    from hf_ui.sources.civitai import CivitaiSource

    payload = b"R\x01red-bytes" * 100
    sha_upper = hashlib.sha256(payload).hexdigest().upper()
    model_payload = {
        "id": 78, "name": "Red Model", "createdAt": "2024-01-01T00:00:00Z",
        "modelVersions": [{
            "id": 10, "index": 1,
            "updatedAt": "2024-02-01T00:00:00Z",
            "publishedAt": "2024-02-01T00:00:00Z",
            "files": [{
                "name": "red.bin", "primary": True,
                "downloadUrl": "https://civitai.red/api/download/models/10",
                "sizeKB": 1.0,
                # the API reports SHA256 in uppercase; _stream_to
                # compares case-insensitively.
                "hashes": {"SHA256": sha_upper},
            }],
        }],
    }
    monkeypatch.setattr(CivitaiSource, "_fetch_model",
                        lambda self, mid: model_payload)

    def fake_get(url, **kw):
        assert url == "https://civitai.red/api/download/models/10", url
        return _FakeStreamResponse([payload])
    monkeypatch.setattr(civ.session, "get", fake_get)

    r = client.post("/api/models", json={"source": "civitai.red",
                                         "name": "78"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "civitai-78-red-model", mid

    st = state_mod.store()
    deadline = time.time() + 10
    rec = None
    while time.time() < deadline:
        rec = st.get(mid)
        if rec and rec["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert rec is not None
    assert rec["status"] == "done", \
        f"m4: civitai.red add failed: {rec.get('message')!r}"
    assert rec["source"] == "civitai.red", \
        "the persisted record must carry the source value the client sent"

    dest = os.path.join(config.CIVITAI_DIR_COLD, "78-red-model", "red.bin")
    assert os.path.isfile(dest), "the file must have been downloaded"
    with open(dest, "rb") as f:
        assert f.read() == payload
