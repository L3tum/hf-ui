"""P1-1: API route happy paths + endpoint-hardening regressions.

Covers the routes the other suites only poke at (health/index/404s),
plus the new hardening behaviors: interactive docs disabled (L-NEW-1),
clickjacking headers (L-NEW-7), /api/health auth-exempt (Arch Minor 8),
reserved local_dir sub-paths (L-NEW-2), and the API-level F1 regression
(POST /api/models must end with status='done' in the store).
"""
import base64
import json
import os
import time

from hf_ui import config, server
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import HuggingFaceSource


# ------------------------------------------------------------------- open mode
def test_health_open_mode(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"ok": True}


def test_index_sends_clickjacking_headers(client):
    """L-NEW-7: the static UI is open-mode reachable -> must carry
    X-Frame-Options: DENY + a CSP whitelisting only self."""
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers.get("x-frame-options") == "DENY"
    csp = r.headers.get("content-security-policy", "")
    assert "default-src 'self'" in csp


def test_interactive_docs_disabled(client):
    """L-NEW-1: /docs, /redoc and /openapi.json are 404 — in open mode
    Swagger would be a click-playground for the destructive endpoints."""
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404, path


def test_models_list_shape(client):
    r = client.get("/api/models")
    assert r.status_code == 200
    body = r.json()
    assert body["models"] == []
    assert body["discovered"] == []


def test_model_not_found_is_404(client):
    assert client.get("/api/models/nope").status_code == 404


def test_add_model_unknown_source_400(client):
    r = client.post("/api/models", json={"source": "bogus", "name": "x"})
    assert r.status_code == 400
    assert "unknown source" in r.json()["error"]


def test_add_model_planned_source_400(client):
    r = client.post("/api/models", json={"source": "torrent", "name": "x"})
    assert r.status_code == 400


def test_add_model_reserved_subpath_400(client):
    """L-NEW-2: local_dir inside hf-ui's own infrastructure sub-paths
    (civitai root / state dir / cold HF cache) is a latent write
    primitive -> rejected with 400."""
    reserved = os.path.join(config.MODEL_ROOT, "civitai")
    os.makedirs(reserved, exist_ok=True)
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "m",
                          "local_dir": reserved})
    assert r.status_code == 400, "reserved sub-path must be rejected"


def test_add_model_happy_path_end_to_end(client, monkeypatch):
    """API-level F1 regression: POST /api/models -> queued background
    job -> the STORE ends at status='done' (not stuck 'downloading' /
    'updating'), with the badge cleared on updates."""
    calls = []

    def fake_start_download(_self, record):
        calls.append(record["repo_id"])
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(HuggingFaceSource, "start_download", fake_start_download)

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/e2e"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "org--e2e"

    deadline = time.time() + 10
    st = state_mod.store()
    rec = None
    while time.time() < deadline:
        rec = st.get(mid)
        if rec and rec["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert rec is not None
    assert calls == ["org/e2e"], "the queued job must have run exactly once"
    assert rec["status"] == "done", f"F1 via API: stuck in {rec['status']!r}"
    assert rec["status"] not in server.BUSY_STATUSES, \
        "record must be actionable after the download job finishes"


# ------------------------------------------------------------------ auth mode
def test_health_exempt_from_auth(client, monkeypatch):
    """Arch Minor 8: with credentials configured, /api/health must be
    reachable WITHOUT them — credential-less probes (Dockerfile
    HEALTHCHECK, orchestrators) must read a healthy app as up."""
    monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
    monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
    assert client.get("/api/models").status_code == 401
    assert client.get("/api/health").status_code == 200


def test_add_model_hf_token_scrubbed_in_error(client, monkeypatch):
    """L-NEW-5 + F6: a malformed upstream response (missing 'id') yields
    a clean 400 — not a 500 — and no secrets in the error body."""

    import hf_ui.sources.civitai as civ

    creds = base64.b64encode(b"tom:s3cret").decode()
    monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
    monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-token-123")

    class _NoIdResponse:
        status_code = 200
        history = ()

        def raise_for_status(self):
            pass

        def json(self):
            return {"name": "no-id-model"}   # malformed: missing "id"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(civ.session, "get", lambda *a, **k: _NoIdResponse())

    r = client.post("/api/models",
                    headers={"Authorization": f"Basic {creds}"},
                    json={"source": "civitai.com", "name": "12345"})
    assert r.status_code == 400, f"F6: expected 400, got {r.status_code}: {r.text}"
    assert "sekrit-token-123" not in r.text


def test_import_civitai_settles_version_metadata(client, monkeypatch):
    """F4 regression: importing a pre-existing civitai dir must record the
    remote version id + files (so the update badge is accurate from the
    first poll — a record without them settles only on its first update
    check), and must survive a metadata-fetch failure (best-effort)."""
    from hf_ui.sources.civitai import CivitaiSource

    model_payload = {
        "id": 4242,
        "createdAt": "2024-03-01T00:00:00Z",
        "modelVersions": [
            {"id": 77, "index": 2, "updatedAt": "2024-03-01T00:00:00Z",
             "files": [{"name": "w.bin", "primary": True, "sizeKB": 1.0,
                        "hashes": {"SHA256": "ab" * 20}}]},
            {"id": 76, "index": 1, "updatedAt": "2024-02-01T00:00:00Z",
             "files": []},
        ],
    }
    monkeypatch.setattr(CivitaiSource, "_fetch_model",
                        lambda self, mid: model_payload)

    d = os.path.join(config.CIVITAI_DIR_COLD, "4242-test-model")
    os.makedirs(d, exist_ok=True)

    r = client.post("/api/discovered/import",
                    json={"source": "civitai.com",
                          "model_dir": "4242-test-model"})
    assert r.status_code == 200, r.text
    rec = r.json()
    assert rec["status"] == "done"
    assert rec["civitai_version_id"] == 77
    assert rec["remote_version_updated_at"] == "2024-03-01T00:00:00Z"
    assert rec["files"] and rec["files"][0]["api_name"] == "w.bin"
    assert rec["files"][0]["sha256"] == "ab" * 20


def test_import_civitai_metadata_failure_keeps_record(client, monkeypatch):
    """F4 best-effort contract: a network blip during the metadata fetch
    must NOT fail the import — the record is tracked (unresolved) and
    settles on the first update check."""
    from hf_ui.sources.civitai import CivitaiSource

    def boom(_self, mid):
        raise RuntimeError("simulated network blip")

    monkeypatch.setattr(CivitaiSource, "_fetch_model", boom)

    d = os.path.join(config.CIVITAI_DIR_COLD, "5555-flaky-model")
    os.makedirs(d, exist_ok=True)

    r = client.post("/api/discovered/import",
                    json={"source": "civitai.com",
                          "model_dir": "5555-flaky-model"})
    assert r.status_code == 200, f"import must survive metadata failure: {r.text}"
    rec = r.json()
    assert rec["status"] == "done"
    assert not rec.get("civitai_version_id")


def test_oversized_body_rejected_413(client):
    """L-NEW-6: bodies over 1 MB are rejected before processing —
    open-mode workers must not be pinnable by multi-GB uploads."""
    body = json.dumps({"source": "huggingface",
                       "name": "x" * (server.MAX_BODY_BYTES + 1)}).encode()
    r = client.post("/api/models", content=body,
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 413, f"expected 413, got {r.status_code}: {r.text}"
    assert "too large" in r.json()["error"]


def test_small_body_passes_body_limit(client):
    """The limit must not reject normal traffic."""
    r = client.get("/api/models")
    assert r.status_code == 200


# ------------------------------------------------------ HF import branch (High #7)
def _seed_hf_cold_cache(repo_id="org/imp"):
    """Create a minimal on-disk cold HF cache repo (cache-mode layout):
    models--<repo>/{refs/main, snapshots/<sha>/m.bin}."""
    sha = "ab" * 20
    base = os.path.join(config.HF_HOME_COLD, "hub",
                        "models--" + repo_id.replace("/", "--"))
    os.makedirs(os.path.join(base, "snapshots", sha), exist_ok=True)
    os.makedirs(os.path.join(base, "refs"), exist_ok=True)
    with open(os.path.join(base, "refs", "main"), "w") as f:
        f.write(sha + "\n")
    with open(os.path.join(base, "snapshots", sha, "m.bin"), "wb") as f:
        f.write(b"x" * 16)
    return base


def test_import_hf_valid_200(client):
    """A repo present in the local cold cache imports as a tracked
    status='done' record with a measured size (no download happens)."""
    _seed_hf_cold_cache("org/imp")

    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "org/imp"})
    assert r.status_code == 200, r.text
    rec = r.json()
    assert rec["id"] == "org--imp"
    assert rec["status"] == "done"
    assert rec["size_bytes"] == 16


def test_import_hf_unknown_repo_400(client):
    """Arch m10: a repo that is NOT in the local cache must not be
    trackable — otherwise the client could fabricate status='done'
    records for repos that are not on disk."""
    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "org/ghost"})
    assert r.status_code == 400
    assert "not found in the local HF cache" in r.json()["error"]


def test_import_hf_bad_repo_id_shape_400(client):
    """repo_id must be 'org/repo' — a bare name is a client error (400),
    not a path into the cache layout."""
    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "noslash"})
    assert r.status_code == 400


def test_import_hf_already_tracked_409(client):
    """Importing a repo whose record already exists must not double-track
    it (409, same contract as the add route)."""
    _seed_hf_cold_cache("org/imp")
    state_mod.store().upsert(
        state_mod.new_record(id="org--imp", source="huggingface",
                             name="org/imp", repo_id="org/imp",
                             status="done"))

    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "org/imp"})
    assert r.status_code == 409


# ------------------------------------------- update / busy / dup / validation

def test_update_route_settles_record_and_clears_badge(client, monkeypatch):
    """Tests M2: POST /api/models/{id}/update queues the update job; on
    success the record ends status='done' with update_available cleared
    (the badge must not linger).

    Bugs HIGH-2 / server-side note: an update IS a re-download of the
    latest version (workflows._job_download with updating=True ->
    start_download), so the fake lands on start_download — the old
    start_update override no longer exists (base shim removed)."""
    calls = []

    def fake_start_download(_self, record):
        calls.append(record["repo_id"])

    monkeypatch.setattr(HuggingFaceSource, "start_download", fake_start_download)

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--upd", source="huggingface", name="org/upd",
        repo_id="org/upd", status="done", update_available=True))

    r = client.post("/api/models/org--upd/update")
    assert r.status_code == 202, r.text

    deadline = time.time() + 10
    while time.time() < deadline:
        rec = st.get("org--upd")
        if rec and rec["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    rec = st.get("org--upd")
    assert calls == ["org/upd"], "the queued update job must have run once"
    assert rec["status"] == "done", f"stuck in {rec['status']!r}: {rec.get('message')}"
    assert rec["update_available"] is False, \
        "M2: the update badge must be cleared on success"


def test_update_route_busy_is_409(client):
    """H5: queuing an update onto a record whose files are being mutated
    must be refused with 409, not run concurrently."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--busy-upd", source="huggingface", name="org/busy-upd",
        repo_id="org/busy-upd", status="downloading"))

    r = client.post("/api/models/org--busy-upd/update")
    assert r.status_code == 409, r.text
    assert "busy" in r.json()["error"]


def test_add_duplicate_is_409(client, monkeypatch):
    """Tests M4: adding a repo whose record already exists is a 409 —
    the mere existence of the record triggers the duplicate check before
    any job runs. start_download is faked so the queued job from the
    first POST never touches the network (fully offline test)."""
    calls = []

    def fake_start_download(_self, record):
        calls.append(record["repo_id"])
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/dup"})
    assert r.status_code == 202, r.text
    assert r.json()["id"] == "org--dup"

    r2 = client.post("/api/models",
                     json={"source": "huggingface", "name": "org/dup"})
    assert r2.status_code == 409, r2.text
    assert "already tracked" in r2.json()["error"]

    # the first POST's job must have run exactly once, offline
    st = state_mod.store()
    deadline = time.time() + 10
    while time.time() < deadline:
        rec = st.get("org--dup")
        if rec and rec["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert calls == ["org/dup"], \
        f"the queued download job must have run once offline, got {calls}"


def test_check_one_busy_is_409(client):
    """Arch m6: the one-model update check refuses (409) while the
    record's files are being mutated — 'downloading' is a MUTATING
    status, so the synchronous check must not race the job."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--busy-chk", source="huggingface", name="org/busy-chk",
        repo_id="org/busy-chk", status="downloading"))

    r = client.post("/api/models/org--busy-chk/check-updates")
    assert r.status_code == 409, r.text
    assert "busy" in r.json()["error"]


def test_unhot_failure_is_400_and_keeps_hot_flag(client, monkeypatch):
    """A failing unhot is a clean 400 — the route raises
    HTTPException(400, "unhot failed: ..."), which FastAPI renders as
    {"error": ...} — and the record must still be hot=True in the
    store: the field-level update only runs on success, so a failed
    operation cannot de-hot on paper."""
    def boom(_self, record):
        raise RuntimeError("boom")

    monkeypatch.setattr(HuggingFaceSource, "unhot", boom)

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--uh", source="huggingface", name="org/uh",
        repo_id="org/uh", status="done", hot=True))

    r = client.post("/api/models/org--uh/unhot")
    assert r.status_code == 400, r.text
    assert "unhot failed" in r.json()["error"], r.text

    rec = st.get("org--uh")
    assert rec["hot"] is True, "a failed unhot must not clear the hot flag"


def test_add_route_missing_name_is_400_not_422(client):
    """Validation pin: AddModelRequest declares `name: str | None = None`
    (NOT a required `Field(...)`), so FastAPI/Pydantic ACCEPTS the
    name-less body and the route-level check rejects it with the
    application-level 400 {"error": "name is required"}. This pins the
    actual validation contract: if the signature ever becomes
    `name: str = Field(...)`, FastAPI would return 422 and this test
    fails."""
    r = client.post("/api/models", json={"source": "huggingface"})
    assert r.status_code == 400, \
        f"route-level contract: 400 'name is required' (got " \
        f"{r.status_code}): {r.text}"
    assert r.json()["error"] == "name is required"
