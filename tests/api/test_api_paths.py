"""P1-1: API route happy paths + endpoint-hardening regressions.

Covers the routes the other suites only poke at (health/index/404s),
plus the new hardening behaviors: interactive docs disabled (L-NEW-1),
clickjacking headers (L-NEW-7), /api/health auth-exempt (Arch Minor 8),
reserved local_dir sub-paths (L-NEW-2), and the API-level F1 regression
(POST /api/models must end with status='done' in the store).
"""
import base64
import json
import logging
import os
import time

import huggingface_hub

from hf_ui import config, server
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import HuggingFaceSource


def _wait_runner_settled(mid, timeout=10):
    """P1 (themed project-wide review): the worker thread does
    post-status work (_persist_job_success / size persistence) after
    the status wait returns — wait for the runner to settle so no
    thread outlives the test and touches state after fixture teardown.

    A Future completes exactly when the job-wrapper function has fully
    returned (hf_ui/jobs.py), so `mid not in runner.running_keys()` is
    the "worker settled" condition (same idiom as
    tests/e2e/test_e2e_offline.py::_wait_runner_settled)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if mid not in server.runner.running_keys():
            return
        time.sleep(0.02)
    raise AssertionError(f"{mid}: runner still holds an in-flight job "
                         f"({server.runner.running_keys()})")


# ------------------------------------------------------------------- open mode
def test_health_open_mode(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"ok": True}


def test_index_sends_clickjacking_headers(client):
    """L-NEW-7: the static UI is open-mode reachable -> must carry
    X-Frame-Options: DENY + a CSP whitelisting only self.
    Security L-NEW-2 (round 7): plus X-Content-Type-Options: nosniff
    (the browser must not MIME-sniff the HTML payload into another
    content type)."""
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers.get("x-frame-options") == "DENY"
    assert r.headers.get("x-content-type-options") == "nosniff"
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


def test_add_model_torrent_is_generic_unknown_source_400(client):
    """R11-PonytailD4-API: the torrent special-case ('planned, not yet
    implemented') is gone from add_model() — source="torrent" is not a
    registered source id, so it gets the GENERIC unknown-source 400
    like any other unregistered id (single rejection path)."""
    r = client.post("/api/models", json={"source": "torrent", "name": "x"})
    assert r.status_code == 400
    assert r.json()["error"] == "unknown source: torrent"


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


def test_add_model_safe_local_dir_accepted_202(client, monkeypatch):
    """R6-T3: the local_dir SUCCESS path through POST /api/models — every
    API-level local_dir test so far was a REJECTION case (unsafe path,
    reserved sub-path), so _is_reserved_model_path's final `return False`
    and the route's local_dir success branch had no API-level pin. A
    safe, non-reserved dir under $MODEL_ROOT must be accepted (202) and
    the persisted record must carry local_dir verbatim; the queued
    download job must actually START (route-level acceptance + the
    record fields + job-start are the pin; the local_dir download
    path is unit-covered elsewhere).

    Tests M-1: the download job's network boundary is faked — the
    original version of this test let the job attempt a REAL
    snapshot_download at huggingface.co on networked machines (incl.
    CI) and only waited until the job STARTED (status != 'pending'),
    so a live background job outlived the test and raced the next
    test's rmtree of the model roots. The fake RAISES instead, so the
    job settles status='error' deterministically, fully offline, and
    the wait below runs to TERMINAL state (no leaked jobs).
    """
    def fake_snapshot_download(*args, **kwargs):
        raise RuntimeError("offline pin: the test network is closed")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    local_dir = os.path.join(config.MODEL_ROOT, "models", "my-model")
    os.makedirs(local_dir, exist_ok=True)

    r = client.post("/api/models",
                    json={"source": "huggingface",
                          "name": "hfui-pin-r6/no-such-repo-t3",
                          "local_dir": local_dir})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "hfui-pin-r6--no-such-repo-t3"

    st = state_mod.store()
    rec = st.get(mid)
    assert rec is not None, "the record must exist right after the POST"
    assert rec["local_dir"] == local_dir, \
        "R6-T3: the persisted record must carry the client's local_dir"
    assert rec["repo_id"] == "hfui-pin-r6/no-such-repo-t3"

    # The 202 means runner.submit() accepted the job -> it must actually
    # START (the job_download wrapper writes status='downloading' before
    # any download work, so leaving 'pending' proves the job ran).
    # Tests M-1: wait to a TERMINAL state ('done'/'error') — the raising
    # fake above settles the job to 'error' deterministically, offline,
    # so no live job outlives this test (the old loop stopped at
    # 'started' and leaked the still-running job into the next test).
    deadline = time.time() + 10
    started = False
    terminal = None
    while time.time() < deadline:
        rec = st.get(mid)
        if rec:
            if rec["status"] == "downloading":
                started = True
            if rec["status"] in ("done", "error"):
                terminal = rec["status"]
                break
        time.sleep(0.05)
    assert started or terminal is not None, \
        "R6-T3: the accepted job must have started (status left 'pending')"
    assert terminal == "error", \
        f"the raising fake must settle the job to 'error', got {terminal!r}"
    assert st.get(mid)["local_dir"] == local_dir, \
        "local_dir must survive the job lifecycle (the job never rewrites it)"


def test_add_model_happy_path_end_to_end(client, monkeypatch):
    """API-level F1 regression: POST /api/models -> queued background
    job -> the STORE ends at status='done' (not stuck 'downloading' /
    'updating'), with the badge cleared on updates."""
    calls = []

    def fake_start_download(_self, record, on_progress=None):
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


def test_add_model_hf_token_redacted_in_error(client, monkeypatch):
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
    monkeypatch.setattr(CivitaiSource, "fetch_model",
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

    monkeypatch.setattr(CivitaiSource, "fetch_model", boom)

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


def test_import_hf_case_variant_is_409_already_tracked(client):
    """R6-B5: the import route canonicalizes case too — importing
    'Org/Imp' while 'org/imp' is tracked must be a 409, not a
    fabricated case-variant twin record (record id + cache dir are
    case-sensitive strings). Without the normalization this would
    answer 400 'not found in the local HF cache' instead."""
    _seed_hf_cold_cache("org/imp")
    state_mod.store().upsert(
        state_mod.new_record(id="org--imp", source="huggingface",
                             name="org/imp", repo_id="org/imp",
                             status="done"))

    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "Org/Imp"})
    assert r.status_code == 409, r.text
    assert "already tracked" in r.json()["error"]
    assert state_mod.store().get("Org--Imp") is None, \
        "the case-variant twin must not be tracked"


# ------------------------------------------- update / busy / dup / validation

def test_update_route_settles_record_and_clears_badge(client, monkeypatch):
    """Tests M2: POST /api/models/{id}/update queues the update job; on
    success the record ends status='done' with update_available cleared
    (the badge must not linger).

    Bugs HIGH-2 / server-side note: an update IS a re-download of the
    latest version (workflows.job_download with updating=True ->
    start_download), so the fake lands on start_download — the old
    start_update override no longer exists (base shim removed)."""
    calls = []

    def fake_start_download(_self, record, on_progress=None):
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

    def fake_start_download(_self, record, on_progress=None):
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


def test_add_civitai_same_model_id_after_remote_rename_is_409(client, monkeypatch):
    """R6-B5: record-id dedup is slug-based, so after a remote rename
    (same civitai_model_id, new name/slug) the add route used to slip
    past st.get(mid) and download the same model TWICE under a second
    record id. Same source + same civitai_model_id must now be a 409
    before any record is created."""
    import hf_ui.sources.civitai as civ

    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(civ.CivitaiSource, "start_download", fake_start_download)
    monkeypatch.setattr(civ.CivitaiSource, "fetch_model",
                        lambda self, mid: {"id": 123, "name": "Original Name",
                                           "modelVersions": []})

    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "123"})
    assert r.status_code == 202, r.text
    assert r.json()["id"] == "civitai-123-original-name"

    # The remote model got renamed -> same id, new name/slug.
    monkeypatch.setattr(civ.CivitaiSource, "fetch_model",
                        lambda self, mid: {"id": 123, "name": "Renamed Model",
                                           "modelVersions": []})
    r2 = client.post("/api/models",
                     json={"source": "civitai.com", "name": "123"})
    assert r2.status_code == 409, r2.text
    assert r2.json()["error"] == \
        "model already tracked (civitai model id 123)"

    st = state_mod.store()
    assert st.get("civitai-123-renamed-model") is None, \
        "the renamed twin must not be tracked"
    civ_records = [rec for rec in st.models().values()
                   if rec.get("civitai_model_id") == 123]
    assert len(civ_records) == 1, \
        f"exactly one record may track civitai id 123, got {len(civ_records)}"


def test_add_hf_case_variant_is_409_already_tracked(client, monkeypatch):
    """R6-B5: HF repo ids are case-insensitive — adding 'Org/Repo' then
    'org/repo' must be a 409, NOT two records + two distinct cache
    dirs (record id + repo_dir_name are case-sensitive strings). The
    canonicalization happens at resolve() time (HF resolve is local —
    no network)."""
    calls = []

    def fake_start_download(_self, record, on_progress=None):
        calls.append(record["repo_id"])
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(HuggingFaceSource, "start_download", fake_start_download)

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "Org/Repo"})
    assert r.status_code == 202, r.text
    assert r.json()["id"] == "org--repo", \
        "the record id must be derived from the lowercased repo id"

    r2 = client.post("/api/models",
                     json={"source": "huggingface", "name": "org/repo"})
    assert r2.status_code == 409, r2.text
    assert "already tracked" in r2.json()["error"]
    assert calls == ["org/repo"], \
        f"the download job must have run once, for the canonical id: {calls}"
    assert state_mod.store().get("Org--Repo") is None, \
        "the case-variant twin must not be tracked"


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


def test_list_payload_entries_carry_busy_field(client):
    """Tests M1 (round 7): `busy` is the UI contract the server explicitly
    owns (_enrich sets out["busy"] from BUSY_STATUSES; the frontend
    disables the check/delete buttons off m.busy) and had NO test
    asserting it — a rename/drop would leave every button enabled during
    busy ops while the suite stayed green. Pin: a 'downloading' record
    carries busy=True, a 'done' record busy=False, and the key is
    present on EVERY model entry in the list payload."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--busy-pin", source="huggingface", name="org/busy-pin",
        repo_id="org/busy-pin", status="downloading", size_bytes=0))
    st.upsert(state_mod.new_record(
        id="org--idle-pin", source="huggingface", name="org/idle-pin",
        repo_id="org/idle-pin", status="done", size_bytes=0))

    r = client.get("/api/models")
    assert r.status_code == 200, r.text
    models = r.json()["models"]
    assert len(models) == 2, f"both seeded records must be listed: {models}"
    for m in models:
        assert "busy" in m, \
            f"Tests M1: the `busy` key must be present on EVERY entry: {m}"
    by_id = {m["id"]: m for m in models}
    assert by_id["org--busy-pin"]["busy"] is True
    assert by_id["org--idle-pin"]["busy"] is False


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


def test_add_model_over_length_note_is_422_envelope(client):
    """Informational pin (themed review batch): AddModelRequest.note is
    `Field(max_length=1024)` (server.py) — a 1025-char note fails
    pydantic validation, and the app's RequestValidationError handler
    flattens it into the single {"error": ...} envelope with status
    422 (NOT FastAPI's default {"detail": [...]} rendering). The
    sibling name/local_dir caps are pinned in test_round11_pins.py;
    the note cap had no HTTP-level pin."""
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/ok-name",
                          "note": "n" * 1025})
    assert r.status_code == 422, r.text
    assert r.json() == {"error": "note: String should have at most "
                                "1024 characters"}


def test_add_model_note_at_cap_is_accepted(client, monkeypatch):
    """Control for the over-length note pin: an EXACT-cap (1024-char)
    note passes the cap itself -> 202 queued (the cap is the only
    constraint on note length at the HTTP level)."""
    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/cap-note",
                          "note": "n" * 1024})
    assert r.status_code == 202, r.text
    # P1 (themed project-wide review): the worker thread does
    # post-status work (_persist_job_success / size persistence) after
    # the status wait returns — wait for the runner to settle so no
    # thread outlives the test and touches state after fixture
    # teardown. The 202 above proves the job was QUEUED, not that it
    # ran — without this wait the test ended with the download job
    # still in flight in the runner's worker pool.
    _wait_runner_settled(r.json()["id"])



# ---------------------------------------------------------------------------
# Relative local_dir normalization (UI request): a bare relative path is
# assumed to live under $MODEL_ROOT instead of failing the containment
# refusal (realpath of a relative name resolves against the process CWD
# — an arbitrary container path — and lands under neither managed root).
# ---------------------------------------------------------------------------
def test_add_model_relative_local_dir_resolves_under_model_root(client,
                                                               monkeypatch):
    """A RELATIVE local_dir must be accepted and persisted as an absolute
    path under $MODEL_ROOT. Normalized at the single entry point (the add
    route), so every downstream consumer (snapshot_download local_dir=,
    start_delete's rmtree guard) sees the same resolved location."""
    def fake_snapshot_download(*args, **kwargs):
        raise RuntimeError("offline pin: the test network is closed")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    r = client.post("/api/models",
                    json={"source": "huggingface",
                          "name": "hfui-pin-rel/rel-dir",
                          "local_dir": "gguf/my-model"})
    assert r.status_code == 202, r.text
    rec = state_mod.store().get("hfui-pin-rel--rel-dir")
    assert rec is not None
    assert rec["local_dir"] == os.path.join(config.MODEL_ROOT,
                                            "gguf/my-model"), \
        ("a relative local_dir must be persisted as an absolute path "
         "under $MODEL_ROOT")
    _wait_runner_settled(rec["id"])


# ---------------------------------------------------------------------------
# /api/logs (Logs tab backend, UI request): the hf_ui.* ring buffer,
# incrementally polled with a seq cursor.
# ---------------------------------------------------------------------------
def test_api_logs_returns_entries_and_advances_cursor(client):
    from hf_ui import logbuf

    logbuf.clear()
    logging.getLogger("hf_ui.test").info("logs-pin: hello %d", 42)

    entries, last = logbuf.snapshot(0)
    assert any("logs-pin: hello 42" in e["msg"] for e in entries), \
        "the ring buffer must carry records from hf_ui.* loggers"
    assert last >= (entries[-1]["seq"] if entries else 0)

    r = client.get("/api/logs?after=0")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "entries" in body and "last" in body
    assert any("logs-pin" in e["msg"] for e in body["entries"])

    # Incremental: with after=<high-water> the SAME log line must not
    # come back a second time, and the cursor still advances.
    r2 = client.get(f"/api/logs?after={body['last']}")
    body2 = r2.json()
    assert all("logs-pin" not in e["msg"] for e in body2["entries"]), \
        "the seq cursor must dedupe the poll"
    assert body2["last"] >= body["last"]


def test_api_logs_scrub_paths_and_secrets(client):
    """The ring handler applies the same $VAR path + secret scrubbing
    as every error text that reaches the API surface (the Logs tab is a
    browser-visible surface). The auth matrix itself is pinned by the
    middleware suites — /api/logs is a standard /api route with no
    exemption, so it inherits those pins automatically."""
    from hf_ui import logbuf

    logbuf.clear()
    logging.getLogger("hf_ui.test").info(
        "poison at %s", os.path.join(config.MODEL_ROOT, "x.bin"))
    r = client.get("/api/logs?after=0")
    body = r.json()
    joined = " ".join(e["msg"] for e in body["entries"])
    assert config.MODEL_ROOT not in joined, \
        "raw container paths must not reach the logs API ($VAR scrubbing)"
    assert "$MODEL_ROOT" in joined


# ---------------------------------------------------------------------------
# Themed review round 3: add-route entry pins
# ---------------------------------------------------------------------------

def test_add_model_second_record_same_local_dir_409(client, monkeypatch):
    """Bugs MEDIUM (themed review, round 3), trigger 2: the add route
    was the ONE entry point that never ran the single-owner scan —
    two huggingface records added with the SAME local_dir would each
    let the other's delete rmtree its files. The add route now runs
    the single-owner scan before creating the record: the second add
    gets 409 BEFORE any record creation or download. F-1 (themed
    review, round 4): the scan is containment-aware
    (find_local_dir_overlap — equality / under / containing) and the
    refusal renders 'destination dir overlaps the local_dir of record
    {owner}' (the round-3 equality-only scan rendered
    'local_dir already tracked by {owner}'; the equality case is
    pinned by this test — the containment directions by
    test_add_model_nested_local_dir_409_both_directions). The first
    record's download job has its network boundary faked (raising ->
    the job settles status='error' deterministically, fully offline —
    the Tests M-1 idiom from test_add_model_safe_local_dir_accepted_202)."""
    def fake_snapshot_download(*args, **kwargs):
        raise RuntimeError("offline pin: the test network is closed")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    local_dir = os.path.join(config.MODEL_ROOT, "owned-dir")
    os.makedirs(local_dir, exist_ok=True)

    # First record claims the dir (202 — accepted, job queued) --------
    r1 = client.post("/api/models",
                     json={"source": "huggingface",
                           "name": "org/ld-own-a",
                           "local_dir": local_dir})
    assert r1.status_code == 202, r1.text
    mid_a = r1.json()["id"]
    assert mid_a == "org--ld-own-a"

    # Settle the first record's doomed job to a terminal state so no
    # live job outlives the test (Tests M-1 hygiene).
    st = state_mod.store()
    deadline = time.time() + 10
    while time.time() < deadline:
        rec = st.get(mid_a)
        if rec and rec["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert st.get(mid_a)["status"] == "error", \
        "the raising fake must settle the job to 'error'"
    _wait_runner_settled(mid_a)

    # Second record with the SAME local_dir -> 409, naming the owner --
    r2 = client.post("/api/models",
                     json={"source": "huggingface",
                           "name": "org/ld-own-b",
                           "local_dir": local_dir})
    assert r2.status_code == 409, r2.text
    err = r2.json()["error"]
    # F-1 (themed review, round 4): containment-aware scan wording
    # (was 'local_dir already tracked by {owner}').
    assert "destination dir overlaps the local_dir of record" in err, err
    assert mid_a in err, f"the refusal must name the owner's id: {err!r}"
    assert st.get("org--ld-own-b") is None, \
        "a refused add must not create a record"


def test_add_model_traversal_revision_refused_400(client, monkeypatch):
    """Security-LOW-3 (themed review, round 3): a revision-shaped
    traversal value ('../x') would point huggingface_hub's
    offline branch-resolution file read (refs/<revision> inside the
    repo dir) outside refs/. The add route now validates `revision`
    against the git-ref-shape allowlist (no '..' components, not
    absolute, <=255 chars, [A-Za-z0-9._/-]+) and refuses with 400
    BEFORE any record creation or download. Control: the shape-valid
    revision 'main' is NOT refused on shape — it proceeds to the
    normal flow (accepted 202, stored on the record). The control
    record's job gets the same raising offline fake so nothing
    outlives the test."""
    def fake_snapshot_download(*args, **kwargs):
        raise RuntimeError("offline pin: the test network is closed")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    # traversal-shaped value -> 400, no record --------------------------
    r = client.post("/api/models",
                    json={"source": "huggingface",
                          "name": "org/revtrav",
                          "revision": "../x"})
    assert r.status_code == 400, r.text
    assert "revision is not a valid git ref name" in r.json()["error"]
    assert state_mod.store().get("org--revtrav") is None, \
        "a refused add must not create a record"

    # Control: shape-valid 'main' proceeds to the normal flow ----------
    r2 = client.post("/api/models",
                     json={"source": "huggingface",
                           "name": "org/revmain",
                           "revision": "main"})
    assert r2.status_code == 202, r2.text
    assert "revision is not a valid git ref name" not in r2.text
    mid = r2.json()["id"]
    rec = state_mod.store().get(mid)
    assert rec["revision"] == "main", \
        "the shape-valid revision must be stored on the record"
    # Settle the queued (failing) job so no live job outlives the test.
    deadline = time.time() + 10
    while time.time() < deadline:
        rec = state_mod.store().get(mid)
        if rec and rec["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert state_mod.store().get(mid)["status"] == "error", \
        "the raising fake must settle the control job to 'error'"
    _wait_runner_settled(mid)


def test_models_list_200_after_null_byte_local_dir_load_heal(
        client, monkeypatch):
    """Bugs LOW (themed review, round 3): a record whose local_dir is
    a NUL-byte STRING in state.json (hand-edited file pre-dating the
    round-3 heal) used to 500 the WHOLE list endpoint on every UI
    poll — the value reached os.path.realpath() in TWO consumers: the
    size poll chain (hot_size's derivation) and the discovered-panel
    derivation (discovery's tracked-local_dirs realpath set).
    Round 3: the load-heal clears the value to None ('treated as
    unset') at store construction — the same warning class as the
    existing non-string heal (pinned in
    tests/unit/test_state_schema.py) — so this same poisoned file
    now loads healed and the list endpoint answers 200 with the
    record listed and local_dir=None.

    The setup writes the poisoned file BEFORE the store is
    constructed (a fresh StateStore monkeypatched onto the singleton)
    because the autouse _clean_state fixture installs its own empty
    store at test start — heal only runs at construction time, on
    the file present then."""
    path = config.STATE_FILE
    rec = state_mod.new_record(id="org--nulldir", source="huggingface",
                               name="org/nulldir", repo_id="org/nulldir",
                               status="done")
    rec["local_dir"] = os.path.join(config.MODEL_ROOT, "a\x00b")
    rec["hot"] = True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"version": 1, "models": {"org--nulldir": rec}}, f)

    monkeypatch.setattr(state_mod, "_store", state_mod.StateStore(path))

    # The load-heal fired at construction ----------------------------
    assert state_mod.store().get("org--nulldir")["local_dir"] is None, \
        "the NUL-byte local_dir must be healed to None at load time"

    # The list endpoint answers 200 (used to 500 via realpath
    # ValueError) and still lists the record -------------------------
    r = client.get("/api/models")
    assert r.status_code == 200, \
        (f"the healed poisoned record must not 500 the list endpoint: "
         f"{r.status_code} {r.text[:200]}")
    models = r.json()["models"]
    listed = next((m for m in models if m["id"] == "org--nulldir"), None)
    assert listed is not None, "the healed record must still be listed"
    assert listed["hot_size_bytes"] is None, \
        "unmeasurable -> None (never a fake 0, never a crash)"


def test_add_model_nested_local_dir_409_both_directions(client):
    """F-1 (themed review, round 4): the add route's entry scan is
    CONTAINMENT-AWARE (find_local_dir_overlap) — a candidate
    local_dir that EQUALS, is UNDER, or CONTAINS another record's
    local_dir is refused with 409 'destination dir overlaps the
    local_dir of record {owner}' BEFORE any record creation or
    download (two records with NESTED local_dirs would be mutually
    destructive on delete/update). test_add_model_second_record_
    same_local_dir_409 pins the equality case (the round-4 scan
    subsumes it); this test pins the two containment directions."""
    st = state_mod.store()
    outer = os.path.join(config.MODEL_ROOT, "nest-a")
    os.makedirs(os.path.join(outer, "b"), exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--outer", source="huggingface", name="org/outer",
        repo_id="org/outer", status="done", local_dir=outer))

    # Direction 1: candidate NESTED UNDER the other record's dir ----
    r1 = client.post("/api/models", json={
        "source": "huggingface", "name": "org/inner",
        "local_dir": "nest-a/b"})
    assert r1.status_code == 409, r1.text
    err1 = r1.json()["error"]
    assert "destination dir overlaps the local_dir of record" in err1, \
        err1
    assert "org--outer" in err1, \
        f"the refusal must name the owner's id: {err1!r}"
    assert st.get("org--inner") is None, \
        "a refused add must not create a record"

    # Direction 2: candidate CONTAINING the other record's dir ------
    nest2 = os.path.join(config.MODEL_ROOT, "nest2")
    inner2 = os.path.join(nest2, "b")
    os.makedirs(inner2, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--innerrec", source="huggingface", name="org/innerrec",
        repo_id="org/innerrec", status="done", local_dir=inner2))
    r2 = client.post("/api/models", json={
        "source": "huggingface", "name": "org/outer2",
        "local_dir": nest2})
    assert r2.status_code == 409, r2.text
    err2 = r2.json()["error"]
    assert "destination dir overlaps the local_dir of record" in err2, \
        err2
    assert "org--innerrec" in err2, \
        f"the refusal must name the owner's id: {err2!r}"
    assert st.get("org--outer2") is None, \
        "a refused add must not create a record"


def test_add_model_nul_byte_local_dir_400(client):
    """Security LOW-1 (themed review, round 4): a NUL byte in the
    client's local_dir used to 500 the add route (realpath ValueError
    downstream of the entry policy) — now refused at ENTRY with
    400 'local_dir is not a valid path' BEFORE any record creation
    or download. The invalid verdict fires BEFORE the containment
    verdict (the value below is outside both roots — pre-round-4 it
    would have rendered the 'must resolve' wording or crashed)."""
    r = client.post("/api/models", json={
        "source": "huggingface", "name": "org/nuladd",
        "local_dir": "/models/x\x00y"})
    assert r.status_code == 400, \
        (f"a NUL-byte local_dir must be a 400 (was a 500): "
         f"{r.status_code} {r.text[:200]}")
    assert "local_dir is not a valid path" in r.json()["error"]
    assert state_mod.store().get("org--nuladd") is None, \
        "a refused add must not create a record"


def test_add_model_overlaps_other_record_hot_artifact_409(client):
    """H2 (themed review, round 5): the add route's entry scan was
    local_dir->local_dir ONLY (find_local_dir_overlap) — a candidate
    claiming ANOTHER record's DERIVED hot artifact passed the F-1
    scan (its own containment check sees no local_dir collision) and
    would merge into the incumbent's serving dir at download time.
    The reverse-direction arm (find_artifact_overlap) now refuses the
    add with 409 'destination dir overlaps the hot artifact of
    record {owner}' BEFORE any record creation or download."""
    st = state_mod.store()
    # Incumbent: local_dir under $MODEL_ROOT -> derived artifact
    # $HOT_MODEL_ROOT/artbar2.
    b_ld = os.path.join(config.MODEL_ROOT, "artbar2")
    os.makedirs(b_ld, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--artowner2", source="huggingface", name="org/artowner2",
        repo_id="org/artowner2", status="done", local_dir=b_ld))

    # Candidate claims the incumbent's DERIVED artifact path.
    r = client.post("/api/models", json={
        "source": "huggingface", "name": "org/artclaim2",
        "local_dir": os.path.join(config.HOT_MODEL_ROOT, "artbar2")})
    assert r.status_code == 409, r.text
    err = r.json()["error"]
    assert "destination dir overlaps the hot artifact of record " \
           "org--artowner2" in err, err
    assert st.get("org--artclaim2") is None, \
        "a refused add must not create a record"


def test_add_model_invalid_git_ref_names_refused(client):
    """Security LOW-3 (themed review, round 4) + B2d (themed review,
    round 6): the entry-time git-ref-shape allowlist's arms BEYOND
    traversal ('../x' is pinned in
    test_add_model_traversal_revision_refused_400). B2d aligned
    AddModelRequest.revision's max_length with
    util.valid_git_ref_name's <=255 bound (256 -> 255), so the 256-char
    revision is now refused at the SCHEMA layer: Pydantic rejects the
    body before the route runs -> 422 through the single {"error":
    ...} envelope (the sibling note-cap pin
    test_add_model_over_length_note_is_422_envelope documents the
    envelope idiom; pre-B2d max_length=256 let this value through the
    schema to the app layer's 400 — the over-cap arm moved classes in
    round 6, this pin updated in place). Traversal/shape violations
    that PASS the schema (absolute path '/x', off-allowlist charset
    'a$b') are refused at the app layer with 400 'revision is not a
    valid git ref name' BEFORE any record creation or download.
    The pin now asserts BOTH refusal layers: 422 at the schema,
    400 at the app."""
    # The schema-layer arm: 256 chars -> 422 envelope --------------
    r = client.post("/api/models", json={
        "source": "huggingface", "name": "org/revbad",
        "revision": "a" * 256})
    assert r.status_code == 422, f"'a'*256: {r.text}"
    assert r.json() == {"error": "revision: String should have at most "
                          "255 characters"}
    assert state_mod.store().get("org--revbad") is None, \
        "a schema-refused add must not create a record"
    # The app-layer arms: shape violations that pass the schema ----
    for bad in ("/x", "a$b"):
        r = client.post("/api/models", json={
            "source": "huggingface", "name": "org/revbad",
            "revision": bad})
        assert r.status_code == 400, f"{bad!r}: {r.text}"
        assert "revision is not a valid git ref name" in \
            r.json()["error"]
        assert state_mod.store().get("org--revbad") is None, \
            f"{bad!r}: a refused add must not create a record"
