"""Security gate tests — the C1/H1 review findings and their fixes.

Run:  python3 -m pytest tests/api/test_security.py -v
"""
import base64
import os
import shutil
import time

import pytest

# Arch Major-3 + Ponytail D1 (themed project-wide review): the runner
# is lifespan-scoped — read it at CALL time via server_mod.runner (the
# import-time slot is None).
import hf_ui.server as server_mod
from hf_ui import config
from hf_ui.sources.civitai import CivitaiSource
from hf_ui.sources.huggingface import HuggingFaceSource


@pytest.fixture(autouse=True)
def _offline_source_boundaries(monkeypatch):
    """Tests #4 (themed review): the GENUINE FINDING this file exposed.

    Every guard test here seeds a record via a VALID POST /api/models
    (the CSRF/Origin guards must see the route actually answer), the
    pass-the-guard tests also POST /hot, and the civitai import test
    imports a pre-existing model dir. None of them faked the source
    boundary, so the queued jobs ran the REAL download paths: worker
    threads doing live DNS to huggingface.co:443 (HF start_download /
    make_hot) and civitai.com:443 (the import route's best-effort
    metadata fetch). The suite stayed green ONLY because dev machines
    are offline — the egress failed, the app's own best-effort
    handlers swallowed it, and no assertion ever looked at those
    records. The Tests #4 socket guard (tests/conftest.py) made that
    silent pass loud; this is the loud finding's fix.

    The fake is the one every other API test already uses (idiom:
    tests/api/test_redownload.py; boom-fake idiom:
    tests/unit/test_import_one.py). No existing assertion here is
    weakened: no test in this file reads the seeded records' settled
    status, and boom_fetch_model reproduces EXACTLY the documented
    best-effort fallback the import test settles on (previously the
    offline DNS failure, now an explicit faked raise)."""

    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"
        record["message"] = ""

    def fake_make_hot(_self, record, on_progress=None):
        record["hot"] = True
        record["status"] = "done"
        record["message"] = ""

    def boom_fetch_model(_self, model_id, **kwargs):
        raise RuntimeError("offline by design (Tests #4): civitai "
                           "metadata fetch faked — import settles on "
                           "the documented fallback")

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)
    monkeypatch.setattr(HuggingFaceSource, "make_hot", fake_make_hot)
    monkeypatch.setattr(CivitaiSource, "fetch_model", boom_fetch_model)


# ---------------------------------------------------------------- C1: civitai import/delete wipe
class TestCivitaiImportWipe:
    def test_dotdot_rejected(self, client):
        r = client.post("/api/discovered/import",
                        json={"source": "civitai.com", "model_dir": ".."})
        assert r.status_code == 400
        # The poison must not be tracked either:
        assert "civitai-unknown-.." not in str(client.get("/api/models").json())

    def test_slash_escape_rejected(self, client):
        r = client.post("/api/discovered/import",
                        json={"source": "civitai.com", "model_dir": "../../etc"})
        assert r.status_code == 400

    def test_dot_rejected(self, client):
        r = client.post("/api/discovered/import",
                        json={"source": "civitai.com", "model_dir": "."})
        assert r.status_code == 400

    def test_missing_dir_rejected(self, client):
        r = client.post("/api/discovered/import",
                        json={"source": "civitai.com", "model_dir": "42-ghost-model"})
        assert r.status_code == 400

    def test_valid_import_then_delete_only_touches_that_dir(self, client):
        d = os.path.join(config.CIVITAI_DIR_COLD, "77-gate-test")
        os.makedirs(d)
        with open(os.path.join(d, "weights.safetensors"), "wb") as f:
            f.write(b"fake-bytes")
        sentinel = os.path.join(config.MODEL_ROOT, "sentinel.txt")
        with open(sentinel, "w") as f:
            f.write("must survive")

        r = client.post("/api/discovered/import",
                        json={"source": "civitai.com", "model_dir": "77-gate-test"})
        assert r.status_code == 200, r.text
        rec = r.json()
        assert rec["civitai_dir"] == "77-gate-test"

        r = client.delete(f"/api/models/{rec['id']}")
        assert r.status_code == 202

        for _ in range(50):
            if not os.path.isdir(d):
                break
            time.sleep(0.1)
        assert not os.path.isdir(d), "model dir should be removed"
        assert os.path.isfile(sentinel), "MODEL_ROOT content outside the model must survive"
        assert os.path.isdir(config.MODEL_ROOT)


# ---------------------------------------------------------------- H1: local_dir arbitrary write
class TestLocalDirValidation:
    def test_outside_roots_rejected(self, client):
        r = client.post("/api/models", json={
            "source": "huggingface", "name": "org/repo", "local_dir": "/tmp/evil-write"})
        assert r.status_code == 400

    def test_parent_escape_rejected(self, client):
        r = client.post("/api/models", json={
            "source": "huggingface", "name": "org/repo",
            "local_dir": os.path.join(config.MODEL_ROOT, "..", "escaped")})
        assert r.status_code == 400

    def test_inside_model_root_accepted_by_validator(self):
        from hf_ui.sources.base import is_safe_model_path
        assert is_safe_model_path(os.path.join(config.MODEL_ROOT, "sub", "dir"))
        assert is_safe_model_path(os.path.join(config.HOT_MODEL_ROOT, "x"))
        assert not is_safe_model_path("/tmp/anything")
        assert not is_safe_model_path(config.MODEL_ROOT + "-evil")  # prefix trick


# ---------------------------------------------------------------- H2: auth middleware
class TestAuth:
    def test_open_when_unconfigured(self, client):
        assert config.HF_UI_USERNAME in (None, "")
        assert client.get("/api/models").status_code == 200

    def test_401_without_credentials(self, client, monkeypatch):
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        assert client.get("/api/models").status_code == 401
        assert client.post("/api/models", json={"source": "huggingface",
                                               "name": "org/repo"}).status_code == 401

    def test_200_with_credentials(self, client, monkeypatch):
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        creds = base64.b64encode(b"tom:s3cret").decode()
        r = client.get("/api/models", headers={"Authorization": f"Basic {creds}"})
        assert r.status_code == 200
        bad = base64.b64encode(b"tom:wrong").decode()
        r = client.get("/api/models", headers={"Authorization": f"Basic {bad}"})
        assert r.status_code == 401

    def test_malformed_auth_header_is_401_never_500(self, client, monkeypatch):
        """P2-4 pin: any malformed Authorization value must yield a
        clean 401 — never a 500 from a decode exception. (Non-ASCII
        header bytes are exercised by the middleware's try/except per
        Security L-3; httpx itself refuses to send them, so they are
        not enumerable through TestClient.)"""
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        for header in ("Basic ", "Basic !!!not-base64!!!", "Bearer abc123",
                       ""):
            r = client.get("/api/models",
                           headers={"Authorization": header})
            assert r.status_code == 401, f"{header!r} -> {r.status_code}"


# ---------------------------------------------------------------- H5: delete while busy
class TestBusyGuard:
    def test_delete_refused_while_downloading(self, client):
        from hf_ui import state as state_mod

        st = state_mod.store()
        rec = state_mod.new_record(id="org--busy-repo", source="huggingface",
                                   name="org/busy-repo", repo_id="org/busy-repo",
                                   status="downloading")
        st.upsert(rec)
        r = client.delete("/api/models/org--busy-repo")
        assert r.status_code == 409
        # record still present
        assert client.get("/api/models/org--busy-repo").status_code == 200


# ---------------------------------------------------------------- F-6: check-all is background

def test_check_all_returns_202_queued(client, monkeypatch):
    """Tests M6: the check-all job itself is a NO-OP here — the old version
    submitted the real job to the global runner, which could keep running
    (and hit the network) during later tests."""

    calls = []
    monkeypatch.setattr(server_mod, "job_check_all",
                        lambda force=False: calls.append(force))
    r = client.post("/api/models/check-updates", json={"force": True})
    assert r.status_code == 202
    assert r.json().get("queued") is True
    # Drain the (no-op) job so nothing leaks onto the global runner.
    deadline = time.time() + 5
    while ("check-all" in server_mod.runner.running_keys()
           and time.time() < deadline):
        time.sleep(0.05)
    assert "check-all" not in server_mod.runner.running_keys()


# ---------------------------------------------------------------- symlink escape (Tests B4)

def test_import_discovered_rejects_symlink_escape(client, tmp_path):
    """A model_dir that is a symlink pointing outside the civitai root must
    be refused — string checks cannot catch this; the realpath containment
    guard is the only defense, and model_dir feeds rmtree later."""

    outside = str(tmp_path / "outside")
    os.makedirs(outside)
    link = os.path.join(config.CIVITAI_DIR_COLD, "999-evil-link")
    os.makedirs(config.CIVITAI_DIR_COLD, exist_ok=True)
    try:
        os.symlink(outside, link)
        r = client.post("/api/discovered/import",
                        json={"source": "civitai.com", "model_dir": "999-evil-link"})
        assert r.status_code == 400
        assert "escapes" in r.json()["error"]
    finally:
        os.unlink(link)
        shutil.rmtree(outside, ignore_errors=True)


# ---------------------------------------------------------------- candidates 409 (Tests M3)

def test_add_model_ambiguous_search_returns_candidates_409(client, monkeypatch):
    """409 {"candidates": [...]} is the contract driving the UI
    disambiguation modal. (respx can't intercept requests; the source's
    shared session .get() is patched instead.)"""
    import hf_ui.sources.civitai as civ

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"items": [
                {"id": 11, "name": "Ambig Model A", "type": "Checkpoint",
                 "modelVersions": [1]},
                {"id": 22, "name": "Ambig Model B", "type": "Checkpoint",
                 "modelVersions": [1]},
            ]}

    monkeypatch.setattr(civ.session, "get", lambda *a, **k: _Resp())
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "ambig model"})
    assert r.status_code == 409
    assert {c["id"] for c in r.json()["candidates"]} == {11, 22}


# ---------------------------------------------------------------- auth edge (Tests m6)

def test_username_without_password_stays_open(client, monkeypatch):
    """Pin the documented open-by-default policy: auth engages only when
    BOTH HF_UI_USERNAME and HF_UI_PASSWORD are set."""
    monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
    monkeypatch.setattr(config, "HF_UI_PASSWORD", "")
    assert client.get("/api/models").status_code == 200


# ---------------------------------------------------------------- Civitai path guard (unit)
def test_is_safe_civitai_dir():
    from hf_ui.sources.civitai import _is_safe_civitai_dir

    base = config.CIVITAI_DIR_COLD
    assert _is_safe_civitai_dir(os.path.join(base, "123-foo"))
    assert not _is_safe_civitai_dir(base)          # the root itself is never a model dir
    assert not _is_safe_civitai_dir(os.path.join(base, "."))  # "." == root
    assert not _is_safe_civitai_dir(os.path.join(base, "..", "secret"))
    assert not _is_safe_civitai_dir("/etc")
    assert not _is_safe_civitai_dir(os.path.join(config.MODEL_ROOT, "not-civitai"))


# ---------------------------------------------------------------- R8-SecF1: CSRF origin guard
def _seed_record(client):
    r = client.post("/api/models",
                    json={"name": "org/csrf", "source": "huggingface"})
    assert r.status_code == 202, r.text
    return r.json()["id"]


def _wait_runner_settled(rid, timeout=10):
    """P1 (themed project-wide review): the worker thread does
    post-status work (_persist_job_success / size persistence) after
    the status wait returns — wait for the runner to settle so no
    thread outlives the test and touches state after fixture teardown.

    A Future completes exactly when the job-wrapper function has fully
    returned (hf_ui/jobs.py), so `rid not in runner.running_keys()` is
    the "worker settled" condition (same idiom as
    tests/e2e/test_e2e_offline.py::_wait_runner_settled). Both jobs
    these guard tests queue — the seed POST's download and, on the
    pass-the-guard tests, the make-hot — run under key=rid, so one
    key wait covers both."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if rid not in server_mod.runner.running_keys():
            return
        time.sleep(0.02)
    raise AssertionError(f"{rid}: runner still holds an in-flight job "
                         f"({server_mod.runner.running_keys()})")


def test_cross_origin_origin_rejected_on_mutation_route(client):
    """R8-SecF1: body-less POSTs to /hot are CORS-'simple' — a malicious
    page fires them cross-origin with NO preflight (empirically
    demonstrated in the round-8 security re-review). The guard rejects
    any mutating /api/ request whose Origin does not match the Host
    header BEFORE the route runs."""
    rid = _seed_record(client)
    r = client.post(f"/api/models/{rid}/hot",
                    headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert "cross-origin" in r.json()["error"]
    # P1 (themed project-wide review): settle the seed POST's download
    # job before the test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


def test_null_origin_rejected_on_mutation_route(client):
    """Origin: 'null' (sandboxed iframes, file:// pages) fails closed."""
    rid = _seed_record(client)
    r = client.post(f"/api/models/{rid}/hot", headers={"Origin": "null"})
    assert r.status_code == 403
    # P1 (themed project-wide review): settle the seed POST's download
    # job before the test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


def test_same_host_wrong_port_rejected(client):
    rid = _seed_record(client)
    # TestClient serves on implicit port 80 (host 'testserver') — an
    # explicit foreign port on the same hostname is still cross-origin.
    r = client.post(f"/api/models/{rid}/hot",
                    headers={"Origin": "http://testserver:9999"})
    assert r.status_code == 403
    # P1 (themed project-wide review): settle the seed POST's download
    # job before the test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


def test_same_origin_origin_passes_guard(client):
    """The bundled UI is same-origin: its POSTs carry an Origin matching
    the Host header and must NOT be refused by the guard (a route-level
    response — 202 queued or 409 busy — proves the request reached the
    route)."""
    rid = _seed_record(client)
    r = client.post(f"/api/models/{rid}/hot",
                    headers={"Origin": "http://testserver"})
    assert r.status_code != 403, r.text
    # P1 (themed project-wide review): the request reached the route,
    # so settle both queued jobs (seed download + make-hot) before the
    # test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


def test_no_origin_passes_guard(client):
    """Non-browser API clients (curl) send no Origin at all — they are
    not browser cross-origin requests and must pass."""
    rid = _seed_record(client)
    r = client.post(f"/api/models/{rid}/hot")
    assert r.status_code != 403, r.text
    # P1 (themed project-wide review): the request reached the route,
    # so settle both queued jobs (seed download + make-hot) before the
    # test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


def test_cross_origin_get_not_rejected(client):
    """GETs are not mutating — the guard only covers POST/PUT/DELETE
    under /api/ (read endpoints stay reachable cross-origin, as
    before)."""
    r = client.get("/api/models", headers={"Origin": "https://evil.example"})
    assert r.status_code == 200


def test_cross_origin_delete_rejected(client):
    """DELETE is not CORS-'simple' (browsers preflight it), but the
    guard covers it too, defense in depth."""
    rid = _seed_record(client)
    r = client.delete(f"/api/models/{rid}",
                      headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    # P1 (themed project-wide review): settle the seed POST's download
    # job before the test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


def test_cross_origin_put_rejected(client):
    """Themed review (test-gap pin): the guard covers PUT as well —
    PUT /api/models/{id}/note carries a JSON body (a JSON-body PUT is
    never CORS-'simple'), so the pin mirrors the cross-origin POST ->
    403 test on the note route instead of a body-less route."""
    rid = _seed_record(client)
    r = client.put(f"/api/models/{rid}/note",
                   json={"note": "cross-origin"},
                   headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert "cross-origin" in r.json()["error"]
    # P1 (themed project-wide review): settle the seed POST's download
    # job before the test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


# ----------------------------------- R11-SecL1: malformed-origin fail-closed
def test_schemeless_origin_rejected_on_mutation_route(client):
    """R11-SecL1: Origin: '//testserver' (schemeless) urlsplit's to
    scheme='' — the pre-fix code normalized its implicit port to 80
    and compared host-only, so it matched the TestClient host ('host
    'testserver') and the request would have REACHED the route. The
    hardened guard rejects it: 403 with the same envelope, before the
    route runs (no record needed — the guard fires first)."""
    r = client.post("/api/models/anything/hot",
                    headers={"Origin": "//testserver"})
    assert r.status_code == 403, r.text
    assert r.json() == {"error": "cross-origin mutating request rejected"}


def test_explicit_port_zero_origin_rejected_on_mutation_route(client):
    """R11-SecL1: Origin: 'http://testserver:0' — urlsplit().port is 0
    (NOT None), and `o.port or 80` used to normalize it to the implicit
    default, letting the origin pass the port-mismatch check as a
    host-only match. Port 0 is never a service port -> fail closed to
    the same 403."""
    r = client.post("/api/models/anything/hot",
                    headers={"Origin": "http://testserver:0"})
    assert r.status_code == 403, r.text
    assert r.json() == {"error": "cross-origin mutating request rejected"}


def test_r11_same_origin_control_still_passes_hardened_guard(client):
    """R11-SecL1 control: a NORMAL same-origin Origin (scheme + implicit
    port, host 'testserver') must NOT be over-rejected by the hardened
    guard — the request reaches the route and gets its route-level
    404 'model not found' (the record does not exist)."""
    r = client.post("/api/models/anything/hot",
                    headers={"Origin": "http://testserver"})
    assert r.status_code != 403, r.text
    assert r.status_code == 404, r.text
    assert r.json()["error"] == "model not found"


# ------------- proxy-aware origin check (reverse-proxy deployments) -------
# Behind a TLS-terminating proxy (Caddy/nginx/Authelia) the browser's
# Origin is the PUBLIC origin (https://site.tld:443) while the app sees
# the internal hop (Host: 127.0.0.1:8080); Caddy sets X-Forwarded-Host/-
# Proto automatically. The guard compares Origin against the forwarded
# public endpoint when those headers are present.
def test_origin_matches_x_forwarded_host_passes_guard(client):
    """The user-facing case: Origin = public https origin, X-Forwarded-
    Host/Proto say the app is served from exactly there -> NOT 403
    (route-level 202/409 proves the request reached the route)."""
    rid = _seed_record(client)
    r = client.post(f"/api/models/{rid}/hot",
                    headers={"Origin": "https://hf-ui.example.com",
                             "X-Forwarded-Host": "hf-ui.example.com",
                             "X-Forwarded-Proto": "https"})
    assert r.status_code != 403, r.text
    # P1 (themed project-wide review): the request reached the route,
    # so settle both queued jobs (seed download + make-hot) before the
    # test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


def test_origin_mismatching_x_forwarded_host_rejected(client):
    """The proxy path must not loosen the guard: a browser Origin that
    does not match the public endpoint the proxy reports is still
    cross-origin -> 403 before the route runs."""
    r = client.post("/api/models/anything/hot",
                    headers={"Origin": "https://evil.example",
                             "X-Forwarded-Host": "hf-ui.example.com",
                             "X-Forwarded-Proto": "https"})
    assert r.status_code == 403
    assert "cross-origin" in r.json()["error"]


def test_x_forwarded_host_with_explicit_port(client):
    """X-Forwarded-Host may carry an explicit public port; Origin's
    explicit port must match it."""
    rid = _seed_record(client)
    r = client.post(f"/api/models/{rid}/hot",
                    headers={"Origin": "https://hf-ui.example.com:8443",
                             "X-Forwarded-Host": "hf-ui.example.com:8443",
                             "X-Forwarded-Proto": "https"})
    assert r.status_code != 403, r.text
    # P1 (themed project-wide review): the request reached the route,
    # so settle both queued jobs (seed download + make-hot) before the
    # test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


def test_x_forwarded_host_port_mismatch_rejected(client):
    """Origin says 443 but the proxy reports the app is served from
    :8443 -> the Origin is not where the app is served from -> 403."""
    r = client.post("/api/models/anything/hot",
                    headers={"Origin": "https://hf-ui.example.com",
                             "X-Forwarded-Host": "hf-ui.example.com:8443",
                             "X-Forwarded-Proto": "https"})
    assert r.status_code == 403


def test_x_forwarded_host_without_proto_defaults_to_http(client):
    """X-Forwarded-Proto absent (plain-HTTP proxy): implicit port 80
    applies on the public side - http:// Origin passes, https:// does
    not (443 != 80)."""
    rid = _seed_record(client)
    r = client.post(f"/api/models/{rid}/hot",
                    headers={"Origin": "http://hf-ui.example.com",
                             "X-Forwarded-Host": "hf-ui.example.com"})
    assert r.status_code != 403, r.text
    r2 = client.post(f"/api/models/{rid}/hot",
                     headers={"Origin": "https://hf-ui.example.com",
                              "X-Forwarded-Host": "hf-ui.example.com"})
    assert r2.status_code == 403, r2.text
    # P1 (themed project-wide review): the first request reached the
    # route, so settle both queued jobs (seed download + make-hot)
    # before the test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


def test_comma_separated_x_forwarded_host_uses_rightmost(client):
    """An append-style proxy chain yields 'client-value,proxy-value';
    the rightmost entry is the one set by the proxy closest to us and
    is the trusted one (an attacker-injected leftmost entry must not
    win)."""
    rid = _seed_record(client)
    r = client.post(f"/api/models/{rid}/hot",
                    headers={"Origin": "https://hf-ui.example.com",
                             "X-Forwarded-Host":
                             "evil.example,hf-ui.example.com",
                             "X-Forwarded-Proto": "https"})
    assert r.status_code != 403, r.text
    # P1 (themed project-wide review): the request reached the route,
    # so settle both queued jobs (seed download + make-hot) before the
    # test ends — see _wait_runner_settled.
    _wait_runner_settled(rid)


def test_garbage_x_forwarded_host_fails_closed(client):
    """X-Forwarded-Host that parses to no host (','-only list) cannot
    match any Origin -> fail closed to the same 403 even when the
    Origin is otherwise same-origin."""
    r = client.post("/api/models/anything/hot",
                    headers={"Origin": "http://testserver",
                             "X-Forwarded-Host": ","})
    assert r.status_code == 403, r.text
    assert r.json() == {"error": "cross-origin mutating request rejected"}


# --------------------- R11-TestsM1-sec: auth '401 never 500' except-branch
def test_auth_middleware_exception_path_yields_401_never_500(monkeypatch):
    """R11-TestsM1-sec: pin the auth gate's `except Exception ->
    ok=False` branch (the '401 never 500' guarantee) DIRECTLY. With
    Basic-auth configured, the try-block computes the expected digest
    (base64 of 'user:password'); a lone surrogate in HF_UI_USERNAME
    makes `.encode()` raise UnicodeEncodeError inside the try -> ok
    stays False -> 401, and call_next is never invoked. No header-
    driven test can reach this branch (httpx refuses to send
    non-ASCII Authorization values), so the middleware is called
    directly with a hand-built ASGI scope.

    Arch Major-1 (themed project-wide review): the gate's single
    owner is now hf_ui/auth.py (server._auth_middleware was deleted
    when the OIDC core was wired in, and the gate moved out of
    oidc.py into auth.py), so this test now calls auth.auth_middleware
    with the OIDC vars explicitly cleared — the Basic-mode path is
    the one under test."""
    import asyncio
    import json

    from starlette.requests import Request
    from starlette.responses import JSONResponse, PlainTextResponse

    import hf_ui.auth as auth_mod

    monkeypatch.setattr(config, "HF_UI_USERNAME", "bad\ud800name")
    monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
    monkeypatch.setattr(config, "HF_UI_OIDC_ISSUER", "")
    monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_ID", "")
    monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_SECRET", "")

    called = []

    async def call_next(request):
        called.append(request)
        return PlainTextResponse("the app must never be reached")

    scope = {
        "type": "http",
        "method": "GET",
        "scheme": "http",
        "server": ("testserver", 80),
        "path": "/api/models",   # NOT /api/health — must go through auth
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
    }
    request = Request(scope)
    resp = asyncio.run(auth_mod.auth_middleware(request, call_next))

    assert isinstance(resp, JSONResponse)
    assert resp.status_code == 401, \
        f"the except-branch must yield 401, got {resp.status_code}"
    assert json.loads(resp.body) == {"error": "authentication required"}
    assert resp.headers.get("www-authenticate") == 'Basic realm="hf-ui"'
    assert called == [], \
        "call_next must NOT be invoked when digest computation throws"
