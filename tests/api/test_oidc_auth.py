"""OIDC wiring (wave 2) — app-level tests for the auth-mode matrix.

Run:  python3 -m pytest tests/api/test_oidc_auth.py -v

The UNIT-level contract of hf_ui/oidc.py (state validation, code
exchange, JWKS token verification, cookie attributes) is pinned by
tests/unit/test_oidc.py. This file pins the WIRING layer, observed
through the real app (the conftest `client` fixture):

- the mode matrix as the API sees it: open (nothing configured) /
  basic (both Basic vars) / oidc (all three HF_UI_OIDC_* vars) /
  oidc+basic (both mechanisms);
- the OIDC session contract: 401 + WWW-Authenticate: Bearer challenge
  without the cookie, 200 with a valid id_token cookie;
- the /api/auth route set via the app: status shape in each mode,
  login 302, the full-page callback round trip (cookie set ->
  authenticated request), logout + the unauthenticated state after;
- `GET /` in OIDC mode redirecting an unauthenticated browser to
  /api/auth/login (302) while serving the page for a valid session
  (and for a Basic header when both mechanisms are configured);
- the CSRF origin guard covering POST /api/auth/logout;
- the startup warning firing only when NEITHER mechanism is
  configured (subprocess-startup tests: the warning belongs to app
  lifespan startup since Arch #8 (themed review) made module import
  side-effect-free, so each branch boots the lifespan in a fresh
  process).

Everything is offline: the IdP's metadata / JWKS / token endpoints
are monkeypatched onto hf_ui.oidc.requests (same technique as
tests/unit/test_oidc.py).
"""
import base64
import json
import os
import subprocess
import sys
import time
import urllib.parse

import pytest
import requests as requests_lib

import hf_ui.oidc as oidc_mod
from hf_ui import config

ISSUER = "https://idp.example.com"
CLIENT_ID = "hf-ui-client"
CLIENT_SECRET = "s3cr3t-client-secret"
AUTH_ENDPOINT = ISSUER + "/realms/x/protocol/openid-connect/auth"
TOKEN_ENDPOINT = ISSUER + "/realms/x/protocol/openid-connect/token"
JWKS_URL = ISSUER + "/realms/x/protocol/openid-connect/certs"


# ---------------------------------------------------------------------------
# Offline IdP simulation (mirror of tests/unit/test_oidc.py)
# ---------------------------------------------------------------------------

def _gen_rsa_key():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub = key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo)
    priv = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption())
    return pub, priv


_PUB_PEM, _PRIV_PEM = _gen_rsa_key()


def _b64url(x: int, length: int) -> str:
    raw = x.to_bytes(length, byteorder="big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _jwk() -> dict:
    from cryptography.hazmat.primitives.serialization import load_pem_public_key
    key = load_pem_public_key(_PUB_PEM)
    nums = key.public_numbers()
    return {"kty": "RSA", "alg": "RS256", "use": "sig",
            "kid": "test-key-1", "n": _b64url(nums.n, 256),
            "e": _b64url(nums.e, 3)}


def _resp(code, json_body=None):
    r = requests_lib.Response()
    r.status_code = code
    if json_body is not None:
        r._content = json.dumps(json_body).encode()
        r.headers["Content-Type"] = "application/json"
    return r


def _make_token(sub="user-1", name="Alice", email="alice@example.com",
                exp_offset=3600, aud=None, iss=None) -> str:
    import jwt as pyjwt
    now = int(time.time())
    payload = {"iss": iss or ISSUER, "aud": aud or CLIENT_ID,
               "sub": sub, "name": name, "email": email,
               "iat": now - 120, "exp": now + exp_offset}
    return pyjwt.encode(payload, _PRIV_PEM.decode(), algorithm="RS256",
                        headers={"kid": "test-key-1"})


class _FakeIdP:
    """Offline stand-in for the IdP: discovery metadata + JWKS + token
    endpoint. Captures the token-exchange POST so tests can assert the
    form fields (client_secret travels server-side -> IdP only)."""

    def __init__(self):
        self.token_calls = []

    def get(self, url, **kw):
        if url == ISSUER + "/.well-known/openid-configuration":
            return _resp(200, {"issuer": ISSUER,
                               "authorization_endpoint": AUTH_ENDPOINT,
                               "token_endpoint": TOKEN_ENDPOINT,
                               "jwks_uri": JWKS_URL})
        if url == JWKS_URL:
            return _resp(200, {"keys": [_jwk()]})
        raise AssertionError(f"unexpected GET {url}")

    def post(self, url, **kw):
        assert url == TOKEN_ENDPOINT, f"unexpected POST {url}"
        self.token_calls.append(dict(kw))
        return _resp(200, {"token_type": "Bearer",
                           "id_token": _make_token(),
                           "access_token": "opaque-access-token",
                           "expires_in": 3600})


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clean_oidc_module_state():
    """oidc.py keeps a process-wide state store + the shared TTL cache
    (Arch #6: a ttlcache.TtlCache, which locks inside clear()); reset
    them before and after each test so state mints from
    one test (and metadata/JWKS cache entries) never leak into the
    next — the app-level clients share one process."""
    with oidc_mod._state_store_lock:
        oidc_mod._state_store.clear()
    oidc_mod._oidc_cache.clear()
    yield
    with oidc_mod._state_store_lock:
        oidc_mod._state_store.clear()
    oidc_mod._oidc_cache.clear()


@pytest.fixture()
def oidc_configured(monkeypatch):
    """ALL THREE HF_UI_OIDC_* vars set -> config.oidc_configured() is
    True (the "all must be set" convention). The Basic vars stay
    unset (None) unless a test configures them explicitly."""
    monkeypatch.setattr(config, "HF_UI_OIDC_ISSUER", ISSUER)
    monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_ID", CLIENT_ID)
    monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_SECRET", CLIENT_SECRET)
    monkeypatch.setattr(config, "HF_UI_OIDC_REDIRECT_URI", "")


@pytest.fixture()
def idp(monkeypatch):
    fake = _FakeIdP()
    monkeypatch.setattr(oidc_mod, "requests", fake)
    return fake


def _no_redirect_client():
    """A TestClient that does NOT follow redirects — for asserting the
    302 Location / Set-Cookie headers of the login flow (the conftest
    `client` fixture follows redirects by default)."""
    from fastapi.testclient import TestClient

    from hf_ui.server import app
    return TestClient(app, follow_redirects=False)


def _state_from_login(location_url: str) -> str:
    q = urllib.parse.parse_qs(
        urllib.parse.urlsplit(location_url).query)
    assert len(q.get("state", [])) == 1, \
        f"login redirect must carry exactly one state param: {location_url}"
    return q["state"][0]


# ---------------------------------------------------------------------------
# The mode probe (GET /api/auth/status) — shape in every configuration
# ---------------------------------------------------------------------------

class TestStatusShape:
    def test_open_mode_shape(self, client):
        # Nothing configured (the test-process default) -> open mode.
        assert config.HF_UI_OIDC_ISSUER in (None, "")
        assert config.HF_UI_USERNAME in (None, "")
        r = client.get("/api/auth/status")
        assert r.status_code == 200
        assert r.json() == {"mode": "open", "authenticated": False,
                            "user": None}

    def test_basic_mode_shape(self, client, monkeypatch):
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        r = client.get("/api/auth/status")
        assert r.status_code == 200
        assert r.json() == {"mode": "basic", "authenticated": False,
                            "user": None}

    def test_oidc_mode_anonymous_shape(self, client, oidc_configured):
        r = client.get("/api/auth/status")
        assert r.status_code == 200
        assert r.json() == {"mode": "oidc", "authenticated": False,
                            "user": None}

    def test_oidc_mode_authenticated_user_object(self, client,
                                                 oidc_configured, idp):
        client.cookies.set(oidc_mod.COOKIE_NAME, _make_token())
        body = client.get("/api/auth/status").json()
        assert body["mode"] == "oidc"
        assert body["authenticated"] is True
        assert body["user"] == {"sub": "user-1", "name": "Alice",
                                "email": "alice@example.com"}

    def test_oidc_mode_invalid_cookie_reports_unauthenticated(
            self, client, oidc_configured):
        # The user object is built exclusively from a VERIFIED
        # id_token — garbage in -> unauthenticated out, never an error.
        client.cookies.set(oidc_mod.COOKIE_NAME, "garbage-token")
        body = client.get("/api/auth/status").json()
        assert body["authenticated"] is False
        assert body["user"] is None


# ---------------------------------------------------------------------------
# The auth gate in OIDC mode (auth.auth_middleware registered on the app —
# Arch Major-1, themed project-wide review)
# ---------------------------------------------------------------------------

class TestOidcAuthGate:
    def test_models_without_cookie_401_bearer_challenge(
            self, client, oidc_configured):
        r = client.get("/api/models")
        assert r.status_code == 401
        assert r.json() == {"error": "authentication required"}
        assert r.headers.get("www-authenticate") == 'Bearer realm="hf-ui"'

    def test_models_with_valid_cookie_200(self, client, oidc_configured,
                                          idp):
        client.cookies.set(oidc_mod.COOKIE_NAME, _make_token())
        r = client.get("/api/models")
        assert r.status_code == 200
        assert "models" in r.json()

    def test_models_with_garbage_cookie_401(self, client, oidc_configured):
        client.cookies.set(oidc_mod.COOKIE_NAME, "garbage")
        assert client.get("/api/models").status_code == 401

    def test_expired_token_cookie_401(self, client, oidc_configured, idp):
        client.cookies.set(oidc_mod.COOKIE_NAME,
                           _make_token(exp_offset=-120))
        assert client.get("/api/models").status_code == 401

    def test_health_stays_exempt_in_oidc_mode(self, client, oidc_configured):
        assert client.get("/api/health").status_code == 200

    def test_basic_header_does_not_authenticate_in_pure_oidc_mode(
            self, client, oidc_configured):
        # Tests m1 (themed review): the Basic escape hatch exists
        # ONLY when the Basic vars are configured (HF_UI_USERNAME +
        # HF_UI_PASSWORD both set). In pure-OIDC mode (only the three
        # HF_UI_OIDC_* vars) a well-formed Authorization: Basic
        # header — any base64 of anything — must NOT authenticate.
        # Guards against a future unconditional-header
        # "improvement".
        creds = base64.b64encode(b"whatever:it-is").decode()
        r = client.get("/api/models",
                       headers={"Authorization": f"Basic {creds}"})
        assert r.status_code == 401
        assert r.json() == {"error": "authentication required"}

    def test_basic_escape_hatch_when_both_mechanisms_configured(
            self, client, oidc_configured, monkeypatch):
        # curl/API clients keep working alongside OIDC: with BOTH
        # mechanisms configured, a matching Basic header authenticates
        # even without the session cookie.
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        creds = base64.b64encode(b"tom:s3cret").decode()
        r = client.get("/api/models",
                       headers={"Authorization": f"Basic {creds}"})
        assert r.status_code == 200
        # ...and the cookie-less, header-less request still 401s.
        assert client.get("/api/models").status_code == 401


# ---------------------------------------------------------------------------
# GET / in OIDC mode: the unauthenticated-browser redirect
# ---------------------------------------------------------------------------

class TestIndexOidcRedirect:
    def test_unauthenticated_browser_redirects_to_login(
            self, oidc_configured, idp):
        c = _no_redirect_client()
        r = c.get("/")
        assert r.status_code == 302
        assert r.headers["location"] == "/api/auth/login"

    def test_valid_session_cookie_serves_the_page(self, oidc_configured,
                                                  idp):
        c = _no_redirect_client()
        c.cookies.set(oidc_mod.COOKIE_NAME, _make_token())
        r = c.get("/")
        assert r.status_code == 200
        assert "hf-ui" in r.text

    def test_basic_header_client_in_oidc_mode_gets_the_page(
            self, oidc_configured, idp, monkeypatch):
        # "the same verification the middleware uses": when both
        # mechanisms are configured, a Basic-authenticated request to /
        # gets the page, not the login redirect.
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        c = _no_redirect_client()
        creds = base64.b64encode(b"tom:s3cret").decode()
        r = c.get("/", headers={"Authorization": f"Basic {creds}"})
        assert r.status_code == 200

    def test_open_mode_serves_page_directly(self, client):
        # Non-OIDC regression: nothing configured -> no redirect; the
        # page is served directly (the pre-OIDC contract).
        r = client.get("/")
        assert r.status_code == 200
        assert "hf-ui" in r.text


# ---------------------------------------------------------------------------
# The login / callback / logout routes, via the app
# ---------------------------------------------------------------------------

class TestLoginCallbackFlow:
    def test_login_302s_to_idp_authorization_endpoint(self, oidc_configured,
                                                      idp):
        c = _no_redirect_client()
        r = c.get("/api/auth/login")
        assert r.status_code == 302
        url = r.headers["location"]
        assert url.startswith(AUTH_ENDPOINT + "?")
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        assert q["response_type"] == ["code"]
        assert q["client_id"] == [CLIENT_ID]
        assert q["scope"] == ["openid"]
        # HF_UI_OIDC_REDIRECT_URI is empty -> derived from the request's
        # public origin (TestClient = http://testserver).
        assert q["redirect_uri"] == ["http://testserver/api/auth/callback"]
        # state was minted + stored (secrets.token_urlsafe(32)).
        assert len(q["state"]) == 1
        assert len(q["state"][0]) >= 32

    def test_login_refused_with_envelope_when_oidc_not_configured(self,
                                                                  client):
        # The router is included unconditionally; unconfigured OIDC ->
        # a clean 400 envelope, not a crash.
        r = client.get("/api/auth/login")
        assert r.status_code == 400
        assert "error" in r.json()

    def test_full_round_trip_sets_cookie_and_authenticates(
            self, oidc_configured, idp):
        c = _no_redirect_client()
        r = c.get("/api/auth/login")
        state = _state_from_login(r.headers["location"])
        # Simulate the IdP redirecting the browser back with a
        # one-time code.
        r2 = c.get(f"/api/auth/callback?code=one-time-code-123"
                   f"&state={state}")
        assert r2.status_code == 302
        assert r2.headers["location"] == "/"
        sc = r2.headers["set-cookie"]
        assert sc.startswith(f"{oidc_mod.COOKIE_NAME}=")
        assert "httponly" in sc.lower()
        assert "samesite=lax" in sc.lower()
        assert "max-age=" in sc.lower()
        token_value = sc.split(";", 1)[0].split("=", 1)[1]
        # The cookie carries the RAW id_token; a fresh request with it
        # is authenticated end-to-end.
        c2 = _no_redirect_client()
        c2.cookies.set(oidc_mod.COOKIE_NAME, token_value)
        assert c2.get("/api/models").status_code == 200
        # The exchange went server-side to the token endpoint with the
        # client_secret + derived redirect_uri (the secret never
        # appears in any response the browser sees).
        assert len(idp.token_calls) == 1
        sent = idp.token_calls[0]["data"]
        assert sent["grant_type"] == "authorization_code"
        assert sent["code"] == "one-time-code-123"
        assert sent["client_id"] == CLIENT_ID
        assert sent["client_secret"] == CLIENT_SECRET
        assert sent["redirect_uri"] == "http://testserver/api/auth/callback"

    def test_callback_with_unknown_state_400_and_no_exchange(
            self, oidc_configured, idp):
        # The state gate fires BEFORE the code exchange: an un-minted
        # state must not trigger a token-endpoint call.
        c = _no_redirect_client()
        r = c.get("/api/auth/callback?code=abc&state=never-minted")
        assert r.status_code == 400
        assert "error" in r.json()
        assert idp.token_calls == []

    def test_callback_state_is_single_use(self, oidc_configured, idp):
        c = _no_redirect_client()
        state = _state_from_login(
            c.get("/api/auth/login").headers["location"])
        first = c.get(f"/api/auth/callback?code=code-1&state={state}")
        assert first.status_code == 302
        # The SAME state replayed -> 400 (already consumed above).
        second = c.get(f"/api/auth/callback?code=code-1&state={state}")
        assert second.status_code == 400

    def test_callback_empty_code_param_is_400_envelope_never_500(self, client):
        """Informational pin (themed review batch): a callback URL
        carrying an EMPTY `code` parameter must answer the single
        {"error": ...} envelope — never a 500-class crash. With no
        minted state the state gate fires first (400 'unknown or
        expired authorization state'); the pin is on the RESPONSE SHAPE
        (400 + envelope), so a future explicit empty-code 400 stays
        green as long as it is a 400 envelope."""
        r = client.get("/api/auth/callback?code=&state=")
        assert r.status_code == 400, r.text
        assert "error" in r.json()

    def test_configured_redirect_uri_travels_in_token_exchange(
            self, oidc_configured, idp, monkeypatch):
        """Informational pin (themed review batch): when
        HF_UI_OIDC_REDIRECT_URI is explicitly set, the token-exchange
        POST body carries the CONFIGURED value (not the
        request-derived public origin) — asserted on the monkeypatched
        requests.post call args (idp.token_calls)."""
        configured = "https://hf.example.com/api/auth/callback"
        monkeypatch.setattr(config, "HF_UI_OIDC_REDIRECT_URI", configured)
        c = _no_redirect_client()
        state = _state_from_login(
            c.get("/api/auth/login").headers["location"])
        r = c.get(f"/api/auth/callback?code=configured-uri-code"
                  f"&state={state}")
        assert r.status_code == 302, r.text
        assert len(idp.token_calls) == 1
        assert idp.token_calls[0]["data"]["redirect_uri"] == configured

    def test_logout_drops_cookie_and_unauthenticated_after(
            self, oidc_configured, idp):
        c = _no_redirect_client()
        state = _state_from_login(
            c.get("/api/auth/login").headers["location"])
        r = c.get(f"/api/auth/callback?code=code-9&state={state}")
        assert r.status_code == 302
        # httpx's cookie jar kept the session cookie from Set-Cookie ->
        # the API opens for the same client.
        assert c.get("/api/models").status_code == 200
        out = c.post("/api/auth/logout")
        assert out.status_code == 200
        assert out.json() == {"ok": True}
        sc = out.headers["set-cookie"]
        assert sc.startswith(f"{oidc_mod.COOKIE_NAME}=")
        assert "max-age=0" in sc.lower()
        # The Max-Age=0 deletion removes the cookie from the jar -> the
        # next request goes out unauthenticated again. (Server-side the
        # token itself stays valid until its exp — the documented
        # trade-off; what matters is the client-side drop.)
        assert c.get("/api/models").status_code == 401


# ---------------------------------------------------------------------------
# The CSRF origin guard covers POST /api/auth/logout
# ---------------------------------------------------------------------------

class TestLogoutCsrf:
    def test_cross_origin_logout_rejected_403(self, client, oidc_configured):
        # Registered outermost, so a cross-origin browser request
        # (Origin present + mismatched) is refused before anything else
        # — logout included.
        r = client.post("/api/auth/logout",
                        headers={"Origin": "http://evil.example",
                                 "Referer": "http://evil.example/page"})
        assert r.status_code == 403

    def test_same_origin_logout_allowed(self, client, oidc_configured):
        r = client.post("/api/auth/logout",
                        headers={"Origin": "http://testserver"})
        assert r.status_code == 200
        assert r.json() == {"ok": True}


# ---------------------------------------------------------------------------
# The startup warning's branching (subprocess boots of the app lifespan)
# ---------------------------------------------------------------------------

class TestStartupWarning:
    """The server module's startup warnings fire only when NEITHER
    mechanism is configured (no-auth), when the roots collide, or when
    the OIDC issuer is not https://.

    Arch #8 (themed review, Medium) CONTRACT MOVE, deliberately
    re-pinned here: these warnings used to run at module IMPORT; they
    now run at app LIFESPAN STARTUP (hf_ui/server.py _startup_warnings,
    called from _lifespan) because merely importing the app object must
    not mutate the host process or print "is running WITHOUT
    authentication" when nothing is running. Import purity itself is
    pinned by tests/unit/test_import_purity.py (which also pins that a
    bare import prints NONE of these warnings). Each branch is
    therefore exercised in a fresh subprocess that BOOTS the lifespan
    once (TestClient's context enter/exit runs the same _lifespan
    uvicorn drives) with a controlled environment — same emission
    owner, same content, now formatted by the lifespan's basicConfig
    exactly like production docker logs."""

    @staticmethod
    def _boot_stderr(extra_env: dict) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items()
               if k not in ("HF_UI_USERNAME", "HF_UI_PASSWORD",
                            "HF_UI_OIDC_ISSUER", "HF_UI_OIDC_CLIENT_ID",
                            "HF_UI_OIDC_CLIENT_SECRET",
                            "HF_UI_ALLOW_OPEN_BIND")}
        env.update(extra_env)
        repo_root = os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))
        return subprocess.run(
            [sys.executable, "-c",
             "from fastapi.testclient import TestClient\n"
             "import hf_ui.server as s\n"
             "with TestClient(s.app):\n"
             "    pass\n"],
            env=env, cwd=repo_root, capture_output=True, text=True,
            timeout=60)

    def test_open_mode_warns(self):
        proc = self._boot_stderr({})
        assert "WITHOUT authentication" in proc.stderr
        # The warning names BOTH mechanisms as remediation.
        assert "HF_UI_USERNAME" in proc.stderr
        assert "HF_UI_OIDC_ISSUER" in proc.stderr

    def test_basic_configured_suppresses_warning(self):
        proc = self._boot_stderr({"HF_UI_USERNAME": "tom",
                                    "HF_UI_PASSWORD": "s3cret"})
        assert "WITHOUT authentication" not in proc.stderr

    def test_oidc_configured_suppresses_warning(self):
        proc = self._boot_stderr({"HF_UI_OIDC_ISSUER": ISSUER,
                                    "HF_UI_OIDC_CLIENT_ID": CLIENT_ID,
                                    "HF_UI_OIDC_CLIENT_SECRET":
                                        CLIENT_SECRET})
        assert "WITHOUT authentication" not in proc.stderr

    def test_half_configured_oidc_still_warns(self):
        """The 'all must be set' convention (config.oidc_configured())
        means exactly TWO of the three HF_UI_OIDC_* vars is
        half-configured = UNAUTHENTICATED — the same convention as
        Basic's both-vars rule — so the startup warning must STILL
        fire (subprocess-startup pin, same technique as the siblings).
        Themed review (test-gap pin)."""
        proc = self._boot_stderr({"HF_UI_OIDC_ISSUER": ISSUER,
                                    "HF_UI_OIDC_CLIENT_ID": CLIENT_ID})
        assert "WITHOUT authentication" in proc.stderr

    def test_non_https_oidc_issuer_warns_at_startup(self):
        """Security L3 (themed review): a non-https:// OIDC issuer
        makes the issuer metadata/JWKS fetches — the OIDC trust
        anchor — MITM-able over plaintext, so startup names that
        risk (subprocess-startup pin, same technique as the siblings).
        The mechanism IS configured -> the no-auth warning stays
        suppressed; the issuer warning fires instead."""
        proc = self._boot_stderr({
            "HF_UI_OIDC_ISSUER": "http://idp.example.com",
            "HF_UI_OIDC_CLIENT_ID": CLIENT_ID,
            "HF_UI_OIDC_CLIENT_SECRET": CLIENT_SECRET})
        assert "WITHOUT authentication" not in proc.stderr
        assert "not https://" in proc.stderr
        assert "trust anchor" in proc.stderr

    def test_roots_conflict_warns_at_startup(self, tmp_path):
        """Arch Major-1 (themed review round 3): MODEL_ROOT ==
        HOT_MODEL_ROOT (a misconfigured env) used to let the gate's
        reserved-ancestor check refuse EVERY local_dir assignment —
        every user dir now 'contains' the reserved cold/hot HF home.
        Startup now names the contradiction (config.roots_conflict():
        the two roots' realpaths are equal). Renamed from
        *_warns_at_import by Arch #8 (themed review): the emission
        moment moved from module import to lifespan startup; content,
        owner and the once-per-boot guarantee are unchanged
        (subprocess-startup pin, same technique as the siblings).
        tmp_path (round-5 hygiene) keeps the fixture dir inside
        pytest's cleanup — the pre-round-5 tempfile.mkdtemp dir
        leaked."""
        proc = self._boot_stderr({"MODEL_ROOT": str(tmp_path),
                                  "HOT_MODEL_ROOT": str(tmp_path)})
        assert "roots conflict" in proc.stderr

    def test_distinct_roots_no_conflict_warning(self, tmp_path):
        """Arch Major-1 (themed review round 3) control: two DISTINCT
        root directories are the normal layout — the 'roots conflict'
        startup warning must NOT fire (subprocess-startup pin, same
        technique as the siblings). tmp_path (round-5 hygiene) keeps
        the fixture dirs inside pytest's cleanup — the pre-round-5
        tempfile.mkdtemp dirs leaked."""
        a = tmp_path / "root-a"
        b = tmp_path / "root-b"
        a.mkdir()
        b.mkdir()
        proc = self._boot_stderr({"MODEL_ROOT": str(a),
                                  "HOT_MODEL_ROOT": str(b)})
        assert "roots conflict" not in proc.stderr
