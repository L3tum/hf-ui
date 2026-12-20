"""Offline unit tests for hf_ui/oidc.py (wave-1 OIDC core).

Arch Major-1 (themed project-wide review) split the former dual-role
module: the app-wide AUTH GATE (auth_middleware / is_authenticated /
_is_exempt / _basic_header_ok) now lives in hf_ui/auth.py — the
gate-behavior tests (middleware accept/reject arms + gate backstop,
the gate-issued `GET /` -> 302 pins) STAY in this file because the
gate contract is part of the OIDC deployment story; they import the
gate from hf_ui.auth. The OIDC-flow tests exercise hf_ui.oidc.

No real network: requests.get/requests.post are monkeypatched (at the
requests-module level — the same object hf_ui.oidc imports) wherever the
module would reach an IdP: metadata discovery, JWKS fetch, and the
authorization-code exchange. Real RS256/ES256 id_tokens are built with
PyJWT over throwaway cryptography keypairs, so the verification tests
exercise genuine signature math, not stubs.
"""
import base64
import re
import time
from urllib.parse import parse_qsl, urlsplit

import jwt
import pytest
import requests
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

import hf_ui.auth as auth
import hf_ui.oidc as oidc
from hf_ui import config
from hf_ui.oidc import (
    COOKIE_NAME,
    OIDCError,
    fetch_jwks,
    load_oidc_metadata,
    verify_id_token,
)

ISSUER = "https://idp.example.com"
AUTH_ENDPOINT = ISSUER + "/realms/hf/protocol/openid-connect/auth"
TOKEN_ENDPOINT = ISSUER + "/realms/hf/protocol/openid-connect/token"
JWKS_URI = ISSUER + "/realms/hf/protocol/openid-connect/certs"
CLIENT_ID = "hf-ui"
CLIENT_SECRET = "super-secret-oidc-client-secret"


# ---------------------------------------------------------------------------
# Keypairs + JWKS doc (module scope: keygen is the only slow step)
# ---------------------------------------------------------------------------

def _b64url(n: int, length: int | None = None) -> str:
    if length is None:
        length = (n.bit_length() + 7) // 8
    raw = n.to_bytes(length, "big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


@pytest.fixture(scope="module")
def rsa_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="module")
def other_rsa_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="module")
def ec_key():
    return ec.generate_private_key(ec.SECP256R1())


@pytest.fixture(scope="module")
def jwks_doc(rsa_key, ec_key):
    pub = rsa_key.public_key().public_numbers()
    ecpub = ec_key.public_key().public_numbers()
    return {"keys": [
        {"kty": "RSA", "kid": "test-rsa-key", "alg": "RS256", "use": "sig",
         "n": _b64url(pub.n), "e": _b64url(pub.e)},
        {"kty": "EC", "kid": "test-ec-key", "alg": "ES256", "use": "sig",
         "crv": "P-256", "x": _b64url(ecpub.x, 32), "y": _b64url(ecpub.y, 32)},
    ]}


def _metadata_doc():
    return {"issuer": ISSUER,
            "authorization_endpoint": AUTH_ENDPOINT,
            "token_endpoint": TOKEN_ENDPOINT,
            "jwks_uri": JWKS_URI}


class _FakeResp:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._data


def _make_token(key, *, sub="user-1", name="Test User",
                email="test@example.com", audience=CLIENT_ID,
                issuer=ISSUER, exp_offset=3600, kid="test-rsa-key",
                algorithm="RS256"):
    now = int(time.time())
    return jwt.encode(
        {"sub": sub, "name": name, "email": email, "aud": audience,
         "iss": issuer, "iat": now, "exp": now + exp_offset},
        key, algorithm=algorithm, headers={"kid": kid})


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def net(monkeypatch, rsa_key, jwks_doc):
    """Patches requests.get/post (the same module object hf_ui.oidc
    uses) and records every call so tests can assert on HTTP traffic."""
    calls = {"get": [], "post": []}

    def fake_get(url, **kwargs):
        calls["get"].append(url)
        if url == ISSUER + "/.well-known/openid-configuration":
            return _FakeResp(_metadata_doc())
        if url == JWKS_URI:
            return _FakeResp(jwks_doc)
        raise AssertionError(f"unexpected GET {url}")

    def fake_post(url, **kwargs):
        calls["post"].append((url, kwargs.get("data")))
        if url == TOKEN_ENDPOINT:
            return _FakeResp({"access_token": "AT", "token_type": "Bearer",
                              "id_token": _make_token(rsa_key)})
        raise AssertionError(f"unexpected POST {url}")

    monkeypatch.setattr(oidc.requests, "get", fake_get)
    monkeypatch.setattr(oidc.requests, "post", fake_post)
    return calls


@pytest.fixture(autouse=True)
def _clean_oidc_state():
    """hf_ui.oidc's module-level caches/state store are process-global —
    clear them before every test so no minted state, aged cache entry,
    or cached public key leaks across tests (same reasoning as
    conftest's _clean_ttl_cache).

    Arch #6 (themed review): the metadata/JWKS + public-key caches are
    ttlcache.TtlCache instances, which take their own lock inside
    clear() — there is no oidc-level cache lock left to hold here (the
    single-use auth-code state store is still a dict + lock)."""
    oidc._oidc_cache.clear()
    with oidc._state_store_lock:
        oidc._state_store.clear()
    oidc._public_key_cache.clear()
    yield


def _age_oidc_cache(seconds: float, monkeypatch) -> None:
    """Age hf_ui.oidc's metadata/JWKS cache by `seconds` through the
    cache's own clock seam (Arch #6, themed review).

    These tests used to monkeypatch the `time` global of the oidc
    module, which only worked because the hand-rolled cache resolved
    time.time through it; the cache now owns an injectable clock. (The
    single-use auth-code state store is still a dict + lock reading
    time.time, so the state-store TTL tests keep the old patch — they
    are not testing the cache.)"""
    real = time.time
    monkeypatch.setattr(oidc._oidc_cache, "clock",
                        lambda: real() + seconds)


def _set_oidc_env(monkeypatch, *, issuer=ISSUER, client_id=CLIENT_ID,
                  client_secret=CLIENT_SECRET, redirect_uri=""):
    monkeypatch.setattr(config, "HF_UI_OIDC_ISSUER", issuer)
    monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_ID", client_id)
    monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_SECRET", client_secret)
    monkeypatch.setattr(config, "HF_UI_OIDC_REDIRECT_URI", redirect_uri)


def _clear_oidc_env(monkeypatch):
    _set_oidc_env(monkeypatch, issuer="", client_id="", client_secret="",
                  redirect_uri="")


def _router_client():
    app = FastAPI()
    app.include_router(oidc.router)
    # follow_redirects=False: the login/callback tests assert on the raw
    # 302 + Location/Set-Cookie headers; the httpx TestClient default
    # (follow_redirects=True) would chase the 302 and hide them.
    return TestClient(app, follow_redirects=False)


def _build_auth_app():
    """Throwaway app whose ONLY middleware is hf_ui.auth.auth_middleware
    (registered exactly the way server.py registers it) +
    a dummy protected route + the health route."""
    app = FastAPI()

    @app.middleware("http")
    async def _auth(request, call_next):
        return await auth.auth_middleware(request, call_next)

    @app.get("/dummy")
    def dummy():
        return {"ok": True}

    @app.get("/api/health")
    def health():
        return {"ok": True}

    return app

# ---------------------------------------------------------------------------
# config.oidc_configured() matrix
# ---------------------------------------------------------------------------

class TestConfigMatrix:
    def test_none_set(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        assert config.oidc_configured() is False

    def test_only_issuer(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_OIDC_ISSUER", ISSUER)
        assert config.oidc_configured() is False

    def test_only_client_id(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_ID", CLIENT_ID)
        assert config.oidc_configured() is False

    def test_only_client_secret(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_SECRET", CLIENT_SECRET)
        assert config.oidc_configured() is False

    def test_issuer_plus_client_id(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_OIDC_ISSUER", ISSUER)
        monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_ID", CLIENT_ID)
        assert config.oidc_configured() is False

    def test_issuer_plus_client_secret(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_OIDC_ISSUER", ISSUER)
        monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_SECRET", CLIENT_SECRET)
        assert config.oidc_configured() is False

    def test_client_id_plus_client_secret(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_ID", CLIENT_ID)
        monkeypatch.setattr(config, "HF_UI_OIDC_CLIENT_SECRET", CLIENT_SECRET)
        assert config.oidc_configured() is False

    def test_all_three(self, monkeypatch):
        _set_oidc_env(monkeypatch)
        assert config.oidc_configured() is True


# ---------------------------------------------------------------------------
# Metadata discovery + JWKS fetch (TTL caches + error paths)
# ---------------------------------------------------------------------------

class TestMetadataJwks:
    def test_metadata_success(self, net):
        doc = load_oidc_metadata(ISSUER)
        assert doc["token_endpoint"] == TOKEN_ENDPOINT
        assert net["get"] == [ISSUER + "/.well-known/openid-configuration"]

    def test_metadata_trailing_slash_issuer(self, net):
        doc = load_oidc_metadata(ISSUER + "/")
        assert doc["issuer"] == ISSUER
        assert net["get"] == [ISSUER + "/.well-known/openid-configuration"]

    def test_metadata_cache_hit_makes_no_second_request(self, net):
        load_oidc_metadata(ISSUER)
        doc = load_oidc_metadata(ISSUER)
        assert doc["jwks_uri"] == JWKS_URI
        assert len(net["get"]) == 1

    def test_metadata_ttl_expiry_refetches(self, net, monkeypatch):
        load_oidc_metadata(ISSUER)
        _age_oidc_cache(oidc.METADATA_TTL_SECONDS + 1, monkeypatch)
        load_oidc_metadata(ISSUER)
        assert len(net["get"]) == 2

    def test_metadata_http_error_raises_oidcerror(self, monkeypatch):
        def fake_get(url, **kwargs):
            return _FakeResp({}, 500)
        monkeypatch.setattr(oidc.requests, "get", fake_get)
        with pytest.raises(OIDCError, match="metadata fetch failed"):
            load_oidc_metadata(ISSUER)

    def test_metadata_unreachable_raises_oidcerror(self, monkeypatch):
        def fake_get(url, **kwargs):
            raise requests.ConnectionError("connection refused")
        monkeypatch.setattr(oidc.requests, "get", fake_get)
        with pytest.raises(OIDCError, match="metadata fetch failed"):
            load_oidc_metadata(ISSUER)

    def test_metadata_bad_json_raises_oidcerror(self, monkeypatch):
        class _BadJson(_FakeResp):
            def json(self):
                raise ValueError("No JSON object")
        monkeypatch.setattr(oidc.requests, "get",
                            lambda url, **k: _BadJson({}))
        with pytest.raises(OIDCError, match="metadata fetch failed"):
            load_oidc_metadata(ISSUER)

    def test_metadata_missing_required_field(self, monkeypatch):
        def fake_get(url, **kwargs):
            doc = _metadata_doc()
            del doc["jwks_uri"]
            return _FakeResp(doc)
        monkeypatch.setattr(oidc.requests, "get", fake_get)
        with pytest.raises(OIDCError, match="jwks_uri"):
            load_oidc_metadata(ISSUER)

    def test_jwks_success_shape(self, net):
        keys = fetch_jwks(JWKS_URI)
        assert set(keys) == {"test-rsa-key", "test-ec-key"}
        assert keys["test-rsa-key"]["kty"] == "RSA"
        assert net["get"] == [JWKS_URI]

    def test_jwks_cache_hit(self, net):
        fetch_jwks(JWKS_URI)
        fetch_jwks(JWKS_URI)
        assert net["get"].count(JWKS_URI) == 1

    def test_jwks_ttl_expiry(self, net, monkeypatch):
        fetch_jwks(JWKS_URI)
        _age_oidc_cache(oidc.JWKS_TTL_SECONDS + 1, monkeypatch)
        fetch_jwks(JWKS_URI)
        assert net["get"].count(JWKS_URI) == 2

    def test_jwks_http_error_raises(self, monkeypatch):
        def fake_get(url, **kwargs):
            return _FakeResp({}, 404)
        monkeypatch.setattr(oidc.requests, "get", fake_get)
        with pytest.raises(OIDCError, match="JWKS fetch failed"):
            fetch_jwks(JWKS_URI)

    def test_jwks_without_keys_raises(self, monkeypatch):
        monkeypatch.setattr(oidc.requests, "get",
                            lambda url, **k: _FakeResp({"weird": True}))
        with pytest.raises(OIDCError, match="no keys"):
            fetch_jwks(JWKS_URI)

    def test_jwks_keys_without_kid_raises(self, monkeypatch):
        monkeypatch.setattr(oidc.requests, "get",
                            lambda url, **k: _FakeResp({"keys": [{"kty": "RSA"}]}))
        with pytest.raises(OIDCError, match="kid"):
            fetch_jwks(JWKS_URI)


# ---------------------------------------------------------------------------
# verify_id_token (real RS256 / ES256 signature math, offline)
# ---------------------------------------------------------------------------

class TestVerifyIdToken:
    def test_valid_rs256_token(self, net, monkeypatch, rsa_key):
        token = _make_token(rsa_key)
        claims = verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)
        assert claims["sub"] == "user-1"
        assert claims["email"] == "test@example.com"

    def test_valid_es256_token(self, net, monkeypatch, ec_key):
        token = _make_token(ec_key, algorithm="ES256", kid="test-ec-key")
        claims = verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)
        assert claims["sub"] == "user-1"

    def test_wrong_issuer_raises(self, net, monkeypatch, rsa_key):
        token = _make_token(rsa_key, issuer="https://evil.example.com")
        with pytest.raises(OIDCError, match="verification failed"):
            verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)

    def test_wrong_audience_raises(self, net, monkeypatch, rsa_key):
        token = _make_token(rsa_key, audience="some-other-client")
        with pytest.raises(OIDCError, match="verification failed"):
            verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)

    def test_expired_token_raises(self, net, monkeypatch, rsa_key):
        token = _make_token(rsa_key, exp_offset=-10)
        with pytest.raises(OIDCError, match="verification failed"):
            verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)

    def test_token_signed_by_different_key_raises(
            self, net, monkeypatch, other_rsa_key):
        # Same kid as the JWKS entry, but a DIFFERENT key signed it —
        # the signature check itself must fail.
        token = _make_token(other_rsa_key)
        with pytest.raises(OIDCError, match="verification failed"):
            verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)

    def test_unknown_kid_raises(self, net, monkeypatch, rsa_key):
        token = _make_token(rsa_key, kid="not-in-jwks")
        with pytest.raises(OIDCError, match="unknown signing key"):
            verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)

    def test_missing_kid_raises(self, net, monkeypatch, rsa_key):
        now = int(time.time())
        token = jwt.encode(
            {"sub": "u", "aud": CLIENT_ID, "iss": ISSUER, "exp": now + 60},
            rsa_key, algorithm="RS256")   # no kid header
        with pytest.raises(OIDCError, match="no kid"):
            verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)

    def test_malformed_token_raises_cleanly(self, net, monkeypatch):
        # Garbage input must raise the scrubbed OIDCError — never an
        # uncaught DecodeError blowing up the call site.
        with pytest.raises(OIDCError):
            verify_id_token("not.a.jwt", client_id=CLIENT_ID, issuer=ISSUER)

    def test_unsupported_jwk_kty_raises(self):
        with pytest.raises(OIDCError, match="kty"):
            oidc._jwk_to_public_key({"kty": "oct", "k": "abc"})

    def test_token_use_access_claim_raises(self, net, monkeypatch,
                                          rsa_key):
        # L-1 (themed project-wide review): an IdP access token
        # carrying correct iss/aud/exp/kid + signature (Keycloak puts
        # "token_use": "access" on access tokens) passes EVERY PyJWT
        # check above — the token_use claim must reject it.
        now = int(time.time())
        token = jwt.encode(
            {"sub": "user-1", "aud": CLIENT_ID, "iss": ISSUER,
             "iat": now, "exp": now + 3600, "token_use": "access"},
            rsa_key, algorithm="RS256", headers={"kid": "test-rsa-key"})
        with pytest.raises(OIDCError, match="token_use"):
            verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)

    def test_token_use_nonconforming_claim_raises(self, net, monkeypatch,
                                                  rsa_key):
        # L-1: any non-conforming value (not just Keycloak's "access")
        # is rejected the same way.
        now = int(time.time())
        token = jwt.encode(
            {"sub": "user-1", "aud": CLIENT_ID, "iss": ISSUER,
             "iat": now, "exp": now + 3600, "token_use": "something"},
            rsa_key, algorithm="RS256", headers={"kid": "test-rsa-key"})
        with pytest.raises(OIDCError, match="token_use"):
            verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)

    def test_token_use_id_claim_verifies(self, net, monkeypatch, rsa_key):
        # Control arm of the L-1 pin: token_use == "id" verifies fine
        # (the existing battery already proves the no-claim case).
        now = int(time.time())
        token = jwt.encode(
            {"sub": "user-1", "aud": CLIENT_ID, "iss": ISSUER,
             "iat": now, "exp": now + 3600, "token_use": "id"},
            rsa_key, algorithm="RS256", headers={"kid": "test-rsa-key"})
        claims = verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)
        assert claims["sub"] == "user-1"
        assert claims["token_use"] == "id"


# ---------------------------------------------------------------------------
# Perf MEDIUM-1: JWK -> public-key reconstruction cache
# ---------------------------------------------------------------------------

class TestPublicKeyCache:
    """Perf MEDIUM-1 (themed project-wide review): the JWK -> public-key
    reconstruction is cached per (jwks_uri, kid, entry-content), so a
    repeated verification of the same token does not rebuild the key —
    and an entry rotated under the SAME kid recomputes instead of
    serving a stale key."""

    def test_second_verification_does_not_rebuild_the_key(
            self, net, monkeypatch, rsa_key):
        calls = {"n": 0}
        real = oidc._jwk_to_public_key

        def counting(entry):
            calls["n"] += 1
            return real(entry)

        monkeypatch.setattr(oidc, "_jwk_to_public_key", counting)
        token = _make_token(rsa_key)
        verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)
        assert calls["n"] == 1
        verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)
        assert calls["n"] == 1   # cached key served — no rebuild
        # The cache carries exactly the one (uri, kid, entry) tuple.
        assert len(oidc._public_key_cache) == 1

    def test_rotated_entry_same_kid_recomputes_and_uses_the_new_key(
            self, net, monkeypatch, rsa_key, other_rsa_key):
        # Same kid, DIFFERENT key material in a second JWKS document ->
        # the entry's SHA-256 changes -> cache miss -> the NEW key is
        # used (serving the old one would fail the signature check).
        calls = {"n": 0}
        real = oidc._jwk_to_public_key

        def counting(entry):
            calls["n"] += 1
            return real(entry)

        monkeypatch.setattr(oidc, "_jwk_to_public_key", counting)
        token = _make_token(rsa_key)
        verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)
        assert calls["n"] == 1

        pub = other_rsa_key.public_key().public_numbers()
        rotated_doc = {"keys": [
            {"kty": "RSA", "kid": "test-rsa-key", "alg": "RS256",
             "use": "sig", "n": _b64url(pub.n), "e": _b64url(pub.e)}]}

        def fake_get(url, **kwargs):
            if url == ISSUER + "/.well-known/openid-configuration":
                return _FakeResp(_metadata_doc())
            if url == JWKS_URI:
                return _FakeResp(rotated_doc)
            raise AssertionError(f"unexpected GET {url}")

        monkeypatch.setattr(oidc.requests, "get", fake_get)
        # Drop the metadata/JWKS TTL cache so fetch_jwks re-serves the
        # rotated document instead of the 15-min-cached one.
        oidc._oidc_cache.clear()
        token2 = _make_token(other_rsa_key)
        claims = verify_id_token(token2, client_id=CLIENT_ID, issuer=ISSUER)
        assert claims["sub"] == "user-1"   # the NEW key verified it
        assert calls["n"] == 2             # recomputed, not served stale


# ---------------------------------------------------------------------------
# Authorization-code `state` store
# ---------------------------------------------------------------------------

class TestStateStore:
    def test_mint_and_consume(self):
        state = oidc._mint_state()
        assert state
        oidc._consume_state(state)   # must not raise
        assert state not in oidc._state_store

    def test_state_is_single_use(self):
        state = oidc._mint_state()
        oidc._consume_state(state)
        with pytest.raises(OIDCError, match="unknown or expired"):
            oidc._consume_state(state)

    def test_unknown_state_raises(self):
        with pytest.raises(OIDCError, match="unknown or expired"):
            oidc._consume_state("never-minted")

    def test_expired_state_raises(self, monkeypatch):
        state = oidc._mint_state()
        real = time.time
        monkeypatch.setattr(oidc.time, "time",
                           lambda: real() + oidc._STATE_TTL_SECONDS + 1)
        with pytest.raises(OIDCError, match="expired"):
            oidc._consume_state(state)

    def test_mint_purges_expired_entries(self, monkeypatch):
        old_state = oidc._mint_state()
        real = time.time
        monkeypatch.setattr(oidc.time, "time",
                           lambda: real() + oidc._STATE_TTL_SECONDS + 1)
        new_state = oidc._mint_state()   # lazy purge runs here
        assert old_state not in oidc._state_store
        assert new_state in oidc._state_store


# ---------------------------------------------------------------------------
# /api/auth/* router
# ---------------------------------------------------------------------------

class TestRouterStatus:
    def test_open_mode(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "")
        r = _router_client().get("/api/auth/status")
        assert r.status_code == 200
        assert r.json() == {"mode": "open",
                           "authenticated": False, "user": None}

    def test_basic_mode(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        r = _router_client().get("/api/auth/status")
        assert r.status_code == 200
        assert r.json() == {"mode": "basic",
                           "authenticated": False, "user": None}

    def test_oidc_mode_unauthenticated(self, monkeypatch):
        _set_oidc_env(monkeypatch)
        r = _router_client().get("/api/auth/status")
        assert r.status_code == 200
        assert r.json() == {"mode": "oidc",
                           "authenticated": False, "user": None}

    def test_oidc_mode_authenticated(self, net, monkeypatch, rsa_key):
        _set_oidc_env(monkeypatch)
        token = _make_token(rsa_key)
        r = _router_client().get("/api/auth/status",
                                 cookies={COOKIE_NAME: token})
        body = r.json()
        assert body["mode"] == "oidc"
        assert body["authenticated"] is True
        assert body["user"] == {"sub": "user-1", "name": "Test User",
                                "email": "test@example.com"}

    def test_oidc_mode_invalid_cookie_unauthenticated(
            self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        r = _router_client().get(
            "/api/auth/status", cookies={COOKIE_NAME: "garbage.token.value"})
        body = r.json()
        assert body["authenticated"] is False
        assert body["user"] is None

    def test_oidc_mode_missing_claims_are_null(
            self, net, monkeypatch, rsa_key):
        # A token whose id_token lacks name/email must still verify —
        # the user object nulls out the missing claims, it does not
        # crash.
        now = int(time.time())
        token = jwt.encode({"sub": "u9", "aud": CLIENT_ID, "iss": ISSUER,
                            "iat": now, "exp": now + 60},
                          rsa_key, algorithm="RS256",
                          headers={"kid": "test-rsa-key"})
        _set_oidc_env(monkeypatch)
        r = _router_client().get("/api/auth/status",
                                 cookies={COOKIE_NAME: token})
        body = r.json()
        assert body["authenticated"] is True
        assert body["user"] == {"sub": "u9", "name": None, "email": None}


class TestRouterLogin:
    def test_400_when_unconfigured(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        r = _router_client().get("/api/auth/login")
        assert r.status_code == 400
        assert "error" in r.json()

    def test_302_with_correct_params(self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        r = _router_client().get("/api/auth/login")
        assert r.status_code == 302
        loc = r.headers["location"]
        assert loc.startswith(AUTH_ENDPOINT + "?")
        qs = dict(parse_qsl(urlsplit(loc).query))
        assert qs["response_type"] == "code"
        assert qs["client_id"] == CLIENT_ID
        assert qs["redirect_uri"] == "http://testserver/api/auth/callback"
        assert qs["scope"] == "openid"
        assert qs["state"]
        # The state was stored for the callback to consume:
        assert qs["state"] in oidc._state_store

    def test_explicit_redirect_uri_wins(self, net, monkeypatch):
        _set_oidc_env(monkeypatch,
                      redirect_uri="https://app.example.com/api/auth/callback")
        r = _router_client().get("/api/auth/login")
        qs = dict(parse_qsl(urlsplit(r.headers["location"]).query))
        assert qs["redirect_uri"] == \
            "https://app.example.com/api/auth/callback"

    def test_public_origin_via_forwarded_headers(self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        r = _router_client().get(
            "/api/auth/login",
            headers={"X-Forwarded-Host": "hf-ui.example.com",
                     "X-Forwarded-Proto": "https"})
        qs = dict(parse_qsl(urlsplit(r.headers["location"]).query))
        assert qs["redirect_uri"] == \
            "https://hf-ui.example.com/api/auth/callback"

    def test_forwarded_host_with_port(self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        r = _router_client().get(
            "/api/auth/login",
            headers={"X-Forwarded-Host": "hf-ui.example.com:8443",
                     "X-Forwarded-Proto": "https"})
        qs = dict(parse_qsl(urlsplit(r.headers["location"]).query))
        assert qs["redirect_uri"] == \
            "https://hf-ui.example.com:8443/api/auth/callback"

    def test_malformed_forwarded_host_port_is_not_a_500(self, net,
                                                        monkeypatch):
        # Bugs LOW-1 (themed review): `urlsplit("//evil.com:99999")
        # .port` raised ValueError OUTSIDE any guard -> a 500 on the
        # auth-exempt login route (the module's never-a-500-class-
        # crash contract). The forwarded header is untrusted input:
        # the malformed port is now ignored with a warning and the
        # origin falls back to the direct request origin
        # (TestClient = http://testserver), so login keeps working.
        _set_oidc_env(monkeypatch)
        r = _router_client().get(
            "/api/auth/login",
            headers={"X-Forwarded-Host": "evil.com:99999"})
        assert r.status_code == 302, r.text
        qs = dict(parse_qsl(urlsplit(r.headers["location"]).query))
        assert qs["redirect_uri"] == \
            "http://testserver/api/auth/callback"

    def test_non_numeric_forwarded_host_port_is_not_a_500(self, net,
                                                          monkeypatch):
        # Same contract for the OTHER urlsplit().port ValueError
        # class (non-numeric port ":abc").
        _set_oidc_env(monkeypatch)
        r = _router_client().get(
            "/api/auth/login",
            headers={"X-Forwarded-Host": ":abc"})
        assert r.status_code == 302, r.text
        qs = dict(parse_qsl(urlsplit(r.headers["location"]).query))
        assert qs["redirect_uri"] == \
            "http://testserver/api/auth/callback"

    def test_metadata_failure_502_envelope(self, net, monkeypatch):
        _set_oidc_env(monkeypatch)

        def boom(url, **kwargs):
            raise requests.ConnectionError("connection refused")
        monkeypatch.setattr(oidc.requests, "get", boom)
        r = _router_client().get("/api/auth/login")
        assert r.status_code == 502
        assert "error" in r.json()


class TestRouterCallback:
    def test_unknown_state_400_no_exchange(self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        r = _router_client().get(
            "/api/auth/callback",
            params={"code": "abc", "state": "never-minted"})
        assert r.status_code == 400
        assert "error" in r.json()
        assert net["post"] == []   # no token exchange attempted

    def test_missing_state_400(self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        r = _router_client().get("/api/auth/callback",
                                 params={"code": "abc"})
        assert r.status_code == 400

    def test_happy_path_sets_cookie_and_redirects(
            self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        state = oidc._mint_state()
        r = _router_client().get(
            "/api/auth/callback", params={"code": "abc123", "state": state})
        assert r.status_code == 302
        assert r.headers["location"] == "/"
        sc = r.headers.get("set-cookie", "")
        assert f"{COOKIE_NAME}=" in sc
        assert "httponly" in sc.lower()
        assert "samesite=lax" in sc.lower()
        assert "path=/" in sc.lower()
        m = re.search(r"Max-Age=(\d+)", sc)
        assert m and 3590 <= int(m.group(1)) <= 3600
        # The state was consumed (single-use):
        assert state not in oidc._state_store
        # The token endpoint was called with the right payload:
        assert len(net["post"]) == 1
        url, data = net["post"][0]
        assert url == TOKEN_ENDPOINT
        assert data["grant_type"] == "authorization_code"
        assert data["code"] == "abc123"
        assert data["client_id"] == CLIENT_ID
        assert data["client_secret"] == CLIENT_SECRET
        assert data["redirect_uri"] == "http://testserver/api/auth/callback"

    def test_secure_cookie_via_forwarded_proto(self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        state = oidc._mint_state()
        r = _router_client().get(
            "/api/auth/callback", params={"code": "c", "state": state},
            headers={"X-Forwarded-Proto": "https"})
        assert "secure" in r.headers.get("set-cookie", "").lower()

    def test_verification_failure_401_and_scrubbed(
            self, monkeypatch, net, rsa_key):
        _set_oidc_env(monkeypatch)
        bad = _make_token(rsa_key, issuer="https://evil.example.com")
        monkeypatch.setattr(
            oidc.requests, "post",
            lambda url, **k: _FakeResp({"id_token": bad}))
        state = oidc._mint_state()
        r = _router_client().get(
            "/api/auth/callback", params={"code": "c", "state": state})
        assert r.status_code == 401
        err = r.json()["error"]
        assert "verification failed" in err
        assert CLIENT_SECRET not in err   # scrubbed before escaping

    def test_exchange_http_error_401(self, monkeypatch, net):
        _set_oidc_env(monkeypatch)
        monkeypatch.setattr(
            oidc.requests, "post",
            lambda url, **k: _FakeResp({"error": "invalid_grant"}, 400))
        state = oidc._mint_state()
        r = _router_client().get(
            "/api/auth/callback", params={"code": "c", "state": state})
        assert r.status_code == 401
        err = r.json()["error"]
        assert "token exchange failed" in err
        assert CLIENT_SECRET not in err

    def test_exchange_response_without_id_token_401(self, monkeypatch, net):
        _set_oidc_env(monkeypatch)
        monkeypatch.setattr(
            oidc.requests, "post",
            lambda url, **k: _FakeResp({"access_token": "x"}))
        state = oidc._mint_state()
        r = _router_client().get(
            "/api/auth/callback", params={"code": "c", "state": state})
        assert r.status_code == 401
        assert "id_token" in r.json()["error"]

    def test_unconfigured_after_valid_state_401(self, monkeypatch):
        state = oidc._mint_state()
        _clear_oidc_env(monkeypatch)
        r = _router_client().get(
            "/api/auth/callback", params={"code": "c", "state": state})
        assert r.status_code == 401
        assert r.json()["error"] == "OIDC is not configured"


class TestRouterLogout:
    def test_logout_ok_and_deletes_cookie(self, monkeypatch):
        r = _router_client().post("/api/auth/logout")
        assert r.status_code == 200
        assert r.json() == {"ok": True}
        sc = r.headers.get("set-cookie", "")
        assert COOKIE_NAME in sc
        assert "Max-Age=0" in sc

    def test_logout_secure_deletion_via_forwarded_proto(self, monkeypatch):
        r = _router_client().post("/api/auth/logout",
                                  headers={"X-Forwarded-Proto": "https"})
        assert "secure" in r.headers.get("set-cookie", "").lower()


# ---------------------------------------------------------------------------
# auth_middleware — the complete auth gate (wave 2's replacement for
# server._auth_middleware), tested on a throwaway app
# ---------------------------------------------------------------------------

class TestAuthMiddleware:
    def test_open_mode_passthrough(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "")
        c = TestClient(_build_auth_app())
        assert c.get("/dummy").status_code == 200
        assert c.get("/api/health").status_code == 200

    def test_basic_mode_401_with_challenge(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        c = TestClient(_build_auth_app())
        r = c.get("/dummy")
        assert r.status_code == 401
        assert r.json() == {"error": "authentication required"}
        assert r.headers.get("www-authenticate") == 'Basic realm="hf-ui"'

    def test_basic_mode_valid_header_200(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        creds = base64.b64encode(b"tom:s3cret").decode()
        c = TestClient(_build_auth_app())
        r = c.get("/dummy", headers={"Authorization": f"Basic {creds}"})
        assert r.status_code == 200

    def test_basic_mode_wrong_password_401(self, monkeypatch):
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        creds = base64.b64encode(b"tom:wrong").decode()
        c = TestClient(_build_auth_app())
        assert c.get("/dummy", headers={"Authorization": f"Basic {creds}"}\
                       ).status_code == 401

    def test_basic_mode_malformed_header_401_not_500(self, monkeypatch):
        # Security L-3: a malformed / non-ASCII Authorization value must
        # yield a clean 401, never a 500-class crash.
        _clear_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        c = TestClient(_build_auth_app())
        r = c.get("/dummy", headers={"Authorization": "Basic !!!"})
        assert r.status_code == 401

    def test_basic_header_exception_branch_returns_false(self, monkeypatch):
        # The _basic_header_ok except branch (a lone surrogate in the
        # username makes .encode() raise) must return False, not raise.
        # httpx refuses non-ASCII header values, so the branch is
        # exercised directly with a hand-built ASGI Request (same
        # idiom as R11-TestsM1-sec in tests/api/test_security.py).
        monkeypatch.setattr(config, "HF_UI_USERNAME", "bad\ud800name")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        scope = {"type": "http", "method": "GET", "scheme": "http",
                 "server": ("testserver", 80), "path": "/x",
                 "query_string": b"",
                 "headers": [(b"authorization", b"Basic x")], "client": None}
        assert auth._basic_header_ok(Request(scope)) is False

    def test_oidc_mode_no_credentials_401_bearer_challenge(
            self, monkeypatch):
        _set_oidc_env(monkeypatch)
        c = TestClient(_build_auth_app())
        r = c.get("/dummy")
        assert r.status_code == 401
        assert r.json() == {"error": "authentication required"}
        assert r.headers.get("www-authenticate") == 'Bearer realm="hf-ui"'

    def test_oidc_mode_valid_cookie_200(self, net, monkeypatch, rsa_key):
        _set_oidc_env(monkeypatch)
        token = _make_token(rsa_key)
        c = TestClient(_build_auth_app())
        r = c.get("/dummy", cookies={COOKIE_NAME: token})
        assert r.status_code == 200

    def test_oidc_mode_invalid_cookie_401(self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        c = TestClient(_build_auth_app())
        r = c.get("/dummy", cookies={COOKIE_NAME: "garbage.token.value"})
        assert r.status_code == 401

    def test_oidc_mode_expired_token_cookie_401(self, net, monkeypatch,
                                               rsa_key):
        _set_oidc_env(monkeypatch)
        token = _make_token(rsa_key, exp_offset=-10)
        c = TestClient(_build_auth_app())
        r = c.get("/dummy", cookies={COOKIE_NAME: token})
        assert r.status_code == 401

    def test_oidc_plus_basic_mode_basic_header_200(self, net, monkeypatch):
        # Both-authors case: OIDC configured AND Basic vars set — the
        # Basic header is the escape hatch and authenticates too.
        _set_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        creds = base64.b64encode(b"tom:s3cret").decode()
        c = TestClient(_build_auth_app())
        r = c.get("/dummy", headers={"Authorization": f"Basic {creds}"})
        assert r.status_code == 200

    def test_oidc_plus_basic_bad_cookie_good_basic_200(
            self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        creds = base64.b64encode(b"tom:s3cret").decode()
        c = TestClient(_build_auth_app())
        r = c.get("/dummy", cookies={COOKIE_NAME: "bad.cookie.value"},
                  headers={"Authorization": f"Basic {creds}"})
        assert r.status_code == 200

    def test_health_exempt_in_all_modes(self, net, monkeypatch, rsa_key):
        # /api/health is auth-exempt in every mode (no cookie needed in
        # the oidc-plus-basic configuration below).
        _set_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")
        c = TestClient(_build_auth_app())
        assert c.get("/api/health").status_code == 200

    def test_auth_paths_exempt_from_gate(self, monkeypatch):
        # /api/auth/* must pass THROUGH the gate (the router manages its
        # own pre-auth semantics). The throwaway app has no /api/auth
        # routes, so reaching a 404 (not a 401) proves the exemption.
        _set_oidc_env(monkeypatch)
        c = TestClient(_build_auth_app())
        assert c.get("/api/auth/status").status_code == 404
        assert c.get("/api/auth/login").status_code == 404


# ---------------------------------------------------------------------------
# Themed review: malformed IdP-served inputs normalize to OIDCError /
# False / the 401 envelope — NEVER a raw raised exception (the "never a
# 500-class crash" contract)
# ---------------------------------------------------------------------------

class TestMalformedInputs:
    """Every malformed shape the themed review identified must
    normalize to OIDCError (gate backstop: False; callback: the 401
    envelope) instead of escaping as a raw KeyError/TypeError/
    AttributeError into a 500-class crash."""

    def test_jwk_rsa_missing_n_raises_oidcerror(self):
        with pytest.raises(OIDCError, match="malformed"):
            oidc._jwk_to_public_key({"kty": "RSA", "kid": "k1", "e": "AQAB"})

    def test_jwk_rsa_missing_e_raises_oidcerror(self):
        with pytest.raises(OIDCError, match="malformed"):
            oidc._jwk_to_public_key({"kty": "RSA", "kid": "k1", "n": "abc"})

    def test_jwk_rsa_non_str_n_raises_oidcerror(self):
        with pytest.raises(OIDCError, match="malformed"):
            oidc._jwk_to_public_key({"kty": "RSA", "kid": "k1",
                                     "n": 12345, "e": "AQAB"})

    def test_jwk_ec_missing_x_raises_oidcerror(self):
        with pytest.raises(OIDCError, match="malformed"):
            oidc._jwk_to_public_key({"kty": "EC", "kid": "k1", "y": "abc"})

    def test_jwk_ec_missing_crv_raises_oidcerror(self, ec_key):
        # PyJWT's from_jwk validates the EC entry's `crv` where the old
        # hand-rolled code silently assumed P-256: a JWK WITHOUT `crv`
        # is now a clean OIDCError (the InvalidKeyError wrapped at the
        # source), never a raw exception (themed review). Real EC
        # keypair coordinates, `crv` field simply absent.
        ecpub = ec_key.public_key().public_numbers()
        entry = {"kty": "EC", "kid": "k1",
                 "x": _b64url(ecpub.x, 32), "y": _b64url(ecpub.y, 32)}
        with pytest.raises(OIDCError, match="malformed"):
            oidc._jwk_to_public_key(entry)

    def test_jwk_non_dict_entry_raises_oidcerror(self):
        with pytest.raises(OIDCError, match="malformed"):
            oidc._jwk_to_public_key("not-a-dict")

    def test_verify_token_malformed_jwk_entry_raises_oidcerror(
            self, monkeypatch, rsa_key):
        # End-to-end: a JWKS entry with a kid but no `n` used to
        # KeyError in _jwk_to_public_key (OUTSIDE verify_id_token's
        # catch tuple) -> 500-class crash. Now: OIDCError at the source.
        def fake_get(url, **kwargs):
            if url == ISSUER + "/.well-known/openid-configuration":
                return _FakeResp(_metadata_doc())
            if url == JWKS_URI:
                return _FakeResp({"keys": [
                    {"kty": "RSA", "kid": "test-rsa-key", "alg": "RS256"}]})
            raise AssertionError(f"unexpected GET {url}")
        monkeypatch.setattr(oidc.requests, "get", fake_get)
        token = _make_token(rsa_key)   # kid test-rsa-key -> the bad entry
        with pytest.raises(OIDCError, match="malformed"):
            verify_id_token(token, client_id=CLIENT_ID, issuer=ISSUER)

    def test_jwks_non_dict_entry_raises_oidcerror(self, monkeypatch):
        # {"keys": [1]} used to AttributeError at k.get("kid") OUTSIDE
        # the fetch try — now a clean OIDCError.
        monkeypatch.setattr(
            oidc.requests, "get",
            lambda url, **k: _FakeResp({"keys": [1]}))
        with pytest.raises(OIDCError, match="non-object"):
            fetch_jwks(JWKS_URI)

    def test_jwks_json_list_doc_raises_oidcerror(self, monkeypatch):
        # A valid-JSON list has no .get -> the old code AttributeError'd
        # at doc.get("keys") outside the fetch try. Now: clean OIDCError.
        monkeypatch.setattr(
            oidc.requests, "get",
            lambda url, **k: _FakeResp([1, 2, 3]))
        with pytest.raises(OIDCError, match="not a JSON object"):
            fetch_jwks(JWKS_URI)

    def test_metadata_json_list_raises_oidcerror(self, monkeypatch):
        # A valid-JSON list is not an object: the old code
        # AttributeError'd at doc.get(...) outside the fetch try.
        # Now: clean OIDCError.
        monkeypatch.setattr(
            oidc.requests, "get",
            lambda url, **k: _FakeResp([1, 2, 3]))
        with pytest.raises(OIDCError, match="not a JSON object"):
            load_oidc_metadata(ISSUER)


class TestCallbackExpHandling:
    """A missing / non-numeric `exp` claim must land in the existing
    401 envelope — never KeyError/TypeError -> 500."""

    def test_id_token_missing_exp_401_envelope(self, monkeypatch, net,
                                              rsa_key):
        # PyJWT treats exp as OPTIONAL -> a token WITHOUT exp verifies
        # fine, and claims["exp"] then used to KeyError -> 500. Now:
        # the numeric-exp check raises OIDCError -> the 401 envelope.
        _set_oidc_env(monkeypatch)
        now = int(time.time())
        token = jwt.encode({"sub": "u", "aud": CLIENT_ID, "iss": ISSUER,
                            "iat": now},
                           rsa_key, algorithm="RS256",
                           headers={"kid": "test-rsa-key"})
        monkeypatch.setattr(oidc.requests, "post",
                            lambda url, **k: _FakeResp({"id_token": token}))
        state = oidc._mint_state()
        r = _router_client().get(
            "/api/auth/callback", params={"code": "c", "state": state})
        assert r.status_code == 401
        assert "exp" in r.json()["error"]

    def test_id_token_string_exp_401_envelope(self, monkeypatch, net,
                                              rsa_key):
        # A string-typed exp used to TypeError on int() at
        # max(1, int(...)) -> 500. Now: the 401 envelope either way
        # (PyJWT rejects the non-numeric exp during verification).
        _set_oidc_env(monkeypatch)
        now = int(time.time())
        token = jwt.encode({"sub": "u", "aud": CLIENT_ID, "iss": ISSUER,
                            "iat": now, "exp": "soon-ish"},
                           rsa_key, algorithm="RS256",
                           headers={"kid": "test-rsa-key"})
        monkeypatch.setattr(oidc.requests, "post",
                            lambda url, **k: _FakeResp({"id_token": token}))
        state = oidc._mint_state()
        r = _router_client().get(
            "/api/auth/callback", params={"code": "c", "state": state})
        assert r.status_code == 401
        assert "error" in r.json()


class TestGateBackstop:
    """Gate-level backstop: ANY raw exception inside verification
    fails closed to False (-> the gate's 401), never escapes to a
    500-class crash."""

    @staticmethod
    def _request_with_cookie_and_basic():
        # Cookie + a VALID Basic header: a (wrong) fall-through to the
        # escape hatch would yield True, so False below pins the
        # immediate return-False of the backstop branch itself.
        creds = base64.b64encode(b"tom:s3cret").decode()
        scope = {"type": "http", "method": "GET", "scheme": "http",
                 "server": ("testserver", 80), "path": "/x",
                 "query_string": b"",
                 "headers": [(b"cookie",
                              f"{COOKIE_NAME}=opaque-token".encode()),
                             (b"authorization",
                              f"Basic {creds}".encode())],
                 "client": None}
        return Request(scope)

    def test_raw_verify_exception_returns_none(self, monkeypatch):
        _set_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")

        def boom(*args, **kwargs):
            raise RuntimeError("raw verification failure")
        monkeypatch.setattr(auth, "verify_id_token", boom)
        # is_authenticated now returns the actor identity (str) or None
        # (the audit "who" contract) — a raw verification exception
        # fails CLOSED to None, never to an accepted identity.
        assert auth.is_authenticated(
            self._request_with_cookie_and_basic()) is None

    def test_oidcerror_still_falls_through_to_basic_hatch(
            self, monkeypatch):
        # The EXPECTED failure class (OIDCError) keeps the existing
        # escape-hatch fall-through (pinned behavior: bad cookie +
        # good Basic header -> authenticated).
        _set_oidc_env(monkeypatch)
        monkeypatch.setattr(config, "HF_UI_USERNAME", "tom")
        monkeypatch.setattr(config, "HF_UI_PASSWORD", "s3cret")

        def expected_failure(*args, **kwargs):
            raise OIDCError("invalid id_token")
        monkeypatch.setattr(auth, "verify_id_token", expected_failure)
        # The EXPECTED failure class (OIDCError) keeps the existing
        # escape-hatch fall-through (pinned behavior: bad cookie +
        # good Basic header -> authenticated AS the Basic username —
        # is_authenticated returns the actor identity, not a bool).
        assert auth.is_authenticated(
            self._request_with_cookie_and_basic()) == "tom"

    def test_middleware_401_not_500_on_raw_verify_exception(
            self, monkeypatch):
        # Same backstop observed at the middleware level: a raw
        # exception inside verification -> the 401 envelope, never a
        # 500-class crash.
        _set_oidc_env(monkeypatch)

        def boom(*args, **kwargs):
            raise RuntimeError("raw verification failure")
        monkeypatch.setattr(auth, "verify_id_token", boom)
        c = TestClient(_build_auth_app())
        r = c.get("/dummy", cookies={COOKIE_NAME: "opaque-token"})
        assert r.status_code == 401
        assert r.json() == {"error": "authentication required"}


class TestNegativeCache:
    """A failed IdP fetch is recorded with the short negative TTL so an
    outage does not re-issue a 10 s fetch on EVERY call (themed
    review: retry-amplification fix, mirroring discovery.py's
    miss-cache idiom)."""

    def test_metadata_failure_negative_caches_then_expires(self,
                                                           monkeypatch):
        calls = {"get": 0}

        def failing_get(url, **kwargs):
            calls["get"] += 1
            raise requests.ConnectionError("idp unreachable")
        monkeypatch.setattr(oidc.requests, "get", failing_get)

        with pytest.raises(OIDCError):
            load_oidc_metadata(ISSUER)            # fetch + fail
        assert calls["get"] == 1
        with pytest.raises(OIDCError, match="cached"):
            load_oidc_metadata(ISSUER)            # negative-cache hit
        assert calls["get"] == 1                  # NO second fetch

        # After the 15 s negative TTL expires the fetch happens again.
        _age_oidc_cache(oidc.NEGATIVE_TTL_SECONDS + 1, monkeypatch)
        with pytest.raises(OIDCError):
            load_oidc_metadata(ISSUER)            # TTL expired -> refetch
        assert calls["get"] == 2

    def test_jwks_failure_negative_caches(self, monkeypatch):
        calls = {"get": 0}

        def failing_get(url, **kwargs):
            calls["get"] += 1
            raise requests.ConnectionError("idp unreachable")
        monkeypatch.setattr(oidc.requests, "get", failing_get)

        with pytest.raises(OIDCError):
            fetch_jwks(JWKS_URI)
        with pytest.raises(OIDCError, match="cached"):
            fetch_jwks(JWKS_URI)
        assert calls["get"] == 1


class TestStateStoreCap:
    def test_cap_evicts_oldest_and_minting_keeps_working(self):
        # Seed the store directly (live-minting 10k states would make
        # the test pay O(n^2) lazy-purge scans): dict insertion order
        # IS mint order, so the first key is the oldest entry.
        with oidc._state_store_lock:
            for i in range(oidc._STATE_STORE_MAX):
                oidc._state_store[f"state-{i}"] = time.time()
        oidc._mint_state()
        assert len(oidc._state_store) == oidc._STATE_STORE_MAX
        assert "state-0" not in oidc._state_store   # evicted (oldest)
        assert "state-1" in oidc._state_store       # younger survives
        # An evicted state's login attempt hits the EXISTING
        # unknown-state path (OIDCError -> the 400 envelope at the
        # callback): no new user-facing failure mode.
        with pytest.raises(OIDCError, match="unknown or expired"):
            oidc._consume_state("state-0")


class TestForwardedProtoMultiValue:
    def test_rightmost_value_wins_in_redirect_uri(self, net, monkeypatch):
        # "https, http" (double proxy) used to become the literal
        # scheme "https, http" -> a garbage redirect_uri. The
        # rightmost (proxy-closest) entry is now the scheme — the same
        # idiom X-Forwarded-Host already used.
        _set_oidc_env(monkeypatch)
        r = _router_client().get(
            "/api/auth/login",
            headers={"X-Forwarded-Host": "hf-ui.example.com",
                     "X-Forwarded-Proto": "https, http"})
        qs = dict(parse_qsl(urlsplit(r.headers["location"]).query))
        assert qs["redirect_uri"] == \
            "http://hf-ui.example.com/api/auth/callback"

    def test_rightmost_https_wins_in_redirect_uri(self, net, monkeypatch):
        _set_oidc_env(monkeypatch)
        r = _router_client().get(
            "/api/auth/login",
            headers={"X-Forwarded-Host": "hf-ui.example.com",
                     "X-Forwarded-Proto": "http, https"})
        qs = dict(parse_qsl(urlsplit(r.headers["location"]).query))
        assert qs["redirect_uri"] == \
            "https://hf-ui.example.com/api/auth/callback"

    def test_secure_cookie_flag_uses_rightmost_value(self, net, monkeypatch):
        # _cookie_secure shares the idiom: "https, http" -> the
        # proxy-closest hop is plain http -> NO Secure flag (a plain
        # Secure cookie on a plain-HTTP deployment is unsendable).
        _set_oidc_env(monkeypatch)
        state = oidc._mint_state()
        r = _router_client().get(
            "/api/auth/callback", params={"code": "c", "state": state},
            headers={"X-Forwarded-Proto": "https, http"})
        assert "secure" not in r.headers.get("set-cookie", "").lower()


class TestMiddlewareRootRedirect:
    """The unauthenticated `GET /` 302 to /api/auth/login is now issued
    BY THE GATE (themed review): unit-level pins on a throwaway app
    whose only middleware is auth.auth_middleware and which has a / route
    at all (the app-level pins in tests/api/test_oidc_auth.py stay as
    the wiring-layer regression)."""

    @staticmethod
    def _root_app():
        app = FastAPI()

        @app.middleware("http")
        async def _auth(request, call_next):
            return await auth.auth_middleware(request, call_next)

        @app.get("/")
        def root():
            return {"page": True}

        return app

    def test_unauthenticated_get_root_gets_302_from_the_gate(
            self, monkeypatch):
        _set_oidc_env(monkeypatch)
        c = TestClient(self._root_app(), follow_redirects=False)
        r = c.get("/")
        assert r.status_code == 302
        assert r.headers["location"] == "/api/auth/login"

    def test_authenticated_get_root_reaches_the_route(
            self, net, monkeypatch, rsa_key):
        _set_oidc_env(monkeypatch)
        token = _make_token(rsa_key)
        c = TestClient(self._root_app(), follow_redirects=False)
        r = c.get("/", cookies={COOKIE_NAME: token})
        assert r.status_code == 200
        assert r.json() == {"page": True}

