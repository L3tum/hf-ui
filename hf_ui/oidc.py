"""OIDC (OpenID Connect) login core — the authorization-code flow against
any standard IdP (Keycloak realm / Authentik / Authelia / ...).

Wired in (the "wave 2" wiring this docstring once described as future
work is DONE in this tree): auth_middleware below IS the app's auth
gate — server.py registers it in the slot the old Basic-only
_auth_middleware used to occupy — the /api/auth router is included on
the app unconditionally, and the UI + __main__.py's Security H-1
bind-refusal consume the same config.

Design decisions (deliberate, documented per repo convention):

- The session cookie (`hfui_oidc_token`) carries the RAW id_token. The
  IdP signs it, so the server verifies it against the issuer's JWKS on
  each request (TTL-cached — no per-request network call) instead of
  holding a second session secret: there is nothing else to forge,
  session lifetime == token lifetime, and logout = drop the cookie.

- Single-process assumption (docs/SECURITY.md): the state store and the
  metadata/JWKS caches are module-level dicts + threading.Lock — the
  same treatment as every other in-process cache in this codebase
  (no file locks).

- Every error message that escapes this module (logs / HTTP responses)
  passes through _scrub() — util.scrub_error (managed-root paths + the
  Civitai API key / HF token) PLUS the OIDC client_secret, which is not
  in util.scrub_error's fixed leaf-module list (util.scrub_secrets takes
  caller-supplied secrets by design).

- The CSRF origin-guard middleware in server.py stays SEPARATE and
  outermost (registered last -> runs first). It guards every mutating
  method under /api/ — POST, PUT, and DELETE (the PUT arm was added for
  PUT /api/models/{id}/note) — including POST /api/auth/logout, as
  defense in depth.
"""
import base64
import hashlib
import hmac
import json
import logging
import secrets
import threading
import time
from collections.abc import Callable
from urllib.parse import urlencode

import anyio
import jwt
import requests
from cryptography.hazmat.primitives.asymmetric.ec import EllipticCurvePublicKey
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.responses import Response

from . import config
from .util import public_origin, scrub_error, scrub_secrets

log = logging.getLogger("hf_ui.oidc")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COOKIE_NAME = "hfui_oidc_token"
_HTTP_TIMEOUT_SECONDS = 10

# TTL-cached remote answers (same idiom as sizes.py / discovery.py:
# module-level dict + lock). 1 h for the endpoint URLs (they barely
# change); 15 min for the JWKS so a key rotation is picked up promptly
# without hammering the IdP.
METADATA_TTL_SECONDS = 3600
JWKS_TTL_SECONDS = 900

# Negative cache (themed review: outage-amplification fix): a FAILED
# metadata/JWKS fetch is recorded for this short window so an IdP outage
# does not turn EVERY login attempt / status probe / verification into
# a fresh 10 s blocking fetch — the same class of unbounded remote-call
# amplification REMOTE_LOOKUP_SEM / _CHECK_SEM budgeting prevents for
# concurrent remote calls elsewhere. Mirrors discovery.py's miss-cache
# idiom: the failure answer selects its own short TTL instead of
# pinning the full success TTL.
NEGATIVE_TTL_SECONDS = 15

# Authorization-code `state` values live at most this long: long enough
# for the browser round-trip through the IdP, short enough to bound the
# replay window of a state an attacker observed in flight.
_STATE_TTL_SECONDS = 600


class OIDCError(ValueError):
    """Every OIDC failure — metadata fetch, JWKS fetch, key resolution,
    token verification, state validation, code exchange. Subclasses
    ValueError so call sites (the router routes, the middleware) catch
    ONE type, and the message is already scrubbed before it escapes."""


# ---------------------------------------------------------------------------
# TTL caches (module-level dict + lock, the sizes.py idiom)
# ---------------------------------------------------------------------------

_oidc_cache: dict[str, tuple[float, object]] = {}   # key -> (stored_at, value)
_oidc_cache_lock = threading.Lock()

# Cached value marking "the last fetch for this key FAILED" (negative
# cache). A sentinel, not a raw answer, so _cache_lookup() can select
# the short NEGATIVE_TTL_SECONDS for it (discovery.py's miss-cache
# idiom, where the cached None selects HEAD_MISS_TTL_SECONDS).
_FAIL = object()


def _cache_lookup(key: str, ttl: int) -> tuple[object, bool]:
    """(value, hit) — hit is True iff the entry exists and is younger
    than its TTL. A cached failure (_FAIL) selects its own short
    NEGATIVE_TTL_SECONDS instead of the success `ttl` (discovery.py's
    miss-cache idiom)."""
    with _oidc_cache_lock:
        ent = _oidc_cache.get(key)
    if ent is None:
        return None, False
    eff_ttl = NEGATIVE_TTL_SECONDS if ent[1] is _FAIL else ttl
    if time.time() - ent[0] < eff_ttl:
        return ent[1], True
    return None, False


def _cache_store(key: str, value: object) -> None:
    with _oidc_cache_lock:
        _oidc_cache[key] = (time.time(), value)


# ---------------------------------------------------------------------------
# Error scrubbing
# ---------------------------------------------------------------------------

def _scrub(msg: object) -> str:
    """util.scrub_error + the OIDC client_secret. The secret is
    caller-supplied here (util.scrub_secrets' contract) because
    scrub_error's fixed list is owned by the leaf util module."""
    return scrub_secrets(scrub_error(str(msg or "")),
                         (config.HF_UI_OIDC_CLIENT_SECRET,))


# ---------------------------------------------------------------------------
# Issuer metadata discovery + JWKS
# ---------------------------------------------------------------------------

def load_oidc_metadata(issuer: str) -> dict:
    """GET {issuer}/.well-known/openid-configuration, TTL-cached (1 h).

    Returns the document dict (authorization_endpoint / token_endpoint /
    jwks_uri / issuer are all required). Raises OIDCError on fetch or
    parse failure (message scrubbed) — including when the last fetch
    FAILED inside the NEGATIVE_TTL_SECONDS window (the failure is
    negative-cached, so the cached error names that state)."""
    key = "metadata:" + issuer
    value, hit = _cache_lookup(key, METADATA_TTL_SECONDS)
    if hit:
        if value is _FAIL:
            # Negative-cache hit: the last fetch failed recently — answer
            # with the same OIDCError the failure raised, WITHOUT paying
            # another 10 s round trip (themed review: outage-amplification
            # fix).
            raise OIDCError(_scrub("issuer metadata fetch failed (recent "
                                   "failure still cached; retry shortly)"))
        return value
    url = issuer.rstrip("/") + "/.well-known/openid-configuration"
    try:
        resp = requests.get(url, timeout=_HTTP_TIMEOUT_SECONDS)
        resp.raise_for_status()
        doc = resp.json()
    except (requests.RequestException, ValueError) as e:
        _cache_store(key, _FAIL)   # negative-cache the failure (15 s)
        raise OIDCError(_scrub(f"issuer metadata fetch failed: {e}")) from e
    # A valid-JSON list / string / number has no .get — the IdP can
    # serve any JSON shape; normalize it to OIDCError at the source
    # instead of letting doc.get(...) AttributeError into a 500-class
    # crash (themed review).
    if not isinstance(doc, dict):
        raise OIDCError(_scrub("issuer metadata is not a JSON object"))
    for field in ("authorization_endpoint", "token_endpoint",
                  "jwks_uri", "issuer"):
        if not doc.get(field):
            raise OIDCError(_scrub(f"issuer metadata missing {field!r}"))
    _cache_store(key, doc)
    return doc


def fetch_jwks(jwks_uri: str) -> dict:
    """GET the issuer's JWKS document, TTL-cached (15 min). Returns
    {kid: key-entry-dict} over the raw `keys` array (kty/n/e or
    kty/x/y per RFC 7517). Raises OIDCError on fetch/parse failure —
    including the negative-cache case (a fetch that failed inside the
    last NEGATIVE_TTL_SECONDS window)."""
    key = "jwks:" + jwks_uri
    value, hit = _cache_lookup(key, JWKS_TTL_SECONDS)
    if hit:
        if value is _FAIL:
            raise OIDCError(_scrub("JWKS fetch failed (recent failure "
                                   "still cached; retry shortly)"))
        return value
    try:
        resp = requests.get(jwks_uri, timeout=_HTTP_TIMEOUT_SECONDS)
        resp.raise_for_status()
        doc = resp.json()
    except (requests.RequestException, ValueError) as e:
        _cache_store(key, _FAIL)   # negative-cache the failure (15 s)
        raise OIDCError(_scrub(f"JWKS fetch failed: {e}")) from e
    if not isinstance(doc, dict):
        raise OIDCError(_scrub("JWKS document is not a JSON object"))
    keys = doc.get("keys")
    if not isinstance(keys, list) or not keys:
        raise OIDCError(_scrub("JWKS document has no keys"))
    # Every entry must be an object: a non-dict entry (e.g.
    # {"keys": [1]}) used to AttributeError at k.get("kid") OUTSIDE the
    # fetch try — normalize to OIDCError at the source (themed review:
    # never a 500-class crash).
    if any(not isinstance(k, dict) for k in keys):
        raise OIDCError(_scrub("JWKS document contains a non-object key entry"))
    result = {k.get("kid"): k for k in keys if k.get("kid")}
    if not result:
        raise OIDCError(_scrub("JWKS keys carry no kid"))
    _cache_store(key, result)
    return result


# ---------------------------------------------------------------------------
# Token verification
# ---------------------------------------------------------------------------

def _jwk_to_public_key(entry: dict) -> RSAPublicKey | EllipticCurvePublicKey:
    """RFC 7517 JWK -> cryptography public key object (RS256 or ES256
    only — the only two algorithms this module verifies).

    Themed review polish (Ponytail S1): the ~25 hand-rolled lines
    (base64url-decode n/e/x/y + cryptography number construction) are
    PyJWT's own from_jwk (pyjwt >= 2.15.1), dispatched on `kty`:
    RSAAlgorithm.from_jwk for RSA, ECAlgorithm.from_jwk for EC. The
    Wave-A malformed-input contract is EXACTLY preserved: PyJWT's
    from_jwk validates kty + required fields (empirically verified on
    2.15.1 — it raises InvalidKeyError / ValueError / TypeError for
    missing `n`/`e`/`x`/`y`, non-string components, and wrong kty),
    and EVERYTHING that escapes is wrapped into OIDCError AT THE
    SOURCE instead of leaking into verify_id_token's catch tuple —
    IdP-served JWKS entries are untrusted input (never a 500-class
    crash). The non-dict-entry check stays OURS: from_jwk treats a
    STRING entry as a JSON document (it would json.loads "not-a-dict"
    and answer InvalidKeyError("Key is not valid JSON")), so the
    entry-SHAPE rejection keeps its own message + semantics.

    Note (behavior nuance, still contract-compatible): from_jwk
    validates the EC entry's `crv` field (P-256/P-384/P-521/
    secp256k1 + coordinate length) where the hand-rolled version
    ignored it and always built a P-256 key — an EC JWK without `crv`
    is now a clean OIDCError instead of a silently P-256-interpreted
    key. Real IdP JWKS documents always carry crv, and the accepted
    algorithm set (RS256/ES256) is unchanged.
    """
    if not isinstance(entry, dict):
        raise OIDCError(f"malformed JWK entry: expected an object, "
                        f"got {type(entry).__name__}")
    kty = entry.get("kty")
    try:
        if kty == "RSA":
            return jwt.algorithms.RSAAlgorithm.from_jwk(entry)
        if kty == "EC":
            return jwt.algorithms.ECAlgorithm.from_jwk(entry)
    except Exception as e:
        # Broad on purpose: from_jwk's raise set (InvalidKeyError,
        # ValueError, TypeError, ...) is PyJWT's to evolve; the
        # contract here is "malformed entry -> OIDCError at the
        # source" (themed review: never a 500-class crash).
        raise OIDCError(f"malformed JWK entry: {e}") from e
    raise OIDCError(f"unsupported JWK kty: {kty!r}")


# JWK -> public-key cache (Perf MEDIUM-1, themed project-wide review):
# verify_id_token runs on EVERY OIDC-authenticated request, and
# reconstructing the cryptography key object from the JWK entry each
# time was needless per-request work. Keyed by (jwks_uri, kid, stable
# entry identity) where the stable identity is the SHA-256 hex of
# json.dumps(entry, sort_keys=True): same entry content -> cached key;
# an entry rotated under the SAME kid (different n/e or x/y) hashes
# differently -> recomputed, so a kid ever reused with new key material
# during rotation never serves a stale key (this codebase treats the
# JWKS as the trust anchor and is careful about exactly this class of
# drift). Only SUCCESSFUL conversions are cached — _jwk_to_public_key
# raises OIDCError for malformed entries, and an entry that fails once
# keeps failing (caching the failure would change the "error at the kid
# requested" semantics). Unbounded growth is a non-concern: a JWKS
# document carries a handful of keys, so the cache is bounded by the
# distinct (uri, kid, entry-content) tuples ever seen — no eviction
# machinery (Ponytail: no needless machinery).
_public_key_cache: dict[tuple[str, str, str],
                        RSAPublicKey | EllipticCurvePublicKey] = {}
_public_key_cache_lock = threading.Lock()


def _public_key_for(jwks_uri: str, kid: str, entry: dict
                    ) -> RSAPublicKey | EllipticCurvePublicKey:
    """JWKS entry -> cryptography public key, cached per
    (jwks_uri, kid, entry-content) (Perf MEDIUM-1, themed project-wide
    review). `_jwk_to_public_key` stays the contract owner for
    malformed-entry handling — only its SUCCESSFUL results are cached
    (an entry that fails once keeps failing, with the same "error at
    the kid requested" semantics; see _public_key_cache)."""
    entry_hash = hashlib.sha256(
        json.dumps(entry, sort_keys=True).encode()
    ).hexdigest()
    cache_key = (jwks_uri, kid, entry_hash)
    with _public_key_cache_lock:
        cached = _public_key_cache.get(cache_key)
    if cached is not None:
        return cached
    key = _jwk_to_public_key(entry)   # OIDCError propagates; not cached
    with _public_key_cache_lock:
        _public_key_cache[cache_key] = key
    return key


def verify_id_token(token: str, *, client_id: str, issuer: str) -> dict:
    """Verify a signed id_token against the issuer's JWKS.

    Resolves the signing key from the JWKS by the token's `kid` header
    (RS256 or ES256, via the (jwks_uri, kid, entry-content) public-key
    cache — Perf MEDIUM-1, themed project-wide review), then PyJWT
    verifies the signature plus `exp`, `aud` (== client_id) and `iss`
    (== issuer). After a successful decode, a PRESENT `token_use`
    claim that is not "id" is rejected (L-1, themed project-wide
    review — OIDC Core §3.1.3.12: an ID token's token_use, if present,
    MUST be "id"; Keycloak puts "token_use": "access" on access tokens,
    and one carrying the same iss/aud/key would pass every PyJWT check
    above). Returns the claims dict on success; raises OIDCError (a
    ValueError subclass) with a SCRUBBED message on any failure — a
    malformed token, an unknown kid, or a non-id token_use is a clean
    error, never a 500-class crash."""
    try:
        header = jwt.get_unverified_header(token)
    except jwt.exceptions.PyJWTError as e:
        raise OIDCError(_scrub(f"malformed id_token: {e}")) from e
    kid = header.get("kid")
    if not kid:
        raise OIDCError(_scrub("id_token header has no kid"))
    meta = load_oidc_metadata(issuer)
    jwks = fetch_jwks(meta["jwks_uri"])
    entry = jwks.get(kid)
    if entry is None:
        raise OIDCError(_scrub(f"unknown signing key (kid {kid!r})"))
    try:
        # _public_key_for wraps _jwk_to_public_key in the (jwks_uri,
        # kid, entry-content) cache (Perf MEDIUM-1, themed project-
        # wide review). Its OIDCError for a malformed entry subclasses
        # ValueError, so it is caught and wrapped here EXACTLY as the
        # direct _jwk_to_public_key call used to be (single clean
        # "id_token verification failed:" wrap, scrubbed message).
        key = _public_key_for(meta["jwks_uri"], kid, entry)
        claims = jwt.decode(token, key, algorithms=["RS256", "ES256"],
                            audience=client_id, issuer=issuer)
    except (jwt.exceptions.PyJWTError, ValueError, TypeError) as e:
        raise OIDCError(_scrub(f"id_token verification failed: {e}")) from e
    # L-1 (themed project-wide review): OIDC Core §3.1.3.12 — if
    # present, token_use MUST be "id" on an ID token. This check runs
    # AFTER the try/except ON PURPOSE: OIDCError subclasses ValueError,
    # so raising it INSIDE the block would be caught by the except
    # tuple and double-wrapped into another "id_token verification
    # failed:" prefix. The single wrap below reads cleanly and keeps
    # the function's existing failure-message style. A MISSING
    # token_use stays accepted (most IdPs omit it on ID tokens).
    token_use = claims.get("token_use")
    if token_use is not None and token_use != "id":
        raise OIDCError(_scrub(f"id_token verification failed: "
                               f"token_use claim is {token_use!r}, "
                               f"expected 'id'"))
    return claims


# ---------------------------------------------------------------------------
# Authorization-code `state` store
# ---------------------------------------------------------------------------

# Single-process assumption (docs/SECURITY.md): an in-memory dict is
# safe — the app is ONE process, so there is no cross-process state to
# share (the same reasoning as the rest of hf-ui's in-process caches).
_state_store: dict[str, float] = {}   # state value -> created_at (epoch s)
_state_store_lock = threading.Lock()

# Bounded by design (themed review): minting is reachable WITHOUT
# credentials (GET /api/auth/login is auth-exempt), so an unbounded mint
# loop would grow this dict without limit. At the cap the OLDEST entry
# (by mint time — dict insertion order IS mint order here, since entries
# only enter via _mint_state) is evicted: an evicted state simply hits
# the existing "unknown state" 400 path at the callback, so the cap adds
# no new user-facing failure mode.
_STATE_STORE_MAX = 10_000


def _purge_expired_states() -> None:
    """Drop state entries older than _STATE_TTL_SECONDS (lazy purge —
    runs on every mint/use, so no timer thread is needed)."""
    now = time.time()
    with _state_store_lock:
        stale = [s for s, ts in _state_store.items()
                 if now - ts > _STATE_TTL_SECONDS]
        for s in stale:
            del _state_store[s]


def _mint_state() -> str:
    """Mint + store a fresh state value (secrets.token_urlsafe, 256 bits
    of entropy) and return it. Enforces the _STATE_STORE_MAX cap by
    evicting the oldest entry first (see _STATE_STORE_MAX's
    rationale)."""
    _purge_expired_states()
    state = secrets.token_urlsafe(32)
    with _state_store_lock:
        # Evict-oldest at the cap: dict insertion order == mint order
        # (entries are only ADDED in _mint_state; _consume_state pops and
        # _purge_expired_states deletes by key — both preserve the
        # surviving entries' relative order), so the first key is the
        # oldest mint.
        while len(_state_store) >= _STATE_STORE_MAX:
            _state_store.pop(next(iter(_state_store)))
        _state_store[state] = time.time()
    return state


def _consume_state(state: str) -> None:
    """Validate + remove a state value (single-use). Raises OIDCError
    when the state is unknown or expired."""
    now = time.time()
    with _state_store_lock:
        created = _state_store.pop(state, None)
    if created is None:
        raise OIDCError("unknown or expired authorization state")
    if now - created > _STATE_TTL_SECONDS:
        raise OIDCError("authorization state expired")


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------

def _public_origin(request: Request) -> str:
    """The request's PUBLIC origin (scheme://host[:port]) — string form
    of util.public_origin, the single owner of the
    X-Forwarded-Proto/-Host derivation (themed review, Arch M1 / Bugs
    LOW-1: the derivation used to live here, in _cookie_secure, and in
    server._csrf_origin_middleware as three DRIFTED copies). When
    X-Forwarded-Host/-Proto are present (TLS-terminating reverse
    proxy) they name the public endpoint; the internal Host header
    only names the proxied hop. An implicit default port (80 http /
    443 https) is omitted, the way urlsplit reports it."""
    scheme, host, port = public_origin(request)
    default_port = 443 if scheme == "https" else 80
    if port is None or port == default_port:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def _basic_header_ok(request: Request) -> bool:
    """True when `Authorization: Basic ...` matches the configured
    user:password (hmac.compare_digest against the expected header).
    The expected header is computed PER REQUEST — config can change
    between requests in tests (same reason as the existing code in
    server.py). Any malformed / non-ASCII Authorization value yields
    False (a clean 401 at the caller), never an exception
    (Security L-3)."""
    try:
        expected = "Basic " + base64.b64encode(
            f"{config.HF_UI_USERNAME}:{config.HF_UI_PASSWORD}".encode()
        ).decode()
        provided = request.headers.get("Authorization", "")
        return hmac.compare_digest(provided, expected)
    except Exception:
        return False


def _cookie_secure(request: Request) -> bool:
    """True when the request is actually HTTPS — directly
    (request.url.scheme) or via a TLS-terminating proxy advertising
    X-Forwarded-Proto. Setting Secure on a plain-HTTP dev deployment
    would make the session cookie unsendable. Consumes util.
    public_origin's scheme (rightmost comma entry of
    X-Forwarded-Proto, the same idiom _public_origin applies) —
    semantics unchanged from the former inline expression. (Themed
    review: the expression was duplicated verbatim in callback() +
    logout(); this helper is now the single owner.)"""
    scheme, _host, _port = public_origin(request)
    return scheme == "https"


# ---------------------------------------------------------------------------
# /api/auth router
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/auth")


@router.get("/status")
def status(request: Request) -> dict:
    """Auth-status probe: {"mode": "oidc"|"basic"|"open",
    "authenticated": bool, "user": {"sub","name","email"}|null}.

    AUTH-EXEMPT (like /api/health — the middleware must let it through):
    it is the endpoint the UI calls to learn which mode the app runs in
    BEFORE it can show anything. It reveals nothing to a caller who
    cannot present a valid cookie: in oidc mode an unauthenticated
    caller only gets mode:"oidc", authenticated:false; the user object
    is built exclusively from a VERIFIED id_token (claims may be
    missing -> the fields are null)."""
    if config.oidc_configured():
        mode = "oidc"
    elif config.HF_UI_USERNAME and config.HF_UI_PASSWORD:
        mode = "basic"
    else:
        mode = "open"
    user = None
    token = request.cookies.get(COOKIE_NAME)
    if token and mode == "oidc":
        try:
            claims = verify_id_token(token,
                                     client_id=config.HF_UI_OIDC_CLIENT_ID,
                                     issuer=config.HF_UI_OIDC_ISSUER)
            # Claims may be missing — .get() nulls them out.
            user = {"sub": claims.get("sub"),
                    "name": claims.get("name"),
                    "email": claims.get("email")}
        except OIDCError:
            user = None   # invalid/expired cookie -> unauthenticated
    return {"mode": mode, "authenticated": user is not None, "user": user}


@router.get("/login")
def login(request: Request) -> Response:
    """Start the authorization-code flow. 400 envelope when OIDC is not
    configured (the UI never links here in that mode, but the endpoint
    must refuse cleanly, not crash). Otherwise: mint + store `state`,
    302 redirect to the issuer's authorization endpoint with
    response_type=code, client_id, redirect_uri (explicit config value
    or derived from the request's public origin), state, scope=openid."""
    if not config.oidc_configured():
        return JSONResponse(status_code=400,
                            content={"error": "OIDC is not configured"})
    try:
        meta = load_oidc_metadata(config.HF_UI_OIDC_ISSUER)
    except OIDCError as e:
        # Upstream IdP failure (metadata unreachable / malformed) —
        # the single error envelope, scrubbed.
        return JSONResponse(status_code=502, content={"error": str(e)})
    state = _mint_state()
    redirect_uri = config.HF_UI_OIDC_REDIRECT_URI \
        or _public_origin(request) + "/api/auth/callback"
    params = urlencode({
        "response_type": "code",
        "client_id": config.HF_UI_OIDC_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "state": state,
        "scope": "openid",
    })
    url = meta["authorization_endpoint"] + "?" + params
    return RedirectResponse(url, status_code=302)


@router.get("/callback")
def callback(request: Request) -> Response:
    """End of the flow: validate `state` (unknown/expired -> 400
    envelope), exchange the code at the token endpoint (POST with
    grant_type/code/client_id/client_secret/redirect_uri), verify the
    id_token, set the session cookie, and 302-redirect to /. On ANY
    failure after state validation: 401 JSON envelope
    {"error": <scrubbed message>} (the browser shows the error page;
    the user retries login)."""
    code = request.query_params.get("code", "")
    state = request.query_params.get("state", "")
    try:
        _consume_state(state)
    except OIDCError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    if not config.oidc_configured():
        # A callback with a valid state but no config is misconfiguration
        # — refuse with the same envelope shape (state already consumed
        # above, so it cannot be replayed).
        return JSONResponse(status_code=401,
                            content={"error": "OIDC is not configured"})
    redirect_uri = config.HF_UI_OIDC_REDIRECT_URI \
        or _public_origin(request) + "/api/auth/callback"
    try:
        meta = load_oidc_metadata(config.HF_UI_OIDC_ISSUER)
        resp = requests.post(
            meta["token_endpoint"],
            data={"grant_type": "authorization_code",
                  "code": code,
                  "client_id": config.HF_UI_OIDC_CLIENT_ID,
                  "client_secret": config.HF_UI_OIDC_CLIENT_SECRET,
                  "redirect_uri": redirect_uri},
            timeout=_HTTP_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        body = resp.json()
    except Exception as e:
        # Broad on purpose (themed review endpoint-level tightening):
        # ANY failure on the exchange path — an OIDCError (metadata
        # fetch, including its negative-cache hit) or an unexpected
        # library exception — becomes the existing 401 envelope, never
        # a 500-class crash.
        return JSONResponse(status_code=401,
                            content={"error": _scrub(f"token exchange failed: {e}")})
    id_token = body.get("id_token") if isinstance(body, dict) else None
    if not id_token:
        return JSONResponse(status_code=401,
                            content={"error": "token response has no id_token"})
    try:
        claims = verify_id_token(id_token,
                                 client_id=config.HF_UI_OIDC_CLIENT_ID,
                                 issuer=config.HF_UI_OIDC_ISSUER)
        # PyJWT treats exp as an OPTIONAL claim, so a token WITHOUT exp
        # verifies fine and claims["exp"] used to KeyError (and a
        # string-typed exp TypeErrors on int()) OUTSIDE any try — both
        # escaped to a 500-class crash. Normalize to OIDCError at the
        # source (themed review: never a 500-class crash).
        exp = claims.get("exp")
        if not isinstance(exp, (int, float)):
            raise OIDCError("id_token has no usable numeric exp claim")
    except Exception as e:
        # ANY failure on the verification path — OIDCError or an
        # unexpected library exception — becomes the existing 401
        # envelope, never a 500 (themed review endpoint-level
        # tightening).
        return JSONResponse(status_code=401,
                            content={"error": _scrub(str(e))})

    # Cookie Max-Age == the token's remaining lifetime (exp was just
    # verified, so it is in the future): session lifetime == token
    # lifetime, and the cookie dies with the token.
    max_age = max(1, int(exp - time.time()))
    resp = RedirectResponse("/", status_code=302)
    resp.set_cookie(COOKIE_NAME, id_token, httponly=True, samesite="lax",
                    path="/", max_age=max_age,
                    secure=_cookie_secure(request))
    return resp


@router.post("/logout")
def logout(request: Request) -> JSONResponse:
    """Delete the session cookie (same attributes, Max-Age=0) and return
    {"ok": true}. NO AUTH required, deliberately: logging out a session
    that is already invalid is harmless (the cookie simply does not
    exist), and the CSRF cost of an unauthenticated cross-origin POST
    here is at worst forcing the user to log in again — denial of one
    click, no data access. (The CSRF origin guard in server.py covers
    this route too, as defense in depth.)"""
    resp = JSONResponse({"ok": True})
    # Mirrors the set-cookie attributes so the deletion targets the same
    # cookie (path + httponly + samesite + secure); Max-Age=0 expires it.
    resp.delete_cookie(COOKIE_NAME, path="/", httponly=True, samesite="lax",
                       secure=_cookie_secure(request))
    return resp


# ---------------------------------------------------------------------------
# The auth gate (registered in server.py in the slot the old Basic-only
# _auth_middleware used to occupy)
# ---------------------------------------------------------------------------

def _is_exempt(path: str) -> bool:
    """/api/health (today's exemption, unchanged) and /api/auth/* —
    the auth routes are exempt by DESIGN, not an oversight:
    /api/auth/status is the auth-exempt mode probe (see its docstring);
    /api/auth/login and /api/auth/callback are pre-authentication by
    nature (they are HOW a user obtains credentials — gating them
    would 401 the login flow itself); /api/auth/logout documents why
    it needs no auth. Their routes manage their own (lack of) auth."""
    return path == "/api/health" or path.startswith("/api/auth/")


def is_authenticated(request: Request) -> bool:
    """The middleware's own acceptance check — only MEANINGFUL in OIDC
    mode (config.oidc_configured() true): its sole caller is the auth
    gate, which consults it exclusively in the OIDC branch (the former
    server.index() caller was deleted with the gate-issued 302 —
    themed review). Non-OIDC modes have no OIDC session to check.

    In OIDC mode: True when the hfui_oidc_token cookie VERIFIES
    (verify_id_token against the issuer's JWKS — TTL-cached, so no
    per-request network call), or, when the Basic vars are ALSO set,
    when the `Authorization: Basic` header matches (the same
    escape-hatch path auth_middleware accepts).

    Gate-level backstop (themed review): ANY exception escaping the
    verification path that the OIDCError normalizers did not catch — a
    malformed IdP-served input, a raw library bug — fails CLOSED to
    False (unauthenticated -> the gate's 401) instead of escaping to a
    500-class crash. The logged message is SCRUBBED: exception text may
    embed secrets (the same reason workflows.py runs util.scrub_error
    over its job-failure logs)."""
    token = request.cookies.get(COOKIE_NAME)
    if token:
        try:
            verify_id_token(token,
                            client_id=config.HF_UI_OIDC_CLIENT_ID,
                            issuer=config.HF_UI_OIDC_ISSUER)
            return True
        except OIDCError:
            pass   # invalid/expired cookie -> Basic fallback below
        except Exception as e:
            # Backstop for the UNEXPECTED failure classes only:
            # OIDCError above keeps the escape-hatch fall-through for
            # the expected ones. Fails closed -> no bypass, and no
            # exception may escape to a 500-class crash.
            log.warning("id_token verification raised unexpectedly "
                        "(treated as unauthenticated): %s", _scrub(e))
            return False
    return bool(config.HF_UI_USERNAME and config.HF_UI_PASSWORD
                and _basic_header_ok(request))


async def auth_middleware(request: Request, call_next: Callable) -> Response:
    """The complete auth gate (registered in server.py in the slot the
    old _auth_middleware used to occupy; last-registered = outermost
    order is pinned by tests/unit/test_round13_pins.py).

    Semantics:
    - Exempt paths (/api/health, /api/auth/*) pass through unchanged.
    - OIDC configured (config.oidc_configured()): accepted exactly
      when is_authenticated(request) says so — a verifying
      hfui_oidc_token cookie OR (Basic vars also set) a matching
      `Authorization: Basic` header (the escape hatch keeps existing
      Basic-auth users and curl/API clients working alongside OIDC).
      Otherwise 401 {"error": "authentication required"} with
      WWW-Authenticate: Bearer realm="hf-ui". EXCEPTION: an
      unauthenticated `GET /` gets the 302 to /api/auth/login ISSUED BY
      THIS MIDDLEWARE itself (the browser's entry point gets the login
      flow, not a raw JSON 401 page) — issued here so GET / pays for
      JWT verification ONCE (themed review: the old pass-through had
      server.index() re-run the very same verification).
    - OIDC NOT configured: EXACTLY today's server.py Basic behavior —
      open mode passes through; Basic mode compares the header with
      hmac.compare_digest; a malformed / non-ASCII Authorization value
      yields a clean 401, never a 500 (Security L-3), with
      WWW-Authenticate: Basic realm="hf-ui".
    - The expected Basic header is computed PER REQUEST (config can
      change between requests in tests — same reason as the existing
      code in server.py).

    Note: server.py's CSRF origin-guard middleware stays separate and
    OUTERMOST (registered last -> runs first); it protects the
    POST/PUT/DELETE routes including /api/auth/logout — no change
    needed there."""
    if _is_exempt(request.url.path):
        return await call_next(request)

    if config.oidc_configured():
        # Offloaded to the anyio worker-thread pool ON PURPOSE (themed
        # review: event-loop offload): on a metadata/JWKS cache miss
        # (process start, every 15 min / 1 h) is_authenticated() does
        # BLOCKING requests.get(timeout=10) calls — run on the uvicorn
        # event loop they would freeze the WHOLE app (every other
        # in-flight request included) for up to ~20-40 s against a slow
        # or unreachable IdP. anyio is already a dependency via
        # FastAPI.
        if await anyio.to_thread.run_sync(
                lambda: is_authenticated(request)):
            return await call_next(request)
        # Unauthenticated `GET /`: the redirect IS the UX — the
        # browser's entry point gets the login flow (the IdP flow entry
        # point), not a raw JSON 401 page that would just render as an
        # error page. Issued HERE by the gate (themed review): the
        # verification already ran above, so GET / no longer pays for
        # JWT verification twice (middleware + server.index()). Only
        # "/" is special: every other unauthenticated path gets the
        # 401 Bearer challenge below.
        if request.url.path == "/":
            return RedirectResponse("/api/auth/login", status_code=302)
        return JSONResponse(status_code=401,
                            content={"error": "authentication required"},
                            headers={"WWW-Authenticate": 'Bearer realm="hf-ui"'})

    # OIDC not configured: today's Basic-only behavior, verbatim.
    if config.HF_UI_USERNAME and config.HF_UI_PASSWORD \
            and not _basic_header_ok(request):
        return JSONResponse(status_code=401,
                            content={"error": "authentication required"},
                            headers={"WWW-Authenticate": 'Basic realm="hf-ui"'})
    return await call_next(request)
