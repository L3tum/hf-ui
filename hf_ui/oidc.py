"""OIDC (OpenID Connect) login core — the authorization-code flow against
any standard IdP (Keycloak realm / Authentik / Authelia / ...).

Wave 1 of 2: this module is SELF-CONTAINED — issuer metadata discovery,
JWKS fetch, id_token verification, the authorization-code `state` store,
an APIRouter under /api/auth, and the complete auth gate (auth_middleware).
Wave 2 wires it into server.py (the middleware REPLACES
server._auth_middleware; the router is included on the app), the UI, and
__main__.py's Security H-1 bind-refusal.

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
  outermost (registered last -> runs first). It already protects the
  POST/DELETE routes, including POST /api/auth/logout, so no change is
  needed there.
"""
import base64
import hmac
import logging
import secrets
import threading
import time
from urllib.parse import urlencode, urlsplit

import jwt
import requests
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse

from . import config
from .util import scrub_error, scrub_secrets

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


def _cache_lookup(key: str, ttl: int):
    """(value, hit) — hit is True iff the entry exists and is younger
    than `ttl`."""
    with _oidc_cache_lock:
        ent = _oidc_cache.get(key)
    if ent is not None and time.time() - ent[0] < ttl:
        return ent[1], True
    return None, False


def _cache_store(key: str, value) -> None:
    with _oidc_cache_lock:
        _oidc_cache[key] = (time.time(), value)


# ---------------------------------------------------------------------------
# Error scrubbing
# ---------------------------------------------------------------------------

def _scrub(msg) -> str:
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
    parse failure (message scrubbed)."""
    key = "metadata:" + issuer
    value, hit = _cache_lookup(key, METADATA_TTL_SECONDS)
    if hit:
        return value
    url = issuer.rstrip("/") + "/.well-known/openid-configuration"
    try:
        resp = requests.get(url, timeout=_HTTP_TIMEOUT_SECONDS)
        resp.raise_for_status()
        doc = resp.json()
    except (requests.RequestException, ValueError) as e:
        raise OIDCError(_scrub(f"issuer metadata fetch failed: {e}")) from e
    for field in ("authorization_endpoint", "token_endpoint",
                  "jwks_uri", "issuer"):
        if not doc.get(field):
            raise OIDCError(_scrub(f"issuer metadata missing {field!r}"))
    _cache_store(key, doc)
    return doc


def fetch_jwks(jwks_uri: str) -> dict:
    """GET the issuer's JWKS document, TTL-cached (15 min). Returns
    {kid: key-entry-dict} over the raw `keys` array (kty/n/e or
    kty/x/y per RFC 7517). Raises OIDCError on fetch/parse failure."""
    key = "jwks:" + jwks_uri
    value, hit = _cache_lookup(key, JWKS_TTL_SECONDS)
    if hit:
        return value
    try:
        resp = requests.get(jwks_uri, timeout=_HTTP_TIMEOUT_SECONDS)
        resp.raise_for_status()
        doc = resp.json()
    except (requests.RequestException, ValueError) as e:
        raise OIDCError(_scrub(f"JWKS fetch failed: {e}")) from e
    keys = doc.get("keys")
    if not isinstance(keys, list) or not keys:
        raise OIDCError(_scrub("JWKS document has no keys"))
    result = {k.get("kid"): k for k in keys if k.get("kid")}
    if not result:
        raise OIDCError(_scrub("JWKS keys carry no kid"))
    _cache_store(key, result)
    return result


# ---------------------------------------------------------------------------
# Token verification
# ---------------------------------------------------------------------------

def _jwk_to_public_key(entry: dict):
    """RFC 7517 JWK -> cryptography public key object (RS256 or ES256
    only — the only two algorithms this module verifies)."""
    from cryptography.hazmat.primitives.asymmetric import ec, rsa
    kty = entry.get("kty")
    if kty == "RSA":
        n = int.from_bytes(base64.urlsafe_b64decode(entry["n"] + "="
                                                    * (-len(entry["n"]) % 4)),
                           "big")
        e = int.from_bytes(base64.urlsafe_b64decode(entry["e"] + "="
                                                    * (-len(entry["e"]) % 4)),
                           "big")
        return rsa.RSAPublicNumbers(e=e, n=n).public_key()
    if kty == "EC":
        # ES256 == ECDSA over P-256 (the only EC curve we support).
        x = int.from_bytes(base64.urlsafe_b64decode(entry["x"] + "="
                                                    * (-len(entry["x"]) % 4)),
                           "big")
        y = int.from_bytes(base64.urlsafe_b64decode(entry["y"] + "="
                                                    * (-len(entry["y"]) % 4)),
                           "big")
        return ec.EllipticCurvePublicNumbers(x=x, y=y,
                                             curve=ec.SECP256R1()).public_key()
    raise OIDCError(f"unsupported JWK kty: {kty!r}")


def verify_id_token(token: str, *, client_id: str, issuer: str) -> dict:
    """Verify a signed id_token against the issuer's JWKS.

    Resolves the signing key from the JWKS by the token's `kid` header
    (RS256 or ES256), then PyJWT verifies the signature plus `exp`,
    `aud` (== client_id) and `iss` (== issuer). Returns the claims dict
    on success; raises OIDCError (a ValueError subclass) with a
    SCRUBBED message on any failure — a malformed token or an unknown
    kid is a clean error, never a 500-class crash."""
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
        key = _jwk_to_public_key(entry)
        return jwt.decode(token, key, algorithms=["RS256", "ES256"],
                          audience=client_id, issuer=issuer)
    except (jwt.exceptions.PyJWTError, ValueError, TypeError) as e:
        raise OIDCError(_scrub(f"id_token verification failed: {e}")) from e


# ---------------------------------------------------------------------------
# Authorization-code `state` store
# ---------------------------------------------------------------------------

# Single-process assumption (docs/SECURITY.md): an in-memory dict is
# safe — the app is ONE process, so there is no cross-process state to
# share (the same reasoning as the rest of hf-ui's in-process caches).
_state_store: dict[str, float] = {}   # state value -> created_at (epoch s)
_state_store_lock = threading.Lock()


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
    of entropy) and return it."""
    _purge_expired_states()
    state = secrets.token_urlsafe(32)
    with _state_store_lock:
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
    """The request's PUBLIC origin (scheme://host[:port]) — the same
    idiom as server._csrf_origin_middleware's proxy path: when
    X-Forwarded-Host/-Proto are present (TLS-terminating reverse proxy),
    they name the public endpoint; the internal Host header only names
    the proxied hop. An implicit default port (80 http / 443 https) is
    omitted, the way urlsplit reports it."""
    proto = (request.headers.get("x-forwarded-proto") or "").strip().lower()
    xfh = (request.headers.get("x-forwarded-host") or "").strip()
    if xfh:
        # Multi-proxy chains comma-separate; the rightmost entry is the
        # proxy closest to us (server.py's origin guard uses the same
        # rule).
        p = urlsplit("//" + xfh.rsplit(",", 1)[-1].strip())
        host = (p.hostname or "").lower()
        port = p.port
    else:
        host = (request.url.hostname or "").lower()
        port = request.url.port
    scheme = proto or request.url.scheme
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


# ---------------------------------------------------------------------------
# /api/auth router
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/auth")


@router.get("/status")
def status(request: Request):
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
def login(request: Request):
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
def callback(request: Request):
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
    except (requests.RequestException, ValueError) as e:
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
    except OIDCError as e:
        return JSONResponse(status_code=401, content={"error": str(e)})

    # Cookie Max-Age == the token's remaining lifetime (exp was just
    # verified, so it is in the future): session lifetime == token
    # lifetime, and the cookie dies with the token.
    max_age = max(1, int(claims["exp"] - time.time()))
    # Secure only when the request is actually HTTPS (direct or via a
    # TLS-terminating proxy advertising X-Forwarded-Proto) — setting it
    # on a plain-HTTP dev deployment would make the cookie unsendable.
    secure = (request.url.scheme == "https"
              or (request.headers.get("x-forwarded-proto") or "").strip()
              .lower() == "https")
    resp = RedirectResponse("/", status_code=302)
    resp.set_cookie(COOKIE_NAME, id_token, httponly=True, samesite="lax",
                    path="/", max_age=max_age, secure=secure)
    return resp


@router.post("/logout")
def logout(request: Request):
    """Delete the session cookie (same attributes, Max-Age=0) and return
    {"ok": true}. NO AUTH required, deliberately: logging out a session
    that is already invalid is harmless (the cookie simply does not
    exist), and the CSRF cost of an unauthenticated cross-origin POST
    here is at worst forcing the user to log in again — denial of one
    click, no data access. (The CSRF origin guard in server.py covers
    this route too, as defense in depth.)"""
    secure = (request.url.scheme == "https"
              or (request.headers.get("x-forwarded-proto") or "").strip()
              .lower() == "https")
    resp = JSONResponse({"ok": True})
    # Mirrors the set-cookie attributes so the deletion targets the same
    # cookie (path + httponly + samesite + secure); Max-Age=0 expires it.
    resp.delete_cookie(COOKIE_NAME, path="/", httponly=True, samesite="lax",
                       secure=secure)
    return resp


# ---------------------------------------------------------------------------
# The auth gate (wave 2: REPLACES server._auth_middleware)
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
    """The middleware's own acceptance check, exported so
    server.index() can decide whether an unauthenticated browser gets
    302'd to /api/auth/login (OIDC mode) or the page as usual.

    In OIDC mode: True when the hfui_oidc_token cookie VERIFIES
    (verify_id_token against the issuer's JWKS — TTL-cached, so no
    per-request network call), or, when the Basic vars are ALSO set,
    when the `Authorization: Basic` header matches (the same
    escape-hatch path auth_middleware accepts). Non-OIDC modes return
    True unconditionally: there is no OIDC session to check, and the
    only caller (server.index) consults this exclusively in OIDC mode.
    """
    if not config.oidc_configured():
        return True
    token = request.cookies.get(COOKIE_NAME)
    if token:
        try:
            verify_id_token(token,
                            client_id=config.HF_UI_OIDC_CLIENT_ID,
                            issuer=config.HF_UI_OIDC_ISSUER)
            return True
        except OIDCError:
            pass   # invalid/expired cookie -> Basic fallback below
    return bool(config.HF_UI_USERNAME and config.HF_UI_PASSWORD
                and _basic_header_ok(request))


async def auth_middleware(request, call_next):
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
      unauthenticated `GET /` is passed through to the route —
      server.index() turns it into the 302 to /api/auth/login (the
      browser's entry point gets the login flow, not a raw JSON
      401 page).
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
        if is_authenticated(request):
            return await call_next(request)
        # Unauthenticated `GET /`: let the ROUTE handle it —
        # server.index() 302s to /api/auth/login (the IdP flow entry
        # point) using the very same verification (is_authenticated).
        # A raw 401 JSON envelope at the browser's entry point would
        # just render as an error page; the redirect IS the UX here.
        # Only "/" is special: every other unauthenticated path gets
        # the 401 Bearer challenge below.
        if request.url.path == "/":
            return await call_next(request)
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
