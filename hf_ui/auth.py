"""The app-wide auth gate (Arch Major-1, themed project-wide review).

`hf_ui/oidc.py` used to be TWO modules: this gate — the middleware
that guards every non-exempt request in EVERY auth mode — and the
OIDC flow. Arch Major-1 (themed project-wide review) split them:
the gate now lives HERE, the OIDC flow (issuer metadata + JWKS
discovery, key resolution, token verification, the
authorization-code state store, the /api/auth router) stays in
`hf_ui/oidc.py`.

The gate is configuration-driven and mode-agnostic — it enforces
whatever auth configuration the deployment carries (all-or-nothing
per mechanism):

- open (nothing configured): every request passes through.
- Basic (`HF_UI_USERNAME` + `HF_UI_PASSWORD` set): the
  `Authorization: Basic` header is compared with hmac.compare_digest
  against the expected header (computed PER REQUEST — config can
  change between requests in tests); a malformed / non-ASCII
  Authorization value yields a clean 401, never a 500 (Security L-3).
- OIDC (all three `HF_UI_OIDC_*` vars set): a verifying
  `hfui_oidc_token` cookie authenticates (verify_id_token against the
  issuer's JWKS — TTL-cached, so no per-request network call); when
  the Basic vars are ALSO set, a matching Basic header authenticates
  too — the OIDC+Basic escape hatch that keeps curl/API clients
  working alongside OIDC. Unauthenticated `GET /` gets the
  gate-issued 302 to /api/auth/login; every other unauthenticated
  path gets the 401 Bearer challenge.

Dependency direction (one-way, deliberately acyclic): THIS module
imports from `hf_ui/oidc.py` (gate -> flow) — `verify_id_token`,
`OIDCError`, `COOKIE_NAME`, and `scrub_oidc_message` (the gate's
backstop log needs the same scrubbing guarantee — imported rather than
duplicated, and shared LEGITIMATELY since Ponytail S2 renamed it from
`_scrub`: an underscore name says "private", and duplicating the
sanitizer is the drift the rename avoids). `hf_ui/oidc.py` NEVER
imports this module (grep-verifiable; tests/unit/test_arch_leaves.py
pins the no-underscore-import rule repo-wide).

Wiring: server.py registers `auth_middleware` in the slot the old
Basic-only `_auth_middleware` used to occupy; server.py's CSRF
origin-guard middleware stays separate and OUTERMOST (registered
last -> runs first) and covers the mutating routes including
POST /api/auth/logout, as defense in depth.
"""
import base64
import hmac
import logging
from collections.abc import Callable

import anyio
from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.responses import Response

from . import config

# Gate -> flow (one-way, Arch Major-1): the gate verifies the session
# cookie through the flow's verify_id_token, treats OIDCError as the
# expected failure class, reuses the flow's COOKIE_NAME, and logs
# through scrub_oidc_message so the backstop warning carries the same
# scrubbing guarantee as every message that escapes the flow. The
# sanitizer is shared by NAME (public since Ponytail S2), not copied.
from .oidc import COOKIE_NAME, OIDCError, scrub_oidc_message, verify_id_token

log = logging.getLogger("hf_ui.auth")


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
    except Exception:  # noqa: BLE001 — fail closed (Security L-3), never a 500
        return False


def _is_exempt(path: str) -> bool:
    """/api/health (today's exemption, unchanged) and /api/auth/* —
    the auth routes are exempt by DESIGN, not an oversight:
    /api/auth/status is the auth-exempt mode probe (see its docstring);
    /api/auth/login and /api/auth/callback are pre-authentication by
    nature (they are HOW a user obtains credentials — gating them
    would 401 the login flow itself); /api/auth/logout documents why
    it needs no auth. Their routes manage their own (lack of) auth."""
    return path == "/api/health" or path.startswith("/api/auth/")


def is_authenticated(request: Request) -> str | None:
    """The middleware's own acceptance check — only MEANINGFUL in OIDC
    mode (config.oidc_configured() true): its sole caller is the auth
    gate, which consults it exclusively in the OIDC branch (the former
    server.index() caller was deleted with the gate-issued 302 —
    themed review). Non-OIDC modes have no OIDC session to check.

    Returns the authenticated identity — the "actor" the audit log
    attributes to the request (audit.py) — or None when
    unauthenticated:
    - OIDC cookie verifies -> the id_token's `sub` claim (OIDC's
      stable user subject); a verified token WITHOUT a `sub` claim is
      attributed to the sentinel `oidc-nosub` (themed review,
      finding 6d: an authenticated user whose identity never reached
      the app must not be conflated with open-mode `anonymous`
      activity in the audit log);
    - when the Basic vars are ALSO set, a matching
      `Authorization: Basic` header (the escape-hatch path
      auth_middleware accepts) -> the configured HF_UI_USERNAME.

    In OIDC mode: authenticated when the hfui_oidc_token cookie
    VERIFIES (verify_id_token against the issuer's JWKS — TTL-cached,
    so no per-request network call), or, when the Basic vars are ALSO
    set, when the `Authorization: Basic` header matches (the same
    escape-hatch path auth_middleware accepts).

    Gate-level backstop (themed review): ANY exception escaping the
    verification path that the OIDCError normalizers did not catch — a
    malformed IdP-served input, a raw library bug — fails CLOSED to
    None (unauthenticated -> the gate's 401) instead of escaping to a
    500-class crash. The logged message is SCRUBBED: exception text may
    embed secrets (the same reason workflows.py runs util.scrub_error
    over its job-failure logs)."""
    token = request.cookies.get(COOKIE_NAME)
    if token:
        try:
            claims = verify_id_token(token,
                                    client_id=config.HF_UI_OIDC_CLIENT_ID,
                                    issuer=config.HF_UI_OIDC_ISSUER)
            # Finding 6d (themed review): an id_token that VERIFIES but
            # carries no `sub` claim is not "anonymous" — that's an
            # authenticated user whose identity never reached the app
            # (token validation is intact, so this is a
            # mis-attribution, not a security bypass). Attribute it to
            # a distinct sentinel so audit.log entries are never
            # conflated with open-mode anonymous activity.
            sub = claims.get("sub")
            return str(sub) if sub else "oidc-nosub"
        except OIDCError:
            pass   # invalid/expired cookie -> Basic fallback below
        except Exception as e:  # noqa: BLE001 — fail closed, never a 500
            # Backstop for the UNEXPECTED failure classes only:
            # OIDCError above keeps the escape-hatch fall-through for
            # the expected ones. Fails closed -> no bypass, and no
            # exception may escape to a 500-class crash.
            log.warning("id_token verification raised unexpectedly "
                        "(treated as unauthenticated): %s",
                        scrub_oidc_message(e))
            return None
    if config.HF_UI_USERNAME and config.HF_UI_PASSWORD \
            and _basic_header_ok(request):
        return config.HF_UI_USERNAME
    return None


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
        actor = await anyio.to_thread.run_sync(
                lambda: is_authenticated(request))
        if actor:
            # Audit attribution: the identity the gate just accepted
            # (the OIDC `sub` claim or the Basic username) rides along
            # on the request for the audit emissions in server.py.
            request.state.actor = actor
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
    # Audit attribution: the configured user in Basic mode, "anonymous"
    # in open mode (the documented attribution for unattributable
    # commands — see audit.py).
    request.state.actor = (config.HF_UI_USERNAME
                          if config.HF_UI_USERNAME else "anonymous")
    return await call_next(request)
