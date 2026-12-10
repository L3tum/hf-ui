"""FastAPI app: all routes + static UI."""
import logging
import os
import threading
import traceback
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import Request
from starlette.responses import Response

from . import auth, config, discovery, gguf, jobs, logbuf, oidc
from . import state as state_mod
from .reconcile import run_startup_reconciliation
from .records import BUSY_STATUSES, MUTATING_STATUSES, NOTE_MAX_LENGTH, ModelRecord, record_id_for
from .sizes import poll_hot_size, poll_record_size
from .sources import CIVITAI_BASES, get_source
from .sources.base import (
    REMOTE_LOOKUP_SEM,
    CandidatesError,
    RemoteLookupError,
    is_safe_model_path,
    slugify,
)
from .update_checks import check_record
from .util import public_origin, scrub_error
from .workflows import job_check_all, job_delete, job_download, job_import_all, job_make_hot

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# Logs tab backend (UI request): mirror every hf_ui.* record into an
# in-memory ring buffer served by GET /api/logs. Attached at import so
# startup reconciliation + every job's output is captured. The
# log-injection filter below is attached to this handler too — the UI
# renders log lines as text, but defense in depth is free here.
_ring_handler = logbuf.install()


class _LogInjectionFilter(logging.Filter):
    """Security L-NEW-1 (CWE-117): user/remote-controlled strings (model
    names, imported repo_id, Civitai API `name`) can carry CR/LF — a forged
    'ERROR:' line in the docker logs is trivial otherwise. Escape newlines
    in the rendered message (only when present, so the common path is free)."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if "\n" in msg or "\r" in msg:
            record.msg = msg.replace("\r", "\\r").replace("\n", "\\n")
            record.args = None
        return True


# Security L-NEW-1 (CWE-117): handler-level (not root-logger-level):
# a logger filter would not see records from the hf_ui.* child loggers.
for _handler in logging.getLogger().handlers:
    _handler.addFilter(_LogInjectionFilter())
_ring_handler.addFilter(_LogInjectionFilter())
_ring_handler = logbuf.install()
_ring_handler.addFilter(_LogInjectionFilter())

log = logging.getLogger("hf_ui.server")

# Truncation cap for HTTP 400 response error strings (named so the
# magic [:300] slice has a single owner — Linting N2; ERR_MESSAGE_MAX
# and BUSY/MUTATING_STATUSES moved with their consumers — Arch Major 2/4).
ERR_RESPONSE_MAX = 300  # HTTP 400 response `error` fields

# Security M-3: check_one performs a synchronous ~30 s remote call ON
# THE REQUEST PATH; N parallel check-one calls would pin all ~40 anyio
# worker threads. Bound the in-flight synchronous checks (same width as
# the check-all nested pool below) and refuse with 429 past the cap.
# Round-13 (Arch Medium-3) + themed review (Arch M1): the width comes
# from the shared WIDTH constant config.MAX_CONCURRENT_REMOTE_CALLS —
# THREE independent limiters (this _CHECK_SEM, the add/import
# REMOTE_LOOKUP_SEM in sources/base.py, and workflows.job_check_all's
# nested pool) are each built at that width (worst case ~3x width
# concurrent remote calls; each limiter enforces its own cap).
_MAX_CONCURRENT_CHECKS = config.MAX_CONCURRENT_REMOTE_CALLS
_CHECK_SEM = threading.Semaphore(_MAX_CONCURRENT_CHECKS)

# R6-P4 (Security M-3): the M-3 rationale now also covers the REMOTE
# portions of the add + import routes — Civitai's add-route resolve()
# (_search/fetch_model) and import-route metadata fetch are the same
# class of up-to-30 s synchronous remote call. An open-mode hostile
# LAN client opening >40 concurrent Civitai adds/imports would
# otherwise starve polling and every other route by pinning all ~40
# anyio worker threads. Same non-blocking acquire + 429 treatment as
# _CHECK_SEM. (HF paths make no remote calls and stay unbounded.)
# Round-13 (Arch Medium-3) + themed review (Arch M1): same WIDTH
# constant as _CHECK_SEM, but an INDEPENDENT limiter — REMOTE_LOOKUP_SEM
# enforces its own cap/429 posture separately from _CHECK_SEM (three
# independent limiters, each built at that width).
_MAX_CONCURRENT_REMOTE_LOOKUPS = config.MAX_CONCURRENT_REMOTE_CALLS
# The shared remote-lookup budget is sources.base.REMOTE_LOOKUP_SEM
# (imported above into this module's namespace); discovery.import_one()
# acquires the SAME object (Ponytail D-1/S-2: the _REMOTE_SEM alias is
# deleted).

# The app is open to unauthenticated use when NEITHER mechanism is
# configured: Basic auth needs BOTH HF_UI_USERNAME and HF_UI_PASSWORD
# set, OIDC login needs ALL THREE HF_UI_OIDC_* vars (config.
# oidc_configured()); a half-configured env of either kind is OFF.
if not config.auth_configured():
    log.warning(
        "hf-ui is running WITHOUT authentication. Set HF_UI_USERNAME and "
        "HF_UI_PASSWORD (HTTP Basic auth) or HF_UI_OIDC_ISSUER / "
        "HF_UI_OIDC_CLIENT_ID / HF_UI_OIDC_CLIENT_SECRET (OIDC login) in "
        "production. Do not expose the port to untrusted networks."
    )
# Security L3 (themed review): a non-https:// OIDC issuer makes the
# issuer metadata/JWKS fetches — the OIDC TRUST ANCHOR (whoever serves
# the JWKS decides whose signatures are accepted) — travel over
# plaintext and MITM-able on the path. Warning, not refusal:
# consistent with the warning-not-refusal startup style above (a local
# dev IdP over http may be deliberate).
if config.oidc_configured() \
        and not config.HF_UI_OIDC_ISSUER.startswith("https://"):
    log.warning(
        "hf-ui OIDC issuer %r is not https://: the issuer metadata/JWKS "
        "fetches (the OIDC trust anchor) are MITM-able over plaintext. "
        "Set HF_UI_OIDC_ISSUER to an https:// URL.",
        config.HF_UI_OIDC_ISSUER,
    )


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # Arch Major 2: the four startup passes now live in reconcile.py
    # (same order, one entry point).
    #
    # Arch Major-3 + Ponytail D1 (themed project-wide review): the
    # runner is LIFESPAN-SCOPED. Reconciliation runs FIRST — it settles
    # every record a previous shutdown left busy to `error` BEFORE any
    # new job can run — then the cycle's fresh runner is created. This
    # replaces the old runner.reset() re-open of the import-time global
    # (test-only scaffolding that lived in PRODUCTION code).
    run_startup_reconciliation()
    global runner
    runner = jobs.JobRunner(max_workers=2)
    yield
    # F2 / Arch M3: explicit shutdown path. Log anything in flight, stop
    # accepting new jobs, and do NOT wait out multi-hour downloads: the
    # pool workers are daemon threads (see jobs.py), so the process exits
    # promptly and `docker stop` no longer pays the full stop-timeout.
    # Interrupted records are reconciled to `error` on next startup.
    in_flight = runner.running_keys()
    if in_flight:
        log.warning("shutting down with %d in-flight job(s): %s "
                    "(records will be marked `error` on next startup)",
                    len(in_flight), in_flight)
    runner.shutdown(wait=False)


app = FastAPI(title="hf-ui", lifespan=_lifespan,
              # L-NEW-1: the interactive API docs / OpenAPI schema would be
              # a click-playground for the destructive endpoints in open
              # mode; the README documents the API.
              docs_url=None, redoc_url=None, openapi_url=None)
# OIDC auth routes (/api/auth/status|login|callback|logout) — the
# router carries its own prefix (oidc.router = APIRouter(prefix=
# "/api/auth")). Included unconditionally: the routes self-refuse
# (400 envelope) when OIDC is not configured, so open/Basic-mode
# deployments keep their route table minus nothing and gain only the
# mode probe.
app.include_router(oidc.router)
# Arch Major-3 + Ponytail D1 (themed project-wide review): lifespan-
# scoped runner slot — created per app lifecycle in _lifespan startup.
# Module import no longer spawns the runner's two daemon worker threads
# before an event loop exists, and each lifespan cycle gets a fresh
# runner, which is what made the old test-only JobRunner.reset()
# scaffolding (in PRODUCTION code) unnecessary. The slot keeps the
# LAST instance after shutdown (already closed) so session-end
# shutdown in tests is a safe no-op. Deliberately NO create_app()
# factory: the routes below register against this module-level `app`
# at import time (@app.get(...)-style decorators), so a factory with
# no per-instance state would be pure indirection.
runner: jobs.JobRunner | None = None


@app.exception_handler(HTTPException)
def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Arch M5: single error envelope {"error": ...} for every HTTPException
    (FastAPI's default renders {"detail"}); app-returned JSONResponses
    already use {"error"}."""
    return JSONResponse(status_code=exc.status_code,
                        content={"error": exc.detail}, headers=exc.headers)


@app.exception_handler(RequestValidationError)
def _request_validation_exception_handler(
        request: Request, exc: RequestValidationError) -> JSONResponse:
    """R12-TestsM3 (round-12 review, Tests Major-3): a NON-OBJECT JSON
    body (e.g. POST /api/models with [1,2,3]) fails pydantic's model
    validation and used to fall through to FastAPI's DEFAULT 422
    rendering — {"detail": [...]}, the ONLY error shape in the app
    without the single {"error": ...} envelope every other error path
    emits (tests/api/test_error_envelope.py's module docstring recorded
    that exclusion as 'framework-level, out of scope'; R12 closes it).
    Flatten pydantic's errors() messages into the envelope (loc-aware:
    "name: String should have at most 256 characters" — the loc
    elements after the 'body'/'path'/... routing prefix name the
    offending field; the pre-R12 default rendering also exposed the
    field name, and tests/api/test_round11_pins.py's length-cap pins
    assert on it).

    (Starlette dispatches on the most specific registered handler by
    walking the exception's MRO, so a RequestValidationError resolves
    to THIS handler rather than the catch-all Exception handler below
    — regardless of registration order.)"""
    msgs = []
    for d in exc.errors():
        if not isinstance(d, dict):
            msgs.append(str(d))
            continue
        loc_parts = [str(p) for p in (d.get("loc") or [])]
        # Drop the routing prefix ('body' for request bodies) — it
        # names the transport slot, not the field.
        if loc_parts and loc_parts[0] in ("body", "path", "query", "header"):
            loc_parts = loc_parts[1:]
        prefix = ".".join(loc_parts)
        msg = d.get("msg", str(d))
        msgs.append(f"{prefix}: {msg}" if prefix else msg)
    return JSONResponse(status_code=422,
                        content={"error": "; ".join(msgs)
                                 or "invalid request body"})


@app.exception_handler(Exception)
def _unhandled_exception_handler(
        request: Request, exc: Exception) -> JSONResponse:
    """Round-7 Arch m-1: an unhandled (non-HTTPException) error used to fall
    through to Starlette's plain-text 'Internal Server Error' response, which
    broke the single {"error": ...} envelope. The real traceback goes to the
    server log; the client gets the envelope with a generic message (no
    internals leaked).

    Security M-2: the traceback text is scrubbed before it lands in the
    server log — exception text can embed container paths / the Civitai
    API key / HF token, and every other error path already runs
    util.scrub_error."""
    # Starlette invokes this handler on a threadpool thread, OUTSIDE the
    # except-block context — log.exception()'s implicit sys.exc_info()
    # would be empty there (verified empirically on starlette 1.10);
    # pass `exc` explicitly so the real traceback lands in the server log.
    # The single-arg format_exception(exc) reads exc.__traceback__
    # directly (the sys.exc_info() form would be empty in this context).
    log.error("unhandled exception on %s %s:\n%s", request.method,
              request.url.path,
              scrub_error("".join(traceback.format_exception(exc))))
    return JSONResponse(status_code=500, content={"error": "internal server error"})


STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


MAX_BODY_BYTES = 1024 * 1024   # L-NEW-6: every legitimate body is tiny JSON


@app.middleware("http")
async def _body_size_middleware(request: Request, call_next: Callable) -> Response:
    """L-NEW-6: FastAPI has no built-in request-body size limit. A
    credential-less (open-mode) client could otherwise pin an anyio
    worker by uploading a multi-GB body — amplifying the accepted DoS
    class. All real bodies here are a few hundred bytes; cap at 1 MB.

    Security M-1: chunked bodies carry no Content-Length header, so
    they BYPASS the cap — Starlette would accumulate the ENTIRE body
    in memory before JSON parsing (unbounded growth -> OOM -> all
    in-flight downloads abandoned). Chunked bodies are now rejected
    with 411 before anything is read; every legitimate JSON client
    sends Content-Length."""
    # Security M-1: reject at the very top of request handling, without
    # calling call_next (the body must never be read/accumulated).
    if request.headers.get("transfer-encoding"):
        return JSONResponse(
            status_code=411,
            content={"error": "chunked transfer-encoding is not supported; send Content-Length"},
        )
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BODY_BYTES:
        return JSONResponse(
            status_code=413,
            content={"error": "request body too large"},
        )
    return await call_next(request)


# Security L-2: registration order is load-bearing: last-registered is
# outermost (runs first) — auth must run before the body cap so
# unauthenticated oversized requests get 401, not 413, and the CSRF
# origin guard below (registered last) stays outermost so a
# cross-origin mutating request is refused before any auth logic.
# The gate itself is auth.auth_middleware (single owner =
# hf_ui/auth.py — Arch Major-1, themed project-wide review; the old
# Basic-only _auth_middleware was deleted here when the OIDC core
# was wired in, and the gate later moved OUT of oidc.py into its own
# module): three modes — open (nothing configured: pass
# through), Basic (both HF_UI_USERNAME/HF_UI_PASSWORD set: header
# compare), OIDC (all three HF_UI_OIDC_* vars set: verified id_token
# cookie, plus the Basic header as an escape hatch when both
# mechanisms are configured). The exemption set is its own:
# /api/health + /api/auth/*.
app.middleware("http")(auth.auth_middleware)


@app.middleware("http")
async def _csrf_origin_middleware(
        request: Request, call_next: Callable) -> Response:
    """R8-SecF1 (CSRF): a malicious web page can fire CORS-'simple'
    body-less POSTs at the mutating routes (/hot, /unhot, /update,
    check-one, check-all) with NO preflight — in open mode that is a
    cross-origin hot-copy-delete / disk-fill vector against the default
    (credential-less) configuration (empirically demonstrated in the
    round-8 security re-review). JSON-body POSTs (add/import) and
    DELETEs already require a preflight the server never answers, so
    the exploitable surface is exactly the body-less routes.

    Guarded methods: POST, DELETE, and PUT. The PUT addition covers
    PUT /api/models/{id}/note — a JSON-body PUT can never be
    CORS-simple (the browser preflight blocks it), so the guard covers
    it explicitly as belt-and-suspenders, keeping "every mutating
    method under /api/ is origin-guarded" true for the next mutating
    method that appears.

    Same-origin requests (the bundled UI) carry an Origin whose
    host:port matches the Host header; non-browser API clients (curl)
    send no Origin at all. Only a browser issuing a CROSS-origin
    request sends a mismatched Origin — reject exactly that case.
    Registered last -> outermost (runs first): a cross-origin
    mutating request is refused before auth/body logic (this also
    covers POST /api/auth/logout as defense in depth).
    When fronted by a TLS-terminating reverse proxy, the expected
    host:port comes from X-Forwarded-Host/-Proto (the public endpoint)
    instead of the internal Host header.
    """
    if request.method in ("POST", "PUT", "DELETE") \
            and request.url.path.startswith("/api/"):
        origin = request.headers.get("origin")
        if origin:
            try:
                o = urlsplit(origin)
                # R11-SecL1: fail closed on origins the host:port
                # comparison below can never validate explicitly:
                # a SCHEMELESS origin ("//testserver" — urlsplit leaves
                # scheme == "") and an EXPLICIT port 0 ("http://host:0";
                # urlsplit's port is 0, not None, and `0 or default`
                # below would normalize it to 80/443) both slipped past
                # the port-mismatch logic and compared as host-only
                # matches. urlsplit('http://host').port is None, so the
                # `is not None and == 0` test fires only for an
                # explicitly written port 0.
                if o.scheme not in ("http", "https") or \
                        (o.port is not None and o.port == 0):
                    log.warning("csrf origin mismatch (malformed origin): %r",
                                origin)
                    return JSONResponse(
                        status_code=403,
                        content={"error": "cross-origin mutating request rejected"},
                    )
                # Both sides may omit a default port (Starlette URL.port is
                # None for implicit ports) — normalize before comparing.
                o_port = o.port or (443 if o.scheme == "https" else 80)
            except ValueError:
                # R10-S1: urlsplit().port raises ValueError for an
                # out-of-range ("http://x:99999") or non-numeric
                # ("http://x:abc") port — fail closed to the same 403
                # instead of escaping to the last-resort 500 handler.
                return JSONResponse(
                    status_code=403,
                    content={"error": "cross-origin mutating request rejected"},
                )
            # Behind a TLS-terminating reverse proxy the browser's
            # Origin reflects the PUBLIC origin (https://site.tld:443)
            # while request.url only reflects the internal hop
            # (http://127.0.0.1:8080, or Caddy's default upstream Host
            # rewrite) - a straight comparison 403s legitimate UI
            # traffic. Proxies advertise the public endpoint via
            # X-Forwarded-Host/-Proto (Caddy sets both automatically; so
            # does the standard nginx snippet): when present, compare
            # the Origin against THOSE. A browser can never forge these
            # on the cross-origin requests this guard exists to stop:
            # X-Forwarded-Host is not a CORS-safelisted request header,
            # so a cross-origin fetch that sets it triggers a preflight
            # this server never answers and the request never reaches
            # us. Unproxied requests carry no X-Forwarded-Host and keep
            # the plain Host comparison.
            # The expected side is the request's PUBLIC origin via
            # util.public_origin — the single owner of the
            # X-Forwarded-Proto/-Host derivation (themed review,
            # Arch M1 / Bugs LOW-1: the middleware's former copy read
            # X-Forwarded-Proto WITHOUT the comma-split the oidc
            # helpers applied, so an "http, https" chain with a
            # portless X-Forwarded-Host normalized to different ports
            # (80 vs 443) and 403ed legitimate UI traffic; and an
            # out-of-range X-Forwarded-Host port raised ValueError
            # outside any guard -> 500 on a mutating route). A
            # malformed forwarded port degrades to the direct request
            # origin inside the helper (warning logged there); the
            # Origin side above keeps its own fail-closed 403
            # (R10-S1 / R11-SecL1).
            scheme, expected_host, forwarded_port = public_origin(request)
            expected_port = forwarded_port or (
                443 if scheme == "https" else 80)
            if (not o.hostname
                    or o.hostname.lower() != expected_host
                    or o_port != expected_port):
                return JSONResponse(
                    status_code=403,
                    content={"error": "cross-origin mutating request rejected"},
                )
    return await call_next(request)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _record_or_404(mid: str) -> dict:
    rec = state_mod.store().get(mid)
    if rec is None:
        raise HTTPException(404, "model not found")
    return rec


def _queue_model_job(mid: str, job: Callable[..., None], *args: Any) -> JSONResponse:
    """Busy-guard + submit pattern shared by the delete / make-hot / update
    routes (Ponytail S1: the guard + submit block was repeated three
    times verbatim).
    202 + queued, or 202 + queued:false when the runner refuses
    (Arch m6: say WHY — busy vs shutting-down), or 409 while busy.
    """
    rec = _record_or_404(mid)
    if rec.get("status") in BUSY_STATUSES:
        return JSONResponse(status_code=409,
                            content={"error": f"model is busy ({rec['status']})"})
    if not runner.submit(mid, job, *args):
        reason = ("job already running" if mid in runner.running_keys()
                  else "server is shutting down")
        return JSONResponse(status_code=202,
                            content={"queued": False, "reason": reason})
    return JSONResponse(status_code=202, content={"queued": True, "id": mid})


def _enrich(record: ModelRecord) -> ModelRecord:
    """Fill in size bytes for records whose size is not yet known.
    Perf H1: live walks are TTL-cached (POLL_SIZE_TTL_SECONDS
    window, kept above the UI poll interval — see that constant) so UI
    polling does not re-walk a growing download on every poll.

    Prefer sizes persisted by jobs on completion (H6). None = "not yet
    measured" → compute live (TTL-cached); a persisted 0 is a measured
    zero and is used as-is (no re-walk on every poll, Perf F10).

    Also exposes `busy` (Ponytail N1: the UI no longer mirrors
    BUSY_STATUSES in JavaScript — single source of truth stays in
    Python)."""
    out = dict(record)
    out["busy"] = record.get("status") in BUSY_STATUSES
    sz = record.get("size_bytes")
    out["size_bytes"] = sz if sz is not None else poll_record_size(record)
    if record.get("hot"):
        hsz = record.get("hot_size_bytes")
        out["hot_size_bytes"] = hsz if hsz is not None else poll_hot_size(record)
    return out




# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# L-NEW-2 / R8-ArchM2: the reserved-infrastructure-path check lives in
# config.py (leaf module that owns the path constants) so the JOB layer
# (sources/huggingface.py start_download / start_delete) can re-check it
# too — an app-assembly-module helper was unimportable from there
# without a cycle.


@app.get("/")
def index() -> FileResponse:
    # The OIDC-mode unauthenticated-browser 302 to /api/auth/login is
    # issued by auth.auth_middleware ITSELF (single owner of the gate —
    # themed review: the gate already ran the verification, so this
    # route used to run the SAME verification a second time). By the
    # time this route runs, the caller is either authenticated or the
    # mode is non-OIDC: open mode serves the page directly; Basic
    # mode's middleware 401s unauthenticated requests before this
    # route runs.
    # L-NEW-7: clickjacking overlay on the static UI (open mode); the UI
    # has no external assets, so the CSP only whitelists self + inline.
    # R6-Sec-L3: object-src 'none' blocks <object>/<embed> plugin
    # injection; base-uri + form-action 'self' pin <base> rewrites and
    # form submission targets.
    # Security L-NEW-2 (round 7): nosniff stops the browser from
    # MIME-sniffing the response body into another content type.
    return FileResponse(os.path.join(STATIC_DIR, "index.html"),
                        headers={"X-Frame-Options": "DENY",
                                 "X-Content-Type-Options": "nosniff",
                                 "Content-Security-Policy":
                                     "default-src 'self'; "
                                     "script-src 'unsafe-inline'; "
                                     "style-src 'unsafe-inline'; "
                                     "object-src 'none'; "
                                     "base-uri 'self'; "
                                     "form-action 'self'"})


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


class AddModelRequest(BaseModel):
    # R11-SecL4 + round-13 (Security LOW-2): explicit length caps on
    # EVERY field — `source` and `include` were unbounded before
    # round-13 (a multi-MB `source`/`include` string was the widest
    # single field in the schema). The caps document intent + fail
    # earlier with a pydantic 422 (the 1 MB body cap already bounds
    # these in practice; the caps make the per-field contract visible).
    source: str = Field(max_length=64)
    name: str | None = Field(default=None, max_length=256)
    local_dir: str | None = Field(default=None, max_length=1024)
    # Comma-separated file patterns (the only form the UI / API users send;
    # the list form was unused and undocumented — removed, Ponytail S2).
    include: str | None = Field(default=None, max_length=1024)
    # HF git revision (branch / tag / PR ref) to track; None = default
    # branch. Round-14 review (script parity): the old download script
    # used --revision for branch downloads (e.g. 'main-gs128'). One
    # record per repo: re-adding the same repo at another revision 409s
    # (delete + re-add to switch).
    revision: str | None = Field(default=None, max_length=256)
    # User's free-form note about the model (what it's for / what makes
    # it special). Source-agnostic: works for HF and Civitai alike, so
    # unlike local_dir/include/revision there is no per-source refusal
    # logic. None = no note. The cap is records.NOTE_MAX_LENGTH (one
    # constant shared with SetNoteRequest — Ponytail N3).
    note: str | None = Field(default=None, max_length=NOTE_MAX_LENGTH)


@dataclass(frozen=True, slots=True)
class AddRefusal:
    """An expected add precondition failure: the human-readable
    reason (byte-identical to the old inline-route error text) + the
    HTTP status code the route maps it to.

    Arch Major-2 (themed project-wide review): the same idiom as
    discovery.ImportRefusal — the code rides with the reason AT THE
    SOURCE, so renaming a message can never change a status code
    (Arch Medium-4 rationale).

    Two fields beyond ImportRefusal's (reason, status_code): they
    carry the add route's two NON-ENVELOPE response shapes, which
    the old inline route returned verbatim and the thin route renders
    byte-identically to today's:

    - ``candidates``: the 409 ambiguous-search body
      ``{"candidates": [...]}`` (the Civitai name search matched
      several models) — NOT the ``{"error": ...}`` envelope, so it
      rides as its own field; ``reason`` is never rendered in that
      branch.
    - ``id``: present ONLY on the 503 shutdown refusal — that body
      is ``{"id": mid, "error": ...}`` (the settled record's id,
      which the client needs to inspect it), again a non-envelope
      shape."""

    reason: str
    status_code: int
    candidates: list | None = None   # the 409 ambiguous-search shape
    id: str | None = None            # ONLY on the 503 shutdown refusal


def add_one(*, source: str, name: str | None, local_dir: str | None,
            include: str | None, revision: str | None,
            note: str | None) -> tuple[dict | None, AddRefusal | None]:
    """Add (track + queue the download of) ONE model — the operation
    core POST /api/models delegates to (Arch Major-2, themed
    project-wide review).

    Same idiom as discovery.import_one(): plain-value parameters (no
    framework Request objects), never raises for an expected
    precondition; returns ``(record, None)`` on success — the
    upserted record dict, ALSO in the concurrent-add case where
    runner.submit() refused because a sibling add already holds the
    job key (that in-flight job runs the download) — or
    ``(None, refusal)`` where refusal is an ``AddRefusal``:
    ``refusal.status_code`` rides with the reason AT THE SOURCE
    (Arch Medium-4 rationale: renaming a message can never change a
    status code) and ``refusal.candidates`` / ``refusal.id`` carry
    the add route's two non-envelope bodies (see AddRefusal).

    ``include`` is the raw comma-separated pattern string the request
    carried (parsed here exactly like the old inline route did);
    ``name`` / ``local_dir`` / ``revision`` / ``note`` are the raw
    request values (None allowed), normalized here exactly like the
    old route did.
    """
    # R11-PonytailD4-API: the torrent special-case ('planned, not yet
    # implemented') is gone — source="torrent" is not a registered
    # source id, so it falls into the generic unknown-source 400 below
    # like any other unregistered id (single rejection path).
    # Ponytail S3 (round-12 pass re-review): unified with the other
    # call sites — get_source() is the ONE source-lookup path (its
    # ValueError carries the same "unknown source: ..." message the old
    # membership check hand-built, now scrubbed like every other error
    # response).
    try:
        src = get_source(source)
    except ValueError as e:
        return None, AddRefusal(
            reason=scrub_error(str(e))[:ERR_RESPONSE_MAX], status_code=400)

    # Old inline-route semantics (`include = None; if req.include:
    # include = [...] or None`) in one expression: a falsy raw value
    # (None or "") parses to [] -> None, so include="" behaves exactly
    # like omitting the field.
    include = [p.strip() for p in (include or "").split(",") if p.strip()] or None

    # H1: containment check on the client-supplied destination. huggingface_hub
    # applies no sandboxing to local_dir, and the remote repo controls file
    # names + content, so only paths inside the managed roots are allowed.
    local_dir = (local_dir or "").strip() or None
    # A RELATIVE local_dir is resolved against $MODEL_ROOT instead of
    # erroring out (UI request): the process CWD is an arbitrary
    # container path, so a bare "gguf/my-model" was previously refused
    # by the containment check (realpath(CWD-relative) is under neither
    # root). The natural reading of a relative destination is "under the
    # models root" — normalize here, at the single entry point, so the
    # record stores an absolute path and every downstream consumer
    # (snapshot_download local_dir=, start_delete's rmtree guard) sees
    # the same resolved location.
    if local_dir is not None and not os.path.isabs(local_dir):
        local_dir = os.path.join(config.MODEL_ROOT, local_dir)
    # R11-BugsL3: a local_dir sent with a non-Hugging-Face source was
    # silently ignored (CivitaiSource.start_download never reads
    # local_dir) — the record would track a model whose files land in
    # $CIVITAI_DIR_COLD, not where the client pointed. Refuse with 400
    # instead of ignoring (before any remote lookup, so this path is
    # fully offline).
    if local_dir is not None and source != "huggingface":
        return None, AddRefusal(
            reason="local_dir is only supported for Hugging Face models",
            status_code=400)
    # R12-BugsL1 (Bugs LOW-1): include patterns reach ONLY
    # HuggingFaceSource.start_download's allow_patterns —
    # CivitaiSource.start_download never reads them, so the record used
    # to CLAIM a filter was in effect when nothing was filtered (the
    # same silent-ignore class R11-BugsL3 fixed for local_dir). Refuse
    # with 400 instead of ignoring (before any remote lookup, so this
    # path is fully offline, like the local_dir refusal above).
    if include is not None and source != "huggingface":
        return None, AddRefusal(
            reason="include is only supported for Hugging Face models",
            status_code=400)
    # Round-14 review: same silent-ignore refusal class as local_dir /
    # include — Civitai has no revision concept, so refuse before any
    # remote lookup (fully offline path).
    revision = (revision or "").strip() or None
    if revision is not None and source != "huggingface":
        return None, AddRefusal(
            reason="revision is only supported for Hugging Face models",
            status_code=400)
    if local_dir and not is_safe_model_path(local_dir):
        return None, AddRefusal(
            reason="local_dir must resolve to a path under "
                   "$MODEL_ROOT or $HOT_MODEL_ROOT", status_code=400)
    if local_dir and config.is_reserved_model_path(local_dir):
        # L-NEW-2: reserved infrastructure sub-paths are not model dirs.
        return None, AddRefusal(
            reason="local_dir must not be under hf-ui's own "
                   "state/civitai/cache sub-paths", status_code=400)

    name = (name or "").strip()
    if not name:
        return None, AddRefusal(reason="name is required", status_code=400)

    # R6-P4 (Security M-3): resolve() is the route's only remote call
    # for Civitai (up-to-30 s synchronous _search/fetch_model).
    # Non-blocking acquire — refuse with 429 instead of pinning another
    # anyio worker. The HF path does no remote call -> no sem.
    # R8-ArchM1: derive from the CIVITAI_BASES registry (the single
    # source of truth in sources/base.py) — a third Civitai host added
    # there must not silently lose the R6-P4 bounding here.
    remote_lookup = source in CIVITAI_BASES
    if remote_lookup and not REMOTE_LOOKUP_SEM.acquire(blocking=False):
        return None, AddRefusal(
            reason="too many concurrent adds in flight; retry shortly",
            status_code=429)
    try:
        meta = src.resolve(name)
    except CandidatesError as e:
        # The 409 ambiguous-search body is {"candidates": [...]} — the
        # NON-ENVELOPE shape AddRefusal.candidates carries (reason is
        # never rendered in this branch).
        return None, AddRefusal(reason="", status_code=409,
                                candidates=e.candidates)
    except RemoteLookupError as e:
        # Arch Minor 3: sources surface remote lookup failures as
        # RemoteLookupError (one exception type, library-agnostic).
        log.warning("resolve failed (remote): %s", e)
        return None, AddRefusal(
            reason=scrub_error(f"remote lookup failed: {e}")[:ERR_RESPONSE_MAX],
            status_code=400)
    except (ValueError, RuntimeError, KeyError) as e:
        # F6: KeyError = malformed upstream response (e.g. Civitai JSON
        # missing `id`) -> clean 400, not a 500.
        return None, AddRefusal(
            reason=scrub_error(str(e))[:ERR_RESPONSE_MAX], status_code=400)
    finally:
        # R6-P4: release only what was acquired (the HF path skips).
        if remote_lookup:
            REMOTE_LOOKUP_SEM.release()

    st = state_mod.store()
    if source == "huggingface":
        mid = record_id_for(source, repo_id=meta["repo_id"])
    else:
        mid = record_id_for(source,
                            civitai_model_id=meta["civitai_model_id"],
                            slug=slugify(meta.get("name") or ""))
    if st.get(mid):
        return None, AddRefusal(
            reason=f"model already tracked: {mid}", status_code=409)

    # R6-B5 record-id dedup scan (moved to discovery.find_civitai_twin —
    # R12-ArchM2): a remote rename (same civitai_model_id, new
    # name/slug) would slip past st.get(mid) and download the same
    # model twice under a second id. "Same source" means ANY Civitai
    # host (R11-BugsI1). The scan reads no `files`, so the strip_files
    # view list_models uses suffices (R12-D1).
    cid = meta.get("civitai_model_id")
    if cid is not None and discovery.find_civitai_twin(
            st.models(strip_files=True), cid):
        return None, AddRefusal(
            reason=f"model already tracked (civitai model id {cid})",
            status_code=409)

    rec = state_mod.new_record(
        id=mid,
        source=source,
        local_dir=local_dir,
        include=include,
        revision=revision,
        note=note,
        **meta,
    )
    st.upsert(rec)
    if not runner.submit(mid, job_download, mid):
        # F3: submit() returns False for TWO reasons — runner closed
        # (terminal) vs a job with the same key already in flight (two
        # concurrent adds of the same NEW model both passed the
        # st.get(mid) 409 check before either upserted). Same disambiguation
        # as _queue_model_job: the same-key case is 202 — the concurrent
        # request's job will run the download.
        # Arch M5 (status note): the two refusal statuses differ on
        # purpose — add-route refusal is TERMINAL (the record was just
        # created and the job can never run, so the user must re-add:
        # 503), while queue-route refusal is TRANSIENT (the record exists
        # and the same operation can simply be retried once the runner
        # is healthy: 202 + queued:false).
        if mid in runner.running_keys():
            log.info("%s: download already in flight (concurrent add)", mid)
            return rec, None
        # Arch m6: if the runner refused (shutting down), settle the record
        # now instead of leaving it "pending" until the next boot's
        # reconciliation marks it error.
        state_mod.store().update(
            mid, status="error",
            message="server is shutting down; re-add the model",
            error="job queue closed")
        return None, AddRefusal(reason="server is shutting down; re-add the model",
                               status_code=503, id=mid)
    log.info("queued download: %s (%s)", mid, source)
    return rec, None


@app.post("/api/models", status_code=202)
def add_model(req: AddModelRequest) -> Response:
    """POST /api/models — thin adapter over ``add_one()`` (Arch Major-2,
    themed project-wide review): unpack the request into plain values,
    call the core, render the ``(record, refusal)`` pair into the HTTP
    envelope. The route carries no add logic of its own anymore; the
    responses are byte-identical to the old inline body for every
    input (202 ``{"id": ...}`` on success incl. the concurrent-add
    case; 400/409/429 ``{"error": ...}`` refusals; 409
    ``{"candidates": [...]}`` ambiguous search; 503
    ``{"id": ..., "error": ...}`` shutdown refusal)."""
    rec, refusal = add_one(source=req.source, name=req.name,
                           local_dir=req.local_dir, include=req.include,
                           revision=req.revision, note=req.note)
    if rec is not None:
        return {"id": rec["id"]}
    if refusal.candidates is not None:
        return JSONResponse(status_code=409,
                            content={"candidates": refusal.candidates})
    body = ({"id": refusal.id, "error": refusal.reason} if refusal.id
            else {"error": refusal.reason})
    return JSONResponse(status_code=refusal.status_code, content=body)


@app.post("/api/normalize-gguf")
def normalize_gguf() -> dict:
    """Round-14 review (script parity): create the stable-name symlinks
    (model.gguf / mmproj.gguf / draft.gguf) in every directory under
    $MODEL_ROOT/gguf — the old download script's link_gguf_subfolders.

    Synchronous (documented exception, same class as the unhot route):
    a purely local one-level walk + pattern match, no remote calls, no
    per-model busy state — queueing it would buy nothing. Idempotent:
    re-runs report unchanged links instead of rewriting them. A
    destination that exists as a REAL file is skipped, never clobbered.
    """
    return gguf.normalize_gguf_folders()


@app.get("/api/models")
def list_models() -> dict:
    st = state_mod.store()
    models = []
    # Perf H1: st.models() does a full copy.deepcopy of every record on
    # each call — fetch ONCE and reuse for both the tracked-set
    # derivation (discovery.tracked_sets) and the loop below (the dict
    # is only read, so this is a pure win).
    # Perf P1: files[] is now stripped by the store view; GET /api/models/{id} is full.
    records = st.models(strip_files=True)
    sets = discovery.tracked_sets(records)
    for rec in records.values():
        models.append(_enrich(rec))
    return {"models": models,
            "discovered": discovery.discover_untracked(sets["repo_ids"],
                                                      sets["civitai_dirs"],
                                                      sets["ids"],
                                                      sets["local_dirs"])}


@app.get("/api/models/{mid}")
def get_model(mid: str) -> ModelRecord:
    return _enrich(_record_or_404(mid))


@app.get("/api/logs")
def get_logs(after: int = 0) -> dict:
    """Log-tab backend: the hf_ui.* log ring buffer, incrementally.

    `after` is the client's cursor (the highest seq it has seen);
    entries with a HIGHER seq are returned oldest-first plus `last`,
    the buffer's high-water seq (returned even when the entry list is
    empty so the cursor always advances). Auth: covered by the standard
    /api middleware like every other route — log lines can carry
    scrubbed-but-sensitive paths, so no exemption."""
    entries, last = logbuf.snapshot(after)
    return {"entries": entries, "last": last}


class SetNoteRequest(BaseModel):
    # NOTE_MAX_LENGTH matches AddModelRequest.note (one constant, one
    # contract for the same field — records.py owns the cap, Ponytail
    # N3).
    note: str | None = Field(default=None, max_length=NOTE_MAX_LENGTH)


@app.put("/api/models/{mid}/note")
def set_note(mid: str, req: SetNoteRequest) -> dict:
    """Set or clear the user's free-form note on a record.

    No busy guard on purpose (documented exception to the busy-guard
    policy): a note is metadata, not a file mutation — the field-level
    update() below cannot race the job's progress writes, so editing a
    downloading model's note is the intended contract. An empty string
    is treated as null (clears the note)."""
    _record_or_404(mid)
    note = req.note or None
    state_mod.store().update(mid, note=note)
    return {"id": mid, "note": note}


@app.post("/api/models/{mid}/hot", status_code=202)
def make_hot(mid: str) -> Response:
    rec = _record_or_404(mid)
    # Perf M3: idempotency — an already-hot record must not re-copy the
    # entire model to the hot cache (O(model size) I/O) on a duplicate
    # click; answer success with no job queued.
    if rec.get("hot"):
        return {"hot": True}
    # Bugs MEDIUM-1: a status="error" record whose last failure was the
    # DOWNLOAD (error_op="download", or a legacy record without the tag)
    # must not be make-hottable — settling make-hot over it would write
    # status="done" + hot=True and erase the failure signal (a partial
    # download would then be served "complete" from the hot location).
    # Refuse; the user retries the download first.
    # A record whose last failure was MAKE-HOT itself (error_op=
    # "make_hot" — e.g. the hot volume was read-only / wrongly owned at
    # the time) is allowed through: the model is already downloaded, and
    # both sources re-validate the cold copy inside make_hot (HF raises
    # "cold cache dir missing"; Civitai refuses a cold dir with no
    # completed files), so a retry can never serve a partial download.
    # Blocking it dead-ended the record: the only routes out of error
    # were a wasteful re-download or delete + re-add.
    # The record's own text is re-scrubbed + truncated (unhot-route
    # idiom) because a hand-edited state.json can carry anything.
    if rec.get("status") == "error" and rec.get("error_op") != "make_hot":
        detail = scrub_error(
            rec.get("error") or rec.get("message") or "unknown failure")
        return JSONResponse(status_code=409, content={
            "error": f"model is in an error state "
                     f"({detail[:ERR_RESPONSE_MAX]}); retry the download "
                     "before making it hot"})
    return _queue_model_job(mid, job_make_hot, mid)


@app.post("/api/models/{mid}/unhot")
def unhot(mid: str) -> Response:
    rec = _record_or_404(mid)
    if rec.get("status") in BUSY_STATUSES:
        return JSONResponse(status_code=409,
                            content={"error": f"model is busy ({rec['status']})"})
    # Deliberately synchronous (documented exception to the queue-everything
    # policy): unhot is a local rmtree of the hot copy only; queueing it would
    # require a 5th busy status mirrored in the JS poller for no real gain.
    # Review High #3: an unknown source value is a data-validity failure
    # (400), not a server error (500). Themed review (Bugs LOW-2): a
    # record missing the field entirely is the same class — rec["source"]
    # raised an uncaught KeyError -> 500; rec.get("source") passes None
    # to get_source, which raises ValueError("unknown source: None")
    # -> clean 400.
    try:
        src = get_source(rec.get("source"))
    except ValueError as e:
        return JSONResponse(status_code=400,
                            content={"error": scrub_error(str(e))[:ERR_RESPONSE_MAX]})
    try:
        src.unhot(rec)
    except Exception as e:
        log.exception("%s: unhot failed", mid)
        raise HTTPException(400, f"unhot failed: {scrub_error(e)}") from e
    # Field-level update (review High #3): the old code upserted the whole
    # pre-operation record snapshot, clobbering any field written
    # concurrently during the unhot (e.g. check_one's update_available
    # badge + throttle stamp).
    state_mod.store().update(mid, hot=False, hot_size_bytes=0)
    # Arch M2 / F9: mid-operation GC removed here (unlocked race +
    # synchronous request-path cost) — orphaned hot blobs wait for the
    # startup pass (see _gc_orphaned_hot_blobs docstring).
    return {"hot": False}


class LocalDirRequest(BaseModel):
    # local_dir starts with "local_" -> silence Pydantic's namespace warning
    model_config = ConfigDict(protected_namespaces=())

    # Same cap as AddModelRequest.local_dir. None = clear the assignment.
    local_dir: str | None = Field(default=None, max_length=1024)


@app.post("/api/models/{mid}/local-dir")
def set_local_dir(mid: str, req: LocalDirRequest) -> Response:
    """Assign (or clear) a destination dir on a tracked HF record (UI
    request: imported models get a dropdown of untracked model dirs
    under $MODEL_ROOT).

    Semantics of an assignment — the SAME field the add route sets, so
    the whole existing behavior graph applies: updates re-run
    snapshot_download(local_dir=...) INTO it (incremental), make-hot
    seeds the hot cache from it (snapshots/<sha>/ + refs), and DELETE
    rmtree()s it. That last one is why the validation is strict:
    - containment ($MODEL_ROOT/$HOT_MODEL_ROOT) + reserved-path refusal
      (the add route's rules verbatim — a hostile local_dir would
      otherwise become a delete-rmtree primitive);
    - the dir must exist;
    - single ownership — another record already claiming the dir is a
      409 (two records sharing a local_dir would make either one's
      delete/update destroy the other's files).

    Clearing (null) is the inverse and always allowed for HF records.
    Synchronous by design (same class as the unhot route): it is a
    validated field write, not file work."""
    rec = _record_or_404(mid)
    if rec.get("source") != "huggingface":
        # R11-BugsL3 idiom: local_dir is HF-only — a Civitai record with
        # a local_dir would track a model whose files are never there.
        raise HTTPException(400, "local_dir is only supported for "
                                 "Hugging Face models")
    if rec.get("status") in BUSY_STATUSES:
        raise HTTPException(409, "model is busy; retry when the current "
                                 "operation finishes")
    val = (req.local_dir or "").strip() or None
    if val is not None:
        # Same relative-path idiom as the add route: a bare relative
        # path means 'under $MODEL_ROOT'.
        if not os.path.isabs(val):
            val = os.path.join(config.MODEL_ROOT, val)
        if not is_safe_model_path(val):
            raise HTTPException(400, "local_dir must resolve to a path "
                                     "under $MODEL_ROOT or "
                                     "$HOT_MODEL_ROOT")
        if config.is_reserved_model_path(val):
            raise HTTPException(400, "local_dir must not be under hf-ui's "
                                     "own state/civitai/cache sub-paths")
        if not os.path.isdir(val):
            raise HTTPException(400, "local_dir must be an existing "
                                     "directory")
        rp = os.path.realpath(val)
        for other in state_mod.store().models(strip_files=True).values():
            if other["id"] != mid and other.get("local_dir") \
                    and os.path.realpath(other["local_dir"]) == rp:
                raise HTTPException(409, f"local_dir already tracked by "
                                         f"{other['id']}")
    state_mod.store().update(mid, local_dir=val)
    # The dir just became (or stopped being) tracked — refresh the
    # discovery panel + the assign dropdowns immediately instead of up
    # to one listing TTL later (settle_imported's idiom).
    discovery.invalidate_discover_listing()
    return {"id": mid, "local_dir": val}


@app.post("/api/models/{mid}/update", status_code=202)
def update_model(mid: str) -> JSONResponse:
    return _queue_model_job(mid, job_download, mid, True)


@app.post("/api/models/{mid}/redownload", status_code=202)
def redownload_model(mid: str) -> Response:
    """Queue a PLAIN re-run of the download job — the UI's 'verify'
    button (UI request: re-call snapshot_download to confirm everything
    is downloaded).

    Deliberately NOT the update route: no update check runs and the
    update_available badge is left alone (job_download(updating=False)
    settles without clearing it) — this is a completeness/repair pass,
    not a version bump. The HF side re-runs snapshot_download, which
    HEAD-checks every file and fetches only missing/changed ones (the
    same cheap-skip an update's re-download gets); a hot record then
    re-syncs the hot copy through the job's shared hot-resync tail
    (make_hot re-verifies the hot cache the same way).

    HF-only by contract: the Civitai downloader re-STREAMS every file
    (its resume logic only saves partial attempts), so a 'verify' click
    there would silently move gigabytes — refused with 400 instead of
    surprising the user."""
    rec = _record_or_404(mid)
    if rec.get("source") != "huggingface":
        return JSONResponse(status_code=400, content={
            "error": "re-download (snapshot verification) is only "
                     "supported for Hugging Face models — Civitai "
                     "re-downloads re-stream every file"})
    return _queue_model_job(mid, job_download, mid)


@app.delete("/api/models/{mid}", status_code=202)
def delete_model(mid: str) -> JSONResponse:
    return _queue_model_job(mid, job_delete, mid)


@app.post("/api/models/{mid}/check-updates")
def check_one(mid: str) -> Response:
    """One-model update check.

    Deliberately synchronous (documented exception): a single bounded
    ~30 s remote call whose result the caller wants immediately. Refuses
    while files are being mutated (Arch m6).

    Security M-3: in-flight synchronous checks are bounded by
    _CHECK_SEM (429 past the cap) — closes the one cheap vector of the
    accepted remote-call DoS class (SECURITY.md 'Accepted risks').
    """
    rec = _record_or_404(mid)
    if rec.get("status") in MUTATING_STATUSES:
        return JSONResponse(status_code=409,
                            content={"error": f"model is busy ({rec['status']})"})
    # Security M-3: non-blocking acquire — refuse with 429 instead of
    # pinning another anyio worker with a ~30 s remote call.
    if not _CHECK_SEM.acquire(blocking=False):
        return JSONResponse(
            status_code=429,
            content={"error": "too many update checks in flight; retry shortly"})
    try:
        # Round-13 (Arch Medium-2): persist under the CANONICAL STORE
        # KEY (the URL's `mid`) — identical to rec["id"] for every
        # record in the store, but load-bearing rather than assumed.
        return check_record(rec, mid)
    finally:
        _CHECK_SEM.release()


class CheckAllBody(BaseModel):
    force: bool = False


@app.post("/api/models/check-updates", status_code=202)
def check_all(body: CheckAllBody) -> Response:
    """F-6: the all-models check runs as a tracked background job, not
    synchronously in a request thread.

    Round-13 (N5): the body is REQUIRED — a no-body POST now gets a
    FastAPI 422 instead of being silently treated as force=False.
    The UI always sends {"force": ...} (index.html checkAll)."""
    force = bool(body.force)
    if not runner.submit("check-all", job_check_all, force):
        return JSONResponse(status_code=202,
                            content={"queued": False, "reason": "check already running"})
    return {"queued": True, "force": force}


class ImportRequest(BaseModel):
    # model_dir starts with "model_" -> silence Pydantic's namespace warning
    model_config = ConfigDict(protected_namespaces=())

    # Round-14 review: the same per-field length caps the round-13
    # Security LOW-2 pass applied to AddModelRequest — `source`,
    # `repo_id` and `model_dir` were the last unbounded request fields.
    # model_dir must be a single directory NAME directly under
    # $MODEL_ROOT/civitai (the route rejects anything longer than a
    # legal on-disk name anyway) and repo_id is an 'org/repo' pair;
    # 256 is generous headroom for both.
    source: str = Field(max_length=64)
    repo_id: str | None = Field(default=None, max_length=256)
    model_dir: str | None = Field(default=None, max_length=256)
    # Destination-dir import (UI request): an existing loose model dir
    # under $MODEL_ROOT claimed as an HF local_dir record. Same cap as
    # AddModelRequest.local_dir.
    local_dir: str | None = Field(default=None, max_length=1024)


@app.post("/api/discovered/import")
def import_discovered(req: ImportRequest) -> Response:
    """Track an existing on-disk model without downloading.

    Thin HTTP layer over ``discovery.import_one()`` — the per-model
    core (round-15 F-6: extracted so the import-all background job
    reuses it verbatim). The route only translates the core's
    ``(record, refusal)`` pair into the HTTP envelope —
    ``ImportRefusal.status_code`` + ``ImportRefusal.reason`` (themed
    review, Arch Medium-4: the route no longer recovers the status
    from the reason's wording prefix); the contract below is
    unchanged by the extraction.

    Contract: 400 ``{"error": ...}`` malformed / not-on-disk / unknown
    source; 409 ``{"error": "model already tracked: <id>"}``
    idempotency; 429 ``{"error": "too many concurrent imports in
    flight; retry shortly"}`` when the shared remote-lookup budget
    (``MAX_CONCURRENT_REMOTE_CALLS`` slots, ``sources.base.
    REMOTE_LOOKUP_SEM``) is exhausted — the same non-blocking acquire
    semantics as the add route. For a Civitai dir the core makes a
    best-effort remote metadata fetch (F4) so the imported record
    settles AT IMPORT TIME: without the recorded
    ``civitai_version_id`` + ``files`` list a record settles only on
    its first successful update check (Bugs HIGH-2:
    CivitaiSource.check_for_updates adopts the latest version as its
    baseline), and without the ``files`` list its first check flags a
    false "new version" until that check records the baseline — see
    ``discovery.import_one``'s docstring for the full rationale. A
    fetch failure keeps the (unresolved) record; it settles on the
    first successful update check instead.

    On success returns the same record shape as
    ``discovery.settle_imported`` (status "done", message "imported
    (pre-existing model)").
    """
    st = state_mod.store()
    rec, refusal = discovery.import_one(st, req.source, repo_id=req.repo_id,
                                        model_dir=req.model_dir,
                                        local_dir=req.local_dir)
    if rec is not None:
        return rec
    return JSONResponse(status_code=refusal.status_code,
                        content={"error": refusal.reason})


@app.post("/api/discovered/import-all", status_code=202)
def import_all_discovered() -> Response:
    """Import EVERY unmanaged on-disk model as one tracked background
    job (F-6: multi-model operations run as tracked background jobs,
    not synchronously on the request path — a Civitai import can cost
    up to ~30 s of remote fetches each).

    202 + ``{"queued": true}`` ALWAYS when the runner accepts the job;
    the only refusal is the runner's (same shape as check-all's), and
    its reason distinguishes the two refusal causes (themed review,
    Bugs LOW-3 + Tests m4 — the old single "import already running"
    string was misleading in the shutdown case, where nothing is
    running): ``{"queued": false, "reason": "import already running"}``
    while a previous import-all job still holds the key, or
    ``{"queued": false, "reason": "server is shutting down"}`` when
    the runner has been shut down.

    Themed review, Perf #2: the route used to compute the FULL
    discovered list on the request path just to answer "nothing to
    import?" — an O(library-size) stat walk on cold caches (NFS/SMB
    $MODEL_ROOT) that the background job then re-ran IDENTICALLY,
    contradicting F-6 itself. The pre-check is gone: the job now
    handles the empty list itself (it logs the no-op summary —
    "import-all done: 0 imported, 0 skipped (already tracked), 0
    failed (nothing to import)" — and exits). The UI disables the
    button when the discovered list is empty, so this API-only empty
    path is for curl users, who simply get queued:true and a logged
    no-op.
    """
    if not runner.submit("import-all", job_import_all):
        # Themed review (Bugs LOW-3 + Tests m4): submit() refuses for
        # TWO distinct reasons — the "import-all" key held by an
        # in-flight job, or the runner shut down (server exiting).
        # Distinct client-facing messages: the old single
        # "import already running" was misleading in the shutdown case
        # (nothing is running).
        reason = ("server is shutting down" if runner.closed
                  else "import already running")
        return JSONResponse(status_code=202,
                            content={"queued": False, "reason": reason})
    return {"queued": True}
