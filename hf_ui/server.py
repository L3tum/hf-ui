"""FastAPI app: all routes + static UI."""
import logging
import os
import threading
import traceback
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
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
from .add_model import add_one
from .local_dir import (
    _remove_hot_local_dir_artifact,
    check_hot_artifact_destination,
    check_local_dir,
    find_artifact_overlap,
    find_local_dir_overlap,
)
from .reconcile import run_startup_reconciliation
from .records import BUSY_STATUSES, MUTATING_STATUSES, NOTE_MAX_LENGTH, ModelRecord
from .sizes import poll_hot_size, poll_record_size
from .sources import get_source
from .update_checks import check_record
from .util import ERR_RESPONSE_MAX, public_origin, scrub_error
from .workflows import (
    job_check_all,
    job_delete,
    job_download,
    job_import_all,
    job_make_hot,
)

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

log = logging.getLogger("hf_ui.server")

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
# The shared remote-lookup budget is sources.base.REMOTE_LOOKUP_SEM
# (built at the same config.MAX_CONCURRENT_REMOTE_CALLS width);
# add_model.add_one() and discovery.import_one() acquire the SAME object
# (Ponytail D-1/S-2: the _REMOTE_SEM alias is deleted).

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
# Ponytail D1 (themed review, round 4): the SINGLE emission owner of
# the roots-conflict startup warning — module-level so BOTH entry
# paths see exactly one warning: the CLI (main() ->
# uvicorn.run("hf_ui.server:app") -> this module import) and the
# direct-uvicorn/Docker path (uvicorn execs hf_ui.server:app and never
# runs main()). The pre-round-4 duplicate print in
# hf_ui.__main__.main() is deleted (same warning, two emissions on
# every CLI startup). The no-auth warning above uses this exact
# module-level mechanism. WARNING only, same semantics as the old
# __main__ print: serving local_dir records directly from
# $HOT_MODEL_ROOT is an approved design; the warning documents the
# degenerate unhot/delete consequence (config.roots_conflict() gives
# the one-line reason).
_roots_conflict = config.roots_conflict()
if _roots_conflict is not None:
    log.warning(
        "hf-ui roots conflict at startup: %s; local_dir unhot/delete "
        "semantics degenerate (approved design; the warning documents "
        "the consequence)",
        _roots_conflict,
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
    # (delete + re-add to switch). Cap aligned with
    # util.valid_git_ref_name's 255-char bound (B2d, themed review
    # round 6).
    revision: str | None = Field(default=None, max_length=255)
    # User's free-form note about the model (what it's for / what makes
    # it special). Source-agnostic: works for HF and Civitai alike, so
    # unlike local_dir/include/revision there is no per-source refusal
    # logic. None = no note. The cap is records.NOTE_MAX_LENGTH (one
    # constant shared with SetNoteRequest — Ponytail N3).
    note: str | None = Field(default=None, max_length=NOTE_MAX_LENGTH)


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
                           revision=req.revision, note=req.note,
                           runner=runner)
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
    # policy): unhot is a local rmtree of the hot side only — the HF hot
    # cache repo dir, and for local_dir records the model's real file
    # tree under $HOT_MODEL_ROOT (the hot copy IS the plain model dir —
    # potentially TB-scale; one unlink per file, minutes on network
    # file systems). The cold side and the record's own local_dir are
    # never touched, so there is nothing to queue or retry. Queueing it
    # would require a 5th busy status mirrored in the JS poller for no
    # real gain.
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
    # C1 (themed review): the make-hot ARTIFACT destination is derived
    # from the persisted local_dir — validate it BEFORE the
    # synchronous rmtree. 409 = conflict: the destination is another
    # record's local_dir (unhot would destroy that record's user
    # files) or is/contains reserved hf-ui infrastructure.
    reason = check_hot_artifact_destination(state_mod.store(), rec)
    if reason is not None:
        return JSONResponse(status_code=409, content={
            "error": f"unhot refused: {scrub_error(reason)[:ERR_RESPONSE_MAX]}"})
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
    copies the PLAIN model dir to $HOT_MODEL_ROOT/<relpath> (the
    "hot artifact") and mirrors ONLY refs/ + trees/ from the cold
    repo dir into the hot HF home's repo dir (nothing lands under the
    hot home's snapshots/), and DELETE
    rmtree()s it. That last one is why the validation is strict:
    - containment ($MODEL_ROOT/$HOT_MODEL_ROOT) + reserved-path refusal
      (the add route's rules verbatim — a hostile local_dir would
      otherwise become a delete-rmtree primitive);
    - the dir must exist;
    - single ownership — another record already claiming an
      OVERLAPPING dir is a 409 (F-1, themed review round 4:
      containment-aware — two records with nested local_dirs would
      make either one's delete/update destroy the other's files);
    - a HOT record's local_dir cannot be reassigned while hot (409 —
      Bugs F3, round 4: the hot artifact is derived from the current
      local_dir; unhot first, then reassign).

    Clearing (null) is the inverse and allowed for HF records
    — and since round 5 (Bugs MEDIUM-1) clearing a HOT record also
    removes the hot artifact derived from its current local_dir
    (warn-and-skip on policy refusal, like unhot's artifact step;
    self-serving records whose local_dir is already under
    $HOT_MODEL_ROOT have nothing derived and are unaffected).
    Since round 6 (A1) a clear while hot is refused with 409 when the
    artifact destination fails the same cross-record gate the unhot
    route runs (e.g. another record's local_dir nested inside the
    artifact would be destroyed by the rmtree).
    Synchronous by design (same class as the unhot route): a
    validated field write, plus that artifact removal when clearing
    while hot."""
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
        # Bugs F3 (themed review, round 4): reassigning local_dir on
        # a HOT record orphans the hot artifact derived from the OLD
        # local_dir (nothing removes it; a future record claiming
        # that path merges the stale-generation files into its
        # artifact). Refuse the SET while hot — unhot first (it
        # removes the old artifact through the policy gate), then
        # reassign. Clearing (null) REMOVES the derived artifact
        # first when the record is hot (Bugs MEDIUM-1, themed review
        # round 5 — the pre-round-5 claim that clearing "removes
        # nothing" was false: unhot() and start_delete() key
        # artifact removal on record["local_dir"], so a cleared value
        # left the artifact at $HOT_MODEL_ROOT/<relpath> to survive
        # both, and a later record claiming that relpath merged the
        # stale-generation files into its serving dir), warn-and-skip
        # on policy refusal like unhot.
        if rec.get("hot"):
            raise HTTPException(409, "unhot the record before "
                                     "changing local_dir (the hot "
                                     "artifact is derived from the "
                                     "current local_dir)")
        # H1 (themed project-wide review): the policy check is ONE
        # function now (check_local_dir: normalize + containment +
        # reserved + existence); this route renders the verdict as HTTP
        # with the route's own wording. The relative-path idiom (a bare
        # relative path means 'under $MODEL_ROOT') lives inside it.
        verdict = check_local_dir(val, require_existing=True)
        val = verdict.path
        if not verdict.ok:
            if verdict.kind == "containment":
                raise HTTPException(400, "local_dir must resolve to a path "
                                         "under $MODEL_ROOT or "
                                         "$HOT_MODEL_ROOT")
            if verdict.kind == "invalid":
                # Security LOW-1 (themed review, round 4): NUL bytes
                # in the client value — "not a valid path", not the
                # "must resolve under ..." wording.
                raise HTTPException(400, "local_dir is not a valid path")
            if verdict.kind == "reserved":
                raise HTTPException(400, "local_dir must not be under hf-ui's "
                                         "own state/civitai/cache sub-paths")
            elif verdict.kind == "reserved_ancestor":
                # Arch Minor 6 (themed review, round 3): the
                # contains-direction arm (distinct from the
                # under-direction "reserved" arm above).
                raise HTTPException(400, "local_dir must not contain "
                                         "hf-ui's own state/civitai/cache "
                                         "sub-paths")
            raise HTTPException(400, "local_dir must be an existing "
                                     "directory")
        # F-1 (themed review, round 4): the entry scan is now
        # containment-aware (find_local_dir_overlap) — two records
        # with NESTED local_dirs would be mutually destructive on
        # delete/update, so assignment is refused, not just
        # equality (the pre-round-4 scan was
        # find_local_dir_owner; equality is the special case).
        owner = find_local_dir_overlap(state_mod.store(), val,
                                       exclude_id=mid)
        if owner is not None:
            raise HTTPException(409, f"local_dir overlaps the local_dir "
                                     f"of record {owner}")
        # H2 (themed review, round 5): the entry scan was
        # local_dir->local_dir only — a candidate claiming ANOTHER
        # record's derived hot artifact passed entry and merged into
        # the incumbent's serving dir at download time.
        art_owner = find_artifact_overlap(state_mod.store(), val,
                                         exclude_id=mid)
        if art_owner is not None:
            raise HTTPException(409, f"local_dir overlaps the hot artifact "
                                     f"of record {art_owner}")
    else:
        # H1 (themed review, round 5): clearing local_dir while HOT
        # REMOVES the derived artifact first (Bugs MEDIUM-1 — the
        # pre-round-5 clear-orphaned-artifact bug: unhot() and
        # start_delete() key artifact removal on
        # record.get("local_dir"), so once cleared it was None and
        # the artifact at $HOT_MODEL_ROOT/<relpath> survived both,
        # and a later record claiming that relpath merged the
        # stale-generation files into its serving dir). strict=False
        # = warn-and-skip on policy refusal — the same semantics as
        # unhot's artifact step. The full cross-record gate
        # (check_hot_artifact_destination) runs here now (A1, round
        # 6), matching the unhot route — pre-round-6 only the
        # helper's config-only backstop ran at this level. The
        # helper itself still handles derivation-None, poison
        # values, and the reserved-collision refusal internally;
        # self-serving records (local_dir under $HOT_MODEL_ROOT)
        # are natural no-ops.
        if rec.get("hot") and rec.get("local_dir"):
            # A1 (themed review, round 6): the clear-while-hot branch is a
            # mutation entry point for the derived artifact — run the SAME
            # cross-record gate the unhot route runs BEFORE the rmtree
            # (pre-round-6 only the helper's config-only backstop ran here,
            # so ARM Y — another record's local_dir nested inside the
            # artifact — was unchecked: clear would silently destroy that
            # record's files).
            reason = check_hot_artifact_destination(state_mod.store(), rec)
            if reason is not None:
                return JSONResponse(status_code=409, content={
                    "error": f"clear refused: {scrub_error(reason)[:ERR_RESPONSE_MAX]}"})
            _remove_hot_local_dir_artifact(
                rec.get("repo_id") or rec.get("name") or mid,
                rec["local_dir"], strict=False)
    if rec.get("hot") and rec.get("local_dir"):
        # F1 (themed review, round 7), guarded (themed review, round 8):
        # clearing local_dir while hot removed the record's ONLY serving
        # bytes at the hot root (the artifact rmtree above) — but that
        # premise holds ONLY for local_dir-bearing records. For
        # cache-mode records (no local_dir) this route never touches the
        # record's serving bytes (they live under $HF_HOME_HOT), so the
        # hot fields must be left alone — the pre-guard settle was the
        # round-8 F1 regression (badge lied about serving state,
        # hot_size_bytes=0 suppressed re-walk, and /update's hot-resync
        # skip made the untouched hot copy stale forever).
        state_mod.store().update(mid, local_dir=val, hot=False, hot_size_bytes=0)
    else:
        # Round-8 regression fix: cache-mode / cold records keep their hot
        # state on a local_dir clear — pre-round-7 behavior for these
        # records (the route updated only local_dir).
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
