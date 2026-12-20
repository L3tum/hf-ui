"""FastAPI app: all routes + static UI."""
import asyncio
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
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import Request
from starlette.responses import Response

from . import audit, auth, config, discovery, events, gguf, jobs, logbuf, oidc
from . import state as state_mod
from .add_model import add_one
from .local_dir import (
    check_hot_artifact_destination,
)
from .reconcile import run_startup_reconciliation
from .records import (
    BUSY_STATUSES,
    # Arch #1: check_one's guard no longer reads this set (it reads
    # BUSY_STATUSES), but the name stays importable from hf_ui.server —
    # tests/unit/test_check_all_semantics.py reads server.MUTATING_STATUSES
    # to pin the check-all skip set against records.py's definition, and
    # the app-wide single owner of that set is records.py.
    MUTATING_STATUSES,  # noqa: F401
    NOTE_MAX_LENGTH,
    ModelRecord,
)
from .set_local_dir import set_local_dir_one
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

# Arch #8 (themed review, Medium): the root-logger reconfiguration
# (logging.basicConfig) and the ring-buffer handler attach used to run
# HERE, at import time. That made merely importing this module (uvicorn/
# gunicorn workers, a test, `python -c "import hf_ui.server"`, any tool
# that introspects the app object) reconfigure the HOST process's root
# logger and hijack stdout/stderr. Both now live in _configure_logging(),
# called from the app's lifespan startup; module import is side-effect
# free (pinned by tests/unit/test_import_purity.py in a fresh
# subprocess).
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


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


def _configure_logging() -> None:
    """Arch #8 (themed review, Medium): the app's logging setup, run at
    LIFESPAN STARTUP instead of module import — idempotent, so a second
    startup in the same process cannot double-add anything:

    - logging.basicConfig is a no-op while the root logger already has
      handlers (and it never touches a stream it did not create), so a
      re-run attaches no second StreamHandler;
    - logbuf.install() returns the ALREADY-attached RingBufferHandler
      (its own idempotence guard);
    - the log-injection filter attach below checks for an existing
      _LogInjectionFilter on each handler before adding one.

    Logs tab backend (UI request): the ring-buffer handler mirrors every
    hf_ui.* record into an in-memory buffer served by GET /api/logs, so
    it is installed BEFORE startup reconciliation runs (its output must
    be captured, exactly as the import-time attach used to capture it).
    The log-injection filter is attached to the ring handler too — the
    UI renders log lines as text, but defense in depth is free here.

    Security L-NEW-1 (CWE-117): the filter attaches handler-level (not
    root-logger-level): a logger filter would not see records from the
    hf_ui.* child loggers."""
    logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT)
    handlers = list(logging.getLogger().handlers)
    handlers.append(logbuf.install())
    for handler in handlers:
        if not any(isinstance(f, _LogInjectionFilter)
                   for f in handler.filters):
            handler.addFilter(_LogInjectionFilter())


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
def _startup_warnings() -> None:
    """The app's three startup WARNINGs, emitted once per lifespan
    startup (Arch #8, themed review: these used to run at module IMPORT
    as part of the import-time side effect this finding removes). Still
    exactly ONE owner for each — the server module's single startup
    function — reached by BOTH entry paths: the CLI (main() ->
    uvicorn.run("hf_ui.server:app") -> lifespan startup) and the
    direct-uvicorn/Docker path (uvicorn execs hf_ui.server:app and runs
    the lifespan; main() never runs there).

    The no-auth warning below keeps its exact wording; the
    roots-conflict warning keeps its Ponytail D1 single-owner role (the
    pre-round-4 duplicate print in hf_ui.__main__.main() stays deleted —
    same warning, which used to print twice on every CLI startup; the
    dedup pin in tests/unit/test_round5_pins.py + the startup-warning
    subprocess pins in tests/api/test_oidc_auth.py were re-pinned to
    the lifespan-startup moment, same content, one emission).

    WARNING only, same semantics as the old __main__ print: serving
    local_dir records directly from $HOT_MODEL_ROOT is an approved
    design; the warning documents the degenerate unhot/delete
    consequence (config.roots_conflict() gives the one-line reason)."""
    if not config.auth_configured():
        log.warning(
            "hf-ui is running WITHOUT authentication. Set HF_UI_USERNAME "
            "and HF_UI_PASSWORD (HTTP Basic auth) or "
            "HF_UI_OIDC_ISSUER / HF_UI_OIDC_CLIENT_ID / "
            "HF_UI_OIDC_CLIENT_SECRET (OIDC login) in production. "
            "Do not expose the port to untrusted networks."
        )
    roots_conflict = config.roots_conflict()
    if roots_conflict is not None:
        log.warning(
            "hf-ui roots conflict at startup: %s; local_dir unhot/delete "
            "semantics degenerate (approved design; the warning documents "
            "the consequence)",
            roots_conflict,
        )
    # Security L3 (themed review): a non-https:// OIDC issuer makes the
    # issuer metadata/JWKS fetches — the OIDC TRUST ANCHOR (whoever
    # serves the JWKS decides whose signatures are accepted) — travel
    # over plaintext and MITM-able on the path. Warning, not refusal:
    # consistent with the warning-not-refusal startup style above (a
    # local dev IdP over http may be deliberate).
    if config.oidc_configured() \
            and not config.HF_UI_OIDC_ISSUER.startswith("https://"):
        log.warning(
            "hf-ui OIDC issuer %r is not https://: the issuer metadata/"
            "JWKS fetches (the OIDC trust anchor) are MITM-able over "
            "plaintext. Set HF_UI_OIDC_ISSUER to an https:// URL.",
            config.HF_UI_OIDC_ISSUER,
        )


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # SSE event bus (research-sse §4): the lifespan brackets "the event
    # loop is alive for the rest of the process" — bind the running
    # loop here so events.publish()/enqueue_log() (called from worker
    # threads, anyio pool threads, and logging.emit) can deliver via
    # call_soon_threadsafe, and unbind at the end so in-flight
    # publishes during shutdown become no-ops.
    events.bind_loop(asyncio.get_running_loop())
    # Arch #8 (themed review, Medium): the root-logger reconfiguration,
    # the ring-buffer attach and the three startup warnings used to run
    # at MODULE IMPORT — i.e. any importer of the app object paid for
    # them. They now run here, at lifespan startup, in the old import
    # order (logging first, then warnings, then reconciliation) so the
    # startup output — formatted, ring-buffered, once per boot — is
    # byte-equivalent on both the CLI and the Docker/uvicorn path.
    _configure_logging()
    _startup_warnings()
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
    # SSE (research-sse §4): unbind AFTER the runner shutdown — the
    # shutdown path itself still mutates state (reconcile-on-next-
    # startup marks interrupted records `error` at the NEXT boot, not
    # here, but any final audit/state writes during teardown must not
    # race a half-closed loop). With _loop = None, publish() is a
    # no-op.
    events.unbind()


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
#
# Arch #8 (themed review, Medium): THE SANCTIONED READ PATH IS
# get_runner() — every route body goes through it. The bare `runner`
# attribute STAYS (tests + pins read it as the lifespan-cycle seam,
# e.g. tests/api/test_import_all.py and tests/unit/
# test_startup_recovery.py), but code must not treat it as always-
# present: it is None before the first lifespan startup.
runner: jobs.JobRunner | None = None


class RunnerUnavailableError(RuntimeError):
    """Arch #8 (themed review, Medium): raised by get_runner() when the
    lifespan-scoped runner slot is empty (a route was reached before
    startup completed — or after a teardown that cleared the slot).
    Dedicated + typed so the app can render a deliberate refusal
    envelope (503 {"error": ...}) instead of the catch-all 500 that
    AttributeError-on-None used to produce."""


# The route-visible refusal text (raised message == rendered envelope).
RUNNER_UNAVAILABLE_MESSAGE = (
    "server is not serving: the job runner is unavailable "
    "(app startup has not completed); retry shortly")


def get_runner() -> jobs.JobRunner:
    """Arch #8 (themed review, Medium): the accessor every route uses
    instead of the module-level Optional slot. Returns the CURRENT
    lifespan-cycle runner (identity, not a copy — instance-level test
    seams like ``monkeypatch.setattr(server.runner, "submit", ...)``
    keep working), and raises RunnerUnavailableError — rendered as the
    pinned 503 envelope, never an AttributeError — when no runner
    exists yet. After shutdown the slot still holds the CLOSED runner
    (see the slot note above), so shutdown-window requests keep getting
    the "not accepting work" refusal from submit() — 503 +
    ``{"error": "server is shutting down"}``, the one contract Finding 2
    (Arch nit) unified across every queue route."""
    current = runner
    if current is None:
        raise RunnerUnavailableError(RUNNER_UNAVAILABLE_MESSAGE)
    return current


@app.exception_handler(HTTPException)
def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Arch M5: single error envelope {"error": ...} for every HTTPException
    (FastAPI's default renders {"detail"}); app-returned JSONResponses
    already use {"error"}."""
    return JSONResponse(status_code=exc.status_code,
                        content={"error": exc.detail}, headers=exc.headers)


@app.exception_handler(RunnerUnavailableError)
def _runner_unavailable_handler(request: Request,
                                exc: RunnerUnavailableError) -> JSONResponse:
    """Arch #8 (themed review, Medium): a route reached before the
    lifespan created the runner is a REFUSAL, not a server bug — the
    pre-Arch-#8 AttributeError-on-None fell into the catch-all 500
    (and logged a fake traceback). Renders the pinned 503
    {"error": RUNNER_UNAVAILABLE_MESSAGE} envelope."""
    return JSONResponse(status_code=503,
                        content={"error": str(exc)})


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


# ---------------------------------------------------------------------------
# ERROR STATUS TAXONOMY (Arch #7, themed review) — the ONE policy owner for
# what status code an error condition gets. tests/api/test_error_taxonomy.py
# pins this table against live behavior; a new route author COPIES it, they
# do not invent a mapping.
#
#   cause class                              -> code(s)
#   (a) client error                         -> 422 body/field validation,
#       malformed body, unknown record, bad     404 unknown record,
#       field value, stored-record data         400 bad value / stored
#       validity ("unknown source"), CSRF       record data validity,
#       origin, oversized/chunked body          403 CSRF origin,
#                                               411 chunked, 413 too large
#   (b) upstream/provider outage or timeout   -> 502 upstream call failed
#       (a provider/network call that this app  / upstream answered
#        made on the client's behalf)          garbage, 504 timed out
#   (c) internal bug (KeyError/TypeError/     -> 500 {"error": "internal
#       AttributeError escaping OUR code)         server error"} + logged
#                                               scrubbed traceback — NEVER
#                                               a 4xx disguise
#   (d) capacity / admission refusal          -> 429 per-route remote-call
#       (retry shortly)                         budget exhausted, SSE cap
#                                               + runner closed (shutdown)
#                                               + runner slot empty
#                                               (pre-startup) -> 503
#   (e) conflict (busy record, duplicate      -> 409 {"error": ...}, or
#       admission, already-tracked, local_dir  202 {"queued": false,
#       overlap, hot-artifact overlap)         "reason": ...} where the
#                                               refusal is a benign
#                                               duplicate-request no-op
#
# "NEVER A 500" RECONCILIATION (Arch #7 (c), tests/api/test_error_envelope.py
# whose several "4xx never 500" pins read as a posture): the app's promise
# is that a CLIENT-TRIGGERABLE condition never falls into a generic 500 —
# it is deliberately NOT a promise to relabel our own bugs as client
# errors. An unexpected exception out of our code (KeyError from a bug,
# an AttributeError on a changed shape) keeps its honest 500 + traceback;
# the unhot route therefore lets its bug-class exception types reach the
# catch-all instead of wrapping everything in 400, and this app never
# converts a genuine bug into a 4xx to keep a count green.
#
# (d) shutdown unification (Arch nit / Finding 2): "the server is not
# accepting work right now" is ONE contract everywhere: 503 + {"error"} —
# add_one's terminal refusal, the queue routes, check-all and import-all
# all say {"error": "server is shutting down"} (add's additionally names
# the stranded record id). 202 + {"queued": false, "reason": ...} is
# reserved for the (e)-class duplicate admission whose work DOES run
# ("job already running" / "check already running" / "import already
# running"). 503 + {"error"} keeps the single {"error"} envelope (Arch M5)
# on a non-2xx, and the bundled UI's `body.error` toast renders it.
#
# DEVIATION CLOSED (Arch #7 completion): the add route's upstream refusals
# used to be built as 400s inside hf_ui/add_model.py — its RemoteLookupError
# arm (class (b): provider unreachable / answered an error status) and its
# old (ValueError, RuntimeError, KeyError) catch-all (F6: "malformed
# upstream response"), which also swallowed payload-shape surprises.
# add_model.py now splits them per this table: RemoteLookupError (and its
# MalformedUpstreamError subclass, raised by sources/civitai.py for a non-
# JSON body, a non-object body, an `items` list of non-objects, or a model
# object with no integer `id`), KeyError/IndexError/TypeError and
# RuntimeError all answer 502; the ValueError arm that remains means what
# it now says — a client-fixable bad value (HF repo-id shape, "no Civitai
# model found"). tests/api/test_error_taxonomy.py replaced its deviation
# pin with conformance pins for each class.
#
# TWO HONEST LIMITS of that closure, both reported rather than papered
# over: (1) 504 is not reachable today — sources/civitai.py wraps
# requests.Timeout into RemoteLookupError with no distinct type, so a
# timeout answers 502 like any other outage; claiming 504 would mean a new
# exception type at the source boundary, which nothing here needs yet.
# (2) An upstream failure is audited as result="refused" like every other
# add refusal (the audit records "the request did not produce a record",
# not who was at fault); making (b)-class refusals write result="error"
# instead is a follow-up, because tests/api/test_audit_coverage.py pins
# the current result values.
# ---------------------------------------------------------------------------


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


def _audit_refusal(command: str, actor: str, rec: dict | None,
                   reason: str, *, job: str | None = None) -> None:
    """Themed review, finding 3 (audit coverage): every mutating command
    that reaches a resolved record owes exactly ONE api-call line
    whatever the outcome — result="ok" on success, "refused" on an
    action-level rejection, "error" when a failure interrupted it.
    Routes recorded ok/error but stayed SILENT on refusals (busy 409s,
    admission refusals, local_dir gates), so `tail audit.jsonl` could
    show a command as never having happened. This is the single
    "refused" writer; callers keep their own response shapes.
    Scope (mirrors the promise restated in audit.py's module docstring):
    404s are NOT refused commands (no target record to attribute them
    to); middleware rejections (auth 401/403, body 411/413, validation
    422) never reached a command handler; accepted jobs are already
    carried by the runner's job-lifecycle lines (jobs.py submit)."""
    audit.record("api-call", command, actor=actor,
                 model=({"id": rec.get("id"), "name": rec.get("name")}
                        if rec is not None else None),
                 job=job, result="refused", error=reason)


def _actor(request: Request) -> str:
    """The audit "who" for this request: the identity
    auth.auth_middleware accepted and stashed on ``request.state``
    (the OIDC ``sub`` claim, the configured Basic username, or
    "anonymous" in open mode). Falls back to "anonymous" when unset
    (e.g. TestClient requests with the middleware bypassed)."""
    return getattr(request.state, "actor", None) or "anonymous"


# Arch #1 (themed review, High): the admission lock. The guard in
# _queue_model_job READs the persisted status and the claim WRITEs it, so
# the pair has to be atomic: without it two concurrent admissions of the
# same id can both read a terminal status, both claim, and the loser's
# rollback then restores the OLD status over the winner's claim —
# re-opening the exact hole this fix closes. Held across
# [read -> guard -> claim] and across the rollback's [re-read -> restore]
# only, deliberately NOT across runner.submit(): jobs.submit's own
# comment records that a shared lock must not be held over its audit
# append's file I/O, and submit() is already serialised per key by the
# runner lock + refuses a duplicate key, so it needs no help from here.
# No lock-ordering hazard: nothing in hf_ui takes _ADMISSION_LOCK and
# then the store/runner lock in the other direction.
_ADMISSION_LOCK = threading.Lock()

# Arch #1 (themed review, High): the status an admitting route claims for
# the whole queued-or-running lifetime of its job. "pending" is NOT new
# vocabulary — it is what ``add_model.add_one`` already persists for
# exactly this window (the record is written status="pending" BEFORE
# runner.submit()), it is already a BUSY_STATUSES member, already healed
# by the startup sweep, already reported as `busy` by _enrich, and already
# known to the JS poller (index.html CHIP_ORDER + .badge.st-pending), so
# no poller change is needed (the unhot route's comment below records that
# a 5th busy status would have to be mirrored there). MUTATING_STATUSES is
# deliberately NOT widened to include the claim:
# tests/unit/test_check_all_semantics.py pins BUSY - {"pending"} ==
# MUTATING and workflows.job_check_all leans on that narrower skip set.
_CLAIM_STATUS = "pending"
_CLAIM_MESSAGE = "queued..."


def _release_claim(mid: str, prev_status: Any, prev_message: Any) -> None:
    """Roll back an admission the runner refused (Arch #1).

    Conditional on purpose: re-read under the admission lock and restore
    ONLY while the record still carries our claim. If any other writer
    touched the status since we claimed — realistically the real owner of
    that job key settling its own terminal state a few statements before
    its Future completes — that value is authoritative and restoring our
    snapshot would clobber it. This is what keeps a REFUSED admission from
    ever leaving a record busy: either the claim is undone, or a job that
    genuinely owns the record has already written a terminal status."""
    with _ADMISSION_LOCK:
        cur = state_mod.store().get(mid)
        if cur is None or cur.get("status") != _CLAIM_STATUS:
            return
        # Restore verbatim (status is always a KNOWN_STATUSES member: a
        # malformed value is healed to "error" at load, so prev_status can
        # never be a value the guards would ignore).
        state_mod.store().update(mid, status=prev_status,
                                 message=prev_message)


def _queue_model_job(mid: str, job: Callable[..., None], *args: Any,
                     actor: str = "anonymous",
                     command: str = "") -> JSONResponse:
    """Busy-guard + CLAIM + submit pattern shared by the delete / make-hot /
    update / redownload routes (Ponytail S1: the guard + submit block was
    repeated three times verbatim).
    202 + queued; a duplicate admission (the key is held) stays
    202 + queued:false + {"reason"} (Arch m6: say WHY); "not accepting
    work" — shut-down runner — is 503 + {"error": "server is shutting
    down"} like add_one (Finding 2, Arch nit); a busy record is 409.

    ``actor`` (the requester's audit identity) rides through
    ``runner.submit()`` into the job's job-lifecycle + state-change
    audit events — the job ATTRIBUTES the enqueuer, not the worker
    thread.

    Arch #1 (themed review, High) — WHY the guard now claims, in the
    order the bug ran: the guard checked the PERSISTED status, but a
    record only became busy INSIDE the worker. The runner is 2 worker
    threads in front of an UNBOUNDED queue (jobs.JobRunner), so a job
    could sit queued-but-not-started for hours (behind a multi-GB
    download) while the record still read "done" — and the guards on `unhot`,
    `set_local_dir` and `check-updates` all admitted. The two silent
    orderings that produced: `unhot` answered {"hot": false} (its rmtree
    deleted the hot copy of a record the queue was about to settle
    hot=True, so the library served nothing while the record said hot);
    `set_local_dir` handed a record a directory that the queued DELETE
    then rmtree()d (user files destroyed underneath a just-made
    assignment). Fix (i) — claim the busy status at admission, mirroring
    ``add_one``'s existing discipline — closes all of it at the ONE site
    the four job routes share, and leaves the guards reading one source
    of truth (the persisted record) exactly as before.

    Why not (ii), making the guards consult ``runner.running_keys()``:
    running_keys() DOES cover the queued-not-started window (submit
    registers the Future before the queue handoff), but it splits the
    truth in two: _enrich's `busy` (the UI's only busy signal — the
    poller would keep every button live while the API 409s under it) and
    the three guard sites would each need the extra clause, and the 409
    body could only name a status that is NOT busy ("model is busy
    (done)"). A claim keeps Python the single owner and makes the queued
    state visible to the UI, the sweep, and every present and future
    guard at once.

    Crash window (the one real cost of (i), and why it is covered): the
    claim is a durable write made before the worker exists, so a crash
    between admission and job start persists "pending". The queue itself
    is in-memory (jobs.JobRunner holds a process-local queue.Queue), so
    submit-then-crash and claim-then-crash are the SAME window — nothing
    survives a restart except the claimed record. reconcile
    ._reconcile_interrupted_jobs sweeps every BUSY_STATUSES member —
    "pending" included — to status="error" at lifespan startup, and
    _lifespan runs that reconciliation BEFORE the cycle's fresh runner is
    created, so no job can run against a stale claim. Pinned by
    test_startup_sweep_heals_a_submit_then_crash_claim.

    A record can never be left permanently busy by this path: (a) an
    accepted job settles done/error or removes the record (workflows);
    (b) a refused admission rolls the claim back (_release_claim), and so
    does an unexpected raise out of submit(); (c) a crash before job
    start is swept at the next startup; (d) a crash mid-write leaves at
    most a .state-*.tmp, which reconcile._clean_stale_state_tmp removes.

    Audit of every other admission / file-mutating route (Arch #1 asks:
    same flaw or provably safe):
    - make_hot / update_model / redownload_model / delete_model: all four
      come through here, all four are fixed by construction.
    - add_model -> add_one: already claimed (the idiom copied here).
    - unhot, set_local_dir, check_one: synchronous BY DESIGN; their
      guards now see the claim (check_one's guard moved from
      MUTATING_STATUSES to BUSY_STATUSES for that reason — see its
      docstring).
    - set_note: the documented no-guard exception (server: the note
      route) — a metadata field write, no file mutation, cannot
      diverge.
    - normalize_gguf: documented synchronous exception; a symlink pass
      over $MODEL_ROOT/gguf with no per-record state. A queued DELETE
      that later removes a linked dir leaves links dangling until the
      next pass re-links them, and gguf._place_link only ever SKIPS a
      destination that is a real file/dir (never clobbers one), so the
      interleaving costs a redundant pass, never another record's bytes.
    - discovered/import + import-all: import_one refuses a key that is
      already tracked (409), and a claimed DELETE record is still
      tracked, so a queued DELETE cannot be raced into an adopted dir;
      import-all runs under the batch key, not a record key.
    - check_all (POST /api/models/check-updates, batch key
      "models:check-updates"): deliberately NOT converted to the claim
      model — it has no record status to guard, and it keeps skipping
      only MUTATING_STATUSES (workflows.job_check_all +
      test_check_all_semantics pin that narrower set). Visiting a record
      whose job is merely QUEUED is therefore still allowed, and it is
      the one remaining benign ordering: the queued job has not touched
      any file yet (that is exactly what MUTATING means here), and the
      only terminal writes that land afterwards refresh the same badge
      fields the check wrote (workflows.py: the hot/update settle writes
      update_available=False), so the pair converges.
    """
    # Arch #8 (themed review, Medium): the sanctioned accessor, read
    # FIRST — before the admission lock and the claim write — so the
    # pre-startup refusal (RunnerUnavailableError -> the pinned 503
    # envelope) can never strand a claimed record. Same-instance as
    # the slot, so submit() and the refusal-reason running_keys()
    # below see one runner object, and no None-race exists between
    # the check and the submit.
    current = get_runner()
    with _ADMISSION_LOCK:
        rec = _record_or_404(mid)
        if rec.get("status") in BUSY_STATUSES:
            _audit_refusal(command or _job_command(job), actor, rec,
                           f"model is busy ({rec['status']})", job=mid)
            return JSONResponse(status_code=409,
                                content={"error": f"model is busy ({rec['status']})"})
        prev_status = rec.get("status")
        prev_message = rec.get("message")
        # Two fields only. error/error_op are cleared by the worker when
        # the job starts (job_download / job_make_hot / job_delete all
        # pass error=None); rolling them back here would instead DESTROY
        # an error-state record's failure text on a refused admission.
        state_mod.store().update(mid, status=_CLAIM_STATUS,
                                 message=_CLAIM_MESSAGE)
    try:
        accepted = current.submit(mid, job, *args, actor=actor)
    except BaseException:
        # Belt-and-braces for the "no path leaves a record busy"
        # contract below: submit's refusals RETURN False, but an
        # unexpected raise after our claim landed (queue.put
        # MemoryError, an empty slot read mid-teardown) would strand
        # the claim with no job ever able to clear it. Release, then
        # let the route 500 as it always has.
        _release_claim(mid, prev_status, prev_message)
        audit.record("api-call", command or _job_command(job), actor=actor,
                     model={"id": mid, "name": rec.get("name")}, job=mid,
                     result="error", error="job submit raised")
        raise
    if not accepted:
        _release_claim(mid, prev_status, prev_message)
        # Themed review finding 2 (Arch nit): the two submit refusals
        # carry DIFFERENT contracts, per the taxonomy note above the
        # static dir. A duplicate admission whose work rides the running
        # job is (e)-class and keeps the pinned 202 + {queued, reason}
        # shape. A SHUT-DOWN refusal is a (d)-class 5xx condition and
        # answers 503 + {"error"} — the SAME contract add_one already
        # uses for "not accepting work" (and the same the get_runner
        # accessor uses for a closed runner); a retry-aware client must
        # not see success-status for work that will never run. The
        # {"error"} envelope keeps Arch M5's single-envelope doctrine
        # on non-2xx. Re-pinned in tests/api/test_error_envelope.py +
        # test_error_taxonomy.py; decision note there.
        if mid in current.running_keys():
            _audit_refusal(command or _job_command(job), actor, rec,
                           "job already running", job=mid)
            return JSONResponse(status_code=202,
                                content={"queued": False,
                                         "reason": "job already running"})
        _audit_refusal(command or _job_command(job), actor, rec,
                       "server is shutting down", job=mid)
        return JSONResponse(status_code=503,
                            content={"error": "server is shutting down"})
    return JSONResponse(status_code=202, content={"queued": True, "id": mid})


_JOB_COMMANDS = {"job_make_hot": "model.make_hot",
                 "job_download": "model.update",   # redownload overrides
                 "job_delete": "model.delete"}


def _job_command(job: Callable[..., None]) -> str:
    """Command name for the refusal audit line when the route didn't pass
    an explicit `command` (job_download serves both update and
    redownload — redownload_model passes its own)."""
    return _JOB_COMMANDS.get(job.__name__, f"job.{job.__name__}")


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
def add_model(req: AddModelRequest, request: Request) -> Response:
    """POST /api/models — thin adapter over ``add_one()`` (Arch Major-2,
    themed project-wide review): unpack the request into plain values,
    call the core, render the ``(record, refusal)`` pair into the HTTP
    envelope. The route carries no add logic of its own anymore; the
    responses are byte-identical to the old inline body for every
    input (202 ``{"id": ...}`` on success incl. the concurrent-add
    case; 400 client / 409 conflict / 429 budget / 502 upstream ``{"error":
    ...}`` refusals; 409
    ``{"candidates": [...]}`` ambiguous search; 503
    ``{"id": ..., "error": ...}`` shutdown refusal)."""
    actor = _actor(request)
    params = {"source": req.source, "name": req.name,
              "local_dir": req.local_dir, "include": req.include,
              "revision": req.revision, "note": req.note}
    rec, refusal = add_one(source=req.source, name=req.name,
                           local_dir=req.local_dir, include=req.include,
                           revision=req.revision, note=req.note,
                           runner=get_runner(), actor=actor)
    if rec is not None:
        audit.record("api-call", "model.add", actor=actor, params=params,
                     model={"id": rec["id"], "name": rec.get("name")},
                     result="ok")
        return {"id": rec["id"]}
    if refusal.candidates is not None:
        return JSONResponse(status_code=409,
                            content={"candidates": refusal.candidates})
    body = ({"id": refusal.id, "error": refusal.reason} if refusal.id
            else {"error": refusal.reason})
    audit.record("api-call", "model.add", actor=actor, params=params,
                 model={"id": refusal.id} if refusal.id else None,
                 result="refused", error=refusal.reason)
    return JSONResponse(status_code=refusal.status_code, content=body)


@app.post("/api/normalize-gguf")
def normalize_gguf(request: Request) -> dict:
    """Round-14 review (script parity): create the stable-name symlinks
    (model.gguf / mmproj.gguf / draft.gguf) in every directory under
    $MODEL_ROOT/gguf — the old download script's link_gguf_subfolders.

    Synchronous (documented exception, same class as the unhot route):
    a purely local one-level walk + pattern match, no remote calls, no
    per-model busy state — queueing it would buy nothing. Idempotent:
    re-runs report unchanged links instead of rewriting them. A
    destination that exists as a REAL file is skipped, never clobbered.
    """
    actor = _actor(request)
    try:
        summary = gguf.normalize_gguf_folders()
    except Exception as e:
        # Themed review (finding 6b): a 500 (an escaping walk/OSError —
        # the per-link failures normalize_gguf_folders itself swallows
        # and reports as "skipped") used to leave the command
        # UNRECORDED. record() scrubs `error` itself (util.scrub_error:
        # paths + Civitai key / HF token); re-raise so the standard
        # 500 envelope is unchanged.
        audit.record("api-call", "gguf.normalize", actor=actor,
                     result="error", error=str(e))
        raise
    # api-call audit event: a disk-only command (stable-name symlinks
    # under $MODEL_ROOT/gguf) — no record fields change, so the event
    # carries the counters as params instead of `changes`.
    audit.record("api-call", "gguf.normalize", actor=actor,
                 params={"linked": summary["linked"],
                         "unchanged": summary["unchanged"],
                         "skipped": summary["skipped"],
                         "missing": summary["missing"]},
                 result="ok")
    return summary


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


@app.get("/api/audit")
def get_audit(after: int = 0) -> dict:
    """Persistent task/audit log (hf_ui.audit) — the durable JSONL next
    to state.json, incrementally. The SAME cursor protocol as
    /api/logs, but over the persistent file: `after` is the client's
    cursor (the highest event seq it has seen); events with a HIGHER
    seq are returned oldest-first plus `last`, the current
    generation's high-water seq (returned even when the event list is
    empty so the cursor always advances). Events SURVIVE RESTARTS
    (the log ring buffer does not — this is the "what happened to my
    library" history). Only the current generation is served; a
    rotated ``audit.jsonl.1`` stays on disk for manual inspection
    (see hf_ui.audit for the full contract)."""
    entries, last = audit.snapshot(after)
    return {"entries": entries, "last": last}


@app.get("/api/events")
async def sse_events(request: Request) -> Response:
    """SSE live-update stream (docs/research-sse.md §4).

    Wire format: an opening ``retry: 3000`` field (the browser's
    reconnection delay), then one frame per event —
    ``data: {"type":"model","id":...,"status":...}\n\n`` (a record
    mutation, status ``null`` on remove) and
    ``data: {"type":"logs","entries":[...],"last":...}\n\n`` (a
    batched log batch, same seq values GET /api/logs serves — the
    client cursor dedupes). Idle streams get a ``: keepalive`` comment
    every HEARTBEAT_SECONDS so proxies do not close them.

    Auth: NOT exempt — the stream passes through the standard /api
    auth middleware like every other route (log lines can carry
    scrubbed-but-sensitive paths). Basic-auth deployments cannot
    authenticate an EventSource (no Authorization header) -> the gate
    401s -> the browser closes the stream permanently -> the UI falls
    back to polling (documented in the README, not a regression).

    Subscribers are capped (events.MAX_SUBSCRIBERS) as a DoS guard for
    open-mode LAN deployments. The cap is enforced at TWO points on
    purpose (Bugs HIGH-1): a cheap read-only pre-check HERE renders the
    503 envelope (the pinned contract: status 503 + the same error
    string) without claiming a slot, and the slot itself is taken by
    the FIRST statement of the stream generator, so acquisition and
    cleanup (that generator's ``finally``) live in the SAME frame. A
    client that disconnects after the route returns but before the
    generator's first ``__anext__`` therefore closes an UNSTARTED
    generator — whose ``finally`` never runs — and strands nothing; a
    route-level ``subscribe()`` leaked exactly that slot
    (MAX_SUBSCRIBERS aborted connects = 503 for everyone, permanently,
    until a restart). On the narrow race where the pre-check passes but
    the in-generator ``subscribe()`` still hits the cap, the stream
    opens as a normal 200 SSE stream and ends immediately after the
    ``retry: 3000`` field + one comment naming the retry — the shape an
    EventSource reconnects on (a 503 body at THAT point would be the
    spec's permanent-close case; see the note in ``gen``).
    """
    if events.subscriber_count() >= events.MAX_SUBSCRIBERS:
        return JSONResponse(
            status_code=503,
            content={"error": "too many live-update streams; retry later"})

    async def gen() -> AsyncIterator[str]:
        # Layer 0 (Bugs HIGH-1): acquire INSIDE the generator so the
        # slot can only exist in a frame whose ``finally`` releases it.
        sub = events.subscribe()
        if sub is None:
            # Race decision note (Bugs HIGH-1): the cap filled between
            # the route pre-check and this subscribe(). Open the stream
            # and end it after a retry field + one comment naming the
            # retry. The WHATWG processing model FAILS THE CONNECTION
            # PERMANENTLY on a non-200 body (readyState CLOSED — this
            # app's watchdog then stays on polling for the whole tab
            # session), whereas an ENDED stream puts EventSource back
            # in CONNECTING to dial again after the reconnection time
            # — the ``retry: 3000`` frame yielded just below, not the
            # UA's implementation-defined default — so a transient cap
            # collision self-heals at the normal 3 s cadence. Nothing
            # was queued here, so there is nothing to clean up. Pinned
            # by test_sse_cap_race_emits_retry_then_ends.
            yield "retry: 3000\n\n"
            yield (": too many live-update streams; retry later "
                   "(reconnecting in 3000 ms)\n\n")
            return
        sid, q = sub
        try:
            # The WHATWG spec lets the server set the reconnection time
            # via this field; 3 s keeps a restarted process from being
            # hammered by N tabs.
            yield "retry: 3000\n\n"
            # Opening comment line (research-sse §4 event catalog's
            # "(initial)" frame): self-describing first payload and a
            # framing confirmation for curl/proxy debugging.
            yield ": hf-ui live update stream\n\n"
            while True:
                # Belt & braces cleanup layer 2 (research-sse §4):
                # starlette cancels the streaming task when the client
                # goes away, but some transports do not deliver
                # http.disconnect promptly — bound worst-case cleanup
                # latency to one loop iteration.
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(
                        q.get(), timeout=events.HEARTBEAT_SECONDS)
                    yield events.format_sse(ev)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            # Layer 1 cleanup: the generator's finally runs on stream
            # end (client gone, task cancelled, or break above) and
            # pairs with the subscribe() above (same frame).
            events.unsubscribe(sid)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache",
                 # Disable nginx response buffering FOR THIS RESPONSE
                 # only (no site config change needed; deployments that
                 # strip response headers need `proxy_buffering off;`
                 # — README).
                 "X-Accel-Buffering": "no"})


class SetNoteRequest(BaseModel):
    # NOTE_MAX_LENGTH matches AddModelRequest.note (one constant, one
    # contract for the same field — records.py owns the cap, Ponytail
    # N3).
    note: str | None = Field(default=None, max_length=NOTE_MAX_LENGTH)


@app.put("/api/models/{mid}/note")
def set_note(mid: str, req: SetNoteRequest, request: Request) -> dict:
    """Set or clear the user's free-form note on a record.

    No busy guard on purpose (documented exception to the busy-guard
    policy): a note is metadata, not a file mutation — the field-level
    update() below cannot race the job's progress writes, so editing a
    downloading model's note is the intended contract. An empty string
    is treated as null (clears the note)."""
    rec = _record_or_404(mid)
    note = req.note or None
    state_mod.store().update(mid, note=note)
    # state-change audit event for this route's direct field write
    # (it does not go through the workflow helpers, so nothing else
    # would observe it).
    audit.record("api-call", "model.note.set", actor=_actor(request),
                 model={"id": mid, "name": rec.get("name")},
                 changes={"note": (rec.get("note"), note)},
                 result="ok")
    return {"id": mid, "note": note}


@app.post("/api/models/{mid}/hot", status_code=202)
def make_hot(mid: str, request: Request) -> Response:
    rec = _record_or_404(mid)
    # Perf M3: idempotency — an already-hot record must not re-copy the
    # entire model to the hot cache (O(model size) I/O) on a duplicate
    # click; answer success with no job queued.
    if rec.get("hot"):
        # Finding 3 (audit coverage): the idempotent no-op still answers
        # the command, so it still writes the command's one line — an
        # audit reader must be able to see that the user ASKED (the old
        # silence made a duplicate click indistinguishable from a
        # dropped request in the log).
        audit.record("api-call", "model.make_hot", actor=_actor(request),
                     model={"id": mid, "name": rec.get("name")},
                     params={"already_hot": True}, result="ok")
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
        why = (f"model is in an error state "
               f"({detail[:ERR_RESPONSE_MAX]}); retry the download "
               "before making it hot")
        _audit_refusal("model.make_hot", _actor(request), rec, why)
        return JSONResponse(status_code=409, content={"error": why})
    return _queue_model_job(mid, job_make_hot, mid,
                            actor=_actor(request), command="model.make_hot")


@app.post("/api/models/{mid}/unhot")
def unhot(mid: str, request: Request) -> Response:
    rec = _record_or_404(mid)
    actor = _actor(request)
    if rec.get("status") in BUSY_STATUSES:
        _audit_refusal("model.unhot", actor, rec,
                       f"model is busy ({rec['status']})")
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
        _audit_refusal("model.unhot", actor, rec,
                       scrub_error(str(e))[:ERR_RESPONSE_MAX])
        return JSONResponse(status_code=400,
                            content={"error": scrub_error(str(e))[:ERR_RESPONSE_MAX]})
    # C1 (themed review): the make-hot ARTIFACT destination is derived
    # from the persisted local_dir — validate it BEFORE the
    # synchronous rmtree. 409 = conflict: the destination is another
    # record's local_dir (unhot would destroy that record's user
    # files) or is/contains reserved hf-ui infrastructure.
    reason = check_hot_artifact_destination(state_mod.store(), rec)
    if reason is not None:
        why = f"unhot refused: {scrub_error(reason)[:ERR_RESPONSE_MAX]}"
        _audit_refusal("model.unhot", actor, rec, why)
        return JSONResponse(status_code=409, content={"error": why})
    # Capture the PRE-op values before src.unhot(rec): both sources
    # mutate the record dict IN PLACE (record["hot"] = False;
    # record["hot_size_bytes"] = 0), so reading rec.get(...) AFTER the
    # op would hand the audit event the post-op values as its "before"
    # side (a degenerate hot false->false event). rec is a deep copy
    # from store().get(), so this reads the persisted pre-op state.
    hot_before = rec.get("hot")
    hot_size_before = rec.get("hot_size_bytes")
    try:
        src.unhot(rec)
    except (KeyError, TypeError, AttributeError) as e:
        # Arch #7(c) (themed review): these three are OUR-code signals — a
        # KeyError here is NOT something the client can fix, and the old
        # catch-all below reported it as 400 "unhot failed", which told
        # the client their (perfectly valid) click was their mistake and
        # hid the bug behind a terminal status. It now records the
        # command's audit line (finding 6b idiom: a failed command must
        # not be UNRECORDED) and re-raises: the catch-all renders the
        # honest 500 + scrubs + logs the real traceback. The taxonomy
        # note above the static dir owns the policy.
        audit.record("api-call", "model.unhot", actor=actor,
                     model={"id": mid, "name": rec.get("name")},
                     result="error", error=str(e))
        raise
    except Exception as e:
        # Operational unhot failures (OSError/EACCES/EROFS from the
        # rmtree, RuntimeError from a source refusing the op) keep
        # TODAY's pinned contract: 400 + "unhot failed: <scrubbed>" (the
        # client's only lever is fixing the record/paths or retrying,
        # and the operator sees the traceback). Re-pinned in
        # tests/api/test_error_envelope.py + test_api_paths.py.
        audit.record("api-call", "model.unhot", actor=actor,
                     model={"id": mid, "name": rec.get("name")},
                     result="error", error=str(e))
        log.exception("%s: unhot failed", mid)
        raise HTTPException(400, f"unhot failed: {scrub_error(e)}") from e
    # Field-level update (review High #3): the old code upserted the whole
    # pre-operation record snapshot, clobbering any field written
    # concurrently during the unhot (e.g. check_one's update_available
    # badge + throttle stamp).
    state_mod.store().update(mid, hot=False, hot_size_bytes=0)
    # state-change audit event for this route's direct field writes
    # (synchronous route — no job events will observe them).
    audit.record("api-call", "model.unhot", actor=actor,
                 model={"id": mid, "name": rec.get("name")},
                 changes={"hot": (hot_before, False),
                          "hot_size_bytes": (hot_size_before, 0)},
                 result="ok")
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
def set_local_dir(mid: str, req: LocalDirRequest, request: Request) -> Response:
    """Assign (or clear) a destination dir on a tracked HF record (the UI's
    assign/clear dropdown).

    Arch Major-2 / Ponytail S2 (themed project-wide review): the ~190-line
    operation body — the HF-only + busy gates, the check_local_dir verdict and
    its wording, the two cross-record ownership scans, the clear-while-hot
    artifact gate plus the artifact removal, the state settle and the
    discovery-cache invalidation — moved to
    hf_ui/set_local_dir.set_local_dir_one, the sibling of
    add_model.add_one. What is left here is HTTP: resolve the record (404),
    then render the core's refusal (one refused audit line + HTTPException,
    byte-identical to the pre-move responses, including the clear-while-hot
    gate refusal that used to hand-build its own JSONResponse) or its success
    (the state-change audit line + the {"id","local_dir"} body). The
    assignment/clearing semantics and the round-by-round rationale live in
    set_local_dir.py's docstring, next to the code they describe.
    """
    rec = _record_or_404(mid)
    actor = _actor(request)
    value, refusal = set_local_dir_one(rec, req.local_dir, mid=mid)
    if refusal is not None:
        # Finding 3 (audit coverage): every local_dir refusal writes the
        # command's one api-call refused line before the raise; the
        # rendered response is byte-identical to the bare
        # HTTPException it replaced.
        _audit_refusal("model.local_dir.set", actor, rec, refusal.reason)
        raise HTTPException(refusal.status_code, refusal.reason)
    # state-change audit event for this command's direct field write(s)
    # (synchronous route — no job events will observe them).
    changes = {"local_dir": (rec.get("local_dir"), value["local_dir"])}
    if value["clear_hot"]:
        # Finding 6a: the same before/after pairs the unhot route
        # audits (the `before` values are the PRE-update record's, as
        # read at route start — rec is the pre-update snapshot).
        changes["hot"] = (rec.get("hot"), False)
        changes["hot_size_bytes"] = (rec.get("hot_size_bytes"), 0)
    audit.record("api-call", "model.local_dir.set", actor=actor,
                 model={"id": mid, "name": rec.get("name")},
                 changes=changes,
                 result="ok")
    return {"id": mid, "local_dir": value["local_dir"]}

@app.post("/api/models/{mid}/update", status_code=202)
def update_model(mid: str, request: Request) -> JSONResponse:
    return _queue_model_job(mid, job_download, mid, True,
                           actor=_actor(request), command="model.update")


@app.post("/api/models/{mid}/redownload", status_code=202)
def redownload_model(mid: str, request: Request) -> Response:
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
        why = ("re-download (snapshot verification) is only "
               "supported for Hugging Face models — Civitai "
               "re-downloads re-stream every file")
        _audit_refusal("model.redownload", _actor(request), rec, why)
        return JSONResponse(status_code=400, content={"error": why})
    return _queue_model_job(mid, job_download, mid, actor=_actor(request),
                            command="model.redownload")


@app.delete("/api/models/{mid}", status_code=202)
def delete_model(mid: str, request: Request) -> JSONResponse:
    return _queue_model_job(mid, job_delete, mid, actor=_actor(request),
                            command="model.delete")


@app.post("/api/models/{mid}/check-updates")
def check_one(mid: str, request: Request) -> Response:
    """One-model update check.

    Deliberately synchronous (documented exception): a single bounded
    ~30 s remote call whose result the caller wants immediately. Refuses
    while files are being mutated (Arch m6).

    Arch #1 (themed review, High): the guard reads BUSY_STATUSES, not
    MUTATING_STATUSES. _queue_model_job now claims status="pending" the
    moment it admits a job, so "queued, worker not started" is a persisted
    busy state on EVERY model job (the add route already had that window,
    every job does now) — and a check run inside it compares the remote
    head against PRE-operation bytes, then persists exactly the badge
    fields (update_available / remote_sha / remote_last_modified /
    last_update_check) the queued mutation is about to invalidate: the
    same silent-ordering divergence unhot and set_local_dir had. The UI
    already treats this route as unreachable while busy (_enrich derives
    `busy` from BUSY_STATUSES and the poller disables the check button),
    so this aligns the API with the existing UI contract instead of
    narrowing it. MUTATING_STATUSES keeps its narrower meaning for
    check_all (workflows.job_check_all): a whole-library pass may still
    visit a queued record, whereas skipping would silently shrink every
    sweep that happens to overlap any queued job.

    Security M-3: in-flight synchronous checks are bounded by
    _CHECK_SEM (429 past the cap) — closes the one cheap vector of the
    accepted remote-call DoS class (SECURITY.md 'Accepted risks').
    """
    rec = _record_or_404(mid)
    if rec.get("status") in BUSY_STATUSES:
        _audit_refusal("model.check", _actor(request), rec,
                       f"model is busy ({rec['status']})")
        return JSONResponse(status_code=409,
                            content={"error": f"model is busy ({rec['status']})"})
    # Security M-3: non-blocking acquire — refuse with 429 instead of
    # pinning another anyio worker with a ~30 s remote call.
    if not _CHECK_SEM.acquire(blocking=False):
        # Finding 3: the (d)-class refusal still owes its one line.
        _audit_refusal("model.check", _actor(request), rec,
                       "too many update checks in flight; retry shortly")
        return JSONResponse(
            status_code=429,
            content={"error": "too many update checks in flight; retry shortly"})
    # Themed review (finding 6e): _actor(request) was called twice
    # (check_record + the audit line) — cache it in a local.
    actor = _actor(request)
    try:
        # Round-13 (Arch Medium-2): persist under the CANONICAL STORE
        # KEY (the URL's `mid`) — identical to rec["id"] for every
        # record in the store, but load-bearing rather than assumed.
        result = check_record(rec, mid, actor=actor)
        # api-call audit event: check_record emits its own
        # state-change event when it changed fields; this line records
        # the command itself (and the no-change outcome).
        audit.record("api-call", "model.check", actor=actor,
                     model={"id": mid, "name": rec.get("name")},
                     result="ok")
        return result
    except Exception as e:
        # Themed review (finding 6b): a 500 (an escaping remote-call /
        # check failure) used to leave the command UNRECORDED — the
        # audit trail said nothing happened. Record it as an error
        # event; record() scrubs `error` itself (util.scrub_error:
        # paths + Civitai key / HF token — the same treatment as every
        # other error audit line). Re-raise so the standard 500
        # envelope is unchanged. NOTE for taxonomy readers (Arch #7):
        # this is NOT class (b) — both sources' check_for_updates are
        # documented NEVER-raise (an ordinary outage/timeout is absorbed
        # inside the source and reported via the record's badge state,
        # a 200 answer), so anything escaping here is an unexpected
        # bug-class escape, which is exactly what an honest 500 is for.
        audit.record("api-call", "model.check", actor=actor,
                     model={"id": mid, "name": rec.get("name")},
                     result="error", error=str(e))
        raise
    finally:
        _CHECK_SEM.release()


class CheckAllBody(BaseModel):
    force: bool = False


@app.post("/api/models/check-updates", status_code=202)
def check_all(body: CheckAllBody, request: Request) -> Response:
    """F-6: the all-models check runs as a tracked background job, not
    synchronously in a request thread.

    Round-13 (N5): the body is REQUIRED — a no-body POST now gets a
    FastAPI 422 instead of being silently treated as force=False.
    The UI always sends {"force": ...} (index.html checkAll).

    Finding 2 (Arch nit): the shutdown refusal joins the single (d)-class
    "not accepting work" contract — 503 + {"error": "server is shutting
    down"} — matching add_one, the queue routes, and import-all; the 202
    + {"queued": false, "reason"} shape stays the (e)-class duplicate-
    admission body ("check already running"). Both refusals write their
    audit line (finding 3).
    """
    force = bool(body.force)
    actor = _actor(request)
    current = get_runner()
    if not current.submit("check-all", job_check_all, force, actor=actor):
        if current.closed:
            _audit_refusal("check_all", actor, None,
                           "server is shutting down", job="check-all")
            return JSONResponse(status_code=503,
                                content={"error": "server is shutting down"})
        _audit_refusal("check_all", actor, None, "check already running",
                       job="check-all")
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
def import_discovered(req: ImportRequest, request: Request) -> Response:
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
    actor = _actor(request)
    rec, refusal = discovery.import_one(st, req.source, repo_id=req.repo_id,
                                        model_dir=req.model_dir,
                                        local_dir=req.local_dir)
    if rec is not None:
        audit.record("api-call", "model.import", actor=actor,
                     model={"id": rec.get("id"), "name": rec.get("name")},
                     params={"source": req.source, "repo_id": req.repo_id,
                             "model_dir": req.model_dir,
                             "local_dir": req.local_dir},
                     result="ok")
        return rec
    audit.record("api-call", "model.import", actor=actor,
                 params={"source": req.source, "repo_id": req.repo_id,
                         "model_dir": req.model_dir,
                         "local_dir": req.local_dir},
                 result="refused", error=refusal.reason)
    return JSONResponse(status_code=refusal.status_code,
                        content={"error": refusal.reason})


@app.post("/api/discovered/import-all", status_code=202)
def import_all_discovered(request: Request) -> Response:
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
    while a previous import-all job still holds the key, or — the
    Finding 2 unification (Arch nit), the SAME contract as add_one, the
    queue routes and check-all — ``503 {"error": "server is shutting
    down"}`` when the runner has been shut down (a 5xx condition does not
    wear a 2xx status; {"error"} keeps the single non-2xx envelope).
    Both refusals write their audit line (finding 3).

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
    current = get_runner()
    if not current.submit("import-all", job_import_all,
                          actor=_actor(request)):
        # Themed review (Bugs LOW-3 + Tests m4): submit() refuses for
        # TWO distinct reasons — the "import-all" key held by an
        # in-flight job, or the runner shut down (server exiting).
        # Distinct causes, and since Finding 2 distinct contracts: the
        # duplicate admission keeps the pinned 202 + {queued, reason}
        # body; the shutdown answers 503 + {"error"} (the (d)-class
        # not-accepting-work contract shared with add/queue/check-all).
        if current.closed:
            _audit_refusal("import_all", _actor(request), None,
                           "server is shutting down", job="import-all")
            return JSONResponse(status_code=503,
                                content={"error": "server is shutting down"})
        _audit_refusal("import_all", _actor(request), None,
                       "import already running", job="import-all")
        return JSONResponse(status_code=202,
                            content={"queued": False,
                                     "reason": "import already running"})
    return {"queued": True}
