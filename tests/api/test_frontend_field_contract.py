"""Frontend <-> API field-contract tripwire.

The UI (hf_ui/static/index.html) reads SPECIFIC field names off the
JSON each /api/* endpoint returns. Nothing detected a server-side
rename: the Python API tests passed, the JS tests passed, and the
browser silently rendered blank columns.

HOW IT WORKS
------------
1. Extraction is MECHANICAL, never hand-listed: field names are read
   out of index.html itself — dot accesses on the variables holding
   fetched payloads inside the exact JS functions/regions that consume
   each endpoint's body (brace-matched `function name(` spans; the
   three top-level .onclick/.addEventListener regions by markers;
   whole-line // comments and /* */ blocks are stripped so prose never
   counts as a read). Destructuring of fetch results
   (`const {status, body} = await api(...)`) is honoured: `body`/`rb`
   IS the payload container those functions dot-read.
2. The REAL payload of every endpoint comes from the in-process
   `client` fixture — including the shapes that need a record to exist
   (seeded the way the neighbouring api tests seed:
   `state_mod.store().upsert(state_mod.new_record(...))`), the 202
   submit-REFUSAL shape (the real JobRunner refusing a held key), and
   the 409 candidates shape (fake Civitai UPSTREAM only — the route
   logic rendering the response is production code).
3. Every extracted field must be a key of the corresponding real
   response, or appear in WHITELIST with its own explicit reason. A
   check ALSO fails on a whitelist entry the payload does not actually
   need, so the table cannot rot into a wildcard.
4. test_every_fetch_site_is_classified is the extraction's own
   tripwire: every `await api(` / `await post(` / `await fetch(` /
   `.json()` / `JSON.parse(` site in index.html must sit inside a
   function/region this file models — a NEW fetched-payload consumer
   added to the UI fails here until wired into the table below.

Semantics: list payloads whose items share ONE schema (models records,
log entries) are checked per item; genuinely heterogeneous feeds the UI
renders per-kind (discovered entries, audit events) are checked as a
UNION — a read field must appear on SOME real item, or its render
branch is dead code (or a rename), and the check says so.

Not exercised (stated, not silently skipped): the SUCCESS path of
POST /api/models/{id}/check-updates (single record) and the Civitai
branch of POST /api/discovered/import — both reach the network (an
update check / the Civitai model API). Their bodies are rendered by
the SAME route code paths asserted offline here; the network-side
behavior belongs to the unit tests (tests/unit/test_civitai_pipeline.py
and friends).
"""
import json
import logging
import re
import threading
import time
from pathlib import Path

import pytest

import hf_ui.add_model as add_model_mod
import hf_ui.server as server
import hf_ui.sources.civitai as civ
from hf_ui import config, discovery, events
from hf_ui import state as state_mod

INDEX_HTML = Path(__file__).resolve().parents[2] / "hf_ui" / "static" / "index.html"
_JS = INDEX_HTML.read_text(encoding="utf-8").replace("\r\n", "\n")


# ---------------------------------------------------------------------------
# Mechanical extraction from index.html
# ---------------------------------------------------------------------------

def _strip_js_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return "\n".join(ln for ln in src.split("\n")
                     if not ln.strip().startswith("//"))


def _function_span(name: str):
    """(def_line, body_src) of the (optionally async) top-level
    `function name()`, brace-matched from its opening {."""
    m = re.search(rf"^(?:async\s+)?function\s+{re.escape(name)}\s*\(",
                  _JS, re.M)
    assert m, (f"function {name}() vanished from index.html — the "
               f"tripwire table in this file must be updated with it")
    i = _JS.index("{", m.end())
    depth, j = 0, i
    while True:
        if _JS[j] == "{":
            depth += 1
        elif _JS[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return _JS.count("\n", 0, m.start()) + 1, _JS[i:j + 1]


# (label, start_marker, end_marker) for the top-level inline handlers.
# The click-delegation one ends at the local-dir change handler; the
# change one ends at askDelete; normalize ends at the filter buttons.
_REGION_DEFS = [
    ("normalize-btn-handler", '$("normalize-gguf-btn").onclick',
     'document.querySelectorAll(".filter-row'),
    ("change-delegation-handler",
     'document.addEventListener("change", async (e) =>',
     "function askDelete"),
    ("click-delegation-handler",
     'document.addEventListener("click", async (e) =>',
     "// Destination-dir assignment"),
]


def _region_spans():
    spans = {}
    for label, start_marker, end_marker in _REGION_DEFS:
        i = _JS.index(start_marker)
        j = _JS.index(end_marker, i)
        spans[label] = (i, j, _JS.count("\n", 0, i) + 1)
    return spans


_REGION_SPANS = _region_spans()


def _fields_in(label: str, var: str, text_from: str) -> dict:
    """{field: [site]} for `var.field` dot-READS in `text_from` (which
    starts AT the site's definition, so sites get real line numbers).
    Method calls (`var.method(`) are behaviour, not payload fields, and
    are excluded; the lookbehind keeps word-internal dots (`rows.map`,
    the `s.` of `rows.`) from matching a shorter var name."""
    clean = _strip_js_comments(text_from)
    def_line = _JS.count("\n", 0, _JS.index(text_from[:60])) + 1
    site = f"{label} index.html:{def_line}"
    out: dict[str, list[str]] = {}
    pat = re.compile(rf"(?<![\w.$]){re.escape(var)}\."
                     rf"([A-Za-z_$][\w$]*)(?!\s*\()")
    for m in pat.finditer(clean):
        out.setdefault(m.group(1), []).append(site)
    return out


def _merge(*dicts: dict) -> dict:
    out: dict[str, list[str]] = {}
    for d in dicts:
        for k, v in d.items():
            out.setdefault(k, []).extend(v)
    return out


def _extract(consumers) -> dict:
    """consumers: (display label, function-or-region name, payload var)."""
    fields: dict[str, list[str]] = {}
    for label, fn, var in consumers:
        if fn in _REGION_SPANS:
            i, j, _line = _REGION_SPANS[fn]
            text = _JS[i:j]
        else:
            _line, text = _function_span(fn)
        fields = _merge(fields, _fields_in(f"{label}()", var, text))
    return fields


# Endpoint table: which JS sites read which endpoint's payload under
# which variable. `resp.body` models pollAccepts' chained read of the
# api() wrapper's payload slot; nested reads (e.model.*, the aliased
# status.user -> u) get their own scan lines.
C_RECORD = [  # GET /api/models -> each models[*] record
    ("rowHtml", "rowHtml", "m"),
    ("destSelHtml", "destSelHtml", "m"),
    ("noteHtml", "noteHtml", "m"),
    ("nameLink", "nameLink", "m"),
    ("srcBadge", "srcBadge", "m"),
    ("buildDeleteItems", "buildDeleteItems", "m"),
    ("filterModels", "filterModels", "m"),
    ("sortModels", "sortModels", "m"),
    ("statusCounts", "statusCounts", "m"),
    ("askDelete", "askDelete", "x"),
    ("openNote", "openNote", "m"),
]
C_DISCOVERED = [  # GET /api/models -> discovered[*]
    ("discItemHtml", "discItemHtml", "d"),
    ("destSelHtml", "destSelHtml", "d"),
    ("destSelHtml", "destSelHtml", "x"),
]
C_MODELS_TOP = [  # GET /api/models -> the body itself
    ("pollAccepts", "pollAccepts", "resp.body"),
    ("render", "render", "lastData"),
    ("importAll", "importAll", "lastData"),
]
C_POST_MODEL = [  # POST /api/models (all branches)
    ("addModel", "addModel", "body"),
    ("confirmCand", "confirmCand", "rb"),
]
C_CANDIDATE = [("showCand", "showCand", "c")]
C_QUEUE_OP = [("callOp", "callOp", "body")]  # hot/unhot/update/redownload
C_NOTE = [("putNote", "putNote", "body")]
C_DELETE = [("confirmDelete", "confirmDelete", "body")]
C_CHECK_ONE = [("checkOne", "checkOne", "body")]
C_CHECK_ALL = [("checkAll", "checkAll", "body")]
C_IMPORT = [("importDisc", "importDisc", "rb")]
C_IMPORT_ALL = [("importAll", "importAll", "body")]
C_NORMALIZE = [("normalize-btn handler", "normalize-btn-handler", "body")]
C_LOCALDIR = [("change-delegation handler", "change-delegation-handler",
               "rb")]
C_LOGS_TOP = [("pollLogs", "pollLogs", "body")]
C_LOG_ENTRY = [("appendLogEntries", "appendLogEntries", "e"),
               ("takeSeqStream", "takeSeqStream", "e")]
C_ACTIVITY_TOP = [("pollActivity", "pollActivity", "body")]
C_ACTIVITY_ENTRY = [("fmtActivityEvent", "fmtActivityEvent", "e"),
                    ("takeSeqStream", "takeSeqStream", "e")]
C_AUTH = [("probeAuthStatus", "probeAuthStatus", "st"),
          ("authHeaderState", "authHeaderState", "status"),
          # `const u = status.user` — the payload sub-object under its
          # local name (the alias form of reading a fetched object)
          ("authHeaderState", "authHeaderState", "u")]
C_SSE = [("maybeStartSse", "maybeStartSse", "ev")]

F_RECORD = _extract(C_RECORD)
F_DISCOVERED = _extract(C_DISCOVERED)
F_MODELS_TOP = _extract(C_MODELS_TOP)
F_POST_MODEL = _extract(C_POST_MODEL)
F_CANDIDATE = _extract(C_CANDIDATE)
F_QUEUE_OP = _extract(C_QUEUE_OP)
F_NOTE = _extract(C_NOTE)
F_DELETE = _extract(C_DELETE)
F_CHECK_ONE = _extract(C_CHECK_ONE)
F_CHECK_ALL = _extract(C_CHECK_ALL)
F_IMPORT = _extract(C_IMPORT)
F_IMPORT_ALL = _extract(C_IMPORT_ALL)
F_NORMALIZE = _extract(C_NORMALIZE)
F_LOCALDIR = _extract(C_LOCALDIR)
F_LOGS_TOP = _extract(C_LOGS_TOP)
F_LOG_ENTRY = _extract(C_LOG_ENTRY)
F_ACTIVITY_TOP = _extract(C_ACTIVITY_TOP)
F_ACTIVITY_ENTRY = _extract(C_ACTIVITY_ENTRY)
_fmt_line, _fmt_src = _function_span("fmtActivityEvent")
F_ACTIVITY_NESTED = {  # fmtActivityEvent's e.model.id / e.model.name
    k.split(".")[-1]: v
    for k, v in _fields_in("fmtActivityEvent()", "e.model", _fmt_src).items()}
F_AUTH = _extract(C_AUTH)
F_SSE = _extract(C_SSE)


# ---------------------------------------------------------------------------
# Contract checking
# ---------------------------------------------------------------------------

_R_DETAIL = ("frontend `body.error || body.detail` fallback: every app "
             "error path is rewritten into the {error} envelope by "
             "server.py's exception handlers (pinned by tests/api/"
             "test_error_envelope.py) — no route emits `detail`; the "
             "read is defensive")
_R_ERROR_2XX = ("error-envelope key: never present on a 2xx body — "
                "asserted against the REAL 4xx body of this endpoint "
                "family in the error probes of this file")
_R_REASON_REFUSED = ("present only on the 202 submit-REFUSAL body "
                     "({queued:false, reason}) — asserted against that "
                     "real response in test_queue_refusals_carry_queued_"
                     "and_reason (same _queue_model_job owner as hot/"
                     "update/redownload) and the import-all refusal "
                     "probe below")


def _check_contract(name: str, items: list, fields: dict,
                    whitelist: dict, union: bool = False) -> None:
    assert items, f"{name}: no payload items — the seed produced nothing"
    missing: dict[str, list[str]] = {}
    used: set[str] = set()
    for field, sites in fields.items():
        present = (any(field in it for it in items) if union
                   else all(field in it for it in items))
        if present:
            continue
        if field in whitelist:
            used.add(field)
            continue
        missing[field] = sites
    if missing:
        lines = [f"{name}: the frontend reads field(s) the response lacks."]
        for field, sites in sorted(missing.items()):
            lines.append(f"  - '{field}' read at: "
                         f"{', '.join(sorted(set(sites)))}")
        lines.append(f"  keys actually present on the response item: "
                     f"{sorted(items[0])}")
        lines.append("  A server-side rename/removal: update the UI "
                     "(hf_ui/static/index.html) or restore the field. A "
                     "legitimate absence: whitelist it WITH ITS REASON.")
        pytest.fail("\n".join(lines))
    stale = sorted(set(whitelist) - used)
    if stale:
        pytest.fail(f"{name}: WHITELIST entries no longer needed: {stale} "
                    "(the field is present — delete the excuse; a stale "
                    "whitelist is how a wildcard is reborn)")


def _seed(mid: str, **fields) -> None:
    fields.setdefault("source", "huggingface")
    fields.setdefault("name", mid.replace("--", "/"))
    fields.setdefault("repo_id", fields["name"])
    state_mod.store().upsert(state_mod.new_record(id=mid, **fields))


def _fake_civitai_upstream(monkeypatch, payload: dict) -> None:
    """Fake the Civitai API RESPONSE OBJECT only — from
    CivitaiSource._api_get's parsing through the route's 409 rendering,
    every layer stays production code."""
    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    monkeypatch.setattr(civ.session, "get", lambda *a, **k: _Resp())


class _BusyKey:
    """Hold a runner key so the route's REAL submit-refusal branch
    ({queued:false, reason:"... already running"}) is what answers the
    request. Releases in __exit__ — a blocked worker thread must never
    outlive the test."""

    def __init__(self, key: str):
        self.key, self.ev = key, threading.Event()

    def __enter__(self):
        # Determinism fix (this round — the one pre-existing suite flake):
        # a route POST EARLIER IN THE SAME TEST may have queued this very
        # key microseconds ago (the route answered 202 once the job was
        # queued; its patched no-op fn finishes at once, but the Future
        # can still be mid-settle when we get here). Waiting for the key
        # to drain keeps the assert below about what it tests — OUR
        # refusal branch — instead of racing the worker. Same idiom as
        # __exit__'s release wait; a still-held key after the deadline
        # lets the assert fail LOUDLY, unchanged.
        deadline = time.time() + 10
        while self.key in server.runner.running_keys():
            if time.time() > deadline:
                break
            time.sleep(0.02)
        # The runner passes the `actor` kwarg through to fn (the real
        # jobs accept it), so the blocker must swallow it.
        assert server.runner.submit(
            self.key, lambda **kw: self.ev.wait(), actor="tripwire"), \
            f"failed to occupy runner key {self.key!r}"
        return self

    def __exit__(self, *exc):
        self.ev.set()
        deadline = time.time() + 10
        while time.time() < deadline:
            if self.key not in server.runner.running_keys():
                break
            time.sleep(0.02)
        return False


# SSE bus is module-global state that outlives a TestClient — reset per
# test (same reason tests/api/test_sse_events.py gives for its copy).
@pytest.fixture(autouse=True)
def _fresh_sse_bus(monkeypatch):
    events.unbind()
    monkeypatch.setattr(events, "_subscribers", {})
    monkeypatch.setattr(events, "_log_pending", {})
    monkeypatch.setattr(events, "_drops", 0)
    monkeypatch.setattr(events, "_drop_logged", False)
    monkeypatch.setattr(events, "_flush_scheduled", False)
    yield
    events.unbind()


# ---------------------------------------------------------------------------
# GET /api/models
# ---------------------------------------------------------------------------

def test_get_models_records_match_the_fields_the_ui_reads(client, monkeypatch):
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id: None)
    _seed("org--tripwire", status="done", note="pinned note")
    _seed("civ--trip", source="civitai.com", civitai_model_id=77,
          civitai_dir="77-trip", status="done")
    # All THREE discovered shapes (loose dest dir, HF cache dir,
    # Civitai cache dir): discItemHtml renders them per-shape, so the
    # discovered contract runs in union mode over three real entries.
    loose = Path(config.MODEL_ROOT) / "loose-tripwire"
    loose.mkdir(parents=True, exist_ok=True)
    (loose / "m.safetensors").write_bytes(b"x")
    hub = Path(config.HF_HOME_COLD) / "hub" / "models--disc--overed"
    (hub / "snapshots" / "abc").mkdir(parents=True, exist_ok=True)
    (hub / "snapshots" / "abc" / "w.safetensors").write_bytes(b"y")
    civ_dir = Path(config.CIVITAI_DIR_COLD) / "77-untracked-dir"
    civ_dir.mkdir(parents=True, exist_ok=True)
    (civ_dir / "w.safetensors").write_bytes(b"z")

    r = client.get("/api/models")
    assert r.status_code == 200, r.text
    body = r.json()
    # Seed sanity FIRST, so a contract failure reads as a contract
    # failure, not as a broken fixture.
    assert len(body["models"]) == 2, body["models"]
    kinds = {(bool(d.get("dest_dir")), bool(d.get("model_id")),
              bool(d.get("repo_id"))) for d in body["discovered"]}
    assert {(True, False, False), (False, True, False),
            (False, False, True)} <= kinds, body["discovered"]

    _check_contract("GET /api/models [body] (pollAccepts/render/importAll "
                    "read the top level)", [body], F_MODELS_TOP, {})
    _check_contract("GET /api/models models[*] (rowHtml and friends read "
                    "every record the same way)", body["models"], F_RECORD,
                    {})
    _check_contract("GET /api/models discovered[*] (discItemHtml reads "
                    "per-shape fields — union over the three real shapes)",
                    body["discovered"], F_DISCOVERED, {}, union=True)


# ---------------------------------------------------------------------------
# POST /api/models
# ---------------------------------------------------------------------------

def test_add_model_202_carries_the_id_the_ui_toasts(client, monkeypatch):
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id: None)
    # The download JOB is the route's side effect; the RESPONSE body
    # (what the contract covers) is rendered by the route regardless.
    monkeypatch.setattr(add_model_mod, "job_download", lambda *a, **k: None)
    r = client.post("/api/models", json={"source": "huggingface",
                                         "name": "Org/Tripwire"})
    assert r.status_code == 202, r.text
    _check_contract("POST /api/models [202 accepted]", [r.json()],
                    F_POST_MODEL,
                    {"candidates": "appears only on the 409 disambiguation "
                                   "body — asserted for real in "
                                   "test_add_model_409_candidates_match_"
                                   "showcand",
                     "error": _R_ERROR_2XX,
                     "detail": _R_DETAIL})


def test_add_model_409_candidates_match_showcand(client, monkeypatch):
    _fake_civitai_upstream(monkeypatch, {"items": [
        {"id": 11, "name": "Ambig One", "type": "Checkpoint",
         "modelVersions": [1]},
        {"id": 22, "name": "Ambig Two", "type": "LORA",
         "modelVersions": [1, 2]}]})
    r = client.post("/api/models", json={"source": "civitai.com",
                                         "name": "Ambig Model"})
    assert r.status_code == 409, r.text
    body = r.json()
    _check_contract("POST /api/models [409 ambiguous] (addModel reads "
                    "body.candidates)", [body], F_POST_MODEL,
                    {"id": "the accepted/refused bodies carry it — "
                            "asserted in test_add_model_202_... and "
                            "test_add_model_refused_...",
                     "error": _R_ERROR_2XX,
                     "detail": _R_DETAIL})
    _check_contract("POST /api/models [409 candidates[*]] (showCand "
                    "renders every candidate row)", body["candidates"],
                    F_CANDIDATE, {})


def test_add_model_refused_carries_id_and_error(client, monkeypatch):
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id: None)
    monkeypatch.setattr(add_model_mod, "job_download", lambda *a, **k: None)
    _seed("org--dup", status="done")
    r = client.post("/api/models", json={"source": "huggingface",
                                         "name": "org/dup"})
    assert r.status_code == 409, r.text
    _check_contract("POST /api/models [refused: duplicate]", [r.json()],
                    F_POST_MODEL,
                    {"candidates": "409-ambiguous body only (asserted in "
                                   "test_add_model_409_candidates_match_"
                                   "showcand)",
                     "id": "read by addModel's SUCCESS toast / confirmCand "
                           "— present on the accepted body (asserted in "
                           "test_add_model_202_...); a refusal without a "
                           "resolved id carries only {error}",
                     "detail": _R_DETAIL})


# ---------------------------------------------------------------------------
# Queue routes + unhot
# ---------------------------------------------------------------------------

def test_queue_routes_success_carries_queued(client, monkeypatch):
    for name in ("job_download", "job_make_hot"):
        monkeypatch.setattr(server, name, lambda *a, **k: None)
    for mid in ("org--q-hot", "org--q-up", "org--q-re"):
        _seed(mid, status="done")
    r = client.post("/api/models/org--q-hot/hot")
    assert r.status_code == 202, r.text
    _check_contract("POST /api/models/{id}/hot [202 queued]", [r.json()],
                    F_QUEUE_OP, {"reason": _R_REASON_REFUSED,
                                 "error": _R_ERROR_2XX,
                                 "detail": _R_DETAIL})
    for mid, route in (("org--q-up", "update"), ("org--q-re", "redownload")):
        rr = client.post(f"/api/models/{mid}/{route}")
        assert rr.status_code == 202, rr.text
        _check_contract(f"POST /api/models/{{id}}/{route} [202 queued]",
                        [rr.json()], F_QUEUE_OP,
                        {"reason": _R_REASON_REFUSED,
                         "error": _R_ERROR_2XX, "detail": _R_DETAIL})


def test_queue_refusals_carry_queued_and_reason(client, monkeypatch):
    """callOp's `body.queued === false` branch — and the `reason` it
    toasts — only exists on _queue_model_job's submit-REFUSAL body.
    The refusal here is the REAL JobRunner refusing a duplicate key."""
    monkeypatch.setattr(server, "job_download", lambda *a, **k: None)
    monkeypatch.setattr(server, "job_make_hot", lambda *a, **k: None)
    _seed("org--q-ref", status="done")
    with _BusyKey("org--q-ref"):
        for route in ("hot", "update", "redownload"):
            r = client.post(f"/api/models/org--q-ref/{route}")
            assert r.status_code == 202, f"{route}: {r.text}"
            _check_contract(
                f"POST /api/models/{{id}}/{route} [202 REFUSED]",
                [r.json()], F_QUEUE_OP,
                {"error": "the >=400 branches carry {error} instead — "
                          "asserted against the real 409 busy body in "
                          "test_unhot_sync_and_busy_error",
                 "detail": _R_DETAIL})
            assert r.json()["queued"] is False and r.json()["reason"], \
                r.json()


def test_delete_carries_queued_and_404_error(client, monkeypatch):
    monkeypatch.setattr(server, "job_delete", lambda *a, **k: None)
    _seed("org--gone", status="done")
    r = client.delete("/api/models/org--gone")
    assert r.status_code == 202, r.text
    _check_contract("DELETE /api/models/{id} [202 queued] (confirmDelete "
                    "reads nothing on success)", [r.json()], F_DELETE,
                    {"error": _R_ERROR_2XX + " (the 404 below is this "
                               "route's real error shape)",
                     "detail": _R_DETAIL})
    r404 = client.delete("/api/models/no-such-model")
    assert r404.status_code == 404, r404.text
    _check_contract("DELETE /api/models/{id} [404] (confirmDelete's "
                    "body.error toast)", [r404.json()], F_DELETE,
                    {"detail": _R_DETAIL})


def test_unhot_sync_and_busy_error(client, monkeypatch):
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id: None)
    _seed("org--cold-model", status="done", hot=False)
    r = client.post("/api/models/org--cold-model/unhot")
    assert r.status_code == 200, r.text
    _check_contract("POST /api/models/{id}/unhot [200 sync]", [r.json()],
                    F_QUEUE_OP,
                    {"queued": "unhot's success is the SYNCHRONOUS shape "
                               "{hot:false} (server unhot_model) — callOp "
                               "only reacts to queued===false, which this "
                               "body cannot carry",
                     "reason": "refused-branch-only on the queued routes; "
                               "unhot never queues",
                     "error": _R_ERROR_2XX + " — the busy 409 is asserted "
                               "right below",
                     "detail": _R_DETAIL})
    _seed("org--busy-model", status="downloading")
    r2 = client.post("/api/models/org--busy-model/unhot")
    assert r2.status_code == 409, r2.text
    _check_contract("POST /api/models/{id}/unhot [409 busy]", [r2.json()],
                    F_QUEUE_OP,
                    {"queued": "the error envelope carries only {error}",
                     "reason": "the error envelope carries only {error}",
                     "detail": _R_DETAIL})


# ---------------------------------------------------------------------------
# note / local-dir / check-one
# ---------------------------------------------------------------------------

def test_note_localdir_checkone_contracts(client, monkeypatch):
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id: None)
    _seed("org--fields", status="done")

    r = client.put("/api/models/org--fields/note", json={"note": "hi"})
    assert r.status_code == 200, r.text
    _check_contract("PUT /api/models/{id}/note [200 {id,note}] (putNote "
                    "only ever reads the error envelope)", [r.json()],
                    F_NOTE, {"error": _R_ERROR_2XX, "detail": _R_DETAIL})

    d = Path(config.MODEL_ROOT) / "assigned-dir"
    d.mkdir(parents=True, exist_ok=True)
    r2 = client.post("/api/models/org--fields/local-dir",
                     json={"local_dir": str(d)})
    assert r2.status_code == 200, r2.text
    r3 = client.post("/api/models/no-such-model/local-dir",
                     json={"local_dir": str(d)})
    assert r3.status_code == 404, r3.text
    _check_contract("POST /api/models/{id}/local-dir [404] (the "
                    "change-delegation handler's rb.error toast)",
                    [r3.json()], F_LOCALDIR, {"detail": _R_DETAIL})

    r4 = client.post("/api/models/no-such-model/check-updates")
    assert r4.status_code == 404, r4.text
    _check_contract("POST /api/models/{id}/check-updates [404] (checkOne's "
                    "body.error toast; its network-bound SUCCESS body is "
                    "never read by the UI — see the module docstring)",
                    [r4.json()], F_CHECK_ONE, {"detail": _R_DETAIL})


# ---------------------------------------------------------------------------
# check-all / import / import-all / normalize
# ---------------------------------------------------------------------------

def test_check_all_import_all_and_import_contracts(client, monkeypatch):
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id: None)
    monkeypatch.setattr(server, "job_check_all", lambda *a, **k: None)
    monkeypatch.setattr(server, "job_import_all", lambda *a, **k: None)

    r = client.post("/api/models/check-updates", json={"force": False})
    assert r.status_code == 202, r.text
    _check_contract("POST /api/models/check-updates [202]", [r.json()],
                    F_CHECK_ALL, {"error": _R_ERROR_2XX + " (the 422 "
                                  "below is this route's real error "
                                  "shape)", "detail": _R_DETAIL})
    r_bodyless = client.post("/api/models/check-updates")
    assert r_bodyless.status_code == 422, r_bodyless.text
    _check_contract("POST /api/models/check-updates [422]",
                    [r_bodyless.json()], F_CHECK_ALL,
                    {"queued": "the error envelope carries only {error}",
                     "detail": _R_DETAIL})

    r2 = client.post("/api/discovered/import-all")
    assert r2.status_code == 202, r2.text
    _check_contract("POST /api/discovered/import-all [202]", [r2.json()],
                    F_IMPORT_ALL, {"reason": _R_REASON_REFUSED,
                                   "error": _R_ERROR_2XX,
                                   "detail": _R_DETAIL})
    with _BusyKey("import-all"):
        r3 = client.post("/api/discovered/import-all")
        assert r3.status_code == 202, r3.text
        _check_contract("POST /api/discovered/import-all [202 REFUSED] "
                        "(importAll's body.reason toast)", [r3.json()],
                        F_IMPORT_ALL, {"error": _R_ERROR_2XX,
                                       "detail": _R_DETAIL})
        assert r3.json()["queued"] is False and r3.json()["reason"]

    loose2 = Path(config.MODEL_ROOT) / "import-me"
    loose2.mkdir(parents=True, exist_ok=True)
    (loose2 / "m.safetensors").write_bytes(b"x")
    r4 = client.post("/api/discovered/import",
                     json={"source": "huggingface",
                           "local_dir": str(loose2),
                           "repo_id": "tripwire/organic"})
    assert r4.status_code == 200, r4.text
    _check_contract("POST /api/discovered/import [200 record] (importDisc "
                    "toasts rb.id)", [r4.json()], F_IMPORT,
                    # NOTE: the success body IS a full record, which
                    # legitimately carries its own `error` column — no
                    # whitelist excuse needed for it here.
                    {"detail": _R_DETAIL})
    r5 = client.post("/api/discovered/import",
                     json={"source": "huggingface", "local_dir": "/etc",
                           "repo_id": "tripwire/organic"})
    assert r5.status_code == 400, r5.text
    _check_contract("POST /api/discovered/import [refused]", [r5.json()],
                    F_IMPORT,
                    {"id": "the success body carries it (asserted by the "
                           "import success check above); an import "
                           "refusal has no record",
                     "detail": _R_DETAIL})


def test_normalize_gguf_summary_keys(client):
    r = client.post("/api/normalize-gguf")
    assert r.status_code == 200, r.text
    _check_contract("POST /api/normalize-gguf [200 summary] (the button "
                    "handler toasts linked/unchanged/missing/skipped)",
                    [r.json()], F_NORMALIZE,
                    {"error": _R_ERROR_2XX, "detail": _R_DETAIL})


# ---------------------------------------------------------------------------
# Logs / activity / auth / SSE
# ---------------------------------------------------------------------------

def test_logs_entries_carry_the_fields_the_ui_renders(client):
    logging.getLogger("hf_ui.tripwire").info("tripwire log line")
    r = client.get("/api/logs?after=0")
    assert r.status_code == 200, r.text
    body = r.json()
    _check_contract("GET /api/logs [body] (pollLogs reads body.entries/"
                    "body.last)", [body], F_LOGS_TOP, {})
    assert body["entries"], "the seeded log line never reached logbuf"
    _check_contract("GET /api/logs entries[*] (appendLogEntries formats "
                    "each line; takeSeqStream reads seq)",
                    body["entries"], F_LOG_ENTRY, {})


def test_audit_events_carry_the_fields_the_ui_renders(client, monkeypatch):
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id: None)
    _seed("org--audited", status="done")
    client.put("/api/models/org--audited/note", json={"note": "audit me"})
    d = Path(config.MODEL_ROOT) / "audit-dir"
    d.mkdir(parents=True, exist_ok=True)
    client.post("/api/models/org--audited/local-dir",
                json={"local_dir": str(d)})
    client.post("/api/normalize-gguf")
    client.post("/api/discovered/import",  # refused -> error field
                json={"source": "huggingface", "local_dir": "/etc",
                      "repo_id": "tripwire/organic"})

    r = client.get("/api/audit?after=0")
    assert r.status_code == 200, r.text
    body = r.json()
    _check_contract("GET /api/audit [body] (pollActivity reads "
                    "body.entries/body.last)", [body], F_ACTIVITY_TOP, {})
    assert body["entries"], "no audit events were recorded"
    _check_contract("GET /api/audit entries[*] (fmtActivityEvent formats "
                    "each event — union over the kinds it branches on)",
                    body["entries"], F_ACTIVITY_ENTRY,
                    {"job": "only job-lifecycle events carry it "
                            "(hf_ui/jobs.py's audit calls); the "
                            "synchronous api-call events exercised here "
                            "never do — fmtActivityEvent reads it as the "
                            "target fallback after model"},
                    union=True)
    models_objs = [e["model"] for e in body["entries"] if "model" in e]
    assert models_objs, "expected at least one model-bearing audit event"
    _check_contract("GET /api/audit entries[*].model (fmtActivityEvent "
                    "reads e.model.id / e.model.name)", models_objs,
                    F_ACTIVITY_NESTED, {}, union=True)


def test_auth_status_probe_fields(client):
    r = client.get("/api/auth/status")
    assert r.status_code == 200, r.text
    _check_contract("GET /api/auth/status [200] (probeAuthStatus caches "
                    "st.mode; authHeaderState reads mode/authenticated/"
                    "user and the user object's name/sub)", [r.json()],
                    F_AUTH,
                    {"name": "the OIDC-mode authenticated user object "
                             "(hf_ui/oidc.py status(), claims verified "
                             "from the id_token; the user key is null in "
                             "open/basic mode — authHeaderState guards "
                             "`u = status.user` for non-null)",
                     "sub": "same as name: oidc-authenticated body only"})


def _sse_next_data(lines, timeout=10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        for line in lines:
            if line.startswith("data: "):
                return json.loads(line[len("data: "):])
    raise AssertionError("no SSE data: frame within the timeout")


def test_sse_frames_carry_the_fields_the_ui_reads(client, monkeypatch):
    monkeypatch.setattr(events, "LOG_FLUSH_SECONDS", 0.1)
    with client.stream("GET", "/api/events") as r:
        assert r.status_code == 200
        lines = r.iter_lines()
        next(lines)  # the retry: frame

        logging.getLogger("hf_ui.tripwire_sse").info("sse tripwire batch")
        ev = _sse_next_data(lines)
        assert ev.get("type") == "logs", ev
        _check_contract("GET /api/events [logs frame] (maybeStartSse "
                        "forwards ev.entries/ev.last to ingestLogBatch)",
                        [ev], F_SSE, {})
        _check_contract("GET /api/events [logs frame entries[*]] (same "
                        "renderers as GET /api/logs)", ev["entries"],
                        F_LOG_ENTRY, {})

        state_mod.store().upsert(state_mod.new_record(
            id="org--sse-ev", source="huggingface", name="org/sse-ev",
            repo_id="org/sse-ev", status="done"))
        ev2 = _sse_next_data(lines)
        assert ev2.get("type") == "model", ev2
        _check_contract("GET /api/events [model frame] (maybeStartSse "
                        "refreshes on ev.type)", [ev2], F_SSE,
                        {"entries": "log-batch frames only — a model "
                                    "notification is {type,id,status}; "
                                    "the logs frame above carries the "
                                    "real entries",
                         "last": "log-batch frames only (same reason as "
                                 "entries)"})


# ---------------------------------------------------------------------------
# Extraction drift guard
# ---------------------------------------------------------------------------

_CLASSIFIED_FETCH_SITES = {
    # api()/post(): the transport core. refresh(): hands resp to
    # pollAccepts (modelled). renderAuthArea(): the sign-out fetch
    # DISCARDS its response (await fetch(...logout); location.href =
    # ... — nothing read off the body). The three "-handler" labels
    # are the top-level regions in _REGION_DEFS.
    "api", "post", "refresh", "addModel", "confirmCand", "callOp",
    "checkOne", "checkAll", "confirmDelete", "putNote", "importAll",
    "importDisc", "pollLogs", "pollActivity", "render", "probeAuthStatus",
    "authHeaderState", "renderAuthArea", "maybeStartSse",
    "normalize-btn-handler", "change-delegation-handler",
    "click-delegation-handler",
}

_FETCH_SITE_RE = re.compile(
    r"await api\(|await post\(|await fetch\(|\.json\(\)|JSON\.parse\(")


def test_every_fetch_site_is_classified():
    """A new `await api(` / `await post(` / `await fetch(` / `.json()`
    / `JSON.parse(` site in index.html outside the modelled
    functions/regions is a NEW fetched-payload consumer: the tripwire
    table must grow with it instead of silently not covering it."""
    fn_spans = [(m.group(1), m.start())
                for m in re.finditer(
                    r"^(?:async\s+)?function\s+(\w+)\s*\(", _JS, re.M)]
    fn_spans.sort(key=lambda t: t[1])
    unmapped = []
    for m in _FETCH_SITE_RE.finditer(_JS):
        pos = m.start()
        line = _JS.count("\n", 0, pos) + 1
        label = None
        for name, start in fn_spans:
            if start < pos:
                label = name
        for label_, (i, j, _ln) in _REGION_SPANS.items():
            if i <= pos <= j:
                label = label_
                break
        if label not in _CLASSIFIED_FETCH_SITES:
            unmapped.append(f"line {line} (inside {label!r}): "
                            f"{_JS.splitlines()[line - 1].strip()}")
    if unmapped:
        pytest.fail(
            "index.html gained fetch/JSON.parse site(s) not modelled by "
            "this tripwire — wire the new consumer into the endpoint "
            "table (or add the enclosing label to "
            "_CLASSIFIED_FETCH_SITES with its reason):\n  "
            + "\n  ".join(unmapped))


# ---------------------------------------------------------------------------
# Binding coverage: every fetched-payload VARIABLE inside a modelled
# site must be a scanned variable (a new `const jb = await nb.json()`
# inside an already-modelled function would otherwise slip between the
# two checks: its fetch site is classified, but no field table reads it)
# ---------------------------------------------------------------------------

_SCANNED_VARS: dict = {}
for _c in (C_RECORD + C_DISCOVERED + C_MODELS_TOP + C_POST_MODEL
           + C_CANDIDATE + C_QUEUE_OP + C_NOTE + C_DELETE + C_CHECK_ONE
           + C_CHECK_ALL + C_IMPORT + C_IMPORT_ALL + C_NORMALIZE
           + C_LOCALDIR + C_LOGS_TOP + C_LOG_ENTRY + C_ACTIVITY_TOP
           + C_ACTIVITY_ENTRY + C_AUTH + C_SSE):
    _SCANNED_VARS.setdefault(_c[1], set()).add(_c[2])

# api() is the transport core: it binds the ONE payload slot every
# consumer destructures; it is validated THROUGH its consumers, so its
# own internal bindings are exempt (reason).
_TRANSPORT_FNS = {"api": "transport core: the single fetch/JSON hub, "
                          "validated through every consumer above"}
# Wrapper bindings (the api()/post()/fetch() result object itself,
# not the parsed payload): only .status/.body/.ok are read off them;
# .body's payload reads are modelled via destructuring/slot bindings.
_WRAPPER_VARS = {"r", "resp"}

_BIND_FETCH = re.compile(
    r"(?:const|let)\s+(\w+)\s*=\s*await\s+(?:api|post|fetch)\(")
_BIND_DESTRUCTURE = re.compile(
    r"(?:const|let)\s*\{([^}]*)\}\s*=\s*await\s+(?:api|post|fetch)\(")
_BIND_JSON = re.compile(
    r"(?:const|let\s+)?(\w+)\s*=\s*await\s+\w+\.json\(\)")
_BIND_PARSE = re.compile(
    r"(?:const|let\s+)?(\w+)\s*=\s*JSON\.parse\(([^)]{0,40})")
_BIND_SLOT = re.compile(
    r"(?:^|[\s;])(\w+)\s*=\s*\w+\.body\b", re.M)


def test_every_payload_binding_is_modelled():
    """Inside every modelled function/region, any variable bound from
    a fetch result (destructured `body`, `x.json()`, `JSON.parse(...)`,
    or `wrapper.body`) must be a variable the field tables scan — or
    an explicitly exempted wrapper/transport/DOM-dataset binding."""
    problems = []
    for fn, svars in sorted(_SCANNED_VARS.items()):
        if fn in _REGION_SPANS:
            i, j, _ = _REGION_SPANS[fn]
            body = _JS[i:j]
        else:
            body = _function_span(fn)[1]
        found: dict[str, str] = {}
        for m in _BIND_FETCH.finditer(body):
            if m.group(1) not in _WRAPPER_VARS:
                found[m.group(1)] = "await api/post/fetch() (unwrapped)"
        for m in _BIND_DESTRUCTURE.finditer(body):
            for part in m.group(1).split(","):
                part = part.strip()
                if part.startswith("body:"):
                    found[part.split(":", 1)[1].strip()] = "destructured body"
                elif part == "body":
                    found["body"] = "destructured body"
        for m in _BIND_JSON.finditer(body):
            found[m.group(1)] = "await x.json()"
        for m in _BIND_PARSE.finditer(body):
            if "dataset" in m.group(2):
                continue  # the UI's OWN el.dataset JSON, never fetched
            found[m.group(1)] = "JSON.parse(...)"
        for m in _BIND_SLOT.finditer(body):
            found[m.group(1)] = "wrapper.body assignment"
        for var, how in sorted(found.items()):
            if var in svars:
                continue
            problems.append(f"{fn}(): variable '{var}' bound from {how} "
                            f"is scanned by NO field table — its reads "
                            f"would drift unseen")
    for fn, reason in _TRANSPORT_FNS.items():
        assert fn in {f for _, f, _ in (C_RECORD + C_POST_MODEL)} | \
            set(_CLASSIFIED_FETCH_SITES), f"transport fn {fn} renamed?"
        assert reason
    if problems:
        pytest.fail(
            "index.html binds fetched payload(s) the tripwire does not "
            "model:\n  " + "\n  ".join(problems)
            + "\n  Add the variable to that site's consumer tuple in "
            "the endpoint table (a real read) or to _WRAPPER_VARS/_"
            "TRANSPORT_FNS (a wrapper, with the reason it carries no "
            "payload reads).")
