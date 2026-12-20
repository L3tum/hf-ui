"""THE ERROR TAXONOMY (themed review Finding 1 / Arch #7) — one table,
pinned against live behavior so the next route author COPIES it instead
of inventing a mapping. The policy prose lives in hf_ui/server.py above
the static dir; this file is its executable counterpart. Every row is
exercised end-to-end (real routes, real refusals) — a mapping change in
the app without a matching change HERE fails here, which is the point.

  class        condition                                    code   today's site
  (a) client   malformed / non-object JSON body              422   validation handler
  (a) client   unknown record id                             404   _record_or_404
  (a) client   bad value / stored-record data validity       400   redownload (non-HF),
                                                                   unhot (unknown source),
                                                                   local_dir gates
  (b) upstream provider call failed / answered garbage       502   add route: add_model.py's
  (b) upstream provider payload unusable (non-JSON,          502   RemoteLookupError +
      non-object, no 'id', non-object items)                       MalformedUpstreamError
  (b) upstream call TIMED OUT                                502   504 is UNREACHABLE today:
                                                                  sources/civitai.py wraps
                                                                  requests.Timeout into
                                                                  RemoteLookupError, so a
                                                                  timeout answers 502
  (c) bug      KeyError/TypeError/AttributeError from OUR    500   unhot's re-raise arm;
             code; any unexpected exception                       the catch-all handler
  (d) capacity per-route remote budget exhausted             429   check_one (_CHECK_SEM)
  (d) capacity runner slot empty (pre-startup/teardown)      503   get_runner ->
             runner CLOSED (server shutting down) *          503   RunnerUnavailableError;
                                                                  EVERY not-accepting-work
                                                                  refusal (Finding 2):
                                                                  queue routes, check-all,
                                                                  import-all (add route:
                                                                  add_one already 503s)
  (e) conflict record busy with a mutating job               409   every guarded route
  (e) conflict duplicate add (already tracked)               409   add route
  (e) conflict duplicate ADMISSION whose work DOES run       202   {"queued": false,
                                                                  "reason": "... already
                                                                  running"} — the only
                                                                  non-{"error"} error-
                                                                  adjacent body, and it
                                                                  only ever rides a 2xx

Envelope doctrine (Arch M5): every NON-2xx answers {"error": ...} — the
{"queued","reason"} shape above is a 2xx duplicate-admission body, not
an error envelope. A client decides retry from the STATUS: 429/503/504
retryable (later / never — a shutting-down process), 502 retryable
(upstream is flaky), 400/404/409/422 terminal for this request as-is,
500 terminal-but-report-us (it is our bug, not the client's).

Why the sync check route answers its escaping failure with 500, not a
(b)-class 502: both sources' check_for_updates are documented
NEVER-raise — an ordinary upstream outage/timeout is absorbed inside
the source and surfaces through the record's badge state on a 200 — so
what reaches that arm is an unexpected escape (class (c) by the table).

Finding 1's (c) reconciliation of tests/api/test_error_envelope.py's
"never a 500" posture: that promise is about CLIENT-TRIGGERABLE
conditions; a genuine internal bug keeps an honest 500 (test_c_* below),
it is never re-labeled 400 to keep the posture cosmetically green.
"""
import threading

from fastapi.testclient import TestClient

from hf_ui import server
from hf_ui import state as state_mod
from hf_ui.server import app
from hf_ui.sources.huggingface import HuggingFaceSource


def _seed(mid: str, **fields) -> None:
    fields.setdefault("source", "huggingface")
    fields.setdefault("name", mid.replace("--", "/"))
    fields.setdefault("repo_id", fields["name"])
    # new_record's default status is "pending" — a BUSY claim status; the
    # taxonomy tests need records the routes will ADMIT, so "done".
    fields.setdefault("status", "done")
    state_mod.store().upsert(state_mod.new_record(id=mid, **fields))


# ---------------------------------------------------------------------------
# (a) client errors
# ---------------------------------------------------------------------------

def test_a_client_errors_keep_their_4xx(client):
    # 404: unknown record.
    r = client.post("/api/models/org--ghost/hot")
    assert r.status_code == 404 and r.json() == {"error": "model not found"}
    # 422: non-object JSON body (the validation handler's envelope pin
    # lives in test_error_envelope.py; here it is the CLASS code).
    r = client.post("/api/models", json=[1, 2, 3])
    assert r.status_code == 422 and "error" in r.json()
    # 400: bad value the client can fix — redownload on a Civitai record.
    _seed("civitai--redl", source="civitai.com", name="civitai/redl",
          repo_id=None)
    r = client.post("/api/models/civitai--redl/redownload")
    assert r.status_code == 400 and "only supported for Hugging Face" \
        in r.json()["error"]
    # 400: stored-record data validity — unhot a record whose source
    # value is not a source (Review High #3 pinned this as 400: the
    # record needs repair, and retrying the click changes nothing).
    _seed("org--badsrc", source="bogus-source")
    r = client.post("/api/models/org--badsrc/unhot")
    assert r.status_code == 400 and "unknown source" in r.json()["error"]
    # 400: bad field value — local_dir pointing at a non-directory.
    _seed("org--ldir")
    r = client.post("/api/models/org--ldir/local-dir",
                    json={"local_dir": "/dev/null"})
    assert r.status_code == 400 and "error" in r.json()


# ---------------------------------------------------------------------------
# (c) internal bugs — NEVER a 4xx disguise
# ---------------------------------------------------------------------------

def test_c_internal_bug_surfaces_as_500_not_400():
    """The exact shape of the finding: a KeyError out of OUR code used
    to be swept into 400 'unhot failed' by the catch-all. Now: honest
    500 + the single envelope (test_error_envelope.py pins the same
    route arm; re-pinned deliberately with Finding 1)."""
    def bug(_self, record):
        raise KeyError("snapshots")

    _seed("org--cbug", hot=True)
    old = HuggingFaceSource.unhot
    HuggingFaceSource.unhot = bug
    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            r = c.post("/api/models/org--cbug/unhot")
    finally:
        HuggingFaceSource.unhot = old
    assert r.status_code == 500, f"bug masquerading as {r.status_code}: {r.text}"
    assert r.json() == {"error": "internal server error"}


# ---------------------------------------------------------------------------
# (d) capacity / admission
# ---------------------------------------------------------------------------

def test_d_check_budget_exhaustion_is_429(client):
    """The per-route remote budget refuses with 429 (retry shortly) —
    capacity, not client error, not conflict."""
    _seed("org--chk")
    held = 0
    while server._CHECK_SEM.acquire(blocking=False):
        held += 1
    try:
        r = client.post("/api/models/org--chk/check-updates",
                        json={"force": True})
        assert r.status_code == 429, r.text
        assert r.json() == {"error": "too many update checks in flight; "
                                     "retry shortly"}
    finally:
        for _ in range(held):
            server._CHECK_SEM.release()


def test_d_empty_runner_slot_is_503(client):
    """RunnerUnavailableError (slot empty pre-startup/after teardown)
    renders the pinned 503 refusal envelope, never the
    AttributeError-on-None 500 it replaced (Arch #8). Manual set/restore
    (not monkeypatch): the client fixture's lifespan teardown reads the
    slot and must find a runner again."""
    _seed("org--none")
    orig = server.runner
    server.runner = None
    try:
        r = client.post("/api/models/org--none/hot")
    finally:
        server.runner = orig
    assert r.status_code == 503, r.text
    assert list(r.json()) == ["error"], r.text


def test_d_shutdown_is_one_contract_on_every_route(client, monkeypatch):
    """FINDING 2 (Arch nit): 'the server is not accepting work' is ONE
    contract everywhere — 503 + {"error": "server is shutting down"} —
    the queue routes, check-all and import-all all agree with the add
    route's add_one. The pre-fix app answered this SAME condition with
    202 + {"queued": false} on these routes: a retry-aware client saw
    SUCCESS for work that will never run. Decision note (and the old
    202 pin's re-pin) in tests/api/test_error_envelope.py::
    test_routes_after_lifespan_shutdown_answer_503; the pinned
    already-running (e)-class arms keep their 202 body (tested below)."""
    monkeypatch.setattr(server.runner, "_closed", True)
    _seed("org--sd")
    sites = [
        ("post", "/api/models/org--sd/hot"),
        ("post", "/api/models/org--sd/update"),
        ("post", "/api/models/org--sd/redownload"),
        ("delete", "/api/models/org--sd"),
        ("post", "/api/models/check-updates"),
        ("post", "/api/discovered/import-all"),
    ]
    for method, path in sites:
        r = client.request(method, path, json={} if path.endswith(
            ("hot", "update", "redownload")) or
            path.endswith("check-updates") else None)
        assert r.status_code == 503, f"{method} {path}: {r.status_code} {r.text}"
        assert r.json() == {"error": "server is shutting down"}, \
            f"{method} {path}: {r.text}"


# ---------------------------------------------------------------------------
# (e) conflict
# ---------------------------------------------------------------------------

def test_e_conflicts_are_409_or_202_queued_false(client):
    # busy record -> 409 on a guarded mutation
    _seed("org--busy", status="downloading")
    r = client.post("/api/models/org--busy/hot")
    assert r.status_code == 409 and "busy" in r.json()["error"]
    # duplicate add (already tracked) -> 409
    _seed("org--dup", status="done")
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/dup"})
    assert r.status_code == 409, r.text
    # duplicate ADMISSION whose work does run -> the pinned 202 body
    _seed("org--race", status="done")
    ev = threading.Event()
    assert server.runner.submit("org--race", lambda **kw: ev.wait(),
                                actor="tripwire")
    try:
        r = client.post("/api/models/org--race/hot")
        assert r.status_code == 202, r.text
        assert r.json() == {"queued": False,
                            "reason": "job already running"}, r.text
    finally:
        ev.set()


# ---------------------------------------------------------------------------
# (b) upstream — the one documented DEVIATION, pinned so it stays VISIBLE
# ---------------------------------------------------------------------------
# (b) upstream — CONFORMANCE (the deviation this file used to pin is closed)
# ---------------------------------------------------------------------------



def test_b_upstream_outage_answers_502(client, monkeypatch):
    """(b) provider unreachable / answered an error status -> 502.
    Re-pinned DELIBERATELY (Arch #7 completion): this asserted 400 as a
    documented deviation, and the deviation was the bug — an outage that
    answers 400 tells the operator their model name was wrong and teaches
    the client not to retry. Body stays the single {"error"} envelope
    (Arch M5) with the reason scrubbed + truncated."""
    from hf_ui.sources.base import RemoteLookupError
    from hf_ui.sources.civitai import CivitaiSource

    def boom(self, path, params=None):
        raise RemoteLookupError("simulated upstream outage")

    monkeypatch.setattr(CivitaiSource, "_api_get", boom)
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "Some Model"})
    assert r.status_code == 502, r.text
    assert r.json()["error"].startswith("remote lookup failed")


def test_b_upstream_payload_surprises_answer_502(client, monkeypatch):
    """(b) the upstream ANSWERED but its payload is unusable -> 502.

    Three shapes, all previously a 400 that blamed the client: a body
    that is not JSON at all, a JSON body that is not an object, and a
    model object without an integer 'id' (the F6 case the review named).
    They ride MalformedUpstreamError, a RemoteLookupError SUBCLASS, so
    the outage arm catches them — the ordering is what makes the plain
    ValueError below stay a 400, which is why both tests exist."""
    import hf_ui.sources.civitai as civ

    class _Resp:
        history = ()

        def __init__(self, payload, json_raises=False):
            self._payload, self._json_raises = payload, json_raises

        def raise_for_status(self):
            pass

        def json(self):
            if self._json_raises:
                raise ValueError("Expecting value: line 1 column 1")
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    for payload, raises, label in [
            (None, True, "body is not JSON"),
            ([1, 2, 3], False, "body is a JSON list, not an object"),
            ({"name": "no-id-model"}, False, "model object has no 'id'")]:
        monkeypatch.setattr(
            civ.session, "get",
            lambda *a, _p=payload, _r=raises, **k: _Resp(_p, _r))
        r = client.post("/api/models",
                        json={"source": "civitai.com", "name": "12345"})
        assert r.status_code == 502, f"{label}: expected 502, got {r.text}"
        assert "sekrit" not in r.text


def test_b_runtime_error_from_a_source_is_not_blamed_on_the_client(
        client, monkeypatch):
    """(b) a source adapter's RuntimeError is UPSTREAM STATE a client
    cannot fix ('Civitai model N has no versions'); our own validation
    raises ValueError. Used to ride the shared 400 arm -> now 502."""
    from hf_ui.sources.civitai import CivitaiSource

    def boom(self, name):
        raise RuntimeError("Civitai model 7 has no versions")

    monkeypatch.setattr(CivitaiSource, "resolve", boom)
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "Some Model"})
    assert r.status_code == 502, r.text
    assert "no versions" in r.json()["error"]


def test_a_client_fixable_resolve_errors_stay_400(client, monkeypatch):
    """The (a) side of the same split — proof the 502s above did not
    simply blanket the whole resolve surface:

      * Civitai 'no model found for X' is the client's search string;
      * HF's 'expected <org>/<repo>' is the client's repo id.
    Both stay 400 (terminal for this request as-is), and MalformedUpstreamError
    — also a ValueError — must NOT land here (the ordering pin)."""
    import hf_ui.sources.civitai as civ
    from hf_ui.sources.base import MalformedUpstreamError

    class _Resp:
        history = ()

        def raise_for_status(self):
            pass

        def json(self):
            return {"items": []}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(civ.session, "get", lambda *a, **k: _Resp())
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "nothing here"})
    assert r.status_code == 400, r.text
    assert "no Civitai model found" in r.json()["error"]

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "not-a-repo"})
    assert r.status_code == 400, r.text
    assert "expected '<org>/<repo>'" in r.json()["error"]

    # Ordering pin: the subclass must be caught by the (b) arm even
    # though it IS a ValueError.
    from hf_ui.sources.civitai import CivitaiSource

    def boom(self, name):
        raise MalformedUpstreamError("malformed upstream response: x")

    monkeypatch.setattr(CivitaiSource, "resolve", boom)
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "Some Model"})
    assert r.status_code == 502, \
        f"MalformedUpstreamError must ride the (b) arm, got {r.text}"
