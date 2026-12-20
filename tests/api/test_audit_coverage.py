"""Themed review FINDING 3 (audit coverage): the audit log used to
record a command's SUCCESS (and check/gguf failures) while whole
families of REFUSALS wrote nothing — `tail audit.jsonl` could show a
user command as never having happened. The invariant the routes now
implement (and this file pins):

  every mutating command that resolves to a target record writes
  EXACTLY ONE `api-call` line whatever the outcome —
      result="ok"       the command succeeded (or its idempotent no-op),
      result="refused"  an action-level rejection (busy 409, admission
                        202/429/503, validation gates),
      result="error"    a failure interrupted the command (unhot/op
                        failure, gguf walk error, check failure);
  accepted background jobs ride on top with their job-lifecycle lines
  (jobs.py — those are the JOB's record, not the command's).

Documented exceptions (deliberate, restated in audit.py's module
docstring — NOT coverage holes):
  * 404s write no line: there is no target record to attribute the
    command to (a misspelled id is not a user command that happened);
  * middleware rejections (auth 401, CSRF 403, 411/413 body, 422
    validation) never reached a command handler;
  * 429 on the SSE subscriber cap is a stream admission, not a command.
"""
import threading

from fastapi.testclient import TestClient

from hf_ui import audit, config, server
from hf_ui import state as state_mod
from hf_ui.server import app
from hf_ui.sources.huggingface import HuggingFaceSource


def _seed(mid: str, **fields) -> None:
    fields.setdefault("source", "huggingface")
    fields.setdefault("name", mid.replace("--", "/"))
    fields.setdefault("repo_id", fields["name"])
    fields.setdefault("status", "done")
    state_mod.store().upsert(state_mod.new_record(id=mid, **fields))


def _cmd_lines(action: str):
    entries, _last = audit.snapshot(0)
    return [e for e in entries
            if e["kind"] == "api-call" and e["action"] == action]


def _one_refused(action: str, reason: str):
    lines = _cmd_lines(action)
    assert len(lines) == 1, f"one command, one line: {lines}"
    assert lines[0]["result"] == "refused", lines[0]
    assert reason in (lines[0].get("error") or ""), lines[0]


def _occupy(key: str):
    """Hold a runner key (same blocker idiom as
    test_frontend_field_contract._BusyKey) — returns the release Event."""
    ev = threading.Event()
    assert server.runner.submit(key, lambda **kw: ev.wait(),
                                actor="tripwire")
    return ev


# ---------------------------------------------------------------------------
# the queue routes (make_hot / update / redownload / delete)
# ---------------------------------------------------------------------------

def test_busy_409_writes_one_refused_line(client):
    _seed("org--busy", status="downloading")
    r = client.post("/api/models/org--busy/hot")
    assert r.status_code == 409
    _one_refused("model.make_hot", "busy")


def test_shutdown_503_writes_one_refused_line(client, monkeypatch):
    monkeypatch.setattr(server.runner, "_closed", True)
    _seed("org--off")
    r = client.post("/api/models/org--off/update")
    assert r.status_code == 503
    _one_refused("model.update", "server is shutting down")


def test_duplicate_admission_202_writes_one_refused_line(client):
    _seed("org--dup")
    ev = _occupy("org--dup")
    try:
        r = client.delete("/api/models/org--dup")
        assert r.status_code == 202
        _one_refused("model.delete", "job already running")
    finally:
        ev.set()


def test_redownload_refused_writes_line(client):
    _seed("civitai--rd", source="civitai.com", repo_id=None)
    r = client.post("/api/models/civitai--rd/redownload")
    assert r.status_code == 400
    _one_refused("model.redownload", "only supported for Hugging Face")


# ---------------------------------------------------------------------------
# make_hot / unhot
# ---------------------------------------------------------------------------

def test_make_hot_idempotent_noop_writes_ok_line(client):
    """Finding 3: the already-hot early return answers the command, so
    it writes the command's line — result=ok + the already_hot marker
    (a duplicate click was previously indistinguishable from a dropped
    request in the log)."""
    _seed("org--hot", hot=True)
    r = client.post("/api/models/org--hot/hot")
    # The route decorator's status_code=202 is what a dict return
    # renders with — today's contract is "success with NO job", pinned
    # below by the absence of the key on the runner (this test is the
    # first explicit pin of the idempotent arm, response code included).
    assert r.status_code == 202 and r.json() == {"hot": True}
    assert "org--hot" not in server.runner.running_keys()
    lines = _cmd_lines("model.make_hot")
    assert len(lines) == 1, lines
    assert lines[0]["result"] == "ok"
    # audit._value stringifies values (True -> "true", test_activity.py
    # notes the same) — the param is there, in the log's own shape.
    assert lines[0]["params"] == {"already_hot": "true"}


def test_make_hot_error_state_409_writes_refused_line(client):
    _seed("org--err", status="error", error_op="download",
          error="mirror said no")
    r = client.post("/api/models/org--err/hot")
    assert r.status_code == 409
    _one_refused("model.make_hot", "error state")


def test_unhot_busy_409_writes_refused_line(client):
    _seed("org--uhbusy", status="deleting")
    r = client.post("/api/models/org--uhbusy/unhot")
    assert r.status_code == 409
    _one_refused("model.unhot", "busy")


def test_unhot_failure_writes_error_line(client, monkeypatch):
    """An operational unhot failure is result="error" (a failure
    interrupted the command) — not "refused" (nothing decided to
    refuse), and not absent (the pre-fix hole)."""
    def boom(_self, record):
        raise RuntimeError("EACCES on rmtree")

    monkeypatch.setattr(HuggingFaceSource, "unhot", boom)
    _seed("org--uhfail", hot=True)
    r = client.post("/api/models/org--uhfail/unhot")
    assert r.status_code == 400, r.text
    lines = _cmd_lines("model.unhot")
    assert len(lines) == 1, lines
    assert lines[0]["result"] == "error"
    assert "EACCES" in (lines[0].get("error") or "")


def test_unhot_internal_bug_500_still_writes_error_line():
    """Finding 1(c) x finding 3: the bug-class re-raise records the
    command's error line BEFORE re-raising (finding 6b idiom), so even
    a 500 leaves its trace in the audit log."""
    def bug(_self, record):
        raise KeyError("refs")

    _seed("org--uhbug", hot=True)
    old = HuggingFaceSource.unhot
    HuggingFaceSource.unhot = bug
    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            r = c.post("/api/models/org--uhbug/unhot")
    finally:
        HuggingFaceSource.unhot = old
    assert r.status_code == 500
    lines = _cmd_lines("model.unhot")
    assert len(lines) == 1, lines
    assert lines[0]["result"] == "error"


# ---------------------------------------------------------------------------
# set_local_dir gates
# ---------------------------------------------------------------------------

def test_local_dir_busy_409_writes_refused_line(client):
    _seed("org--ldbusy", status="downloading")
    r = client.post("/api/models/org--ldbusy/local-dir",
                    json={"local_dir": str(config.MODEL_ROOT)})
    assert r.status_code == 409
    _one_refused("model.local_dir.set", "busy")


def test_local_dir_overlap_409_writes_refused_line(client):
    import os
    shared = os.path.join(config.MODEL_ROOT, "shared-model-dir")
    os.makedirs(shared, exist_ok=True)
    _seed("org--owner", local_dir=shared)
    _seed("org--claimant")
    r = client.post("/api/models/org--claimant/local-dir",
                    json={"local_dir": shared})
    assert r.status_code == 409, r.text
    _one_refused("model.local_dir.set", "overlaps")


# ---------------------------------------------------------------------------
# check routes
# ---------------------------------------------------------------------------

def test_check_one_429_writes_refused_line(client):
    _seed("org--cap")
    held = 0
    while server._CHECK_SEM.acquire(blocking=False):
        held += 1
    try:
        r = client.post("/api/models/org--cap/check-updates")
        assert r.status_code == 429, r.text
        _one_refused("model.check", "too many update checks")
    finally:
        for _ in range(held):
            server._CHECK_SEM.release()


def test_check_all_refusals_write_their_lines(client, monkeypatch):
    """check-all owed lines for BOTH admission refusals; it also gains
    the Finding 2 shutdown split (the 503 arm makes the second line
    reachable — pre-fix shutdown and duplicates shared one 202 arm with
    one misleading reason)."""
    ev = _occupy("check-all")
    try:
        r = client.post("/api/models/check-updates", json={"force": False})
        assert r.status_code == 202, r.text
    finally:
        ev.set()
    lines = _cmd_lines("check_all")
    assert len(lines) == 1 and lines[0]["result"] == "refused"
    assert lines[0]["error"] == "check already running"
    assert lines[0]["job"] == "check-all"

    monkeypatch.setattr(server.runner, "_closed", True)
    r = client.post("/api/models/check-updates", json={"force": False})
    assert r.status_code == 503, r.text
    lines = _cmd_lines("check_all")
    assert len(lines) == 2, lines
    assert lines[1]["result"] == "refused"
    assert lines[1]["error"] == "server is shutting down"


def test_import_all_refusals_write_their_lines(client, monkeypatch):
    ev = _occupy("import-all")
    try:
        r = client.post("/api/discovered/import-all")
        assert r.status_code == 202, r.text
    finally:
        ev.set()
    lines = _cmd_lines("import_all")
    assert len(lines) == 1 and lines[0]["result"] == "refused"
    assert lines[0]["error"] == "import already running"
    assert lines[0]["job"] == "import-all"

    monkeypatch.setattr(server.runner, "_closed", True)
    r = client.post("/api/discovered/import-all")
    assert r.status_code == 503, r.text
    lines = _cmd_lines("import_all")
    assert len(lines) == 2, lines
    assert lines[1]["error"] == "server is shutting down"


# ---------------------------------------------------------------------------
# the add route's refusal lines (pre-existing contract — re-pinned here so
# the invariant is stated where a coverage reader looks)
# ---------------------------------------------------------------------------

def test_add_duplicate_writes_one_refused_line(client):
    _seed("org--tracked", status="done")
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/tracked"})
    assert r.status_code == 409, r.text
    lines = _cmd_lines("model.add")
    assert len(lines) == 1, lines
    assert lines[0]["result"] == "refused"


# ---------------------------------------------------------------------------
# the documented exception: 404 writes nothing
# ---------------------------------------------------------------------------

def test_404_writes_no_command_line(client):
    entries_before = len(_cmd_lines("model.make_hot"))
    r = client.post("/api/models/org--nobody/hot")
    assert r.status_code == 404
    assert len(_cmd_lines("model.make_hot")) == entries_before, \
        "404 is the documented no-line exception (no target record)"
