"""Arch #1 (themed review, High): job-queue ADMISSION race pins.

The bug these pins lock shut: ``_queue_model_job`` checked the PERSISTED
record status to enforce the busy guard, but a record only became busy
INSIDE the worker. Every submit then spent the whole time its job sat in
the queue (hours, behind a multi-GB download on the 2-slot pool) looking
IDLE, so the guards on ``unhot``, ``set_local_dir`` and ``check-updates``
all passed. Two silent orderings came out of that:

  * ``unhot`` answered ``{"hot": false}`` for a record whose queued
    ``make_hot`` then settled ``hot=True`` — the record claims to serve,
    the hot bytes are gone, and nothing will re-copy them;
  * ``set_local_dir`` handed a record a directory that the queued DELETE
    then ``rmtree``()d — user files destroyed underneath a just-made
    assignment.

The fix under test (hf_ui/server.py, ``_queue_model_job``): the admitting
route CLAIMS the busy status (``status="pending"``, the vocabulary
``add_one`` already used for this window) at submit time under an
admission lock, and rolls the claim back if the runner refuses.

These pins need the QUEUED-BUT-NOT-STARTED state to be real, not a lucky
sleep, so the `admission` fixture runs two ``threading.Event`` gates:

  * one Event-gated blocker per worker thread — the pool is provably full
    before the route is called, so a submitted job CANNOT have started
    (asserted via the fake's own entry log, not assumed);
  * Event-gated fakes in place of the three workflow job functions — a
    job that gets a free slot still does nothing until the gate opens,
    and then applies the same terminal writes / filesystem effects the
    real job settles, so a pin can release the queue and watch the
    divergence land (or not).

Local fixtures on purpose: tests/conftest.py is shared with the rest of
the suite (its autouse store/root wiping is what keeps these tests
hermetic) and nothing here needed a change to it."""
import os
import shutil
import threading

import pytest

import hf_ui.server as server
from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.reconcile import run_startup_reconciliation
from hf_ui.records import BUSY_STATUSES

# Tests #9 (themed review): this file's local _wait_until (same 10s
# budget, same pred()/0.02s-tick semantics) is now the single
# suite-wide helper in tests/_helpers.py — every call site below keeps
# its predicate and its `what` label unchanged; only the
# timeout-exceeded message got richer. (_WAIT stays: it also sizes the
# threading.Event gates below, which is a different concern.)
from tests._helpers import wait_until

_WAIT = 10.0


def _hf_record(mid, repo_id, **fields):
    """A settled, cold, non-hot HF record — the shape every guard here
    sees on the pre-fix path (a terminal status, nothing in flight)."""
    rec = state_mod.new_record(id=mid, source="huggingface", name=repo_id,
                               repo_id=repo_id, status="done",
                               message="up to date")
    rec.update(fields)
    state_mod.store().upsert(rec)
    return rec


class _Admission:
    """Pool-holders + gated fake jobs (see the module docstring)."""

    def __init__(self, runner, fakes, release_pool):
        self.runner = runner
        self.fakes = fakes
        self._release_pool = release_pool

    def queued_only(self, mid):
        """True while submit() holds the key but NO worker has entered
        the job — the exact window Arch #1 is about."""
        return (mid in self.runner.running_keys()
                and not self.fakes.started(mid))

    def finish(self, mid=None, timeout=_WAIT):
        """Open both gates so the queued fakes run; optionally wait for
        `mid`'s job to leave the runner."""
        self.fakes.gate.set()
        self._release_pool.set()
        if mid is not None:
            wait_until(lambda: mid not in self.runner.running_keys(),
                        f"job {mid} to finish", timeout)

    def crash(self, timeout=_WAIT):
        """Simulate the process dying with the job still queued: the
        queued fakes become no-ops (a dead process runs nothing) and the
        pool drains. Only the PERSISTED claim survives — which is the
        window the startup sweep has to cover."""
        self.fakes.abandoned = True
        self.fakes.gate.set()
        self._release_pool.set()
        wait_until(lambda: not self.runner.running_keys(),
                    "the queue to drain (simulated process death)",
                    timeout)


class _Fakes:
    """Event-gated stand-ins for the three workflow jobs that
    ``_queue_model_job`` submits. Each parks on `gate` before touching
    anything, then applies the same terminal effect its real twin
    settles (see hf_ui/workflows.py)."""

    def __init__(self):
        self.gate = threading.Event()
        self.abandoned = False
        self._lock = threading.Lock()
        self._entered = []

    def started(self, mid):
        with self._lock:
            return any(m == mid for _, m in self._entered)

    def _enter(self, op, mid):
        with self._lock:
            self._entered.append((op, mid))
        if not self.gate.wait(_WAIT * 2):
            raise AssertionError("the fake-job gate was never opened")
        return not self.abandoned

    def download(self, mid, updating=False, actor="anonymous"):
        if not self._enter("download", mid):
            return
        st = state_mod.store()
        if st.get(mid) is not None:
            st.update(mid, status="done", message="", error=None,
                      error_op=None)

    def make_hot(self, mid, actor="anonymous"):
        if not self._enter("make_hot", mid):
            return
        st = state_mod.store()
        if st.get(mid) is not None:
            # The real make-hot settle: hot=True + terminal status.
            st.update(mid, hot=True, hot_size_bytes=0, status="done",
                      message="", error=None, error_op=None)

    def delete(self, mid, actor="anonymous"):
        if not self._enter("delete", mid):
            return
        st = state_mod.store()
        rec = st.get(mid) or {}
        local_dir = rec.get("local_dir")
        # What a local_dir DELETE does to the record's directory
        # (sources/huggingface.start_delete rmtree()s it), re-read AT
        # JOB TIME exactly like the real job does.
        if local_dir and os.path.isdir(local_dir):
            shutil.rmtree(local_dir, ignore_errors=True)
        st.remove(mid)


@pytest.fixture()
def admission(client, monkeypatch):
    """Full pool + gated fake jobs. `client` is requested first so the
    runner this fixture occupies is the one the app is using (the runner
    is lifespan-scoped — read it off server.runner at call time)."""
    runner = server.runner
    assert runner is not None, "the lifespan must have created the runner"
    fakes = _Fakes()
    monkeypatch.setattr(server, "job_download", fakes.download)
    monkeypatch.setattr(server, "job_make_hot", fakes.make_hot)
    monkeypatch.setattr(server, "job_delete", fakes.delete)

    release_pool = threading.Event()
    started: list[str] = []
    n_slots = len(runner._threads)
    assert n_slots > 0, "the runner must expose its worker threads"
    keys = [f"__pool-holder-{i}" for i in range(n_slots)]

    def make_holder(key):
        def holder():
            started.append(key)
            release_pool.wait(_WAIT * 2)
        return holder

    for k in keys:
        assert runner.submit(k, make_holder(k)), f"the runner must accept {k}"
    # Occupy, then PROVE occupation: until every slot runs a holder, a
    # queued job could still be picked up and the window would be a race.
    wait_until(lambda: len(started) == n_slots,
                f"{n_slots} pool holders to start running")

    yield _Admission(runner, fakes, release_pool)

    # Never leave a parked worker thread behind for the next test.
    fakes.abandoned = True
    fakes.gate.set()
    release_pool.set()
    wait_until(lambda: not [k for k in runner.running_keys()
                             if k.startswith("__pool-holder")],
                "the pool holders to drain", _WAIT)


def _stub_check(monkeypatch):
    """Stub the synchronous remote check so a pin can tell 'refused' from
    'ran a remote lookup' without any network. check_one returns whatever
    this hands back."""
    calls = []

    def fake_check(rec, mid, actor="anonymous"):
        calls.append(mid)
        return {"update_available": False, "checked": mid}

    monkeypatch.setattr(server, "check_record", fake_check)
    return calls


# ---------------------------------------------------------------------------
# The three routes the finding named: queued-not-started must be a refusal
# ---------------------------------------------------------------------------

def test_queued_job_refuses_unhot_with_the_busy_envelope(client, admission):
    """Arch #1: with a make-hot queued but not started, unhot must refuse
    with the pinned 409 envelope instead of rmtree-ing the hot side out
    from under the queued job."""
    mid = "org--adm-unhot"
    _hf_record(mid, "org/adm-unhot")

    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    assert r.json() == {"queued": True, "id": mid}
    assert admission.queued_only(mid), \
        "the make-hot job must be queued-and-not-started for this pin"

    r2 = client.post(f"/api/models/{mid}/unhot")
    assert r2.status_code == 409, r2.text
    assert r2.json() == {"error": "model is busy (pending)"}, r2.text
    # The refusal is a no-op: the record still carries the claim.
    assert state_mod.store().get(mid)["status"] == "pending"


def test_queued_job_refuses_set_local_dir_with_the_busy_envelope(client,
                                                                admission):
    """Arch #1: the same window on the (synchronous, policy-validated)
    local-dir route — a claim made now is mutated by the queued job
    later, so it has to refuse now."""
    mid = "org--adm-ld"
    _hf_record(mid, "org/adm-ld")
    dest = os.path.join(config.MODEL_ROOT, "gguf", "claim-me")
    os.makedirs(dest)

    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    assert admission.queued_only(mid)

    r2 = client.post(f"/api/models/{mid}/local-dir",
                     json={"local_dir": dest})
    assert r2.status_code == 409, r2.text
    assert "model is busy" in r2.json()["error"], r2.text
    assert state_mod.store().get(mid)["local_dir"] is None, \
        "a refused claim must not touch the record"


def test_queued_job_refuses_check_one_without_a_remote_call(client, admission,
                                                           monkeypatch):
    """Arch #1: check-updates guards on MUTATING_STATUSES (BUSY minus
    "pending"), so the claim alone would NOT have covered it — the guard
    moved to BUSY_STATUSES. The stub proves the refusal happens BEFORE any
    remote lookup."""
    mid = "org--adm-check"
    _hf_record(mid, "org/adm-check")
    calls = _stub_check(monkeypatch)

    r = client.post(f"/api/models/{mid}/redownload")
    assert r.status_code == 202, r.text
    assert admission.queued_only(mid)

    r2 = client.post(f"/api/models/{mid}/check-updates")
    assert r2.status_code == 409, r2.text
    assert r2.json() == {"error": "model is busy (pending)"}, r2.text
    assert calls == [], "a refused check must not reach the remote lookup"


# ---------------------------------------------------------------------------
# The two named consequences, pinned end-to-end
# ---------------------------------------------------------------------------

def test_unhot_cannot_answer_hot_false_while_make_hot_is_queued(client,
                                                                admission):
    """The finding's first consequence, pinned as a sequence: pre-fix this
    route answered {"hot": false} (its rmtree ran) and the queued
    make_hot then settled hot=True — a record that says it serves with no
    hot bytes behind it. Post-fix the unhot refuses, and the queued job
    settles hot=True over an untouched hot side."""
    mid = "org--adm-order"
    _hf_record(mid, "org/adm-order")

    assert client.post(f"/api/models/{mid}/hot").status_code == 202
    assert admission.queued_only(mid)

    r = client.post(f"/api/models/{mid}/unhot")
    assert r.status_code == 409, r.text
    assert r.json() != {"hot": False}, \
        "unhot must never answer {'hot': false} for a record whose " \
        "make-hot job is merely queued (Arch #1)"

    # Let the queue run: the job settles hot=True on a hot side that was
    # never deleted out from under it.
    admission.finish(mid)
    rec = state_mod.store().get(mid)
    assert rec["hot"] is True, f"the queued make-hot must settle hot: {rec}"
    assert rec["status"] == "done", rec


def test_set_local_dir_cannot_claim_a_dir_a_queued_delete_will_rmtree(client,
                                                                     admission):
    """The finding's second consequence, pinned with real files: the
    DELETE job re-reads local_dir when it starts (that is what its
    rmtree is keyed on), so pre-fix a local-dir assignment that landed
    while the delete was queued pointed the record at a directory the
    SAME queue was about to destroy. Post-fix the assignment refuses and
    the directory survives the delete."""
    mid = "org--adm-rmtree"
    _hf_record(mid, "org/adm-rmtree")           # local_dir=None
    dest = os.path.join(config.MODEL_ROOT, "loose", "adopt-me")
    payload = os.path.join(dest, "weights.bin")
    os.makedirs(dest)
    with open(payload, "w") as f:
        f.write("user data")

    r = client.delete(f"/api/models/{mid}")
    assert r.status_code == 202, r.text
    assert r.json() == {"queued": True, "id": mid}
    assert admission.queued_only(mid)

    r2 = client.post(f"/api/models/{mid}/local-dir",
                     json={"local_dir": dest})
    assert r2.status_code == 409, r2.text
    assert "model is busy" in r2.json()["error"], r2.text

    admission.finish(mid)
    assert state_mod.store().get(mid) is None, "the delete job ran"
    assert os.path.isfile(payload), \
        "a refused assignment must not hand the queued DELETE a " \
        "directory to rmtree (Arch #1)"


# ---------------------------------------------------------------------------
# Negative control: with nothing queued, the same routes behave as before
# ---------------------------------------------------------------------------

def test_no_queued_job_the_same_routes_still_succeed(client, monkeypatch):
    """The fix must only ever refuse the queued window. Same three routes,
    same record shape, no job in flight (and the worker pool free): all
    three still answer exactly as they did before Arch #1."""
    mid = "org--adm-free"
    _hf_record(mid, "org/adm-free", hot=True, hot_size_bytes=42)
    dest = os.path.join(config.MODEL_ROOT, "gguf", "free-claim")
    os.makedirs(dest)
    calls = _stub_check(monkeypatch)

    # unhot: unchanged 200 + the hot settle.
    r = client.post(f"/api/models/{mid}/unhot")
    assert r.status_code == 200, r.text
    assert r.json() == {"hot": False}
    rec = state_mod.store().get(mid)
    assert rec["hot"] is False and rec["hot_size_bytes"] == 0

    # set_local_dir: unchanged 200 + the persisted value.
    r2 = client.post(f"/api/models/{mid}/local-dir",
                     json={"local_dir": dest})
    assert r2.status_code == 200, r2.text
    assert r2.json() == {"id": mid, "local_dir": dest}
    assert state_mod.store().get(mid)["local_dir"] == dest

    # check-updates: unchanged 200, and the remote check really ran.
    r3 = client.post(f"/api/models/{mid}/check-updates")
    assert r3.status_code == 200, r3.text
    assert r3.json() == {"update_available": False, "checked": mid}
    assert calls == [mid]


# ---------------------------------------------------------------------------
# The claim itself: persisted at submit, rolled back when refused
# ---------------------------------------------------------------------------

def test_admission_persists_the_claim_before_any_worker_starts(client,
                                                               admission):
    """Arch #1's mechanism: the guard's decision must be visible in the
    PERSISTED record at 202 time (the UI's `busy` flag and every guard
    read the same source), while the job is still queued."""
    mid = "org--adm-claim"
    _hf_record(mid, "org/adm-claim")

    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    assert r.json() == {"queued": True, "id": mid}
    assert admission.queued_only(mid)

    rec = state_mod.store().get(mid)
    assert rec["status"] == "pending", \
        f"the admitted record must carry the claimed busy status: {rec}"
    assert rec["message"] == "queued..."
    assert rec["status"] in BUSY_STATUSES
    # The UI contract (_enrich's busy = the poller's only busy signal).
    assert client.get(f"/api/models/{mid}").json()["busy"] is True


def test_refused_admission_rolls_its_claim_back(client):
    """A runner refusal must leave no trace: the 202 queued:false
    envelope is unchanged (Arch m6), the record goes back to the status +
    message it had, and nothing is left busy forever."""
    mid = "org--adm-refused"
    _hf_record(mid, "org/adm-refused")
    stop = threading.Event()

    def hold_key():
        stop.wait(_WAIT)

    assert server.runner.submit(mid, hold_key), \
        "the record's job key must be held by a foreign job"

    r = client.post(f"/api/models/{mid}/hot")
    assert r.status_code == 202, r.text
    assert r.json() == {"queued": False, "reason": "job already running"}

    rec = state_mod.store().get(mid)
    assert rec["status"] == "done", \
        f"a refused admission must not leave the record busy: {rec}"
    assert rec["message"] == "up to date", rec
    assert rec["status"] not in BUSY_STATUSES

    stop.set()
    wait_until(lambda: mid not in server.runner.running_keys(),
                "the foreign job to finish")
    # ...and the record is still operable afterwards.
    r2 = client.post(f"/api/models/{mid}/local-dir",
                     json={"local_dir": None})
    assert r2.status_code == 200, r2.text


def test_a_raise_out_of_submit_does_not_strand_the_claim(client, monkeypatch):
    """The other half of "no path leaves a record busy": submit's
    refusals return False, but an unexpected raise AFTER the claim
    landed would strand it with no job ever able to clear it. The claim
    is released and the route still 500s as it always has."""
    mid = "org--adm-raise"
    _hf_record(mid, "org/adm-raise")

    def boom(key, fn, *args, **kwargs):
        raise RuntimeError("submit exploded")

    monkeypatch.setattr(server.runner, "submit", boom)
    with pytest.raises(RuntimeError):
        client.post(f"/api/models/{mid}/hot")

    rec = state_mod.store().get(mid)
    assert rec["status"] == "done", \
        f"a stranded claim is a permanently-busy record: {rec}"
    assert rec["status"] not in BUSY_STATUSES


def test_concurrent_admissions_admit_exactly_one(client, admission):
    """The check-then-claim TOCTOU on top of Arch #1: N simultaneous
    admissions of one idle record. Exactly one may be admitted; the rest
    must be refused by the guard, and no loser may restore the OLD status
    over the winner's claim (which is what a lock-free claim would do)."""
    mid = "org--adm-race"
    _hf_record(mid, "org/adm-race")
    n = 6
    barrier = threading.Barrier(n)
    results = []
    results_lock = threading.Lock()

    def hit():
        barrier.wait()
        r = client.post(f"/api/models/{mid}/hot")
        with results_lock:
            results.append((r.status_code, r.json()))

    threads = [threading.Thread(target=hit) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=_WAIT)
    assert not any(t.is_alive() for t in threads), "a request thread hung"

    admitted = [b for code, b in results if code == 202 and b.get("queued")]
    refused = [code for code, _ in results if code == 409]
    assert len(admitted) == 1, f"exactly one admission may win: {results}"
    assert len(refused) == n - 1, f"the rest must be 409 busy: {results}"
    for code, body in results:
        if code == 409:
            assert body == {"error": "model is busy (pending)"}, body
    # The winner's claim survives the losers' rollbacks.
    assert state_mod.store().get(mid)["status"] == "pending"


# ---------------------------------------------------------------------------
# Fix (i)'s crash window: submit-then-crash-before-worker-start
# ---------------------------------------------------------------------------

def test_startup_sweep_heals_a_submit_then_crash_claim(client, admission,
                                                       monkeypatch):
    """Arch #1, the cost of claiming: the claim is a DURABLE write made
    before the worker exists, so a process that dies between admission
    and job start leaves status="pending" on disk. The queue itself is
    in-memory (jobs.JobRunner holds a process-local queue.Queue), so
    submit-then-crash and claim-then-crash are the same window, and
    reconcile._reconcile_interrupted_jobs — run by _lifespan BEFORE the
    cycle's fresh runner exists — must sweep it. Without this the record
    would be busy forever and unrecoverable from the API."""
    mid = "org--adm-crash"
    _hf_record(mid, "org/adm-crash")

    assert client.post(f"/api/models/{mid}/hot").status_code == 202
    assert admission.queued_only(mid)

    admission.crash()
    rec = state_mod.store().get(mid)
    assert rec["status"] == "pending", \
        "the claim is persisted, so it is exactly what a restart sees"

    run_startup_reconciliation()

    rec = state_mod.store().get(mid)
    assert rec["status"] == "error", \
        f"the sweep must heal the abandoned claim: {rec}"
    assert rec["status"] not in BUSY_STATUSES, \
        "a swept record must never still read busy"
    assert "interrupted by server restart" in rec["message"], rec

    # Operable again: the guards let it through (and check_one, which the
    # sweep's status no longer blocks, runs its lookup).
    calls = _stub_check(monkeypatch)
    r = client.post(f"/api/models/{mid}/check-updates")
    assert r.status_code == 200, r.text
    assert calls == [mid]
