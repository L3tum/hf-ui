"""Shared wait helpers for background-job tests (Tests #9, themed review).

WHY: the suite grew ~7 near-copies of "poll the job/queue until settle",
and the copies DIFFERED in ways that let a test pass for the wrong
reason (the classic: a record that STARTS at a terminal status matches
a terminal-status wait before the job has even started — the bug
`_wait_make_hot_ran` was written for, now documented inline in
tests/api/test_include_filter.py). This module is the single source of
truth; the strictest correct semantics of every copy is preserved:

  * every wait FAILS LOUDLY on timeout with a message that names what
    it was waiting for and shows the LAST-SEEN record (the inline
    loops in test_api_paths.py silently fell through to a weaker
    later assert; the helper loops in include_filter/revision/e2e did
    name the record — the helper version wins);
  * `wait_job_settled` = terminal status AND the runner having released
    the key (`running_keys()` clear, the _wait_runner_settled
    condition): a Future completes exactly when the job-wrapper
    function has fully returned (hf_ui/jobs.py), so this also covers
    the worker's POST-status persistence — no thread outlives the
    test, and re-using the id as a submit key cannot hit the
    "queued:false / job already running" window (CI failure
    2026-12-06, documented in the include_filter copy);
  * the `also=` hook preserves the one genuinely different wait
    semantics in the suite (tests/api/test_redownload.py: wait until
    the source fake was CALLED, not just the status, because the
    record starts at 'done' and settles BACK to 'done' — terminal
    status alone is not proof the job ran).

The runner/store are read AT CALL TIME through the module attributes
(Arch Major-3: server.runner is lifespan-scoped; the import-time slot
is None), so the helpers work under every fixture style in the suite.
"""
import time

import hf_ui.server as server
from hf_ui import state as state_mod

# 10 s everywhere in every copy that set a timeout (test_queue_admission
# used an explicit _WAIT = 10.0); the suite is offline and in-process, so
# a job not settled in 10 s is hung, not slow — pytest.ini --timeout=30
# stays the outer hang backstop.
WAIT_TIMEOUT = 10.0

# Poll cadences kept from the copies they come from: status polls at the
# 0.05 s cadence of the _wait_status/inline loops, predicate/runner polls
# at the 0.02 s cadence of _wait_until/_wait_runner_settled. Both are
# settle-latency courtesy, not semantics.
STATUS_INTERVAL = 0.05
PREDICATE_INTERVAL = 0.02


def wait_until(pred, what, timeout=WAIT_TIMEOUT, interval=PREDICATE_INTERVAL):
    """Poll `pred()` until it is true; on timeout raise AssertionError
    naming `what`.

    Consolidates tests/api/test_queue_admission.py's module-local
    `_wait_until` verbatim (same message shape, same cadence) — the
    generic predicate wait every other specialized helper is built on."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return
        time.sleep(interval)
    raise AssertionError(f"timed out after {timeout}s waiting for {what}")


def wait_runner_settled(mid, timeout=WAIT_TIMEOUT, runner=None):
    """Wait until the runner no longer holds an in-flight job under `mid`.

    Worker post-status work (_persist_job_success / size persistence)
    runs AFTER the terminal status write; a Future completes exactly when
    the job wrapper has returned (hf_ui/jobs.py), so
    `mid not in runner.running_keys()` is the "no thread outlives the
    test / key is reusable" condition — the union of
    tests/e2e/test_e2e_offline.py's and tests/api/test_api_paths.py's
    identical `_wait_runner_settled` copies.

    `runner` defaults to the lifespan-scoped server.runner read at call
    time; the admission fixture passes its own runner instance."""
    if runner is None:
        runner = server.runner
        if runner is None:
            raise AssertionError(
                f"{mid}: server.runner is None — wait_runner_settled needs "
                "an active lifespan (a `client` fixture / TestClient cycle)")
    wait_until(lambda: mid not in runner.running_keys(),
               f"runner to release job key {mid!r} "
               f"(still in flight: {runner.running_keys()})",
               timeout=timeout)


def wait_record_status(mid, want=("done", "error"), timeout=WAIT_TIMEOUT,
                       also=None, interval=STATUS_INTERVAL):
    """Poll the store until record `mid` reaches a status in `want`
    (and, if `also` is given, until `also(rec)` is truthy), then return
    the record. Timeout -> AssertionError showing the last-seen record.

    Consolidates the `_wait_status` copies (include_filter/revision/
    e2e) plus the inline terminal-status loops of test_api_paths.py.
    `also` is the test_redownload.py semantics: pass a predicate that
    proves the job actually RAN (e.g. a fake-calls list) whenever the
    record's START status is already in `want` — otherwise the wait can
    settle on the stale pre-job status."""
    deadline = time.time() + timeout
    rec = None
    while time.time() < deadline:
        rec = state_mod.store().get(mid)
        if rec and rec["status"] in want and (also is None or also(rec)):
            return rec
        time.sleep(interval)
    raise AssertionError(
        f"{mid} never reached status {want} within {timeout}s "
        f"(also={also!r}); last state: {rec}")


def wait_job_settled(mid, want=("done", "error"), timeout=WAIT_TIMEOUT,
                     also=None, runner=None):
    """The strict superset every full job wait should be: the record
    reaches a terminal status AND the runner releases the key — then
    return the record.

    Order matters: status first, then the key release (the worker
    persists the terminal status a few statements before its Future
    resolves), so this is the two documented waits run back-to-back,
    not a new condition."""
    rec = wait_record_status(mid, want=want, timeout=timeout, also=also)
    wait_runner_settled(mid, timeout=timeout, runner=runner)
    return rec
