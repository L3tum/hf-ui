"""Round-13 review pins — behavioral pins for the round-13 fixes.

This file exists because the fixes it pins (shared .part predicate,
concurrent job execution, middleware order, shared remote-call
budget) are behavioral contracts that pre-round-13 code would violate,
and the thematic test files predate them.
"""
import threading
import time


def test_part_leftovers_predicate_semantics():
    """Round-13 (Ponytail S3): util.part_leftovers is now the shared
    `.part` leftover-vs-recorded rule (previously re-derived with
    subtly different matching in civitai.make_hot's usable-filter,
    make_hot's copytree-ignore, and reconcile's startup sweep).

    The rule: a name is a leftover iff it carries a temp-file suffix
    (`.part` / `.part.meta`) AND its FULL name is not recorded.
    R10-H2/R11-BugsL2 semantics: a remote file legitimately named
    weights.bin.part is a COMPLETED file once recorded — it survives
    verbatim — while its download's own temp file
    (weights.bin.part.part) and sidecars are leftovers."""
    from hf_ui.util import part_leftovers

    recorded = {"weights.bin.part"}   # legitimately-named completed file
    assert part_leftovers(["weights.bin.part"], recorded) == [], \
        "a recorded file named *.part must survive verbatim (R10-H2)"
    assert part_leftovers(["weights.bin.part.part"], recorded) \
        == ["weights.bin.part.part"], \
        "the temp file OF the download of weights.bin.part is a leftover"
    assert part_leftovers(["weights.bin.part.meta"], recorded) \
        == ["weights.bin.part.meta"], \
        "a sidecar is judged by its own full name (completed files have none)"
    assert part_leftovers(["weights.bin", "a.safetensors"], recorded) == [], \
        "non-.part names are never leftovers"
    assert part_leftovers(["old.bin.part", "old.bin.part.meta"], set()) \
        == ["old.bin.part", "old.bin.part.meta"], \
        "unrecorded temp file + sidecar are both leftovers"


def test_two_distinct_jobs_run_concurrently_in_pool():
    """Round-13 (Tests m1): no test ever observed two jobs executing
    AT THE SAME TIME — the 2-worker pool width was pinned by
    construction only. Two gate-Event-held jobs with distinct keys
    must BOTH be in running_keys() simultaneously; a silently
    serialized pool (one live worker) would queue the second job and
    this poll loop would time out."""
    from hf_ui.jobs import JobRunner

    r = JobRunner(max_workers=2)
    g1, g2 = threading.Event(), threading.Event()
    release = threading.Event()
    try:
        def held(gate):
            gate.set()                    # worker is alive inside fn
            release.wait(timeout=10)      # hold until released

        assert r.submit("job-a", held, g1)
        assert r.submit("job-b", held, g2)
        deadline = time.time() + 5
        while time.time() < deadline and not (g1.is_set() and g2.is_set()):
            time.sleep(0.01)
        assert g1.is_set() and g2.is_set(), \
            "both jobs must start — a queued second job means the pool " \
            "is serialized (one live worker)"
        assert set(r.running_keys()) >= {"job-a", "job-b"}, \
            "both distinct keys must be visible as running at once"
    finally:
        release.set()
        r.shutdown(wait=False)


def test_middleware_registration_order_is_pinned():
    """Round-13 (Arch Minor-2): the security semantics depend on the
    three HTTP middlewares' relative order — Starlette wraps each
    later registration OUTERMOST (last-registered runs first), so the
    execution order is:

      csrf-origin (403) -> auth (401) -> body-size (413/411) -> route

    (app.user_middleware is listed outermost-first, i.e. in execution
    order.) A future middleware registered between auth and body-size
    — or a re-ordering of these three — would silently change which
    error an unauthenticated oversized cross-origin request sees
    (401-vs-413 vs 403). Pin the order.

    Arch Major-1 (themed project-wide review): the auth gate moved to
    hf_ui/auth.py (single owner; server.py now registers
    auth.auth_middleware in the same slot — the dispatch function's
    __name__ is therefore "auth_middleware", ununderscored, since it
    has always carried that name, now in its own module)."""
    from hf_ui.server import app

    names = [m.kwargs.get("dispatch").__name__
             for m in app.user_middleware
             if m.kwargs.get("dispatch") is not None]
    assert names == ["_csrf_origin_middleware", "auth_middleware",
                     "_body_size_middleware"], \
        f"middleware execution order changed: {names}"


def test_remote_call_budget_constant_wired_into_all_limiter_sites():
    """Round-13 (Arch Medium-3 + Perf F-5): the three independent
    concurrency limits (check-one semaphore, remote-lookup semaphore,
    check-all fan-out pool width) must all read from ONE shared
    documented budget constant (config.MAX_CONCURRENT_REMOTE_CALLS) —
    the pre-fix code carried two local literals plus a nested
    executor width not counted against any shared budget.

    One shared WIDTH constant (config.MAX_CONCURRENT_REMOTE_CALLS)
    wired into THREE INDEPENDENT limiter sites: _CHECK_SEM (server.py,
    built from _MAX_CONCURRENT_CHECKS), REMOTE_LOOKUP_SEM
    (sources/base.py — the add/import remote-lookup budget acquired
    by add_model.add_one + discovery.import_one), and
    workflows.job_check_all's nested pool (max_workers=config.
    MAX_CONCURRENT_REMOTE_CALLS). The server-side width alias that
    used to shadow it is gone (H4 cleanup) — the pin
    now measures the REAL object's capacity: non-blocking acquires
    until one fails (the drain idiom from
    tests/unit/test_dest_dirs.py / test_import_one.py), then EXACTLY
    that many releases, so the semaphore is left fully released for
    other tests."""
    import hf_ui.server as server_mod
    from hf_ui import config
    from hf_ui.sources.base import REMOTE_LOOKUP_SEM

    assert server_mod._MAX_CONCURRENT_CHECKS \
        == config.MAX_CONCURRENT_REMOTE_CALLS, \
        "the check semaphore must be sized from the shared budget"
    held = 0
    while REMOTE_LOOKUP_SEM.acquire(blocking=False):
        held += 1
    try:
        assert held == config.MAX_CONCURRENT_REMOTE_CALLS, \
            "REMOTE_LOOKUP_SEM's capacity must equal the shared budget"
    finally:
        for _ in range(held):
            REMOTE_LOOKUP_SEM.release()
