"""Background job runner: bounded daemon-worker pool + job tracking.

At most 2 concurrent jobs, matching the old workflow's --max-workers 2.

The workers are daemon threads (Bugs F2 / Arch M3): `concurrent.futures.
ThreadPoolExecutor` workers are non-daemon, so CPython's atexit handler
joined them at interpreter exit — every `docker stop` waited out the full
10 s stop-timeout and SIGKILLed mid-download on every stop. With daemon
workers the process exits promptly instead; in-flight downloads are
abandoned and startup reconciliation (CRIT-2) marks their records
`error` and cleans stale `.part` files on next boot.
"""
import logging
import queue
import threading
import traceback
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from . import audit
from .util import scrub_error

log = logging.getLogger("hf_ui.jobs")

# Job function -> audit action prefix (the "op" label). The audit line
# reads ``<op>.<phase>`` (model.download.queued, ...). A function not
# listed here falls back to its own name, so a new job function gets a
# readable action even before someone adds it here.
_JOB_OPS = {
    "job_download": "model.download",
    "job_make_hot": "model.make_hot",
    "job_delete": "model.delete",
    "job_check_all": "check_all",
    "job_import_all": "import_all",
}


def _job_op(fn: Callable[..., None]) -> str:
    name = getattr(fn, "__name__", "<fn>")
    return _JOB_OPS.get(name, name)


class JobRunner:
    def __init__(self, max_workers: int = 2) -> None:
        self._queue: queue.Queue = queue.Queue()
        self._futures: dict[str, Future] = {}
        self._lock = threading.Lock()
        self._closed = False
        self._threads = [
            threading.Thread(target=self._worker, daemon=True,
                             name=f"hfui-job-{i}")
            for i in range(max_workers)
        ]
        for t in self._threads:
            t.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:          # shutdown sentinel
                return
            fut, key, fn, args, kwargs, actor = item
            # `op` is derivable from fn (_job_op) — recomputed here
            # instead of being carried in the queue tuple (SIMPLIFY-2,
            # themed review: the field was redundant with fn).
            op = _job_op(fn)
            # Audit (job-lifecycle): the job identity is the runner key
            # (the record id for model jobs, "check-all" /
            # "import-all" for batch jobs); `actor` is the user who
            # ENQUEUED the job (threaded through submit from the
            # route handler) — job events attribute the enqueuer, not
            # the worker thread.
            #
            # .started is deliberately LEFT at this site (themed
            # review, finding 1): it runs on the WORKER thread, off
            # the HTTP request path — submit() (and therefore the
            # route's 202) has already returned by the time the
            # worker picks the item up, so this append cannot delay
            # the 202. It precedes fn()'s first state write by one
            # audit append, but that is worker-local time on a thread
            # that holds no shared lock the request path contends
            # with — moving it would only re-order the audit line
            # against the job's own state-change events for no
            # request-path gain.
            audit.record("job-lifecycle", f"{op}.started",
                         actor=actor, job=key)
            try:
                result = fn(*args, **kwargs)
                # .finished is recorded BEFORE set_result (themed
                # review, finding 3): a caller observing the Future's
                # completion used to race the audit append — the line
                # could land microseconds-to-milliseconds AFTER the
                # Future became done. The result value is already
                # computed, so recording first loses nothing. (The
                # .failed path below was already ordered this way.)
                audit.record("job-lifecycle", f"{op}.finished",
                             actor=actor, job=key)
                fut.set_result(result)
            except BaseException as e:  # deliver to the Future
                # R6-Sec-L2b: nobody retrieves these Futures, so an escaped
                # exception was otherwise swallowed silently. Workflow-layer
                # jobs already log their own scrubbed tracebacks, so this
                # line catches anything that escapes those wrappers.
                # The last-resort line now routes through scrub_error()
                # like the workflow wrappers (Themed review, Security L-1).
                log.error("job %s raised an unhandled exception:\n%s",
                          getattr(fn, "__name__", "<fn>"),
                          scrub_error(traceback.format_exc()))
                audit.record("job-lifecycle", f"{op}.failed", actor=actor,
                             job=key, result="error",
                             error=scrub_error(str(e)))
                fut.set_exception(e)
            finally:
                self._queue.task_done()

    def submit(self, key: str, fn: Callable[..., None], *args: Any, **kwargs: Any) -> bool:
        """Run fn in the pool. Returns False (skipped) if a job with the
        same key is still running, or if the runner was shut down
        (a shut-down runner is permanent — the NEXT lifespan startup
        creates a fresh runner; Arch Major-3 + Ponytail D1, themed
        project-wide review). Finished jobs are pruned on submit.

        Audit attribution: an `actor` keyword, when present in
        ``kwargs``, attributes the job-lifecycle audit events (queued
        here, started/finished/failed in _worker) — it is passed
        through to ``fn`` UNCHANGED, so the workflow job functions
        declare an ``actor`` parameter and pass it to their own
        state-change emissions. Any OTHER keyword args ride along as
        the queued event's ``params``."""
        actor = kwargs.get("actor") or "anonymous"
        params = {k: v for k, v in kwargs.items() if k != "actor"}
        op = _job_op(fn)
        with self._lock:
            if self._closed:
                log.info("runner is shut down, rejecting job: %s", key)
                return False
            # prune finished futures so _futures does not grow unbounded
            for k in [k for k, f in self._futures.items() if f.done()]:
                del self._futures[k]
            fut = self._futures.get(key)
            if fut is not None and not fut.done():
                log.info("job already running, skipping: %s", key)
                return False
            fut = Future()
            self._futures[key] = fut
            log.info("queued job: %s", key)
        # The queued event is recorded AFTER the put succeeds (themed
        # review, finding 1): pre-fix it ran UNDER the runner lock and
        # BEFORE queue.put — on the HTTP request path (the 202 cannot
        # be sent until submit() returns) — and the append's file I/O
        # (the pre-fix seq counter paid a full-file line-count read per
        # event on network-backed $MODEL_ROOT) delayed the record's
        # first state write relative to the HTTP 202 and held the
        # runner lock (blocking every other submit() / running_keys()
        # caller) across that I/O. The put is the durable handoff to
        # the worker; recording after it keeps the submit critical
        # path to lock + Future bookkeeping + queue.put only. The
        # queued-before-started file ordering the pre-fix comment
        # documented is deliberately dropped: the worker can now
        # observe the item before this append lands, so .started may
        # precede .queued in the file. The lifecycle events remain
        # complete + correctly attributed; strict file-order
        # happens-before was never a pinned contract (the tests pin
        # event presence, not ordering).
        self._queue.put((fut, key, fn, args, kwargs, actor))
        audit.record("job-lifecycle", f"{op}.queued", actor=actor,
                     job=key, params=params or None)
        return True

    @property
    def closed(self) -> bool:
        """Whether shutdown() has run (submit() refuses while True)."""
        return self._closed

    def running_keys(self) -> list[str]:
        """Keys of jobs that have not finished yet (shutdown logging)."""
        with self._lock:
            return [k for k, f in self._futures.items() if not f.done()]

    def shutdown(self, wait: bool = True) -> None:
        """Stop accepting jobs and tell workers to drain + exit.
        wait=False (the server-shutdown use) does not join: daemon
        workers are abandoned at process exit."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        for _ in self._threads:
            self._queue.put(None)
        if wait:
            for t in self._threads:
                t.join()
