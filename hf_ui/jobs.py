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

from .util import scrub_error

log = logging.getLogger("hf_ui.jobs")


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
            fut, fn, args, kwargs = item
            try:
                fut.set_result(fn(*args, **kwargs))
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
                fut.set_exception(e)
            finally:
                self._queue.task_done()

    def submit(self, key: str, fn: Callable[..., None], *args: Any, **kwargs: Any) -> bool:
        """Run fn in the pool. Returns False (skipped) if a job with the
        same key is still running, or if the runner was shut down
        (a shut-down runner is permanent — the NEXT lifespan startup
        creates a fresh runner; Arch Major-3 + Ponytail D1, themed
        project-wide review). Finished jobs are pruned on submit."""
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
        self._queue.put((fut, fn, args, kwargs))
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
