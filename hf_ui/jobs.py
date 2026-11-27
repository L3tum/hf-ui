"""Background job runner: ThreadPoolExecutor(max_workers=2) + job tracking.

At most 2 concurrent jobs, matching the old workflow's --max-workers 2.
"""
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger("hf_ui.jobs")


class JobRunner:
    def __init__(self, max_workers: int = 2):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="hfui-job")
        self._futures = {}
        self._lock = threading.Lock()

    def submit(self, key: str, fn, *args, **kwargs) -> bool:
        """Run fn in the pool. Returns False (skipped) if a job with the
        same key is still running. Finished jobs are pruned on submit."""
        with self._lock:
            # prune finished futures so _futures does not grow unbounded
            for k in [k for k, f in self._futures.items() if f.done()]:
                del self._futures[k]
            fut = self._futures.get(key)
            if fut is not None and not fut.done():
                log.info("job already running, skipping: %s", key)
                return False
            fut = self._pool.submit(fn, *args, **kwargs)
            self._futures[key] = fut
            log.info("queued job: %s", key)
        return True

    def is_running(self, key: str) -> bool:
        """True if a job with this key is still running (used by tests)."""
        with self._lock:
            fut = self._futures.get(key)
            return fut is not None and not fut.done()

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)
