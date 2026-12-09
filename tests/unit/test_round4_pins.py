"""Round-4 review pins (unit level): stuck-in-busy + job-runner worker
behavior.

These guard the failure classes this project has shipped before —
records sitting in busy statuses forever and wasted multi-GB downloads:

- H-1: job_make_hot failure path (a make-hot exception must settle
  status="error", never leave the record "making_hot").
- (The H-3/R6-B4 JobRunner.reset() sentinel-purge + surviving-job-drop
  pin was removed WITH the mechanism — Arch Major-3 + Ponytail D1,
  themed project-wide review: the runner is now lifespan-scoped, so
  there is no re-open path for a shut-down runner's queue and nothing
  to purge or drop. The USER behavior it protected — an interrupted
  job never re-runs on the next boot, its record already settled
  `error` by startup reconciliation — is pinned in
  tests/unit/test_startup_recovery.py.)
- R6-T1: JobRunner._worker exception propagation (a raising job must
  deliver its exception to the submitted Future AND the worker must
  survive to run subsequent jobs).
- M-1: the production HF update path (round 5: the base-class
  start_update shim is gone — an update IS a start_download re-run;
  the pin exercises start_download directly + local_dir
  re-validation).
"""
import logging
import os
import time
import types

from hf_ui import config, server, workflows
from hf_ui import state as state_mod
from hf_ui.jobs import JobRunner
from hf_ui.sources import SOURCES
from hf_ui.sources.base import ModelSource
from hf_ui.sources.civitai import CivitaiSource


# ------------------------------------------------------------- H-1: make-hot
def test_make_hot_failure_settles_error_not_making_hot(monkeypatch):
    """Tests H-1: a make-hot exception must settle the record to
    status="error" — never leave it in "making_hot" (stuck-in-busy:
    409 on every subsequent operation until a server restart)."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="civitai-42-x", source="civitai.com", name="x",
        civitai_model_id=42, civitai_dir="42-x", status="done"))

    def boom(_self, record):
        raise RuntimeError("boom")

    monkeypatch.setattr(CivitaiSource, "make_hot", boom)

    # job_make_hot is a plain sync function (the job-wrapper body) —
    # call it directly instead of going through the runner.
    workflows.job_make_hot("civitai-42-x")

    rec = st.get("civitai-42-x")
    assert rec["status"] == "error", \
        f"H-1: make-hot exception left the record in {rec['status']!r}"
    assert rec["status"] not in server.BUSY_STATUSES, \
        "record must be actionable again after a failed make-hot"
    assert "make hot failed" in rec["message"], \
        f"message must name the failed operation, got {rec['message']!r}"
    assert rec["error"], "the error field must carry the failure reason"
    assert "boom" in rec["error"]
    # error_op tag (make-hot retry pin): the failure must be tagged as a
    # make-hot failure so the route layer can allow a retry — the model
    # itself may be fully downloaded (e.g. the hot volume was read-only).
    assert rec["error_op"] == "make_hot", \
        f"make-hot failure must tag error_op='make_hot', got {rec['error_op']!r}"


# -------------------------------------------------- R6-T1: exception propagation
def test_runner_delivers_worker_exception_and_survives():
    """R6-T1: JobRunner._worker exception propagation — a job that raises
    through the REAL worker loop must (a) deliver its exception to the
    submitted Future and (b) leave the worker alive to run subsequent
    jobs. If the except block in _worker were ever removed, the worker
    thread would die silently on the first raising job (permanently
    shrinking the pool) and nothing would notice."""
    r = JobRunner(max_workers=1)

    def boom():
        raise ValueError("boom")

    assert r.submit("boom-key", boom)
    fut = r._futures["boom-key"]   # private, but tests may reach it
    deadline = time.time() + 5
    while time.time() < deadline and not fut.done():
        time.sleep(0.01)
    assert fut.done(), "the Future must settle once the job raises"
    exc = fut.exception()         # also marks it retrieved (no GC warning)
    assert isinstance(exc, ValueError), \
        f"R6-T1: the Future must carry the raised exception, got {exc!r}"
    assert str(exc) == "boom", f"R6-T1: wrong message: {exc!r}"

    # (b) the worker survived: a subsequent job still runs to completion.
    ran = []
    assert r.submit("after-key", ran.append, "ran")
    fut2 = r._futures["after-key"]
    deadline = time.time() + 5
    while time.time() < deadline and not fut2.done():
        time.sleep(0.01)
    assert fut2.done() and fut2.exception() is None, \
        "the worker must have survived the raising job to run the next one"
    assert ran == ["ran"]
    r.shutdown(wait=True)


def test_worker_fallback_traceback_is_scrubbed(monkeypatch, caplog):
    """Themed review (Security L-1): JobRunner._worker's LAST-RESORT line —
    the path for an exception ESCAPING the workflow wrappers' own try
    blocks (e.g. a NON-wrapped function submitted straight to the
    runner) — must log its traceback through scrub_error(), not
    log.exception()'s raw traceback: an escaped exception can carry
    the container filesystem layout (and a request URL embedding
    token=<key>) into docker logs. Workflow-layer jobs already scrub
    their own tracebacks, so this pin exercises the escape path only."""
    monkeypatch.setattr(config, "CIVITAI_API_KEY", "SEKRIT-WORKER-77")
    secret = config.CIVITAI_API_KEY

    def boom():
        raise RuntimeError(
            "GET https://civitai.com/api/download/models/7?token="
            + config.CIVITAI_API_KEY + " failed")

    r = JobRunner(max_workers=1)   # LOCAL runner — not the global server one
    try:
        with caplog.at_level(logging.ERROR, logger="hf_ui.jobs"):
            assert r.submit("secret-key", boom)
            fut = r._futures["secret-key"]   # private, but tests may reach it
            deadline = time.time() + 5
            while time.time() < deadline and not fut.done():
                time.sleep(0.01)
            assert fut.done(), "the Future must settle once the job raises"
        exc = fut.exception()               # also marks it retrieved
        assert isinstance(exc, RuntimeError)

        assert "[REDACTED]" in caplog.text, \
            "the last-resort line must log a SCRUBBED traceback"
        assert secret not in caplog.text, \
            "the CIVITAI_API_KEY value must never reach the worker log"
    finally:
        r.shutdown(wait=True)


# -------------------------------------------------- M-1: HF update path
def test_hf_update_delegates_to_start_download(monkeypatch):
    """Tests M-1 (Ponytail D1): the production HF update path. The
    base-class start_update shim is REMOVED — an update is a plain
    re-download (workflows.job_download(updating=True) -> start_download),
    so this pin asserts start_update no longer exists on the protocol
    and then exercises start_download(record) directly: it re-validates
    local_dir and calls snapshot_download. (Pre-D1 the test drove the
    base-class delegation; every other update test fakes the update
    entry point itself.)"""
    import huggingface_hub

    # Explicit assertion: the update shim is gone from the protocol.
    assert not hasattr(ModelSource, "start_update")

    local_dir = os.path.join(config.MODEL_ROOT, "org--local-model")
    os.makedirs(local_dir, exist_ok=True)

    calls: dict = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        return "/nonexistent/snap"   # basename is not a git sha

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    sha = "c" * 40
    info = types.SimpleNamespace(sha=sha, created_at=None, last_modified=None)

    class _FakeApi:
        def repo_info(self, repo_id, **kw):
            return info

    # R10-P2: reset the shared client so the patched HfApi is the one used
    # (start_download goes through the process-global _HF_API singleton;
    # a prior test's fake may still be cached).
    import hf_ui.sources.huggingface as hf_src
    monkeypatch.setattr(hf_src, "_HF_API", None)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: _FakeApi())

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--repo", source="huggingface", name="org/repo",
        repo_id="org/repo", status="done", local_dir=local_dir,
        include=None))
    record = st.get("org--repo")

    SOURCES["huggingface"].start_download(record)

    assert calls, "snapshot_download must have been called"
    assert calls["repo_id"] == "org/repo"
    # local_dir re-validation passed (it is inside $MODEL_ROOT) and the dir
    # was handed to snapshot_download; include=None -> no allow_patterns.
    assert calls["local_dir"] == local_dir
    assert calls["allow_patterns"] is None
    # Terminal state settled on the record. local_dir mode has no local
    # refs/main, so remote_sha comes from repo_info() — the documented
    # fallback for exactly this case.
    assert record["status"] == "done"
    assert record["remote_sha"] == sha


# ------------------------------------------------- make-hot progress sink + ghost
def test_job_make_hot_wires_progress_sink_to_state(monkeypatch):
    """The make-hot job must give its source a progress sink that writes
    the poll-visible record message (UI request: more status messages) —
    same protocol as job_download's _report_progress."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="civitai-46-prog", source="civitai.com", name="prog",
        civitai_model_id=46, civitai_dir="46-prog", status="done"))

    seen = []

    def fake_make_hot(_self, record, on_progress=None):
        assert on_progress is not None, \
            "job_make_hot must pass a progress sink to the source"
        on_progress("copying cold cache to hot root...")
        seen.append(state_mod.store().get("civitai-46-prog")["message"])
        record["hot"] = True
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(CivitaiSource, "make_hot", fake_make_hot)
    workflows.job_make_hot("civitai-46-prog")
    assert seen == ["copying cold cache to hot root..."], \
        "the sink must write the phase message into the live record"


def test_job_delete_invalidates_discover_listing_cache():
    """After a successful delete the 'unmanaged on disk' listing cache
    must be dropped — a stale 30 s listing kept showing the deleted model
    as importable (indistinguishable from 'delete removed nothing')."""
    import hf_ui.config as cfg
    from hf_ui.discovery import (
        DISCOVER_LIST_TTL_SECONDS,
        discover_listing,
        invalidate_discover_listing,
    )

    cold_hub = os.path.join(cfg.HF_HOME_COLD, "hub")
    ghost = os.path.join(cold_hub, "models--org--ghost")
    os.makedirs(ghost, exist_ok=True)
    # Warm the cache, then remove the dir behind its back (what a delete
    # used to leave visible for up to DISCOVER_LIST_TTL_SECONDS).
    assert discover_listing(cold_hub, os.path.join(cfg.HF_HOME_HOT, "hub"))
    os.rmdir(ghost)
    assert discover_listing(cold_hub, os.path.join(cfg.HF_HOME_HOT, "hub")), \
        "precondition: the stale listing still shows the deleted dir"

    invalidate_discover_listing()
    assert discover_listing(cold_hub, os.path.join(cfg.HF_HOME_HOT, "hub")) == [], \
        "post-delete invalidation must re-list the roots live"
    assert DISCOVER_LIST_TTL_SECONDS > 0   # the TTL itself is unchanged
