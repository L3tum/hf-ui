"""Startup reconciliation: settle records interrupted by a dead process
and sweep the stale files that pass left behind.

Arch Major 2: moved out of server.py — the app-assembly module no longer
carries the recovery machinery; the lifespan just calls
run_startup_reconciliation().
"""
import contextlib
import glob
import logging
import os

from . import config
from . import state as state_mod
from .records import BUSY_STATUSES
from .sources import SOURCES

log = logging.getLogger("hf_ui.reconcile")


# ---------------------------------------------------------------------------
# Startup reconciliation (CRIT-2)
# ---------------------------------------------------------------------------

def _reconcile_interrupted_jobs() -> None:
    """Mark records stuck in a busy status as `error` after a restart.

    status is persisted when a job starts; if the previous process died
    mid-job (deploy, OOM, SIGTERM) no job is actually running, and without
    this step DELETE/hot/update would refuse with 409 'model is busy'
    forever, unrecoverable from the API.
    """
    st = state_mod.store()
    for mid, rec in st.models().items():
        if rec.get("status") in BUSY_STATUSES:
            log.warning("%s: interrupted by server restart (was %s)",
                        mid, rec.get("status"))
            st.update(mid, status="error", message="interrupted by server restart",
                      error="job interrupted by server restart")


def _clean_stale_part_files() -> None:
    """Remove the temp leftovers an interrupted download left in each
    provider's cold root (Arch #3, themed review, Medium).

    This used to hardcode Civitai's *.part + .part.meta convention and
    import model_dirname from sources/civitai.py — reconcile's weld to
    the concrete class (the same Arch #3 problem as discovery.py's seven
    concrete imports). The policy is the PROVIDER's now: every
    registered source sweeps its own root through the
    ModelSource.sweep_stale_temp_files hook (CivitaiSource carries the
    full R11-BugsL2/F-A recorded-file protection there; sources without
    download residue default to a no-op), and `records` is passed in so
    no source touches the state singleton (Arch M3).

    The pass order and the function NAME are pinned by the startup
    tests (tests/unit/test_startup_recovery.py, test_round11_pins.py)
    and by run_startup_reconciliation below — both keep calling THIS
    wrapper. The two Civitai hosts share one root, so Civitai's sweep
    runs twice; it is idempotent (the second pass sees only the
    recorded *.part files it deliberately keeps).
    """
    records = state_mod.store().models()
    for src in SOURCES.values():
        src.sweep_stale_temp_files(records)


def _clean_stale_state_tmp() -> None:
    """F8: `.state-*.tmp` are the temp files of atomic state writes; they
    only survive a SIGKILL between write and rename. At startup no write
    is in flight, so any leftover is garbage from a dead process."""
    d = os.path.dirname(config.STATE_FILE)
    if not os.path.isdir(d):
        return
    for tmp in glob.glob(os.path.join(d, ".state-*.tmp")):
        with contextlib.suppress(OSError):
            os.unlink(tmp)
            log.info("removed stale state temp file: %s", tmp)


def _gc_orphaned_hot_blobs() -> None:
    """Arch Minor 1: unhot/delete remove the hot repo dir but leave the
    shared content-addressed blobs under $HF_HOME_HOT/hub/blobs/ — a slow
    disk leak. GC pass: keep every blob still referenced by a symlink
    inside a live hot repo, delete the rest. Conservative on purpose:
    files only, only inside hub/blobs/, only when positively unreferenced
    (symlink targets resolve with realpath).

    Arch M2 / F9 / Perf Major 1: runs at STARTUP ONLY now. The two
    mid-operation call sites (delete job / unhot route) were removed:
    the two-phase pass had no lock (a blob created between collect and
    delete was treated as orphan -> dangling symlink in a just-made-hot
    model) and it walked the entire hot library on the synchronous
    request path (multi-second stalls on NFS/CIFS roots). Orphaned
    blobs accumulate until the next restart — accepted trade-off.

    Arch #3 (why this one provider-shaped pass STAYS inline): it needs
    NO concrete import (it walks $HF_HOME_HOT/hub generically — the
    models--/blobs/symlink layout is spelled out here, not imported
    from sources/huggingface.py), and relocating the emit site into
    HuggingFaceSource would move these INFO records off the
    "hf_ui.reconcile" logger that tests/unit/test_branch_pins.py pins
    with caplog.at_level(logger="hf_ui.reconcile") — green pins
    outside this change set. It also blocks nothing for a third
    provider: the sweep owns only HF's shared-blob leak. When a
    provider WITH its own shared hot-blob store lands, the hook is
    gc_orphaned_hot_artifacts() on ModelSource, called per source from
    here exactly like sweep_stale_temp_files above."""
    hub = os.path.join(config.HF_HOME_HOT, "hub")
    blobs_root = os.path.join(hub, "blobs")
    if not os.path.isdir(blobs_root):
        return
    blobs_real = os.path.realpath(blobs_root)
    referenced = set()
    for entry in os.listdir(hub):
        repo_path = os.path.join(hub, entry)
        if not entry.startswith("models--") or not os.path.isdir(repo_path):
            continue
        for root, _dirs, files in os.walk(repo_path):
            for f in files:
                p = os.path.join(root, f)
                if not os.path.islink(p):
                    continue
                tgt = os.path.realpath(p)
                if tgt.startswith(blobs_real + os.sep):
                    referenced.add(tgt)
    removed = 0
    for root, _dirs, files in os.walk(blobs_root):
        for f in files:
            p = os.path.join(root, f)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            if os.path.realpath(p) not in referenced:
                with contextlib.suppress(OSError):
                    os.unlink(p)
                    removed += 1
    if removed:
        log.info("GC: removed %d orphaned blob(s) from %s", removed, blobs_root)


def run_startup_reconciliation() -> None:
    """Called from the app lifespan at startup (Arch Major 2): the four
    startup passes above, in their established order."""
    _reconcile_interrupted_jobs()
    _clean_stale_part_files()
    _clean_stale_state_tmp()
    _gc_orphaned_hot_blobs()
