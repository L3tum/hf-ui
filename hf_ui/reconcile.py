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
from .sources.civitai import model_dirname
from .util import part_leftovers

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
    """Remove *.part files (and their .part.meta resume sidecars) left by
    an interrupted Civitai download.

    Civitai downloads stream to <dest>.part then os.replace(); at startup
    no job is running, so any .part file is from a dead process. Keeping
    the partial file across a restart would let a stale byte-prefix from
    a DIFFERENT server lifetime poison a resumed download, so we clean
    both at boot (resume only works within one server lifetime).

    R11-BugsL2: mirrors the R10-H2 rule from CivitaiSource's
    _prune_stale_files — a remote file LEGITIMATELY named *.part (e.g.
    weights.bin.part, which _sanitize_filename allows) is a COMPLETED
    file recorded in some record's files[]; the startup sweep must not
    unlink it. The recorded-file-name set is keyed by the SAME on-disk
    dir the download path resolves to — model_dirname(): the
    record's civitai_dir when present, else the
    {civitai_model_id}-{slugify(name)} fallback (F-A (themed
    project-wide review): keying ONLY on civitai_dir left records
    lacking that field — legacy or hand-edited state.json — out of
    the index entirely, so their completed file legitimately named
    *.part in the fallback dir was unlinked at every boot, silently).
    A .part file whose basename appears in its own dir's recorded set
    is skipped entirely (no unlink of the file AND no unlink of P +
    '.meta' — sidecars belong to temp files only; a completed file
    named x.part has no resume sidecar). A genuine temp file (X.part
    whose FINAL file would be X) is never in the recorded set, so it
    and its sidecar are still deleted as before (weights.bin.part is
    recorded, but weights.bin.part.part — the temp file of a download
    of a file NAMED weights.bin.part — is not, and is swept).
    """
    if not os.path.isdir(config.CIVITAI_DIR_COLD):
        return
    # R11-BugsL2 / F-A (themed project-wide review): per-on-disk-dir
    # set of recorded (completed) file names — keyed by model_dirname()
    # (civitai_dir when present, else the
    # {civitai_model_id}-{slugify(name)} fallback the download path
    # resolves to), from every record that CAN have a Civitai on-disk
    # dir (civitai_dir or civitai_model_id — a plain HF record must
    # not pollute the index with a bogus "None-<slug>" key) and a
    # files list (a hand-edited state.json can hold anything else —
    # skip it).
    recorded_by_dir: dict[str, set[str]] = {}
    for rec in state_mod.store().models().values():
        if not (rec.get("civitai_dir") or rec.get("civitai_model_id")):
            continue
        files = rec.get("files")
        if isinstance(files, list):
            recorded_by_dir.setdefault(model_dirname(rec), set()).update(
                f.get("name") for f in files if isinstance(f, dict))
    for part in glob.glob(os.path.join(config.CIVITAI_DIR_COLD, "*", "*.part")):
        # The glob is <COLD>/<civitai-dir>/<name>.part — the civitai dir
        # is the parent dir's basename.
        civ_dir = os.path.basename(os.path.dirname(part))
        # R11-BugsL2 (judgment now shared via util.part_leftovers —
        # Ponytail S3): a recorded completed file legitimately named
        # *.part is NOT a leftover — skip it entirely (do NOT unlink P
        # and do NOT unlink P + '.meta': a completed file has no
        # sidecar of its own).
        if not part_leftovers([os.path.basename(part)],
                              recorded_by_dir.get(civ_dir, set())):
            continue
        for p in (part, part + ".meta"):
            with contextlib.suppress(OSError):
                os.unlink(p)
                log.info("removed stale partial download: %s", p)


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
    blobs accumulate until the next restart — accepted trade-off."""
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
