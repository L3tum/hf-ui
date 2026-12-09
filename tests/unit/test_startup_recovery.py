"""P0-1: startup reconciliation + stale-file cleanup.

Documented as "Hardened" (CRIT-2) but previously untested: on boot,
records left in a busy status by a dead process must be reconciled to
`error` (otherwise DELETE/unhot refuse with 409 forever), and stale
`.part` / `.state-*.tmp` files from a SIGKILL must be removed.
"""
import os

from hf_ui import config, reconcile, server
from hf_ui import state as state_mod


def test_reconcile_marks_every_busy_status_error():
    """A record stuck in ANY busy status by a dead process must end in
    status='error' after startup reconciliation — recoverable via the API."""
    from hf_ui.records import BUSY_STATUSES

    st = state_mod.store()
    for i, status in enumerate(sorted(BUSY_STATUSES)):
        st.upsert(state_mod.new_record(
            id=f"org--stuck-{i}", source="huggingface",
            name=f"org/stuck-{i}", repo_id=f"org/stuck-{i}", status=status))

    reconcile._reconcile_interrupted_jobs()

    for i in range(len(BUSY_STATUSES)):
        rec = st.get(f"org--stuck-{i}")
        assert rec["status"] == "error", \
            f"status {BUSY_STATUSES} member {i} not reconciled: {rec['status']}"
        assert "interrupted" in rec["message"]
        assert rec["status"] not in server.BUSY_STATUSES, \
            "reconciled record must be actionable again"


def test_reconcile_leaves_done_and_error_records_alone():
    st = state_mod.store()
    st.upsert(state_mod.new_record(id="org--ok", source="huggingface",
                                   name="org/ok", repo_id="org/ok",
                                   status="done", message="all good"))
    st.upsert(state_mod.new_record(id="org--err", source="huggingface",
                                   name="org/err", repo_id="org/err",
                                   status="error", message="old failure",
                                   error="old failure"))

    reconcile._reconcile_interrupted_jobs()

    assert st.get("org--ok")["status"] == "done"
    assert st.get("org--ok")["message"] == "all good"
    assert st.get("org--err")["status"] == "error"
    assert st.get("org--err")["message"] == "old failure", \
        "a pre-existing error record must keep its own failure message"


def test_lifespan_cycle_settles_interrupted_job_and_starts_fresh_runner():
    """Arch Major-3 + Ponytail D1 (themed project-wide review): the
    USER behavior the removed JobRunner.reset() R6-B4 mechanism pin
    guarded — a job interrupted by the previous shutdown does NOT
    re-run on the next boot. Startup reconciliation settles its
    record to `error` BEFORE the cycle's fresh runner is created (the
    lifespan's order), and the fresh runner starts with an empty
    queue, so nothing from the previous cycle is ever re-queued. Pinned
    through the REAL lifespan path (a TestClient boot), not a direct
    reconcile call."""
    from fastapi.testclient import TestClient

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--interrupted", source="huggingface",
        name="org/interrupted", repo_id="org/interrupted",
        status="downloading"))   # busy: a job that never finished

    prev = server.runner   # the previous cycle's runner (already closed)
    with TestClient(server.app):   # _lifespan startup runs in here
        rec = st.get("org--interrupted")
        assert rec["status"] == "error", \
            (f"an interrupted job's record must be settled `error` at "
             f"startup, got {rec['status']!r}")
        assert "interrupted" in rec["message"]
        # The job did NOT re-run: the cycle's runner holds no in-flight
        # work...
        assert server.runner.running_keys() == [], \
            "the fresh runner must start empty — no re-queued work"
        # ...and it is a FRESH instance (the old runner.reset() re-open
        # path is gone, so there is no mechanism to re-run the previous
        # cycle's queue at all).
        assert prev is None or server.runner is not prev, \
            "each lifespan cycle must create its own runner"


def test_clean_stale_part_files_removes_parts_and_meta():
    """Interrupted Civitai downloads leave `<dest>.part` (+ its
    `.part.meta` resume sidecar); at startup no job runs, so every
    .part/.part.meta under the civitai cold root is dead weight."""
    model_dir = os.path.join(config.CIVITAI_DIR_COLD, "42-recovery-test")
    os.makedirs(model_dir, exist_ok=True)
    part = os.path.join(model_dir, "weights.safetensors.part")
    meta = part + ".meta"
    good = os.path.join(model_dir, "weights.safetensors")
    for p in (part, meta, good):
        with open(p, "wb") as f:
            f.write(b"x" * 8)

    reconcile._clean_stale_part_files()

    assert not os.path.exists(part), "stale .part must be removed at startup"
    assert not os.path.exists(meta), \
        "the resume sidecar must be removed too (no cross-restart resume)"
    assert os.path.isfile(good), "complete files must survive startup cleanup"


def test_startup_sweep_keeps_recorded_part_in_fallback_dir():
    """F-A (themed project-wide review): a record WITHOUT civitai_dir
    (legacy / hand-edited state.json) resolves its on-disk dir to the
    {civitai_model_id}-{slugify(name)} FALLBACK the download path uses
    (model_dirname). Its completed file legitimately named *.part must
    SURVIVE startup reconciliation — pre-fix such records contributed
    no index key, so the file was unlinked at every boot (silent data
    loss). Regression pin: this file MUST exist after the full
    startup pass."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="civitai-99-fallback-dir-model", source="civitai.com",
        name="Fallback Dir Model", civitai_model_id=99,
        status="done",
        files=[{"name": "weights.bin.part", "api_name": "weights.bin.part",
                "size_bytes": 10, "sha256": None}]))
    # slugify("Fallback Dir Model") == "fallback-dir-model" -> the
    # download path writes into <COLD>/99-fallback-dir-model/.
    model_dir = os.path.join(config.CIVITAI_DIR_COLD,
                             "99-fallback-dir-model")
    os.makedirs(model_dir, exist_ok=True)
    completed = os.path.join(model_dir, "weights.bin.part")
    with open(completed, "wb") as f:
        f.write(b"x" * 10)

    reconcile.run_startup_reconciliation()

    assert os.path.isfile(completed), \
        "a recorded completed file named *.part in the record's fallback " \
        "dir must survive startup reconciliation"


def test_startup_sweep_still_sweeps_unrecorded_part_in_fallback_dir():
    """F-A (themed project-wide review): same fallback-dir record, but
    the .part file is NOT in the record's files[] — a genuine
    download-temp leftover (+ its .part.meta resume sidecar). It must
    STILL be swept: protection is keyed per recorded file name, not per
    dir (no over-protection of everything in a fallback dir)."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="civitai-99-fallback-dir-model", source="civitai.com",
        name="Fallback Dir Model", civitai_model_id=99,
        status="done",
        files=[{"name": "weights.bin.part", "api_name": "weights.bin.part",
                "size_bytes": 10, "sha256": None}]))
    model_dir = os.path.join(config.CIVITAI_DIR_COLD,
                             "99-fallback-dir-model")
    os.makedirs(model_dir, exist_ok=True)
    recorded = os.path.join(model_dir, "weights.bin.part")
    temp = os.path.join(model_dir, "other.bin.part")
    sidecar = temp + ".meta"
    for p in (recorded, temp, sidecar):
        with open(p, "wb") as f:
            f.write(b"x" * 8)

    reconcile.run_startup_reconciliation()

    assert os.path.isfile(recorded), \
        "the recorded completed file named *.part must survive"
    assert not os.path.exists(temp), \
        "an UNRECORDED .part in the same fallback dir is still a " \
        "temp-file leftover and must be swept"
    assert not os.path.exists(sidecar), \
        "the unrecorded temp file's resume sidecar must be swept too"


def test_clean_stale_state_tmp_removes_leaked_temp_files():
    """F8: `.state-*.tmp` only survive a SIGKILL between write and rename;
    startup must sweep them from the state dir."""
    d = os.path.dirname(config.STATE_FILE)
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, ".state-deadbeef.tmp")
    with open(tmp, "w") as f:
        f.write("{}")

    reconcile._clean_stale_state_tmp()

    assert not os.path.exists(tmp)
    # the state file itself (if present) is untouched — only .state-*.tmp
    if os.path.exists(config.STATE_FILE):
        assert os.path.isfile(config.STATE_FILE)


# ------------------------------------------------------------ GC of hot blobs
def test_gc_removes_orphaned_blobs_and_keeps_referenced():
    """Arch Minor 1 / review High #6: unhot/delete leave shared blobs under
    $HF_HOME_HOT/hub/blobs/. GC keeps every blob still referenced by a
    symlink inside a live hot repo and deletes the rest."""
    hub = os.path.join(config.HF_HOME_HOT, "hub")
    snap = os.path.join(hub, "models--org--x", "snapshots", "s1")
    os.makedirs(snap)
    blobs_root = os.path.join(hub, "blobs")
    referenced = os.path.join(blobs_root, "ab", "cdef")
    orphan = os.path.join(blobs_root, "ff", "ee")
    os.makedirs(os.path.dirname(referenced))
    os.makedirs(os.path.dirname(orphan))
    with open(referenced, "wb") as f:
        f.write(b"ref-blob")
    with open(orphan, "wb") as f:
        f.write(b"orphan-blob")
    os.symlink(referenced, os.path.join(snap, "model.bin"))

    reconcile._gc_orphaned_hot_blobs()

    assert os.path.exists(referenced), \
        "a blob still referenced by a hot repo symlink must survive"
    assert not os.path.exists(orphan), "an unreferenced blob must be GC'd"


def test_gc_skips_symlinks_inside_blobs_dir():
    """Conservative by design: files only inside hub/blobs/ — a symlink
    there (even pointing outside, e.g. at /etc/hostname) is never
    unlinked."""
    blobs = os.path.join(config.HF_HOME_HOT, "hub", "blobs")
    orphan = os.path.join(blobs, "ff", "ee")
    os.makedirs(os.path.dirname(orphan))
    with open(orphan, "wb") as f:
        f.write(b"orphan-blob")
    os.symlink("/etc/hostname", os.path.join(blobs, "evil-link"))

    reconcile._gc_orphaned_hot_blobs()

    assert not os.path.exists(orphan), "regular orphan files are GC'd"
    assert os.path.islink(os.path.join(blobs, "evil-link")), \
        "symlinks inside the blobs dir must never be unlinked"


def test_gc_noop_when_blobs_dir_missing():
    """No hot cache at all -> GC is a silent no-op (no exception, nothing
    created)."""
    blobs = os.path.join(config.HF_HOME_HOT, "hub", "blobs")
    assert not os.path.exists(blobs)

    reconcile._gc_orphaned_hot_blobs()   # must not raise

    assert not os.path.exists(blobs), "GC must not create the blobs dir"
