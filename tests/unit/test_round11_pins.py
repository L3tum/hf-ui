"""Round-11 review pins (R11-* findings).

- R11-BugsL1: HuggingFaceSource.start_delete with a null repo_id (a
  hand-editable state.json can produce this) used to crash
  (repo_dir_name(None) -> AttributeError) -> the delete job settled
  error -> the DELETE route accepts error-state records -> every retry
  crashed identically: an empirically confirmed stuck-delete loop.
- R11-BugsL2: a remote file legitimately named *.part (which
  _sanitize_filename allows) was unconditionally deleted at every
  restart by reconcile._clean_stale_part_files() and excluded from the
  hot copy by CivitaiSource.make_hot() — mirrors the R10-H2 defect
  class fixed in _prune_stale_files.
- R11-BugsL4: hf_repo_size() returned 0 for a falsy head_commit where
  the documented contract is None = 'unmeasurable'.
- R11-PonytailS1: StateStore._load ran three separate heal passes,
  each with its own fsync'd atomic write — one corrupt file triggered
  up to three redundant writes.
- R11-TestsM1-blob: _fix_shared_blob_links' two early-exit branches
  were untested (target-inside-repo-dir skip; already-exists skip).
- R11-TestsM2: JobRunner queue depth beyond max_workers was unverified
  (no test ever submitted MORE than two distinct-key jobs).
"""
import json
import os
import threading
import time

from hf_ui import config, reconcile, workflows
from hf_ui import state as state_mod
from hf_ui.jobs import JobRunner
from hf_ui.sources.civitai import CivitaiSource
from hf_ui.sources.huggingface import HuggingFaceSource, hf_repo_cache_dir, hf_repo_size

# ---------------------------------------------------------------------------
# R11-BugsL1: start_delete with a null repo_id (stuck-delete loop)
# ---------------------------------------------------------------------------

def test_hf_start_delete_null_repo_id_succeeds_and_unhots():
    """R11-BugsL1: a source='huggingface' record with repo_id=None and
    no local_dir -> start_delete() succeeds WITHOUT raising (pre-fix:
    repo_dir_name(None) -> AttributeError) and still sets
    record['hot']=False unconditionally."""
    src = HuggingFaceSource()
    record = state_mod.new_record(id="org--null-del",
                                  source="huggingface", name="org/null-del",
                                  repo_id=None, local_dir=None)
    record["hot"] = True

    src.start_delete(record)   # must not raise

    assert record["hot"] is False


def test_job_delete_null_repo_id_removes_record_from_store():
    """R11-BugsL1 user-visible outcome: driving the null-repo_id record
    through job_delete (workflows.py) must REMOVE the record from the
    state store — pre-fix it settled status='error' and every API
    retry crashed identically (the record could never be deleted via
    the API)."""
    st = state_mod.store()
    # A record in the exact state the stuck loop left it in: status
    # "error" from the first crashed delete attempt (the DELETE route
    # accepts error-state records for retry).
    st.upsert(state_mod.new_record(id="org--null-del2",
                                   source="huggingface",
                                   name="org/null-del2",
                                   repo_id=None, status="error",
                                   message="delete failed: ..."))

    workflows.job_delete("org--null-del2")

    assert st.get("org--null-del2") is None, \
        "the record must be REMOVED from the state store"
    assert "org--null-del2" not in st.models()


# ---------------------------------------------------------------------------
# R11-BugsL2: a remote file legitimately named *.part
# ---------------------------------------------------------------------------

def test_clean_stale_part_files_skips_recorded_part_files():
    """R11-BugsL2: reconcile._clean_stale_part_files() used to unlink
    EVERY *.part (and its .part.meta sidecar) at startup — including a
    COMPLETED file legitimately named *.part that is recorded in a
    record's files[]. Now: a .part file whose basename is in its own
    civitai dir's recorded set is skipped entirely (file AND sidecar);
    genuine temp files (X.part whose final file would be X) and their
    sidecars are still deleted."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="civitai-m-42", source="civitai.com", name="part-named-model",
        civitai_dir="m-42",
        files=[{"name": "weights.bin.part", "api_name": "weights.bin.part",
                "size_bytes": 10, "sha256": None}]))
    # An HF record (no civitai_dir) in the same store must be ignored by
    # the recorded-set builder (the falsy civ_dir side of the guard).
    st.upsert(state_mod.new_record(
        id="org--hf-no-civdir", source="huggingface",
        name="org/hf-no-civdir", repo_id="org/hf-no-civdir"))

    model_dir = os.path.join(config.CIVITAI_DIR_COLD, "m-42")
    os.makedirs(model_dir, exist_ok=True)
    untracked_dir = os.path.join(config.CIVITAI_DIR_COLD, "m-untracked")
    os.makedirs(untracked_dir, exist_ok=True)
    # weights.bin.part      -> recorded completed file -> SURVIVES
    # stale.part            -> genuine temp file      -> gone
    # stale.part.meta       -> its resume sidecar     -> gone
    # weights.bin.part.part -> temp file of a download of a file NAMED
    #                         weights.bin.part       -> gone
    # weights.bin.part.part.meta -> its sidecar       -> gone
    for name in ("weights.bin.part", "stale.part", "stale.part.meta",
                 "weights.bin.part.part", "weights.bin.part.part.meta"):
        with open(os.path.join(model_dir, name), "wb") as f:
            f.write(b"x" * 8)
    with open(os.path.join(untracked_dir, "foo.part"), "wb") as f:
        f.write(b"x" * 8)

    reconcile._clean_stale_part_files()

    assert os.path.isfile(os.path.join(model_dir, "weights.bin.part")), \
        "a recorded completed file named *.part must SURVIVE the sweep"
    for name in ("stale.part", "stale.part.meta",
                 "weights.bin.part.part", "weights.bin.part.part.meta"):
        assert not os.path.exists(os.path.join(model_dir, name)), \
            f"{name} is a genuine temp file (+sidecar) and must be removed"
    assert not os.path.exists(os.path.join(untracked_dir, "foo.part")), \
        "control: a .part in a dir with no record is still deleted"


def test_civitai_make_hot_copies_recorded_part_named_file():
    """R11-BugsL2: make_hot's usable-filter + copytree ignore used to
    exclude *.part names UNCONDITIONALLY (ignore_patterns('*.part')) —
    now a recorded completed file legitimately named *.part rides into
    the hot copy while unrecorded .part junk does not."""
    cold = os.path.join(config.CIVITAI_DIR_COLD, "42-r11")
    os.makedirs(cold, exist_ok=True)
    with open(os.path.join(cold, "weights.bin.part"), "wb") as f:
        f.write(b"recorded-completed-bytes")
    with open(os.path.join(cold, "junk.part"), "wb") as f:
        f.write(b"junk")
    with open(os.path.join(cold, "junk.part.meta"), "wb") as f:
        f.write(b"junk-meta")

    src = CivitaiSource("https://civitai.com")
    record = state_mod.new_record(id="civitai-42-r11",
                                  source="civitai.com", name="r11",
                                  civitai_dir="42-r11",
                                  files=[{"name": "weights.bin.part",
                                          "api_name": "weights.bin.part",
                                          "size_bytes": 26,
                                          "sha256": None}])
    src.make_hot(record)

    hot = os.path.join(config.CIVITAI_DIR_HOT, "42-r11")
    assert os.path.isfile(os.path.join(hot, "weights.bin.part")), \
        "a recorded completed file named *.part must be in the hot copy"
    assert not os.path.exists(os.path.join(hot, "junk.part"))
    assert not os.path.exists(os.path.join(hot, "junk.part.meta"))
    assert record["hot"] is True
    assert record["status"] == "done"


# ---------------------------------------------------------------------------
# R11-BugsL4: hf_repo_size falsy head -> None (not a fake measured 0)
# ---------------------------------------------------------------------------

def test_hf_repo_size_falsy_head_returns_none(tmp_path):
    """R11-BugsL4: a falsy head_commit is 'unmeasurable' -> None (the
    documented contract of stats.record_size()), not 0.

    Round-13 (H-2): resolved-dir signature."""
    home = str(tmp_path)
    assert hf_repo_size(hf_repo_cache_dir(home, "org/repo"), None) is None


def test_hf_repo_size_empty_snapshot_dir_is_measured_zero(tmp_path):
    """R11-BugsL4 control: a RESOLVABLE head with an existing-but-empty
    snapshot dir is a MEASURED size — 0 as an int (dir_size of an empty
    dir), explicitly not None.

    Round-13 (H-2): resolved-dir signature."""
    home = str(tmp_path)
    sha = "ab" * 20
    snap = os.path.join(home, "hub", "models--org--repo", "snapshots", sha)
    os.makedirs(snap)
    size = hf_repo_size(hf_repo_cache_dir(home, "org/repo"), sha)
    assert size == 0
    assert size is not None


# ---------------------------------------------------------------------------
# R11-PonytailS1: StateStore._load consolidates the three heal passes
# into ONE pass + ONE write
# ---------------------------------------------------------------------------

def test_state_load_heals_all_three_defects_with_single_write(
        tmp_path, monkeypatch):
    """R11-PonytailS1: a state file carrying ALL THREE heal-defect
    classes (one non-dict entry, one record with a malformed status,
    one record missing its 'id' field) must heal to the correct final
    state with EXACTLY ONE _save() write call (pre-fix: up to
    three redundant fsync'd writes). H-1 (round-13): the write unit is
    _save() now (snapshot + seq-guarded commit) instead of
    _save_locked()."""
    path = str(tmp_path / "state.json")
    data = {
        "version": 1,
        "models": {
            "org--not-a-dict": "just a string",      # defect 1
            "org--bad-status": {                     # defect 2
                "id": "org--bad-status",
                "source": "huggingface",
                "status": "downloading-old",
            },
            "org--no-id": {                          # defect 3
                "source": "huggingface",
                "repo_id": "org/no-id",
                "status": "done",
            },
        },
    }
    with open(path, "w") as f:
        json.dump(data, f)

    calls = []
    original_save = state_mod.StateStore._save

    def spy(self):
        calls.append(1)
        original_save(self)

    monkeypatch.setattr(state_mod.StateStore, "_save", spy)
    store = state_mod.StateStore(path)

    assert len(calls) == 1, \
        f"R11-PonytailS1: exactly ONE healed write expected, got {len(calls)}"

    # Final in-memory state (all three healings applied):
    models = store.models()
    assert "org--not-a-dict" not in models, \
        "the non-dict entry must be dropped"
    assert models["org--bad-status"]["status"] == "error"
    assert "downloading-old" in models["org--bad-status"]["error"], \
        "the status heal must explain itself in the error field"
    assert models["org--no-id"]["id"] == "org--no-id", \
        "the missing-id heal must adopt the store key"

    # Final on-disk state (the single write persisted the healed file):
    with open(path) as f:
        on_disk = json.load(f)
    assert "org--not-a-dict" not in on_disk["models"]
    assert on_disk["models"]["org--bad-status"]["status"] == "error"
    assert on_disk["models"]["org--no-id"]["id"] == "org--no-id"


def test_state_load_clean_file_performs_no_write(tmp_path, monkeypatch):
    """R11-PonytailS1 control: a well-formed state file must trigger
    ZERO _save() writes at load ('write only when at least one
    healing occurred' semantics). H-1 (round-13): the write unit is
    _save() now (snapshot + seq-guarded commit) instead of
    _save_locked()."""
    path = str(tmp_path / "state.json")
    data = {"version": 1, "models": {
        "org--clean": {"id": "org--clean", "source": "huggingface",
                       "status": "done"}}}
    with open(path, "w") as f:
        json.dump(data, f)

    calls = []
    original_save = state_mod.StateStore._save

    def spy(self):
        calls.append(1)
        original_save(self)

    monkeypatch.setattr(state_mod.StateStore, "_save", spy)
    state_mod.StateStore(path)

    assert calls == [], \
        "a clean file must not trigger a write at load"


def test_state_load_missing_id_only_heals_with_single_write(tmp_path, monkeypatch):
    """R11-PonytailS1: a file whose ONLY defect is a record missing its
    'id' field exercises the third operand of the consolidated
    `if bad or bad_status or no_id:` condition (the first two lists
    empty) and must still write exactly once."""
    path = str(tmp_path / "state.json")
    data = {"version": 1, "models": {
        "org--noid2": {"source": "huggingface", "status": "done"}}}
    with open(path, "w") as f:
        json.dump(data, f)

    calls = []
    original_save = state_mod.StateStore._save

    def spy(self):
        calls.append(1)
        original_save(self)

    monkeypatch.setattr(state_mod.StateStore, "_save", spy)
    store = state_mod.StateStore(path)

    assert len(calls) == 1
    assert store.models()["org--noid2"]["id"] == "org--noid2"


# ---------------------------------------------------------------------------
# R11-TestsM1-blob: _fix_shared_blob_links early-exit branches
# ---------------------------------------------------------------------------

def test_fix_shared_blob_links_skips_internal_repo_symlink(monkeypatch,
                                                           tmp_path):
    """R11-TestsM1-blob(a): a symlink inside a hot repo whose target
    RESOLVES INSIDE that repo's own dir is skipped (the
    `if abs_target == hot_repo_dir or abs_target.startswith(prefix):
    continue` branch) — no cold-side repair copy is performed. The
    cold-side file at the would-be copy source carries DIFFERENT
    content, so any accidental repair would be observable."""
    tmp = str(tmp_path)
    cold_home, hot_home = os.path.join(tmp, "cold"), os.path.join(tmp, "hot")
    cold_hub, hot_hub = os.path.join(cold_home, "hub"), os.path.join(hot_home, "hub")
    hot_repo = os.path.join(hot_hub, "models--org--r11int")
    snap = os.path.join(hot_repo, "snapshots", "abc")
    os.makedirs(snap)
    internal = os.path.join(snap, "internal.bin")
    with open(internal, "wb") as f:
        f.write(b"HOT-internal")
    link = os.path.join(snap, "link-to-internal.bin")
    os.symlink("internal.bin", link)
    # The REL location the repair WOULD copy from (relpath of the target
    # against the hot hub root, under the cold hub root).
    src = os.path.join(cold_hub, "models--org--r11int", "snapshots", "abc",
                       "internal.bin")
    os.makedirs(os.path.dirname(src))
    with open(src, "wb") as f:
        f.write(b"COLD-would-overwrite")

    monkeypatch.setattr(config, "HF_HOME_COLD", cold_home)
    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    src_obj = HuggingFaceSource()
    src_obj._fix_shared_blob_links(hot_repo)   # must not raise

    with open(internal, "rb") as f:
        assert f.read() == b"HOT-internal", \
            "target-inside-repo-dir symlink must be SKIPPED (no repair)"
    assert os.path.islink(link)


def test_fix_shared_blob_links_skips_existing_destination(monkeypatch,
                                                          tmp_path):
    """R11-TestsM1-blob(b): a symlink resolving OUTSIDE the repo dir
    whose target ALREADY EXISTS at the destination is skipped (the
    `if os.path.exists(abs_target): continue` branch) — no repair copy
    overwrites the existing file. The cold-side source file carries
    DIFFERENT content, so any accidental repair would be observable."""
    tmp = str(tmp_path)
    cold_home, hot_home = os.path.join(tmp, "cold"), os.path.join(tmp, "hot")
    cold_hub, hot_hub = os.path.join(cold_home, "hub"), os.path.join(hot_home, "hub")
    hot_repo = os.path.join(hot_hub, "models--org--r11exists")
    snap = os.path.join(hot_repo, "snapshots", "abc")
    os.makedirs(snap)
    # The destination blob ALREADY EXISTS in the hot hub (e.g. shared
    # across two hot repos): content must survive untouched.
    hot_blobs = os.path.join(hot_hub, "blobs")
    os.makedirs(hot_blobs)
    dest = os.path.join(hot_blobs, "shared.bin")
    with open(dest, "wb") as f:
        f.write(b"HOT-existing")
    cold_blobs = os.path.join(cold_hub, "blobs")
    os.makedirs(cold_blobs)
    with open(os.path.join(cold_blobs, "shared.bin"), "wb") as f:
        f.write(b"COLD-would-overwrite")
    link = os.path.join(snap, "model.safetensors")
    os.symlink(os.path.join("..", "..", "blobs", "shared.bin"), link)

    monkeypatch.setattr(config, "HF_HOME_COLD", cold_home)
    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    src_obj = HuggingFaceSource()
    src_obj._fix_shared_blob_links(hot_repo)   # must not raise

    with open(dest, "rb") as f:
        assert f.read() == b"HOT-existing", \
            "an existing destination must be SKIPPED (already present)"


# ---------------------------------------------------------------------------
# R11-TestsM2: JobRunner queue depth beyond max_workers
# ---------------------------------------------------------------------------

def test_job_runner_queues_beyond_max_workers_without_dropping():
    """R11-TestsM2: submit()'s docstring promises 'every accepted job
    will run once a worker frees up' (unbounded queue), but no test
    ever submitted MORE than two distinct-key jobs concurrently. Four
    distinct-key jobs on a 2-worker runner — jobs 1-2 occupy the
    workers (blocking on a shared gate), jobs 3-4 queue behind them —
    must ALL eventually run, and the runner must still accept + run a
    fifth job afterwards. This pins that queue depth beyond
    max_workers does not drop jobs."""
    r = JobRunner(max_workers=2)
    gate = threading.Event()
    results = []
    results_lock = threading.Lock()

    def make_job(name):
        def job():
            gate.wait(timeout=10)
            with results_lock:
                results.append(name)
        return job

    try:
        for key in ("j1", "j2", "j3", "j4"):
            assert r.submit(key, make_job(key)) is True, \
                f"{key}: a distinct-key submit must be accepted"
        gate.set()
        deadline = time.time() + 10
        with results_lock:
            n = len(results)
        while time.time() < deadline and n < 4:
            time.sleep(0.01)
            with results_lock:
                n = len(results)
        assert sorted(results) == ["j1", "j2", "j3", "j4"], \
            f"all four queued jobs must eventually run, got {results}"

        fifth = threading.Event()
        assert r.submit("j5", fifth.set) is True, \
            "the runner must still accept a fifth job"
        assert fifth.wait(timeout=10), "the fifth job must run"
    finally:
        gate.set()
        r.shutdown(wait=True)
