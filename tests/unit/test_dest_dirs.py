"""Destination-dir discovery + import (UI request round).

Pins the three pieces that make destination-dir models first-class:

1. discover_destination_dirs — the $MODEL_ROOT scan that finds loose
   model dirs (snapshot_download(local_dir=...) output or hand-moved
   files): candidates, reserved-path pruning, tracked-local_dir
   pruning, subtree claiming, hidden/symlink/depth rules.
2. discovery.import_one's local_dir branch — track a loose dir as an
   HF local_dir record, with the add-route validation idioms, the
   single-owner refusal, and the best-effort remote-sha capture.
3. check_for_updates' baseline adoption — an imported destination-dir
   record has NO sha and NO local refs; its first successful check
   adopts the remote head instead of returning update_available=None
   forever (the Civitai "settles on its first successful update
   check" idiom).
"""
import os

from hf_ui import config, discovery, workflows
from hf_ui import state as state_mod
from hf_ui.records import record_id_for
from hf_ui.sources.base import REMOTE_LOOKUP_SEM
from hf_ui.sources.huggingface import HuggingFaceSource


def _make_dest_dir(name, files=(("weights.safetensors", 16),),
                   under=None):
    d = os.path.join(under or config.MODEL_ROOT, name)
    os.makedirs(d, exist_ok=True)
    for fname, nbytes in files:
        path = os.path.join(d, fname)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"x" * nbytes)
    return d


# ------------------------------------------------------- the MODEL_ROOT scan

def test_scan_finds_model_dir_with_weights():
    d = _make_dest_dir("gguf/my-model")
    assert d in discovery.discover_destination_dirs(set())


def test_scan_ignores_dir_without_model_files():
    os.makedirs(os.path.join(config.MODEL_ROOT, "just-docs"), exist_ok=True)
    with open(os.path.join(config.MODEL_ROOT, "just-docs", "readme.txt"),
              "w") as f:
        f.write("hi")
    assert discovery.discover_destination_dirs(set()) == []


def test_scan_skips_reserved_paths():
    # civitai root + the state dir + the HF caches are owned by the
    # other scans / hf-ui itself — never destination-dir candidates.
    _make_dest_dir(os.path.join("civitai", "42-model"))
    os.makedirs(os.path.join(config.MODEL_ROOT, ".hf-ui"), exist_ok=True)
    found = discovery.discover_destination_dirs(set())
    assert not any("civitai" in p for p in found)
    assert not any(".hf-ui" in p for p in found)


def test_scan_skips_tracked_local_dir_subtree():
    tracked = _make_dest_dir("models/tracked-model")
    _make_dest_dir("models/tracked-model/nested/other")
    found = discovery.discover_destination_dirs({tracked})
    assert not any(p.startswith(tracked) for p in found)


def test_scan_claims_subtree_of_a_candidate():
    _make_dest_dir("big-model", files=(
        ("weights.safetensors", 16), ("sub/other.bin", 8)))
    found = discovery.discover_destination_dirs(set())
    # The parent is reported once; the nested subdir with its own model
    # file is INSIDE it and must not produce a second row.
    assert len([p for p in found if p.endswith("big-model")]) == 1
    assert not any(p.endswith("other") or "sub" in p for p in found)


def test_scan_skips_hidden_dirs():
    _make_dest_dir(".hidden-model")
    assert discovery.discover_destination_dirs(set()) == []


def test_scan_depth_cap():
    deep = os.path.join(config.MODEL_ROOT, *("l" for _ in range(6)))
    _make_dest_dir("deep", under=deep)
    assert discovery.discover_destination_dirs(set()) == []


def test_scan_prunes_symlink_escape_from_root(tmp_path):
    """The `realpath escape from the root` branch of
    discover_destination_dirs: a symlinked dir under $MODEL_ROOT whose
    target sits OUTSIDE the root is pruned from the scan (same
    paranoia class as is_safe_model_path) — the outside dir's files
    are never reported through the escape."""
    real_model = _make_dest_dir("real-model")
    outside = tmp_path / "outside-model"
    outside.mkdir()
    with open(outside / "model.gguf", "wb") as f:
        f.write(b"x" * 8)
    link = os.path.join(config.MODEL_ROOT, "escape-link")
    os.symlink(str(outside), link)
    try:
        found = discovery.discover_destination_dirs(set())
    finally:
        # MODEL_ROOT is shared process-global in this suite — drop our
        # symlink so it cannot leak into a sibling test (the autouse
        # _clean_state fixture wipes the root before each test too).
        if os.path.islink(link):
            os.unlink(link)
    assert real_model in found
    assert link not in found
    # The outside dir (and its files) must not be reachable through the
    # pruned symlink — nothing from it may appear in the scan result.
    assert not any(str(outside) in p for p in found)


def test_discover_untracked_emits_dest_rows():
    d = _make_dest_dir("gguf/row-model")
    discovery.invalidate_discover_listing()
    rows = discovery.discover_untracked(set(), set(), frozenset(),
                                        frozenset({"/nope"}))
    dest_rows = [r for r in rows if r.get("dest_dir")]
    assert any(r["dest_dir"] == d for r in dest_rows)
    row = next(r for r in dest_rows if r["dest_dir"] == d)
    assert row["source"] == "huggingface"
    # Not recoverable from loose files — the UI asks for org/repo.
    assert row["repo_id"] is None
    assert row["size_bytes"] == 16
    # Tracked local_dirs never resurface. The dest-scan cache is keyed
    # WITHOUT the tracked set (it is invalidated on import/delete, not
    # per call) — drop it to observe the fresh scan.
    discovery.invalidate_discover_listing()
    rows2 = discovery.discover_untracked(set(), set(), frozenset(),
                                         frozenset({d}))
    assert not any(r.get("dest_dir") == d for r in rows2)


def test_tracked_sets_includes_local_dirs():
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--ld", source="huggingface", name="org/ld",
        repo_id="org/ld", status="done",
        local_dir=os.path.join(config.MODEL_ROOT, "x")))
    sets = discovery.tracked_sets(st.models(strip_files=True))
    assert sets["local_dirs"] == {os.path.join(config.MODEL_ROOT, "x")}


def test_dest_scan_cache_invalidation():
    discovery.invalidate_discover_listing()
    assert discovery.discover_destination_dirs_cached(set()) == []
    _make_dest_dir("cached-model")
    # Still cached: the answer is frozen until invalidation.
    assert discovery.discover_destination_dirs_cached(set()) == []
    discovery.invalidate_discover_listing()
    assert discovery.discover_destination_dirs_cached(set()) != []


# ------------------------------------------------- import_one local_dir branch

def test_import_one_local_dir_success(monkeypatch):
    d = _make_dest_dir("gguf/imp-dest")
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: "cd" * 20)
    st = state_mod.store()
    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="Org/Imp-Dest",
                                        local_dir=d)
    assert refusal is None
    assert rec["id"] == record_id_for("huggingface", repo_id="org/imp-dest")
    assert rec["local_dir"] == d
    assert rec["status"] == "done"
    assert rec["message"] == "imported (pre-existing model)"
    assert rec["remote_sha"] == "cd" * 20, \
        "the best-effort sha capture must stamp the update baseline"
    assert rec["size_bytes"] == 16
    assert st.get(rec["id"])["local_dir"] == d


def test_import_one_local_dir_relative_resolves_under_model_root(monkeypatch):
    _make_dest_dir("gguf/rel-dest")
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: None)
    rec, refusal = discovery.import_one(
        state_mod.store(), "huggingface", repo_id="org/rel-dest",
        local_dir="gguf/rel-dest")
    assert refusal is None
    assert rec["local_dir"] == os.path.join(config.MODEL_ROOT,
                                            "gguf", "rel-dest")


def test_import_one_local_dir_refusals():
    st = state_mod.store()
    # local_dir=None is NOT a refusal — it means the cache-mode import
    # path (which refuses because no cache repo exists here).
    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/none", local_dir=None)
    assert rec is None and refusal.status_code == 400
    assert "not found in the local HF cache" in refusal.reason
    # unsafe containment
    rec, refusal = discovery.import_one(st, "huggingface", repo_id="org/esc",
                                        local_dir="/etc")
    assert rec is None and refusal.status_code == 400
    assert "must resolve to a path under" in refusal.reason
    # reserved infrastructure path
    rec, refusal = discovery.import_one(st, "huggingface", repo_id="org/res",
                                        local_dir=config.CIVITAI_DIR_COLD)
    assert rec is None and refusal.status_code == 400
    assert "state/civitai/cache sub-paths" in refusal.reason
    # missing dir
    rec, refusal = discovery.import_one(
        st, "huggingface", repo_id="org/gone",
        local_dir=os.path.join(config.MODEL_ROOT, "nope"))
    assert rec is None and refusal.status_code == 400
    assert "not found" in refusal.reason
    # empty dir
    empty = os.path.join(config.MODEL_ROOT, "empty-dest")
    os.makedirs(empty, exist_ok=True)
    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/empty", local_dir=empty)
    assert rec is None and refusal.status_code == 400
    assert "empty" in refusal.reason


def test_import_one_local_dir_already_tracked_409(monkeypatch):
    d = _make_dest_dir("gguf/twin")
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: None)
    st = state_mod.store()
    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/twin", local_dir=d)
    assert refusal is None
    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/twin", local_dir=d)
    assert rec is None and refusal.status_code == 409
    assert "already tracked" in refusal.reason


def test_import_one_local_dir_second_owner_409(monkeypatch):
    """Single ownership: a SECOND record claiming the same dir is a 409 —
    two records sharing a local_dir would make either one's delete/update
    destroy the other's files. F-1 (themed review, round 4): the scan is
    now containment-aware (find_local_dir_overlap — equality / under /
    containing; the containment directions are pinned by
    test_import_one_local_dir_nested_under_existing_409) and the refusal
    renders
    'destination dir overlaps the local_dir of record {owner}' (was
    'destination dir already tracked by {owner}' when the scan was
    equality-only)."""
    d = _make_dest_dir("gguf/shared")
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: None)
    st = state_mod.store()
    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/first", local_dir=d)
    assert refusal is None
    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/second", local_dir=d)
    assert rec is None and refusal.status_code == 409
    # F-1 (themed review, round 4): containment-aware scan wording.
    assert "destination dir overlaps the local_dir of record org--first" \
        in refusal.reason


def test_import_one_local_dir_nested_under_existing_409(monkeypatch):
    """F-1 (themed review, round 4): the import route's scan is
    containment-aware (find_local_dir_overlap) — a destination dir
    NESTED UNDER an existing record's local_dir is a 409 (the
    pre-round-4 equality-only scan missed it: the nested record's
    delete would rmtree files the outer record still claims)."""
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: None)
    st = state_mod.store()

    outer = _make_dest_dir("gguf/imp-outer")
    inner = os.path.join(outer, "nested")
    os.makedirs(inner, exist_ok=True)
    with open(os.path.join(inner, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)

    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/imp-outer",
                                        local_dir=outer)
    assert rec is not None and refusal is None

    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/imp-nested",
                                        local_dir=inner)
    assert rec is None and refusal.status_code == 409
    assert "destination dir overlaps the local_dir of record " \
        "org--imp-outer" in refusal.reason


def test_import_one_local_dir_overlaps_hot_artifact_409(monkeypatch):
    """H2 (themed review, round 5): the import route's entry scan was
    local_dir->local_dir ONLY (find_local_dir_overlap) — a candidate
    claiming ANOTHER record's DERIVED hot artifact ($HOT_MODEL_ROOT/
    <relpath>) passed entry and merged into the incumbent's serving
    dir at download time. The reverse-direction arm
    (find_artifact_overlap) now refuses the import with
    'destination dir overlaps the hot artifact of record {owner}'.
    (API-level twin: tests/api/test_dest_dir_api.py::
    test_import_route_overlaps_other_record_hot_artifact_409.)"""
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: None)
    st = state_mod.store()

    # Incumbent: local_dir under $MODEL_ROOT -> derived artifact
    # $HOT_MODEL_ROOT/bar.
    b_ld = os.path.join(config.MODEL_ROOT, "bar")
    os.makedirs(b_ld, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--barowner", source="huggingface", name="org/barowner",
        repo_id="org/barowner", status="done", local_dir=b_ld))

    # Candidate claims the incumbent's DERIVED artifact path (exists
    # and is non-empty — the import's existence + non-empty gates
    # pass; only the H2 scan can refuse it).
    a_ld = _make_dest_dir("bar", under=config.HOT_MODEL_ROOT)

    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/barclaim",
                                        local_dir=a_ld)
    assert rec is None and refusal.status_code == 409
    assert "destination dir overlaps the hot artifact of record " \
        "org--barowner" in refusal.reason


def test_import_one_local_dir_unowned_hot_root_dir_succeeds(monkeypatch):
    """H2 control (themed review, round 5): claiming a $HOT_MODEL_ROOT
    dir that NO record's derived artifact territory covers must
    still SUCCEED — the new reverse-direction scan must not
    over-refuse the whole hot root (only another record's DERIVED
    artifact paths are protected)."""
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: None)
    st = state_mod.store()

    # Incumbent: local_dir under $MODEL_ROOT -> its artifact territory
    # is $HOT_MODEL_ROOT/bar ONLY.
    b_ld = os.path.join(config.MODEL_ROOT, "bar")
    os.makedirs(b_ld, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--bazowner", source="huggingface", name="org/bazowner",
        repo_id="org/bazowner", status="done", local_dir=b_ld))

    # Candidate claims $HOT_MODEL_ROOT/baz — nobody's artifact.
    a_ld = _make_dest_dir("baz", under=config.HOT_MODEL_ROOT)

    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/bazclaim",
                                        local_dir=a_ld)
    assert refusal is None, refusal.reason if refusal else ""
    assert rec is not None
    assert rec["local_dir"] == a_ld


def test_import_one_local_dir_budget_exhausted_429(monkeypatch):
    d = _make_dest_dir("gguf/busy-dest")
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: "ab" * 20)
    held = 0
    while REMOTE_LOOKUP_SEM.acquire(blocking=False):
        held += 1
    try:
        st = state_mod.store()
        rec, refusal = discovery.import_one(st, "huggingface",
                                            repo_id="org/busy-dest",
                                            local_dir=d)
        assert rec is None
        assert refusal.status_code == 429
        assert st.get(record_id_for("huggingface",
                                    repo_id="org/busy-dest")) is None, \
            "a budget-exhausted answer must have no side effects"
    finally:
        for _ in range(held):
            REMOTE_LOOKUP_SEM.release()


def test_import_one_local_dir_remote_fetch_failure_keeps_record(monkeypatch):
    """F4 idiom: a failed sha capture must not fail the import — the
    record settles (unresolved) and its first update check adopts a
    baseline."""
    d = _make_dest_dir("gguf/offline-dest")
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: None)
    rec, refusal = discovery.import_one(state_mod.store(), "huggingface",
                                        repo_id="org/offline-dest",
                                        local_dir=d)
    assert refusal is None
    assert rec["remote_sha"] is None
    assert rec["status"] == "done"


# --------------------------------------------------- baseline adoption

def test_check_for_updates_adopts_baseline_when_none(monkeypatch):
    """An imported destination-dir record starts with NO remote_sha and
    NO local refs — its first successful check must adopt the remote
    head as the baseline (update_available=False, sha stamped) instead
    of returning None forever."""
    import types

    import hf_ui.sources.huggingface as hf_src
    sha = "ef" * 20
    api = types.SimpleNamespace(
        repo_info=lambda repo_id, **kw: types.SimpleNamespace(
            sha=sha, created_at=None, last_modified=None))
    monkeypatch.setattr(hf_src, "_HF_API", api)
    rec = state_mod.new_record(
        id="org--adopt", source="huggingface", name="org/adopt",
        repo_id="org/adopt", status="done", local_dir="/nope")
    assert rec["remote_sha"] is None
    HuggingFaceSource().check_for_updates(rec)
    assert rec["update_available"] is False
    assert rec["remote_sha"] == sha, "the remote head must be adopted"
    assert rec["last_update_check"], "the throttle must be stamped"


def test_check_for_updates_still_flags_new_version_with_baseline(monkeypatch):
    """The adoption branch must not disturb the normal comparison."""
    import types

    import hf_ui.sources.huggingface as hf_src
    api = types.SimpleNamespace(
        repo_info=lambda repo_id, **kw: types.SimpleNamespace(
            sha="ff" * 20, created_at=None, last_modified=None))
    monkeypatch.setattr(hf_src, "_HF_API", api)
    rec = state_mod.new_record(
        id="org--norm", source="huggingface", name="org/norm",
        repo_id="org/norm", status="done", remote_sha="0" * 40)
    HuggingFaceSource().check_for_updates(rec)
    assert rec["update_available"] is True


# ------------------------------------------------- import-all skip

def test_import_all_skips_dest_rows_without_repo_id(monkeypatch, caplog,
                                                     temp_store):
    """Destination-dir rows cannot be bulk-imported (no repo id on
    disk): the job counts them skipped and never calls the core."""
    def fake_discover(repo_ids, civitai_dirs, ids, local_dirs):
        return [{"source": "huggingface", "dest_dir": "/x/y",
                 "repo_id": None, "size_bytes": 1, "hot": False}]

    def boom(*a, **kw):
        raise AssertionError("import_one must not be called for a "
                             "destination-dir row")

    monkeypatch.setattr(discovery, "discover_untracked", fake_discover)
    monkeypatch.setattr(discovery, "import_one", boom)
    with caplog.at_level("INFO", logger="hf_ui.workflows"):
        workflows.job_import_all()
    assert any("needs a repo id" in m for m in caplog.messages)


# --------------------------------------------- H2 pins (themed review,
# Tests Major-2): scan branches the old "Accepted untested branches"
# table never adjudicated.

def test_scan_returns_empty_when_model_root_absent(monkeypatch, tmp_path):
    """discover_destination_dirs' MODEL_ROOT-absent early return —
    the first-run case (nothing downloaded yet). The suite's conftest
    always materializes $MODEL_ROOT, so the branch never fires
    naturally; it is pointed at a nonexistent root directly."""
    monkeypatch.setattr(config, "MODEL_ROOT", str(tmp_path / "absent-root"))
    assert discovery.discover_destination_dirs(set()) == []


def test_scan_reports_model_once_despite_symlink_alias(tmp_path):
    """A symlink INSIDE $MODEL_ROOT pointing at an already-reported
    model dir must not report the model a second time under the alias
    (the `claimed` prune in discover_destination_dirs — the
    defense-in-depth twin of the post-report descent block
    `dirnames[:] = []`)."""
    real_model = _make_dest_dir("alias-target-model")
    link = os.path.join(config.MODEL_ROOT, "alias-link")
    os.symlink(real_model, link)
    try:
        found = discovery.discover_destination_dirs(set())
    finally:
        if os.path.islink(link):
            os.unlink(link)
    assert real_model in found
    assert link not in found
    assert sum(1 for p in found if os.path.realpath(p)
               == os.path.realpath(real_model)) == 1


def test_discover_destination_dirs_poisoned_tracked_values_no_crash():
    """H4-c (themed review, round 5): a tracked set carrying a
    NUL-byte STRING or a NON-STRING value (a hand-edited store view
    upserted past the load-heal) must not crash the scan —
    os.path.realpath would ValueError on the NUL string and
    TypeError on the int. The poison values are excluded from the
    prune set (the function's documented poison-class convention),
    so a dir a clean value would have pruned is still reported.
    (The existing API pin, test_models_list_200_after_null_byte_
    local_dir_load_heal, covers the HEALED path only — this pins the
    unhealed direct-upsert path.)"""
    d = _make_dest_dir("poison-prune-model")
    # Control: the clean value prunes the dir from the report.
    assert discovery.discover_destination_dirs({d}) == []
    # Poisoned values (NUL string + non-string int) are excluded from
    # the prune set — the scan completes WITHOUT raising
    # ValueError/TypeError and reports the dir.
    assert discovery.discover_destination_dirs({"a\x00b", 123}) == [d]
