"""Cheap branch pins for the remaining uncovered branches (themed
review round-10 Tests m-1..m-5).

Findings pinned here:
- Tests m-1: workflows job wrappers on a record gone before job start
- Tests m-2: stats.record_size already-warned branch (68->71) + the
  documented recovery semantics (a success discards the id)
- Tests m-4: util.dir_size excluding a broken symlink (the OSError
  guards of the 5 s poll path)
- Tests m-5: reconcile._gc_orphaned_hot_blobs early return (missing
  blobs dir), a pass removing only unreferenced blobs, and a pass with
  no orphans (the removed==0 branch, 116->exit)
- util.scrub_error falsy path-constant branch (123->117)
- Optional read-only civitai pin: _stream_to on an EMPTY .part with a
  matching .part.meta sidecar (branch 150->152, no Range header)

Fully offline; monkeypatch only — no manual save/restore.
"""
import json
import logging
import os

from hf_ui import config, reconcile, sizes, workflows
from hf_ui import state as state_mod
from hf_ui.util import dir_size, scrub_error
from tests.fakes import FakeStreamResponse


# ------------------------------------------------------------------ Tests m-1
def test_job_wrappers_noop_when_record_gone_before_start(monkeypatch, caplog,
                                                         tmp_path):
    """Tests m-1: with an EMPTY state store, all three job wrappers on
    an unknown id return quietly — no raise, no record created,
    nothing persisted (the record-gone-before-job-start race)."""
    import hf_ui.state as s_mod

    path = os.path.join(str(tmp_path), "s.json")
    # Round-13 (Test M2): monkeypatch.setattr replaces the manual
    # try/finally reset (restoration at teardown survives mid-body
    # assertion failures — Tests P2-1).
    monkeypatch.setattr(s_mod, "_store", state_mod.StateStore(path))
    with caplog.at_level(logging.WARNING, logger="hf_ui.workflows"):
        workflows.job_download("ghost")
        workflows.job_make_hot("ghost")
        workflows.job_delete("ghost")
    assert state_mod.store().models() == {}, \
        "no record may be created or persisted"
    assert not os.path.exists(path), \
        "nothing persisted for a record that never existed"
    warns = [r for r in caplog.records
             if "record gone before job start" in r.getMessage()]
    assert len(warns) == 1, \
        "only job_download logs the gone-record warning"


def test_settle_error_noop_when_record_gone_before_settle(monkeypatch, tmp_path):
    """Tests m-1 class (workflows.py L147): _settle_error() on a record
    REMOVED mid-job is a silent no-op — no exception, no resurrected
    record, nothing persisted (H5: never resurrect stale copies). The
    record-present side of the branch is pinned by
    test_job_download_persists_error_status_on_failure."""
    import hf_ui.state as s_mod

    path = os.path.join(str(tmp_path), "s.json")
    # Round-13 (Test M2): monkeypatch.setattr replaces the manual
    # try/finally reset.
    monkeypatch.setattr(s_mod, "_store", state_mod.StateStore(path))
    workflows._settle_error("no-such-id", "boom", "download")
    assert state_mod.store().models() == {}, \
        "a settled-on-gone record must not be created"
    assert not os.path.exists(path), \
        "nothing may be persisted for a record that no longer exists"


# ------------------------------------------------------------------ Tests m-2
def test_record_size_failure_warns_once_per_episode(monkeypatch, caplog):
    """Tests m-2: branch 68->71 — a second record_size() failure for an
    id already in _size_fail_warned does NOT warn again; the documented
    recovery semantics: a SUCCESS discards the id from
    sizes._size_fail_warned, so a later failure warns again."""

    class _FlakySource:
        def __init__(self):
            self.should_fail = True

        def record_size(self, rec):
            if self.should_fail:
                raise RuntimeError("simulated IO failure")
            return 42

    src = _FlakySource()
    monkeypatch.setattr("hf_ui.sources.SOURCES", {"fake": src})
    rec = state_mod.new_record(id="m2-branch-pin", source="fake",
                               name="m2/branch-pin")
    state_mod.store().upsert(rec)

    with caplog.at_level(logging.WARNING, logger="hf_ui.sizes"):
        assert sizes.record_size(rec) is None    # failure #1 -> warns
        assert sizes.record_size(rec) is None    # failure #2 -> NO re-warn
        assert "m2-branch-pin" in sizes._size_fail_warned
        src.should_fail = False
        assert sizes.record_size(rec) == 42      # success -> id discarded
        assert "m2-branch-pin" not in sizes._size_fail_warned
        src.should_fail = True
        assert sizes.record_size(rec) is None    # failure #3 -> warns again

    warns = [r for r in caplog.records
             if "record_size failed" in r.getMessage()]
    assert len(warns) == 2, \
        "exactly one warning per failure-episode per record id"


# ------------------------------------------------------------------ Tests m-4
def test_dir_size_excludes_broken_symlink(tmp_path):
    """Tests m-4: a BROKEN symlink inside the walked dir (the most
    plausible production trigger on the 5 s poll path) is excluded from
    the total without raising (util.py's is_file/OSError guards)."""
    (tmp_path / "ok.bin").write_bytes(b"12345")
    os.symlink(str(tmp_path / "missing-target"), str(tmp_path / "broken"))
    assert dir_size(str(tmp_path)) == 5


# ------------------------------------------------------------------ Tests m-5
def test_gc_orphaned_hot_blobs_no_blobs_dir_early_return(monkeypatch, caplog,
                                                         tmp_path):
    """Tests m-5: $HF_HOME_HOT/hub/blobs ABSENT ->
    _gc_orphaned_hot_blobs() returns early — no raise, no log."""
    monkeypatch.setattr(config, "HF_HOME_HOT", str(tmp_path))
    with caplog.at_level(logging.INFO, logger="hf_ui.reconcile"):
        reconcile._gc_orphaned_hot_blobs()
    assert "GC: removed" not in caplog.text


def test_gc_orphaned_hot_blobs_removes_only_unreferenced(monkeypatch, caplog,
                                                          tmp_path):
    """Tests m-5: a full pass — a blob referenced by a live hot repo's
    symlink survives; an unreferenced regular file under hub/blobs is
    removed with a single log.info 'GC: removed'. The repo walk also
    sees a regular (non-symlink) file (the line-102 continue) and a
    symlink resolving OUTSIDE hub/blobs (branch 104->99)."""
    hot_home = os.path.join(str(tmp_path), "hot")
    hub = os.path.join(hot_home, "hub")
    blobs_root = os.path.join(hub, "blobs")
    sub = os.path.join(blobs_root, "73")
    os.makedirs(sub)
    referenced = os.path.join(sub, "blobfile")
    with open(referenced, "wb") as f:
        f.write(b"referenced-blob-bytes")
    orphan = os.path.join(blobs_root, "orphan.bin")
    with open(orphan, "wb") as f:
        f.write(b"orphan-bytes")

    snap = os.path.join(hub, "models--x--y", "snapshots", "s")
    os.makedirs(snap)
    os.symlink(referenced, os.path.join(snap, "weights.safetensors"))
    outside = os.path.join(hot_home, "outside.bin")
    with open(outside, "wb") as f:
        f.write(b"outside-bytes")
    os.symlink(outside, os.path.join(snap, "outside-link"))
    with open(os.path.join(snap, "regular.bin"), "wb") as f:
        f.write(b"regular")

    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    with caplog.at_level(logging.INFO, logger="hf_ui.reconcile"):
        reconcile._gc_orphaned_hot_blobs()

    assert os.path.isfile(referenced), "referenced blob must survive"
    assert not os.path.exists(orphan), "unreferenced blob must be removed"
    gc = [r for r in caplog.records if "GC: removed" in r.getMessage()]
    assert len(gc) == 1, "exactly one GC info for this pass"
    assert gc[0].getMessage() == \
        f"GC: removed 1 orphaned blob(s) from {blobs_root}"


def test_gc_orphaned_hot_blobs_no_orphans_is_silent(monkeypatch, caplog,
                                                    tmp_path):
    """Tests m-5 (branch 116->exit): a pass with NO orphans (every blob
    referenced) removes nothing and logs nothing."""
    hot_home = os.path.join(str(tmp_path), "hot")
    hub = os.path.join(hot_home, "hub")
    blobs_root = os.path.join(hub, "blobs")
    os.makedirs(blobs_root)
    blob = os.path.join(blobs_root, "referenced.bin")
    with open(blob, "wb") as f:
        f.write(b"referenced")
    snap = os.path.join(hub, "models--z--w", "snapshots", "s")
    os.makedirs(snap)
    os.symlink(blob, os.path.join(snap, "w.bin"))

    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    with caplog.at_level(logging.INFO, logger="hf_ui.reconcile"):
        reconcile._gc_orphaned_hot_blobs()

    assert os.path.isfile(blob)
    assert "GC: removed" not in caplog.text


# ----------------------------------------------- util.scrub_error branch
def test_scrub_error_skips_falsy_path_constant(monkeypatch):
    """util branch 123->117: a FALSY config path constant (empty string)
    is skipped by the path-replacement loop — msg.replace('', var) would
    insert the $VAR name between every character."""
    monkeypatch.setattr(config, "MODEL_ROOT", "")
    assert scrub_error("no paths here") == "no paths here"


# ------------------------------------------------------------ civitai branch
def test_stream_to_empty_part_with_matching_meta_restarts_without_range(
        monkeypatch, tmp_path):
    """Optional civitai pin (branch 150->152): an EMPTY .part with a
    matching .part.meta sidecar resumes from offset 0 — NO Range header
    is sent (resume_from == 0 skips the Range setup). Read-only: this
    pin exercises civitai.py without editing it."""
    import hf_ui.sources.civitai as civ

    tmp = str(tmp_path)
    dest = os.path.join(tmp, "model.bin")
    part = dest + ".part"
    identity = "civitai:42:7:m.safetensors"
    with open(part, "wb"):
        pass   # zero-byte .part -> resume_from == 0
    with open(part + ".meta", "w") as f:
        json.dump({"identity": identity, "sha256": None}, f)

    seen = {}

    def fake_get(url, **kw):
        seen.update(kw)
        return FakeStreamResponse([b"hello"])

    monkeypatch.setattr(civ.session, "get", fake_get)
    civ._stream_to("https://civitai.com/api/download/models/42", dest,
                   expected_sha256=None, identity=identity)

    assert seen.get("headers") is None, \
        "an empty .part must restart from byte 0 WITHOUT a Range header"
    with open(dest, "rb") as f:
        assert f.read() == b"hello"
    assert not os.path.exists(part + ".meta"), "sidecar removed on success"
