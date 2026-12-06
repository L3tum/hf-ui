"""Round-10 themed-review pins (unit level).

- R10-H1: case-variant on-disk HF repo dirs (original-case download on
  a case-sensitive FS) must resolve on the write/delete paths —
  make_hot / start_delete / unhot / start_download used to derive
  ONLY the lowercased canonical dir.
- R10-H2: a remote Civitai file legitimately named `*.part` must not
  be pruned by _prune_stale_files() immediately after its own
  download.

Fully offline: huggingface_hub's network functions are faked (same
style as tests/unit/test_hf_source.py).
"""
import os
import shutil

import pytest

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.sources.civitai import _prune_stale_files
from hf_ui.sources.huggingface import HuggingFaceSource, hf_repo_dir_on_disk, hf_repo_dirs_on_disk

_SHA = "b" * 40  # a valid 40-char lowercase hex git sha


def _fs_case_sensitive(root: str) -> bool:
    """True if 'Foo' and 'foo' can coexist under `root` (the FS is
    case-sensitive there). APFS/NTFS are case-insensitive by default,
    and there the R10-H1 pins below cannot seed their case-variant
    dirs at all."""
    upper = os.path.join(root, "hf-ui-case-probe-Foo")
    lower = os.path.join(root, "hf-ui-case-probe-foo")
    try:
        os.mkdir(upper)
        try:
            os.mkdir(lower)
        except FileExistsError:
            return False
        return True
    finally:
        for p in (upper, lower):
            shutil.rmtree(p, ignore_errors=True)


def _skip_if_case_insensitive(tmp_path):
    """H-3 (Tests M-2, round-12 pass re-review): on a case-insensitive
    root (APFS/NTFS — the default on macOS/Windows dev machines) the
    seeded 'models--Org--CaseRepo' name COLLIDES with the lowercased
    canonical name, so the R10-H1 pins below would pass (or error out
    at the second makedirs) without exercising the case-variant
    resolution path they guard. CI (ubuntu-latest, ext4) is
    case-sensitive, so the pins stay enforced there."""
    if not _fs_case_sensitive(str(tmp_path)):
        pytest.skip("R10-H1 pins need a case-sensitive filesystem root "
                    "(this FS is case-insensitive)")


def _seed_repo_dir(home: str, dir_name: str) -> str:
    """<home>/hub/<dir_name> with refs/main + snapshots/<_SHA>/weights.bin."""
    repo_dir = os.path.join(home, "hub", dir_name)
    os.makedirs(os.path.join(repo_dir, "refs"))
    os.makedirs(os.path.join(repo_dir, "snapshots", _SHA))
    with open(os.path.join(repo_dir, "refs", "main"), "w") as f:
        f.write(_SHA + "\n")
    with open(os.path.join(repo_dir, "snapshots", _SHA, "weights.bin"),
              "wb") as f:
        f.write(b"weights-bytes")
    return repo_dir


def _pin_hf_api(monkeypatch):
    """Point the module-level lazy HfApi holder at an offline fake (same
    approach as tests/unit/test_hf_source.py::_pin_hf_api)."""
    import types

    import hf_ui.sources.huggingface as hf_src

    api = types.SimpleNamespace(
        repo_info=lambda repo_id, **kw: types.SimpleNamespace(
            sha="c" * 40, created_at=None, last_modified=None))
    monkeypatch.setattr(hf_src, "_HF_API", api)


def _case_variant_entries(home: str) -> list[str]:
    """Hub entries that are case variants of models--org--caserepo."""
    hub = os.path.join(home, "hub")
    if not os.path.isdir(hub):
        return []
    return [e for e in os.listdir(hub)
            if e.lower() == "models--org--caserepo"]


# -------------------------------------------------------------------- R10-H1
def test_make_hot_resolves_case_variant_cold_dir(monkeypatch, tmp_path):
    """R10-H1: a case-variant cold dir (original-case download on a
    case-sensitive FS) used to make make_hot fail permanently with
    'cold cache dir missing: .../models--org--repo' — it must resolve
    the on-disk dir and copy it into the LOWERCASED canonical hot dir.
    The trailing networked validation (snapshot_download against the
    hot cache) fails offline and is tolerated by the existing
    try/except (warning -> settles done on the local copy)."""
    _skip_if_case_insensitive(tmp_path)
    cold_home = str(tmp_path / "cold")
    hot_home = str(tmp_path / "hot")
    monkeypatch.setattr(config, "HF_HOME_COLD", cold_home)
    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    _seed_repo_dir(cold_home, "models--Org--CaseRepo")

    import huggingface_hub

    def fake_snapshot_download(**kw):
        raise RuntimeError("offline")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    rec = state_mod.new_record(id="org--caserepo", source="huggingface",
                               name="org/caserepo", repo_id="org/caserepo",
                               status="done")
    HuggingFaceSource().make_hot(rec)

    assert rec["hot"] is True
    hot_dir = os.path.join(hot_home, "hub", "models--org--caserepo")
    assert os.path.isdir(hot_dir), \
        "the hot copy must land in the lowercased canonical dir"
    assert os.path.isfile(os.path.join(hot_dir, "snapshots", _SHA,
                                       "weights.bin"))


def test_start_delete_removes_every_case_variant(monkeypatch, tmp_path):
    """R10-H1: start_delete rmtree'd ONLY the lowercased dir ->
    orphaned bytes for case-variant repos (record gone, files intact).
    Every case variant on BOTH sides must go."""
    _skip_if_case_insensitive(tmp_path)
    cold_home = str(tmp_path / "cold")
    hot_home = str(tmp_path / "hot")
    monkeypatch.setattr(config, "HF_HOME_COLD", cold_home)
    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    for home in (cold_home, hot_home):
        _seed_repo_dir(home, "models--Org--CaseRepo")
        _seed_repo_dir(home, "models--org--caserepo")

    rec = state_mod.new_record(id="org--caserepo", source="huggingface",
                               name="org/caserepo", repo_id="org/caserepo")
    HuggingFaceSource().start_delete(rec)

    for home in (cold_home, hot_home):
        assert _case_variant_entries(home) == [], \
            f"no case variant may remain under {home}"
    assert rec["hot"] is False


def test_unhot_removes_case_variant_hot_dir(monkeypatch, tmp_path):
    """R10-H1: unhot rmtree'd ONLY the lowercased hot dir -> a
    case-variant hot dir survived unhot (and would re-appear as
    'discovered' on the next poll)."""
    _skip_if_case_insensitive(tmp_path)
    cold_home = str(tmp_path / "cold")
    hot_home = str(tmp_path / "hot")
    monkeypatch.setattr(config, "HF_HOME_COLD", cold_home)
    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    _seed_repo_dir(hot_home, "models--Org--CaseRepo")

    rec = state_mod.new_record(id="org--caserepo", source="huggingface",
                               name="org/caserepo", repo_id="org/caserepo",
                               hot=True)
    HuggingFaceSource().unhot(rec)

    assert not os.path.isdir(os.path.join(hot_home, "hub",
                                          "models--Org--CaseRepo"))
    assert rec["hot"] is False
    assert rec["hot_size_bytes"] == 0


def test_start_download_reuses_case_variant_dir(monkeypatch, tmp_path):
    """R10-H1: start_download passed the lowercased canonical id to
    snapshot_download, which would create a SECOND
    models--org--caserepo dir beside the existing case-variant dir
    (doubling disk usage on every update). With a case-variant cold
    dir the case-matched id must be passed instead — and the record's
    canonical repo_id must stay lowercase."""
    _skip_if_case_insensitive(tmp_path)
    cold_home = str(tmp_path / "cold")
    hot_home = str(tmp_path / "hot")
    monkeypatch.setattr(config, "HF_HOME_COLD", cold_home)
    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    _seed_repo_dir(cold_home, "models--Org--CaseRepo")

    import huggingface_hub

    calls = {}

    def fake_snapshot_download(**kw):
        calls.update(kw)
        return "/tmp/fake-snap"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)
    _pin_hf_api(monkeypatch)

    rec = state_mod.new_record(id="org--caserepo", source="huggingface",
                               name="org/caserepo", repo_id="org/caserepo",
                               status="done")
    HuggingFaceSource().start_download(rec)

    assert calls["repo_id"] == "Org/CaseRepo", \
        "the case-variant dir's id must be passed to snapshot_download"
    assert rec["repo_id"] == "org/caserepo", \
        "the record's canonical id must stay lowercase"
    assert rec["status"] == "done"


def test_start_download_lowercased_dir_keeps_lowercased_id(monkeypatch,
                                                          tmp_path):
    """R10-H1 control: only the lowercased dir exists (or nothing at
    all) -> snapshot_download still receives the lowercased id
    (behavior identical to today)."""
    cold_home = str(tmp_path / "cold")
    hot_home = str(tmp_path / "hot")
    monkeypatch.setattr(config, "HF_HOME_COLD", cold_home)
    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    _seed_repo_dir(cold_home, "models--org--caserepo")

    import huggingface_hub

    calls = {}

    def fake_snapshot_download(**kw):
        calls.update(kw)
        return "/tmp/fake-snap"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)
    _pin_hf_api(monkeypatch)

    rec = state_mod.new_record(id="org--caserepo", source="huggingface",
                               name="org/caserepo", repo_id="org/caserepo",
                               status="done")
    HuggingFaceSource().start_download(rec)

    assert calls["repo_id"] == "org/caserepo"
    assert rec["status"] == "done"


def test_hf_repo_dir_on_disk_no_match_or_missing_hub(tmp_path):
    """R10-H1: the cheap huggingface branch — a hub dir that exists but
    holds no case variant of models--org--x -> None; a missing hub dir
    entirely -> None (pinned via the public function so it survives an
    internal restructuring of hf_repo_dir_on_disk)."""
    home = str(tmp_path / "home")
    os.makedirs(os.path.join(home, "hub", "models--other--repo"))
    assert hf_repo_dir_on_disk(home, "org/x") is None
    assert hf_repo_dir_on_disk(str(tmp_path / "nowhere"), "org/x") is None


def test_hf_repo_dirs_on_disk_all_variants_sorted(tmp_path):
    """R10-H1: the new public helper returns EVERY case variant,
    sorted (deterministic); [] for a missing hub dir."""
    _skip_if_case_insensitive(tmp_path)
    home = str(tmp_path / "home")
    hub = os.path.join(home, "hub")
    os.makedirs(os.path.join(hub, "models--Org--CaseRepo"))
    os.makedirs(os.path.join(hub, "models--org--caserepo"))
    assert hf_repo_dirs_on_disk(home, "org/caserepo") == [
        os.path.join(hub, "models--Org--CaseRepo"),
        os.path.join(hub, "models--org--caserepo")]
    assert hf_repo_dirs_on_disk(str(tmp_path / "nowhere"),
                                "org/caserepo") == []


# -------------------------------------------------------------------- R10-H2
def test_prune_keeps_legitimately_named_part_file(tmp_path):
    """R10-H2: a remote file legitimately NAMED weights.bin.part
    (expected_names contains the FULL name) used to have its suffix
    stripped to weights.bin -> fail the expected check -> be unlinked
    immediately after its own successful download (silent byte loss;
    the record settles done with the measured-zero size). The file
    must survive."""
    dest = str(tmp_path / "dest")
    os.makedirs(dest)
    with open(os.path.join(dest, "weights.bin.part"), "wb") as f:
        f.write(b"legit-bytes")
    _prune_stale_files(dest, {"weights.bin.part"})
    assert os.path.isfile(os.path.join(dest, "weights.bin.part"))


def test_prune_still_removes_stale_part_leftover(tmp_path):
    """R10-H2 regression guard: a stale .part leftover whose full name
    AND base are not expected is still pruned (no over-keeping)."""
    dest = str(tmp_path / "dest")
    os.makedirs(dest)
    with open(os.path.join(dest, "old.bin.part"), "wb") as f:
        f.write(b"stale-bytes")
    _prune_stale_files(dest, {"weights.bin"})
    assert not os.path.exists(os.path.join(dest, "old.bin.part"))


def test_prune_keeps_part_of_expected_base(tmp_path):
    """R10-H2: pre-existing keep semantics — a .part whose BASE name is
    expected is kept (the full name need not be in expected_names)."""
    dest = str(tmp_path / "dest")
    os.makedirs(dest)
    with open(os.path.join(dest, "weights.bin.part"), "wb") as f:
        f.write(b"part-bytes")
    _prune_stale_files(dest, {"weights.bin"})
    assert os.path.isfile(os.path.join(dest, "weights.bin.part"))


def test_prune_missing_dest_dir_no_raise():
    """R10-H2: a missing dest dir (listdir OSError) hits the early-
    return branch — no raise."""
    _prune_stale_files("/nonexistent/dest", set())
