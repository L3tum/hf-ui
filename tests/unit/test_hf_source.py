"""P0-4: HuggingFaceSource, offline (snapshot_download/HfApi faked).

The HF source previously had no direct tests at all — every path
(resolve / start_download / make_hot / unhot / start_delete /
record_size) was only exercised indirectly.
"""
import os
import types

import pytest

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import HuggingFaceSource, repo_dir_name


# --------------------------------------------------------------------- resolve
def test_resolve_accepts_owner_name():
    src = HuggingFaceSource()
    out = src.resolve("stability/sd-v1-5", local_dir=None, include=None)
    assert out["repo_id"] == "stability/sd-v1-5"
    assert out["name"] == "stability/sd-v1-5"


def test_resolve_rejects_bad_shapes():
    src = HuggingFaceSource()
    for bad in ("no-slash", "a/b/c", "", "a/b/c/d"):
        with pytest.raises(ValueError):
            src.resolve(bad)


def test_resolve_passthrough():
    """Pin resolve()'s actual contract (finding: record['repo_id']
    passthrough was untested): resolve() only takes `name` — a valid
    'org/repo' name round-trips into
    {'repo_id': 'org/repo', 'name': 'org/repo'} unchanged."""
    src = HuggingFaceSource()
    out = src.resolve("org/repo")
    assert out == {"repo_id": "org/repo", "name": "org/repo"}


def test_resolve_local_dir_is_ignored_by_source():
    """HF resolve returns hub coordinates only; `local_dir` is handled at
    the server layer (the source passes it straight to snapshot_download)."""
    src = HuggingFaceSource()
    out = src.resolve("x/y", local_dir="/some/dir")
    assert out == {"repo_id": "x/y", "name": "x/y"}


# --------------------------------------------------------------- start_download
def test_hf_start_download_sets_done_remote_sha(monkeypatch):
    """Happy path: snapshot_download (HF_HOME points at the cold cache
    process-wide), sha from repo_info, terminal status settled on the
    record. Without an explicit local_dir the source passes None — the
    cold home does the placement."""
    import huggingface_hub

    src = HuggingFaceSource()
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        return "/tmp/fake-snap"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    info = types.SimpleNamespace(sha="abc123def456",
                                 created_at="2024-01-01T00:00:00Z",
                                 last_modified="2024-02-01T00:00:00Z")

    class _FakeApi:
        def repo_info(self, repo_id, **kw):
            return info

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: _FakeApi())

    st = state_mod.store()
    rec = state_mod.new_record(id="org--repo", source="huggingface",
                               name="org/repo", repo_id="org/repo")
    st.upsert(rec)
    record = st.get("org--repo")

    src.start_download(record)

    assert calls["repo_id"] == "org/repo"
    assert calls["local_dir"] is None
    assert calls["allow_patterns"] is None
    assert record["status"] == "done"
    assert record["remote_sha"] == "abc123def456"
    assert record["publish_date"] == "2024-01-01T00:00:00Z"
    assert record["message"] == ""


def test_hf_start_download_with_valid_local_dir(monkeypatch):
    """L-3 happy path: a local_dir inside MODEL_ROOT passes the
    download-time re-validation and is handed to snapshot_download."""
    import huggingface_hub

    local_dir = os.path.join(config.MODEL_ROOT, "subdir")
    os.makedirs(local_dir, exist_ok=True)

    src = HuggingFaceSource()
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        return "/tmp/fake-snap"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    info = types.SimpleNamespace(sha="abc123def456",
                                 created_at="2024-01-01T00:00:00Z",
                                 last_modified="2024-02-01T00:00:00Z")

    class _FakeApi:
        def repo_info(self, repo_id, **kw):
            return info

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: _FakeApi())

    record = state_mod.new_record(id="org--loc", source="huggingface",
                                  name="org/loc", repo_id="org/loc",
                                  local_dir=local_dir)

    src.start_download(record)

    assert calls["local_dir"] == local_dir
    assert record["status"] == "done"


def test_hf_start_download_refuses_outside_local_dir(monkeypatch):
    """L-3: a record written/imported with a poisoned local_dir is
    refused at download time, before snapshot_download is used."""
    import huggingface_hub

    def fake_snapshot_download(**kwargs):
        pytest.fail("snapshot_download must not be reached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    src = HuggingFaceSource()
    record = state_mod.new_record(id="org--evil2", source="huggingface",
                                  name="org/evil2", repo_id="org/evil2",
                                  local_dir="/tmp/evil-outside")

    with pytest.raises(RuntimeError, match="not inside"):
        src.start_download(record)


def test_hf_start_download_error_propagates_to_job_wrapper(monkeypatch):
    """Contract: the HF source does NOT swallow snapshot failures — the
    ValueError propagates to _job_download's except branch, which owns
    status='error' (pinned in tests/test_job_success.py)."""
    import huggingface_hub

    def fake_snapshot_download(**kwargs):
        raise ValueError("401 Client Error: access denied to org/secret")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    src = HuggingFaceSource()
    record = state_mod.new_record(id="org--secret", source="huggingface",
                                  name="org/secret", repo_id="org/secret")

    with pytest.raises(ValueError, match="access denied"):
        src.start_download(record)


# --------------------------------------------------------------------- make_hot
def _make_cold_snapshot(repo_id: str, filename: str = "weights.safetensors"):
    snap = os.path.join(config.HF_HOME_COLD, "hub", repo_dir_name(repo_id),
                        "snapshots", "abc123def456")
    os.makedirs(snap, exist_ok=True)
    p = os.path.join(snap, filename)
    with open(p, "wb") as f:
        f.write(b"weights")
    return p


def test_hf_make_hot_copies_files_and_sets_hot(monkeypatch):
    import huggingface_hub

    _make_cold_snapshot("org/repo")
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: "/tmp/fake-hot")

    src = HuggingFaceSource()
    record = state_mod.new_record(id="org--repo", source="huggingface",
                                  name="org/repo", repo_id="org/repo")

    src.make_hot(record)

    hot = os.path.join(config.HF_HOME_HOT, "hub",
                       repo_dir_name("org/repo"), "snapshots",
                       "abc123def456", "weights.safetensors")
    assert os.path.isfile(hot), "make-hot must copy snapshot files to hot"
    assert record["hot"] is True
    assert record["status"] == "done"


def test_hf_unhot_removes_hot_dir_and_resets_hot_size_bytes():
    """Arch Minor 9 regression: unhot must zero hot_size_bytes like the
    Civitai source does, or _enrich() keeps re-walking a removed dir."""
    hot_repo = os.path.join(config.HF_HOME_HOT, "hub", repo_dir_name("org/rep2"))
    os.makedirs(os.path.join(hot_repo, "snapshots", "s"), exist_ok=True)
    with open(os.path.join(hot_repo, "snapshots", "s", "w.bin"), "wb") as f:
        f.write(b"x" * 8)

    src = HuggingFaceSource()
    record = state_mod.new_record(id="org--rep2", source="huggingface",
                                  name="org/rep2", repo_id="org/rep2")
    record["hot"] = True
    record["hot_size_bytes"] = 12345

    src.unhot(record)

    assert not os.path.isdir(hot_repo)
    assert record["hot"] is False
    assert record["hot_size_bytes"] == 0, "Arch Minor 9: hot_size_bytes reset"


# ------------------------------------------------------------------- start_delete
def test_hf_start_delete_missing_dir_is_noop():
    """Deleting a record whose dirs are already gone must not raise;
    status bookkeeping belongs to the server's _job_delete wrapper."""
    src = HuggingFaceSource()
    record = state_mod.new_record(
        id="org--gone", source="huggingface", name="org/gone",
        repo_id="org/gone", local_dir=os.path.join(config.MODEL_ROOT, "nope"))
    record["hot"] = True
    src.start_delete(record)   # must not raise
    assert record["hot"] is False


# -------------------------------------------------------------------- record_size
def test_hf_repo_size_missing_snapshot_dir_is_zero():
    """Perf M-1 precondition: an un-downloaded repo must measure 0 (and be
    persistable), not re-walk on every poll via a None size."""
    from hf_ui import stats

    assert stats.hf_repo_size(config.HF_HOME_COLD, "org/never-downloaded",
                              None) == 0


# ---------------------------------------------------------------- update check
# Arch Major 1 / Tests M5: the HF-side update check now lives on the
# source (HuggingFaceSource.check_for_updates); the lazy _HF_API holder
# moved from stats.py to sources/huggingface.py.

def _pin_hf_api(monkeypatch, sha, last_modified=None):
    """Point the module-level lazy HfApi holder at a fake instance (the
    check imports _hf_api() at call time — no network, no HfApi import).
    """
    import hf_ui.sources.huggingface as hf_src

    api = types.SimpleNamespace(
        repo_info=lambda repo_id, **kw: types.SimpleNamespace(
            sha=sha, created_at=None, last_modified=last_modified))
    monkeypatch.setattr(hf_src, "_HF_API", api)


def test_check_for_updates_flags_new_remote_sha(monkeypatch):
    """Arch Major 1 / Tests M5: remote head sha != recorded baseline ->
    update_available=True, and the throttle stamp is present."""
    _pin_hf_api(monkeypatch, "f" * 40)
    rec = state_mod.new_record(
        id="org--new", source="huggingface", name="org/new",
        repo_id="org/new", remote_sha="0" * 40)
    HuggingFaceSource().check_for_updates(rec)
    assert rec["update_available"] is True
    assert rec["last_update_check"], \
        "a successful check must stamp the throttle"


def test_check_for_updates_same_sha_no_flag(monkeypatch):
    """Arch Major 1 / Tests M5: remote head sha == recorded baseline ->
    update_available=False (up to date), stamped."""
    sha = "a" * 40
    _pin_hf_api(monkeypatch, sha)
    rec = state_mod.new_record(
        id="org--same", source="huggingface", name="org/same",
        repo_id="org/same", remote_sha=sha)
    HuggingFaceSource().check_for_updates(rec)
    assert rec["update_available"] is False
    assert rec["last_update_check"], \
        "a successful check must stamp the throttle"
