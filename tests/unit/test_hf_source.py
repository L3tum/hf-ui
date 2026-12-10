"""P0-4: HuggingFaceSource, offline (snapshot_download/HfApi faked).

The HF source previously had no direct tests at all — every path
(resolve / start_download / make_hot / unhot / start_delete /
record_size) was only exercised indirectly.
"""
import os
import shutil
import types
import unittest.mock

import pytest

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import (
    HuggingFaceSource,
    hf_head_commit,
    hf_repo_cache_dir,
    hf_repo_size,
    remote_head_commit,
    repo_dir_name,
)


# --------------------------------------------------------------------- resolve
def test_resolve_accepts_owner_name():
    src = HuggingFaceSource()
    out = src.resolve("stability/sd-v1-5")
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


# --------------------------------------------------------------- start_download
def test_hf_start_download_sets_done_remote_sha(monkeypatch):
    """Happy path: snapshot_download (the cold cache root is pinned per
    call via cache_dir= — no process-wide HF_HOME mutation), sha from
    repo_info, terminal status settled on the record. Without an explicit
    local_dir the source passes None — the cold home does the placement."""
    from datetime import datetime, timezone

    import huggingface_hub

    src = HuggingFaceSource()
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        return "/tmp/fake-snap"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    # S2 (round 7): huggingface_hub's repo_info() returns real datetimes
    # — the old string fixture used to ride the now-removed str(v) branch
    # of util.iso_value().
    info = types.SimpleNamespace(sha="abc123def456",
                                 created_at=datetime(2024, 1, 1,
                                                     tzinfo=timezone.utc),
                                 last_modified=datetime(2024, 2, 1,
                                                        tzinfo=timezone.utc))

    class _FakeApi:
        def repo_info(self, repo_id, **kw):
            return info

    # R10-P2: start_download now goes through the process-global _HF_API
    # singleton — reset it so this test's patched HfApi is the one used
    # (a prior test's fake may still be cached).
    import hf_ui.sources.huggingface as hf_src
    monkeypatch.setattr(hf_src, "_HF_API", None)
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
    assert record["publish_date"] == "2024-01-01T00:00:00+00:00"
    assert record["message"] == ""


def test_hf_start_download_with_valid_local_dir(monkeypatch):
    """L-3 happy path: a local_dir inside MODEL_ROOT passes the
    download-time re-validation and is handed to snapshot_download."""
    from datetime import datetime, timezone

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

    # S2 (round 7): datetimes, as huggingface_hub returns (see the
    # happy-path test above for the rationale).
    info = types.SimpleNamespace(sha="abc123def456",
                                 created_at=datetime(2024, 1, 1,
                                                     tzinfo=timezone.utc),
                                 last_modified=datetime(2024, 2, 1,
                                                        tzinfo=timezone.utc))

    class _FakeApi:
        def repo_info(self, repo_id, **kw):
            return info

    import hf_ui.sources.huggingface as hf_src
    # R10-P2: reset the shared client so the patched HfApi is the one used.
    monkeypatch.setattr(hf_src, "_HF_API", None)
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
    ValueError propagates to job_download's except branch, which owns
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


def test_hf_make_hot_offline_validation_settles_done(monkeypatch, caplog):
    """R6-Arch-4: the validation snapshot_download (cache_dir under the
    HOT hub) raises when offline, but the cold->hot copytree already
    produced a complete local copy -> make_hot must still settle
    hot=True + status='done' (done-with-warning, not error), log a
    WARNING naming the repo_id, and scrub any token embedded in the
    exception text."""
    import huggingface_hub

    _make_cold_snapshot("org/offline-hot")
    monkeypatch.setattr(config, "HF_TOKEN", "hf_test_secret_token")

    def fake_snapshot_download(repo_id=None, token=None, local_dir=None,
                               allow_patterns=None, cache_dir=None, **kw):
        # Only the hot-hub validation call carries cache_dir= in make_hot.
        if cache_dir == os.path.join(config.HF_HOME_HOT, "hub"):
            raise RuntimeError("401: token hf_test_secret_token invalid")
        return "/tmp/fake-cold"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    src = HuggingFaceSource()
    record = state_mod.new_record(id="org--offline-hot", source="huggingface",
                                  name="org/offline-hot",
                                  repo_id="org/offline-hot")

    with caplog.at_level("WARNING", logger="hf_ui.huggingface"):
        src.make_hot(record)

    assert record["hot"] is True
    assert record["status"] == "done", \
        "offline validation must degrade to done-with-warning, not error"
    hot = os.path.join(config.HF_HOME_HOT, "hub",
                       repo_dir_name("org/offline-hot"), "snapshots",
                       "abc123def456", "weights.safetensors")
    assert os.path.isfile(hot), \
        "the local copy must survive the validation failure"
    assert any("org/offline-hot" in m for m in caplog.messages), \
        "the warning must name the repo_id"
    assert not any("hf_test_secret_token" in m for m in caplog.messages), \
        "the token must be scrubbed from the logged exception"


# --------------------------------------------------- make_hot (local_dir seed)
def _make_local_dir(repo_id: str, sha: str, revision: str | None = None):
    """Build a destination dir with a flat + a nested file, and a record
    shaped like a finished local_dir download (remote_sha captured)."""
    local_dir = os.path.join(config.MODEL_ROOT, "ld", repo_id.split("/")[1])
    os.makedirs(os.path.join(local_dir, "sub"), exist_ok=True)
    with open(os.path.join(local_dir, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)
    with open(os.path.join(local_dir, "sub", "config.json"), "wb") as f:
        f.write(b"{}")
    record = state_mod.new_record(
        id=repo_id.replace("/", "--"), source="huggingface",
        name=repo_id, repo_id=repo_id, status="done", local_dir=local_dir,
        remote_sha=sha, revision=revision)
    return local_dir, record


def test_hf_make_hot_local_dir_seeds_snapshots_and_refs(monkeypatch):
    """A local_dir record seeds the hot cache from the destination dir:
    real files land under snapshots/<remote_sha>/ (flat AND nested),
    refs/main points at that sha, and the verification pass runs against
    the HOT cache (cache_dir=) where it finds the seeded files."""
    import huggingface_hub

    sha = "b" * 40
    local_dir, record = _make_local_dir("org/ldrepo", sha)

    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        return "/tmp/fake-hot"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    HuggingFaceSource().make_hot(record)

    hot_repo = os.path.join(config.HF_HOME_HOT, "hub",
                            repo_dir_name("org/ldrepo"))
    assert os.path.isfile(os.path.join(hot_repo, "snapshots", sha,
                                       "weights.safetensors")), \
        "the flat destination file must be seeded under snapshots/<sha>/"
    assert os.path.isfile(os.path.join(hot_repo, "snapshots", sha,
                                       "sub", "config.json")), \
        "nested destination files must keep their relative structure"
    with open(os.path.join(hot_repo, "refs", "main"), encoding="utf-8") as f:
        assert f.read().strip() == sha, \
            "refs/main must resolve to the seeded snapshot for offline loads"
    assert seen.get("cache_dir") == os.path.join(config.HF_HOME_HOT, "hub"), \
        "the verification pass must run against the HOT cache"
    assert record["hot"] is True and record["status"] == "done"
    assert os.path.isfile(os.path.join(local_dir, "weights.safetensors")), \
        "the user's local_dir must survive make-hot (copy, never move)"


def test_hf_make_hot_local_dir_revision_writes_revision_ref(monkeypatch):
    """A revision-pinned local_dir record gets refs/<revision> beside
    refs/main, and the verification pass verifies THAT revision."""
    import huggingface_hub

    sha = "c" * 40
    _local_dir, record = _make_local_dir("org/ldrev", sha, revision="v1.2.3")

    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        return "/tmp/fake-hot"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    HuggingFaceSource().make_hot(record)

    hot_repo = os.path.join(config.HF_HOME_HOT, "hub",
                            repo_dir_name("org/ldrev"))
    for ref in ("main", "v1.2.3"):
        with open(os.path.join(hot_repo, "refs", ref), encoding="utf-8") as f:
            assert f.read().strip() == sha, f"refs/{ref} must point at the sha"
    assert seen.get("revision") == "v1.2.3"


def test_hf_make_hot_local_dir_offline_validation_settles_done(monkeypatch,
                                                               caplog):
    """Same R6-Arch-4 degradation as the cold path, with the seed source
    named: the seeded local_dir copy settles hot=True + done even when
    the live verification fails, and the record message says where the
    copy came from."""
    import huggingface_hub

    sha = "d" * 40
    _local_dir, record = _make_local_dir("org/ldoff", sha)

    def fake_snapshot_download(**kw):
        if kw.get("cache_dir") == os.path.join(config.HF_HOME_HOT, "hub"):
            raise RuntimeError("connection reset")
        return "/tmp/fake-cold"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    with caplog.at_level("WARNING", logger="hf_ui.huggingface"):
        HuggingFaceSource().make_hot(record)

    assert record["hot"] is True and record["status"] == "done"
    assert "local_dir copy" in record["message"], \
        "the offline fallback must name the local_dir seed source"


def test_hf_make_hot_local_dir_unhot_keeps_local_dir(monkeypatch):
    """The COPY-not-move contract end to end: unhot removes the hot repo
    dir but the user's destination dir — the only copy the update path
    can incrementally re-check — must survive untouched."""
    import huggingface_hub

    sha = "e" * 40
    local_dir, record = _make_local_dir("org/ldunhot", sha)
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: "/tmp/fake-hot")

    src = HuggingFaceSource()
    src.make_hot(record)
    hot_repo = os.path.join(config.HF_HOME_HOT, "hub",
                            repo_dir_name("org/ldunhot"))
    assert os.path.isdir(hot_repo)

    src.unhot(record)

    assert not os.path.isdir(hot_repo)
    assert record["hot"] is False and record["hot_size_bytes"] == 0
    assert os.path.isfile(os.path.join(local_dir, "weights.safetensors")), \
        "unhot must never destroy the user's local_dir"


def test_hf_make_hot_local_dir_missing_dir_fails_loud(monkeypatch):
    """A local_dir that vanished (deleted behind our back) must fail the
    job loudly, not produce an empty 'verified' hot copy."""
    import huggingface_hub

    sha = "f" * 40
    _local_dir, record = _make_local_dir("org/ldgone", sha)
    import shutil as _shutil
    _shutil.rmtree(record["local_dir"])
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: pytest.fail(
                            "verification must not run on a failed seed"))

    with pytest.raises(RuntimeError, match="local_dir missing"):
        HuggingFaceSource().make_hot(record)
    assert record["hot"] is False


def test_hf_make_hot_local_dir_no_sha_fails_loud():
    """Without the download-time sha capture there is no honest snapshot
    dir to seed — refuse instead of writing an unresolvable hot cache."""
    import huggingface_hub

    _local_dir, record = _make_local_dir("org/ldnosha", "a" * 40)
    record["remote_sha"] = None
    with unittest.mock.patch.object(
            huggingface_hub, "snapshot_download",
            lambda **kw: pytest.fail("verification must not run")), \
            pytest.raises(RuntimeError, match="commit sha"):
        HuggingFaceSource().make_hot(record)
    assert record["hot"] is False


def test_hf_make_hot_local_dir_reserved_path_fails_loud():
    """A hand-edited state.json carrying a local_dir inside hf-ui's own
    infrastructure dirs must be refused before anything is copied."""
    import huggingface_hub

    record = state_mod.new_record(
        id="org--ldres", source="huggingface", name="org/ldres",
        repo_id="org/ldres", status="done",
        local_dir=config.HF_HOME_COLD, remote_sha="a" * 40)
    with unittest.mock.patch.object(
            huggingface_hub, "snapshot_download",
            lambda **kw: pytest.fail("verification must not run")), \
            pytest.raises(RuntimeError, match="reserved"):
        HuggingFaceSource().make_hot(record)
    assert record["hot"] is False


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
    status bookkeeping belongs to the server's job_delete wrapper."""
    src = HuggingFaceSource()
    record = state_mod.new_record(
        id="org--gone", source="huggingface", name="org/gone",
        repo_id="org/gone", local_dir=os.path.join(config.MODEL_ROOT, "nope"))
    record["hot"] = True
    src.start_delete(record)   # must not raise
    assert record["hot"] is False


def test_hf_start_delete_removes_existing_local_dir_and_cold_cache():
    """R6-T4: the local_dir branch of start_delete with an EXISTING
    local_dir — the noop test above only pins the isdir()==False path.
    A populated local_dir must be rmtree'd, the cold cache dir
    (models--org--ldel under $HF_HOME_COLD/hub) removed, and hot reset
    to False. start_delete owns NO status bookkeeping (that belongs to
    the server's job_delete wrapper), so status is asserted unchanged.
    """
    local_dir = os.path.join(config.MODEL_ROOT, "ldel-model")
    os.makedirs(local_dir, exist_ok=True)
    with open(os.path.join(local_dir, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 64)
    with open(os.path.join(local_dir, "config.json"), "wb") as f:
        f.write(b"{}")

    cold = os.path.join(config.HF_HOME_COLD, "hub",
                        repo_dir_name("org/ldel"))
    os.makedirs(os.path.join(cold, "snapshots", "abc123def456"), exist_ok=True)
    with open(os.path.join(cold, "snapshots", "abc123def456", "m.bin"),
              "wb") as f:
        f.write(b"x" * 32)

    src = HuggingFaceSource()
    record = state_mod.new_record(id="org--ldel", source="huggingface",
                                  name="org/ldel", repo_id="org/ldel",
                                  local_dir=local_dir)
    record["hot"] = True

    src.start_delete(record)

    assert not os.path.exists(local_dir), \
        "R6-T4: an EXISTING local_dir must be rmtree'd"
    assert not os.path.isdir(cold), "the cold cache dir must be removed"
    assert record["hot"] is False
    assert record["status"] == "pending", \
        "start_delete owns no status bookkeeping (that is job_delete's)"


# -------------------------------------------------------------------- record_size
def test_hf_repo_size_falsy_head_is_unmeasurable():
    """R11-BugsL4 (supersedes 'missing snapshot dir is zero'): a FALSY
    head_commit is 'unmeasurable' -> None (the documented contract of
    stats.record_size(): 'returns None — not 0 — when the size cannot
    be measured'), not a fake measured 0 that would be persisted and
    stop every future re-walk."""
    # R6-D1: call the canonical location directly, not the stats.* alias.
    # Round-13 (H-2): resolved-dir signature (home, repo_id) ->
    # (hf_repo_cache_dir(home, repo_id), head).
    assert hf_repo_size(hf_repo_cache_dir(config.HF_HOME_COLD,
                                          "org/never-downloaded"),
                        None) is None


# --------------------------------------------------------------------- R6-B2
# hf_head_commit must resolve the LOCAL refs head generically:
# huggingface_hub writes refs/<default-branch>, not only refs/main.

def _write_ref(repo_id: str, branch: str, sha: str) -> str:
    refs_dir = os.path.join(config.HF_HOME_COLD, "hub",
                            repo_dir_name(repo_id), "refs")
    os.makedirs(refs_dir, exist_ok=True)
    p = os.path.join(refs_dir, branch)
    with open(p, "w") as f:
        f.write(sha + "\n")
    return p


def _write_snapshot_dir(repo_id: str, sha: str, mtime: float) -> str:
    d = os.path.join(config.HF_HOME_COLD, "hub",
                     repo_dir_name(repo_id), "snapshots", sha)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "model.bin"), "wb") as f:
        f.write(b"weights")
    os.utime(d, (mtime, mtime))
    return d


def test_hf_head_commit_reads_non_main_default_branch_ref():
    """R6-B2: a repo whose default branch is 'master' gets refs/master
    (refs/main never exists) -> head commit must still be read from the
    single regular file under refs/."""
    sha = "c" * 40
    _write_ref("org/master-default", "master", sha)
    assert hf_head_commit("org/master-default") == sha


def test_hf_head_commit_no_refs_falls_back_to_newest_snapshot():
    """R6-B2: NO refs dir at all -> newest snapshots/<sha> dir by mtime
    wins; a non-sha dir name is ignored even when it has the newest
    mtime (only util.SHA_RE-named dirs qualify)."""
    older, newer = "d" * 40, "e" * 40
    t0 = 1_700_000_000.0
    _write_snapshot_dir("org/no-refs", older, t0)
    _write_snapshot_dir("org/no-refs", newer, t0 + 3600)
    garbage = os.path.join(config.HF_HOME_COLD, "hub",
                           repo_dir_name("org/no-refs"), "snapshots",
                           "not-a-sha")
    os.makedirs(garbage, exist_ok=True)
    os.utime(garbage, (t0 + 9999, t0 + 9999))
    assert hf_head_commit("org/no-refs") == newer


def test_hf_head_commit_ambiguous_refs_falls_back_to_newest_snapshot():
    """R6-B2: >1 ref files (and no refs/main) is ambiguous ->
    deterministic fallback to the newest snapshots/<sha> dir by mtime.
    The newer sha ('0' * 40) also sorts lexicographically FIRST here, so
    the assertion proves mtime — not name order or first-match — decides.
    """
    older_sha, newer_sha = "f" * 40, "0" * 40
    _write_ref("org/ambiguous", "master", older_sha)
    _write_ref("org/ambiguous", "develop", newer_sha)
    t0 = 1_700_000_000.0
    _write_snapshot_dir("org/ambiguous", older_sha, t0)
    _write_snapshot_dir("org/ambiguous", newer_sha, t0 + 7200)
    assert hf_head_commit("org/ambiguous") == newer_sha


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


# ------------------------------------------------------------------ revision (round-14 review)
def test_hf_start_download_passes_revision_and_prefers_api_sha(monkeypatch):
    """Round-14 review (script parity for --revision): a revision record
    passes revision= to snapshot_download AND to repo_info, and records
    the API's sha for THAT revision as the baseline (preferred over the
    local-refs resolution, which can mis-resolve when the cache also
    holds a main ref beside the revision's)."""
    from datetime import datetime, timezone

    import huggingface_hub

    src = HuggingFaceSource()
    sd_calls, info_calls = {}, []

    def fake_snapshot_download(**kwargs):
        sd_calls.update(kwargs)
        return "/tmp/fake-snap"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    REV_SHA = "f" * 40
    info = types.SimpleNamespace(sha=REV_SHA,
                                 created_at=datetime(2024, 1, 1,
                                                     tzinfo=timezone.utc),
                                 last_modified=datetime(2024, 2, 1,
                                                        tzinfo=timezone.utc))

    class _FakeApi:
        def repo_info(self, repo_id, **kw):
            info_calls.append(kw)
            return info

    import hf_ui.sources.huggingface as hf_src
    monkeypatch.setattr(hf_src, "_HF_API", None)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: _FakeApi())

    record = state_mod.new_record(id="org--rev", source="huggingface",
                                  name="org/rev", repo_id="org/rev",
                                  revision="main-gs128")
    src.start_download(record)

    assert sd_calls["revision"] == "main-gs128"
    assert info_calls and info_calls[0].get("revision") == "main-gs128"
    # The API sha for the revision wins over the (fake) snapshot path.
    assert record["remote_sha"] == REV_SHA
    assert record["status"] == "done"


def test_hf_check_for_updates_uses_revision(monkeypatch):
    """The update check for a revision record queries THAT revision's
    head via repo_info(revision=...), not main's."""
    import huggingface_hub

    src = HuggingFaceSource()
    info_calls = []

    class _FakeApi:
        def repo_info(self, repo_id, **kw):
            info_calls.append((repo_id, kw))
            return types.SimpleNamespace(sha="a" * 40, last_modified=None)

    import hf_ui.sources.huggingface as hf_src
    monkeypatch.setattr(hf_src, "_HF_API", None)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: _FakeApi())

    record = state_mod.new_record(id="org--rev2", source="huggingface",
                                  name="org/rev2", repo_id="org/rev2",
                                  revision="main-gs128",
                                  remote_sha="a" * 40)
    src.check_for_updates(record)

    assert info_calls and info_calls[0][1].get("revision") == "main-gs128"
    assert record["update_available"] is False   # same sha -> up to date


def test_hf_check_for_updates_no_revision_sends_none(monkeypatch):
    """Revision-less records keep the pre-revision call shape: no
    revision kwarg at all (the fakes' explicit signatures keep working)."""
    import huggingface_hub

    src = HuggingFaceSource()
    info_calls = []

    class _FakeApi:
        def repo_info(self, repo_id, **kw):
            info_calls.append(kw)
            return types.SimpleNamespace(sha="a" * 40, last_modified=None)

    import hf_ui.sources.huggingface as hf_src
    monkeypatch.setattr(hf_src, "_HF_API", None)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: _FakeApi())

    record = state_mod.new_record(id="org--plain", source="huggingface",
                                  name="org/plain", repo_id="org/plain",
                                  remote_sha="a" * 40)
    src.check_for_updates(record)
    assert info_calls and "revision" not in info_calls[0]


def test_hf_make_hot_verify_passes_revision(monkeypatch):
    """The hot-cache verification run verifies the record's REVISION, not
    main (F2's include-honoring rule, generalized to revisions)."""
    import huggingface_hub

    src = HuggingFaceSource()
    hot_calls = []

    def fake_snapshot_download(**kwargs):
        hot_calls.append(kwargs)
        return "/tmp/fake-hot-snap"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    repo_id = "org/hotrev"
    cold = hf_repo_cache_dir(config.HF_HOME_COLD, repo_id)
    snap = os.path.join(cold, "snapshots", "b" * 40)
    os.makedirs(snap, exist_ok=True)
    os.makedirs(os.path.join(cold, "refs"), exist_ok=True)
    with open(os.path.join(cold, "refs", "main-gs128"), "w") as f:
        f.write("b" * 40 + "\n")

    record = state_mod.new_record(id="org--hotrev", source="huggingface",
                                  name="org/hotrev", repo_id=repo_id,
                                  revision="main-gs128",
                                  remote_sha="b" * 40)
    src.make_hot(record)

    assert record["hot"] is True and record["status"] == "done"
    # First (and only) hot-side snapshot_download call carries the revision.
    assert hot_calls and hot_calls[0].get("revision") == "main-gs128"
    assert hot_calls[0]["cache_dir"] == os.path.join(config.HF_HOME_HOT, "hub")


def test_hf_start_delete_removes_locks_sidecar_and_survives_hot_failure():
    """UI request ('delete doesn't delete everything'): start_delete must
    also remove the repo's hub/.locks/models--* sidecar dir, and the
    removal order must be HOT first then COLD — so a hot-side rmtree
    failure (EACCES on a root-owned/read-only hot volume, the same
    failure class as the make-hot permission-denied reports) leaves the
    cold copy intact for a later retry instead of destroying it and then
    failing."""
    src = HuggingFaceSource()
    record = state_mod.new_record(id="org--locks", source="huggingface",
                                  name="org/locks", repo_id="org/locks")
    record["hot"] = True

    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        repo_dir = os.path.join(home, "hub", repo_dir_name("org/locks"))
        os.makedirs(os.path.join(repo_dir, "snapshots", "a" * 40),
                    exist_ok=True)
        locks = os.path.join(home, "hub", ".locks",
                             repo_dir_name("org/locks"))
        os.makedirs(locks, exist_ok=True)
        with open(os.path.join(locks, "model.bin.lock"), "w") as f:
            f.write("0")

    hot_dir = os.path.join(config.HF_HOME_HOT, "hub",
                           repo_dir_name("org/locks"))
    real_rmtree = shutil.rmtree

    def failing_rmtree(path, *args, **kwargs):
        if os.path.realpath(str(path)) == os.path.realpath(hot_dir):
            raise PermissionError(13, "hot volume not writable")
        return real_rmtree(path, *args, **kwargs)

    with pytest.raises(PermissionError), unittest.mock.patch("shutil.rmtree", failing_rmtree):
        src.start_delete(record)

    # Hot-first: the hot failure must abort BEFORE the cold copy dies.
    cold_dir = os.path.join(config.HF_HOME_COLD, "hub",
                            repo_dir_name("org/locks"))
    assert os.path.isdir(cold_dir), \
        "a hot-side failure must leave the cold copy intact (retryable)"
    # Now succeed and verify everything (dirs + .locks) disappears.
    src.start_delete(record)
    assert not os.path.isdir(hot_dir)
    assert not os.path.isdir(cold_dir)
    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        locks = os.path.join(home, "hub", ".locks",
                             repo_dir_name("org/locks"))
        assert not os.path.isdir(locks), \
            "the .locks sidecar must be removed on a successful delete"
    assert record["hot"] is False


# -------------------------------------------------------------------- progress
def test_progress_tqdm_reports_file_and_percent_events():
    """The tqdm subclass behind the per-file download progress (UI
    request: more status messages) reports the file-start event and then
    only ~10%-bucket crossings — never per chunk (each event becomes a
    durable state.json write via the job layer's sink)."""
    from hf_ui.sources.huggingface import _progress_tqdm_class

    events = []
    cls = _progress_tqdm_class(events.append)
    assert _progress_tqdm_class(None) is None, \
        "no sink -> stock bar behavior (None class)"

    bar = cls(desc="model.safetensors", total=100)   # bar forced alive
    bar.update(5)     # first update -> immediate file event (5%)
    bar.update(5)     # 10% bucket
    bar.update(1)     # 11% -> same bucket, no event
    bar.update(49)    # 60% bucket
    bar.close()

    assert events == ["model.safetensors: 5%",
                      "model.safetensors: 10%",
                      "model.safetensors: 60%"], events


def test_progress_tqdm_swallows_sink_crashes():
    """A raising sink must never break a download (reporting is a UI
    nicety; the download is the job)."""
    from hf_ui.sources.huggingface import _progress_tqdm_class

    def bad_sink(_msg):
        raise RuntimeError("sink exploded")

    cls = _progress_tqdm_class(bad_sink)
    bar = cls(desc="f.bin", total=10)
    bar.update(1)   # must not raise
    bar.close()


def test_make_hot_reports_phases_and_sets_fallback_message(monkeypatch):
    """The HF make-hot phases reach the job's progress sink ('copying...',
    'verifying hot cache...'), and a FAILED verification download leaves
    the reason in record['message'] instead of hiding it in the log (UI
    request: make-hot must visibly behave like an hf download into the
    hot cache, and a degraded local-copy-only result must say so)."""
    import huggingface_hub

    src = HuggingFaceSource()
    record = state_mod.new_record(id="org--hotprog", source="huggingface",
                                  name="org/hotprog", repo_id="org/hotprog")
    cold = os.path.join(config.HF_HOME_COLD, "hub",
                        repo_dir_name("org/hotprog"))
    os.makedirs(os.path.join(cold, "snapshots", "b" * 40), exist_ok=True)

    events = []

    def failing_download(**kwargs):
        raise ConnectionError("no network in this pin")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        failing_download)

    src.make_hot(record, on_progress=events.append)

    assert any("copying" in e for e in events), events
    assert any("verifying" in e for e in events), events
    assert record["hot"] is True and record["status"] == "done"
    assert "verification failed" in record["message"], record["message"]
    assert "no network" in record["message"], \
        "the failure reason must be user-visible, scrubbed into the message"
    if config.HF_TOKEN:
        assert config.HF_TOKEN not in record["message"]


# ------------------------------------------------- remote_head_commit (H3)
class TestRemoteHeadCommitDirect:
    # H3 (themed project-wide review): the real remote_head_commit()
    # body was never executed by any test — every prior site
    # (tests/unit/test_dest_dirs.py, tests/api/test_dest_dir_api.py)
    # monkeypatched the imported name away, and its failure mode is
    # SILENT (None on any exception), so a contract regression would
    # pass the whole suite green. These pins run the REAL function
    # against a fake HfApi: timeout=30 wiring, revision forwarding,
    # SHA_RE validation, except Exception -> None fail-soft.
    #
    # Mechanics: the module keeps a lazy singleton _HF_API (None until
    # the first _hf_api() call); pinning it with monkeypatch.setattr
    # makes _hf_api() return our fake without importing
    # huggingface_hub (the same no-network idiom as _pin_hf_api
    # above; monkeypatch restores the original value after each test).

    SHA = "a" * 40   # 40 lowercase hex chars — qualifies util.SHA_RE

    def test_revisionless_call_returns_sha_and_sends_only_timeout(self,
                                                                  monkeypatch):
        """H3 pin 1 (success + timeout wiring): the sha comes back
        unchanged and repo_info received EXACTLY {"timeout": 30} —
        no "revision" key (the conditional-kwargs contract keeps the
        revision-less call byte-identical to the pre-revision shape).
        """
        import hf_ui.sources.huggingface as hf_src

        calls = []

        def repo_info(repo_id, **kw):
            calls.append((repo_id, dict(kw)))
            return types.SimpleNamespace(sha=self.SHA)

        monkeypatch.setattr(hf_src, "_HF_API",
                            types.SimpleNamespace(repo_info=repo_info))

        assert remote_head_commit("org/repo") == self.SHA
        assert calls == [("org/repo", {"timeout": 30})], \
            "the revision-less call must carry EXACTLY timeout=30 (no revision key)"

    def test_revision_forwarded_into_repo_info_kwargs(self, monkeypatch):
        """H3 pin 2 (revision forwarding): the revision rides through
        to repo_info — the recorded kwargs are EXACTLY
        {"timeout": 30, "revision": "dev"} — and the sha is returned.
        """
        import hf_ui.sources.huggingface as hf_src

        calls = []

        def repo_info(repo_id, **kw):
            calls.append((repo_id, dict(kw)))
            return types.SimpleNamespace(sha=self.SHA)

        monkeypatch.setattr(hf_src, "_HF_API",
                            types.SimpleNamespace(repo_info=repo_info))

        assert remote_head_commit("org/repo", revision="dev") == self.SHA
        assert calls == [("org/repo", {"timeout": 30, "revision": "dev"})]

    def test_repo_info_exception_settles_none_never_raises(self, monkeypatch):
        """H3 pin 3 (fail-soft): ANY exception out of repo_info (a
        wedged huggingface.co) settles to None — remote_head_commit
        never raises (best-effort by contract: the caller keeps the
        record unresolved and it settles on its first successful
        update check)."""
        import hf_ui.sources.huggingface as hf_src

        def repo_info(repo_id, **kw):
            raise ConnectionError("wedged huggingface.co")

        monkeypatch.setattr(hf_src, "_HF_API",
                            types.SimpleNamespace(repo_info=repo_info))

        assert remote_head_commit("org/repo") is None

    def test_non_sha_and_null_sha_are_rejected(self, monkeypatch):
        """H3 pin 4 (SHA_RE validation): a .sha that is not 40
        lowercase hex ("NOT-A-SHA") and a .sha of None both settle to
        None — a mistagged tag or a null head must never be stamped
        as a commit baseline."""
        import hf_ui.sources.huggingface as hf_src

        for bad in ("NOT-A-SHA", None):
            # _bad=bad binds the loop value at def time (B023-safe).
            def repo_info(repo_id, _bad=bad, **kw):
                return types.SimpleNamespace(sha=_bad)

            monkeypatch.setattr(hf_src, "_HF_API",
                                types.SimpleNamespace(repo_info=repo_info))
            assert remote_head_commit("org/repo") is None

    def test_info_without_sha_attribute_settles_none(self, monkeypatch):
        """H3 pin 5 (missing attribute): a repo_info return value with
        NO .sha attribute at all (a bare object()) hits the
        getattr(info, "sha", None) default -> None."""
        import hf_ui.sources.huggingface as hf_src

        monkeypatch.setattr(hf_src, "_HF_API",
                            types.SimpleNamespace(
                                repo_info=lambda repo_id, **kw: object()))

        assert remote_head_commit("org/repo") is None


# --------------------------------------- H2 pins (themed project-wide
# review, Tests Major-2): the old "Accepted untested branches" table in
# tests/README.md never adjudicated these security-relevant lines —
# they are now executed directly instead of accepted.

def test_seed_hot_from_local_dir_refuses_outside_root_local_dir():
    """_seed_hot_from_local_dir's containment refusal (its
    reserved-path twin was pinned, but the containment arm had never
    executed): a poisoned record carrying an outside-root local_dir
    is refused before anything is copied into the hot cache."""
    record = state_mod.new_record(
        id="org--ldcont", source="huggingface", name="org/ldcont",
        repo_id="org/ldcont", status="done",
        local_dir="/etc/passwd", remote_sha="a" * 40)
    hot = os.path.join(config.HF_HOME_HOT, "hub", "org--ldcont")
    with pytest.raises(RuntimeError,
                       match="not inside a permitted model root"):
        HuggingFaceSource()._seed_hot_from_local_dir(
            record, "/etc/passwd", hot, None)
    # The refusal precedes any FS mutation of the hot dir.
    assert not os.path.exists(hot)


def test_write_hot_refs_refuses_unsafe_revision_ref_names():
    """_write_hot_refs' traversal refusal: a hand-edited state.json
    revision of the form '../evil' is '/'-joined path components under
    refs/ — it must be refused (warned + skipped), not materialized as
    a file OUTSIDE refs/ (path traversal via the revision field)."""
    src = HuggingFaceSource()
    hot = os.path.join(config.HF_HOME_HOT, "hub", "unsafe-ref-model")
    try:
        src._write_hot_refs(hot, revision="../evil", sha="a" * 40)
        # The safe ref (refs/main) is still written...
        assert os.path.isfile(os.path.join(hot, "refs", "main"))
        # ...but the traversal target was refused: no `evil` file at
        # the hot root (or anywhere outside refs/).
        assert not os.path.exists(os.path.join(hot, "evil"))
    finally:
        shutil.rmtree(hot, ignore_errors=True)


def test_write_hot_refs_never_clobbers_existing_ref():
    """_write_hot_refs' existing-ref skip: another record of the same
    repo may already own the hot dir — a pre-existing refs/main is
    NEVER overwritten (a successful verification pass re-points refs
    at the remote head anyway)."""
    src = HuggingFaceSource()
    hot = os.path.join(config.HF_HOME_HOT, "hub", "clobber-model")
    refs = os.path.join(hot, "refs")
    os.makedirs(refs, exist_ok=True)
    existing = "f" * 40
    with open(os.path.join(refs, "main"), "w") as f:
        f.write(existing + "\n")
    try:
        src._write_hot_refs(hot, None, "a" * 40)
        with open(os.path.join(refs, "main")) as f:
            assert f.read().strip() == existing   # untouched
    finally:
        shutil.rmtree(hot, ignore_errors=True)
