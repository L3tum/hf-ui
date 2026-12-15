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


# ------------------------------------------------- make_hot (local_dir records)
# New semantics (approved design): the hot side of a local_dir record is
# the PLAIN model dir at $HOT_MODEL_ROOT/<local_dir's path relative to
# $MODEL_ROOT> (NOT the HF cache) + the cold repo cache subtree mirrored
# into the hot home (carries refs/main). Verification runs
# snapshot_download IN LOCAL_DIR MODE against that hot copy — the mode
# whose per-file check has teeth (HEAD per file, LFS content-hash vs the
# remote etag, missing files downloaded; offline: explicit presence
# check instead of the cache-mode pass's silent no-op).

def _make_local_dir(repo_id: str, sha: str | None,
                    revision: str | None = None, under_hot_root: bool = False):
    """Build a destination dir with a flat + a nested file, and a record
    shaped like a finished local_dir download (remote_sha captured).

    When `sha` is given, also create what a real local_dir-mode download
    leaves behind in the COLD cache: the repo dir with refs/main (hf
    writes refs into the cold storage_folder even in local_dir mode —
    that file is what make-hot's mirror step carries into the hot home).
    """
    root = config.HOT_MODEL_ROOT if under_hot_root else config.MODEL_ROOT
    local_dir = os.path.join(root, "ld", repo_id.split("/")[1])
    os.makedirs(os.path.join(local_dir, "sub"), exist_ok=True)
    with open(os.path.join(local_dir, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)
    with open(os.path.join(local_dir, "sub", "config.json"), "wb") as f:
        f.write(b"{}")
    if sha:
        refs = os.path.join(config.HF_HOME_COLD, "hub",
                           repo_dir_name(repo_id), "refs")
        os.makedirs(refs, exist_ok=True)
        # F7 (themed review): real hf writes refs via
        # write_text(commit_hash) — NO trailing newline (the e2e fake
        # does the same). The H2 heuristic compares the RAW ref
        # content, so the fixture must match the real file shape.
        with open(os.path.join(refs, "main"), "w", encoding="utf-8") as f:
            f.write(sha)
    record = state_mod.new_record(
        id=repo_id.replace("/", "--"), source="huggingface",
        name=repo_id, repo_id=repo_id, status="done", local_dir=local_dir,
        remote_sha=sha, revision=revision)
    return local_dir, record


def test_hf_make_hot_local_dir_copies_to_hot_model_root(monkeypatch):
    """A local_dir record gets its PLAIN model dir copied to
    $HOT_MODEL_ROOT/<relpath> — NOT the HF cache layout: the hot HF cache
    repo dir holds the mirrored refs/main only, and NOTHING lands under
    snapshots/ (the 'NOT CACHE' guarantee). The verification pass runs
    against the HOT copy (cache_dir + local_dir both hot-side)."""
    import huggingface_hub

    sha = "b" * 40
    local_dir, record = _make_local_dir("org/ldrepo", sha)

    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    HuggingFaceSource().make_hot(record)

    hot_ld = os.path.join(config.HOT_MODEL_ROOT, "ld", "ldrepo")
    assert os.path.isfile(os.path.join(hot_ld, "weights.safetensors")), \
        "the flat destination file must be copied to the hot model dir"
    assert os.path.isfile(os.path.join(hot_ld, "sub", "config.json")), \
        "nested destination files must keep their relative structure"
    hot_repo = os.path.join(config.HF_HOME_HOT, "hub",
                           repo_dir_name("org/ldrepo"))
    with open(os.path.join(hot_repo, "refs", "main"),
              encoding="utf-8") as f:
        assert f.read().strip() == sha, \
            "the mirrored refs/main must resolve the recorded sha offline"
    assert not os.path.exists(os.path.join(hot_repo, "snapshots")), \
        "local_dir records must NOT populate the hot HF cache layout"
    assert seen.get("cache_dir") == os.path.join(config.HF_HOME_HOT, "hub"), \
        "the verification pass must run against the HOT cache"
    assert seen.get("local_dir") == hot_ld, \
        "the verification pass must target the hot model dir (local_dir mode)"
    assert record["hot"] is True and record["status"] == "done"
    assert os.path.isfile(os.path.join(local_dir, "weights.safetensors")), \
        "the user's local_dir must survive make-hot (copy, never move)"


def test_hf_make_hot_local_dir_verification_pins_recorded_sha(monkeypatch):
    """A local_dir record with a recorded commit sha verifies THAT sha
    (remote_sha): snapshot_download resolves revision -> sha once and
    passes it to every per-file download, so online this is
    behaviorally identical to the branch case. Offline it is decisive:
    a raw sha short-circuits resolution entirely, so hf's offline
    presence check reads the commit's tree listing from the hot dir's
    own .cache/huggingface/trees/<sha>.json and fails explicitly on any
    missing file — whereas a branch name resolves through refs/<branch>
    (which huggingface_hub 1.31.0 reads WITHOUT stripping the trailing
    newline), the tree lookup misses, and the presence check is
    silently skipped: the 'the check never ran' failure mode."""
    import huggingface_hub

    sha = "c" * 40
    local_dir, record = _make_local_dir("org/ldrev", sha, revision="v1.2.3")
    # The cold side holds the revision's ref (a real local_dir download
    # with revision=v1.2.3 writes refs/v1.2.3 into the cold storage
    # folder) — the mirror must carry it.
    refs = os.path.join(config.HF_HOME_COLD, "hub",
                        repo_dir_name("org/ldrev"), "refs")
    with open(os.path.join(refs, "v1.2.3"), "w", encoding="utf-8") as f:
        # F7 (themed review): no trailing newline (real hf shape —
        # see _make_local_dir's note).
        f.write(sha)

    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    HuggingFaceSource().make_hot(record)

    hot_repo = os.path.join(config.HF_HOME_HOT, "hub",
                            repo_dir_name("org/ldrev"))
    with open(os.path.join(hot_repo, "refs", "v1.2.3"),
              encoding="utf-8") as f:
        assert f.read().strip() == sha, \
            "the mirrored refs/<revision> must carry the recorded sha"
    assert seen.get("revision") == sha, \
        "the verification pass must pin the recorded commit sha"
    assert seen.get("local_dir"), \
        "the verification pass must be a local_dir-mode call"


def test_hf_make_hot_local_dir_verification_shaless_uses_branch(monkeypatch):
    """An IMPORTED local_dir (never downloaded through hf-ui) has no
    remote_sha — the verification falls back to the tracked branch (or
    the default branch when the record has none): online verification
    still works; offline, hf has no commit to check against and skips
    the presence check (its own limitation, not ours). A revision-less
    sha-less record keeps the pre-revision call shape (no revision
    kwarg at all)."""
    import huggingface_hub

    local_dir, record = _make_local_dir("org/ldimported", None,
                                        revision="v1.2.3")
    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)
    HuggingFaceSource().make_hot(record)
    assert seen.get("revision") == "v1.2.3", \
        "a sha-less record verifies its tracked branch"

    local_dir2, record2 = _make_local_dir("org/ldimported2", None)
    seen2 = {}

    def fake_snapshot_download2(**kw):
        seen2.update(kw)
        return local_dir2

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download2)
    HuggingFaceSource().make_hot(record2)
    assert "revision" not in seen2, \
        "a sha-less, revision-less record keeps the pre-revision call shape"


def test_hf_make_hot_local_dir_strips_download_metadata(monkeypatch):
    """The per-file download metadata is stripped from the HOT artifact
    after the copy: with intact metadata, hf's freshness check ('file
    mtime within 1 s of the metadata timestamp') lets a make-hot that
    runs within 1 s of the download take the zero-network fast path —
    verification running non-deterministically on the wall-clock gap.
    Without metadata every file counts as 'outdated', so the full
    per-file pass (LFS local sha256 vs remote etag, non-LFS re-fetch,
    missing download) always runs. Nested paths keep nested metadata
    files (download/sub/file.metadata) — the strip must reach them."""
    import huggingface_hub

    sha = "e" * 40
    local_dir, record = _make_local_dir("org/ldmeta", sha)
    # Seed what a real local_dir download leaves behind.
    meta = os.path.join(local_dir, ".cache", "huggingface", "download")
    os.makedirs(os.path.join(meta, "sub"), exist_ok=True)
    with open(os.path.join(meta, "weights.safetensors.metadata"), "w") as f:
        f.write(sha + "\netag\n123.0\n")
    with open(os.path.join(meta, "sub", "config.json.metadata"), "w") as f:
        f.write(sha + "\netag\n123.0\n")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: local_dir)

    HuggingFaceSource().make_hot(record)

    hot_ld = os.path.join(config.HOT_MODEL_ROOT, "ld", "ldmeta")
    assert not os.path.exists(
        os.path.join(hot_ld, ".cache", "huggingface", "download",
                     "weights.safetensors.metadata")), \
        "flat metadata must be stripped from the hot artifact"
    assert not os.path.exists(
        os.path.join(hot_ld, ".cache", "huggingface", "download", "sub",
                     "config.json.metadata")), \
        "nested metadata must be stripped from the hot artifact"
    assert os.path.isfile(os.path.join(hot_ld, "weights.safetensors")), \
        "the model files themselves survive the metadata strip"


def test_hf_make_hot_local_dir_verification_failure_raises(monkeypatch, caplog):
    """The local_dir verification failure is LOUD: unlike the cache-mode
    pass (which settles done on the local copy), a local_dir record that
    fails its check raises — the check IS the verification, and
    'done' would claim a check that never passed. The job wrapper
    settles status='error'; the token is scrubbed from the reason.

    F6 (themed review): a failed make_hot leaves record["hot"]
    UNTOUCHED at the source level — the job layer's R6-B1 settle
    decides the resync semantics, so a failed make_hot on an
    ALREADY-HOT record must not un-hot it. Both entry states are
    pinned below: fresh (hot=False) stays falsy, pre-hot (hot=True)
    stays True."""
    import huggingface_hub

    monkeypatch.setattr(config, "HF_TOKEN", "hf_test_secret_token")

    def failing_snapshot_download(**kw):
        raise RuntimeError("401: token hf_test_secret_token invalid")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        failing_snapshot_download)

    # Case 1 (fresh record): the existing pin — the failure must not
    # settle hot=True.
    sha = "d" * 40
    _local_dir, record = _make_local_dir("org/ldoff", sha)

    with caplog.at_level("WARNING", logger="hf_ui.huggingface"):
        raised = None
        try:
            HuggingFaceSource().make_hot(record)
        except RuntimeError as e:
            raised = e
    assert raised is not None and "401" in str(raised), \
        f"the verification failure must raise RuntimeError, got: {raised!r}"

    assert record["hot"] is False, \
        "a failed verification must not settle hot=True"
    assert any("org/ldoff" in m for m in caplog.messages), \
        "the warning must name the repo_id"
    assert not any("hf_test_secret_token" in m for m in caplog.messages), \
        "the token must be scrubbed from the logged exception"

    # Case 2 (F6): an ALREADY-HOT record that fails its make_hot
    # verification keeps hot=True — make_hot does not touch
    # record["hot"] on failure (the job layer's R6-B1 settle keeps the
    # stale hot copy serving, recoverable via re-run/update).
    _local_dir2, record2 = _make_local_dir("org/ldoffhot", sha)
    record2["hot"] = True
    try:
        HuggingFaceSource().make_hot(record2)
        raised2 = None
    except RuntimeError as e:
        raised2 = e
    assert raised2 is not None, \
        "the already-hot record's failed verification must raise too"
    assert record2["hot"] is True, \
        "a FAILED make_hot must not un-hot an already-hot record at " \
        "the source level"


def test_hf_make_hot_local_dir_unhot_removes_hot_artifact(monkeypatch):
    """The COPY-not-move contract end to end: unhot removes the hot HF
    cache repo dir (the mirrored refs) AND the make-hot artifact (the
    plain model dir under $HOT_MODEL_ROOT) — but the user's destination
    dir, the only copy the update path can incrementally re-check,
    must survive."""
    import huggingface_hub

    sha = "e" * 40
    local_dir, record = _make_local_dir("org/ldunhot", sha)
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: local_dir)

    src = HuggingFaceSource()
    src.make_hot(record)
    hot_repo = os.path.join(config.HF_HOME_HOT, "hub",
                            repo_dir_name("org/ldunhot"))
    hot_ld = os.path.join(config.HOT_MODEL_ROOT, "ld", "ldunhot")
    assert os.path.isdir(hot_repo)
    assert os.path.isdir(hot_ld)

    src.unhot(record)

    assert not os.path.isdir(hot_repo)
    assert not os.path.isdir(hot_ld), \
        "unhot must remove the make-hot artifact too"
    assert record["hot"] is False and record["hot_size_bytes"] == 0
    assert os.path.isfile(os.path.join(local_dir, "weights.safetensors")), \
        "unhot must never destroy the user's local_dir"


def test_hf_make_hot_local_dir_missing_dir_fails_loud(monkeypatch):
    """A local_dir that vanished (deleted behind our back) must fail the
    job loudly, not produce an empty 'verified' hot copy."""
    import huggingface_hub

    sha = "f" * 40
    _local_dir, record = _make_local_dir("org/ldgone", sha)
    shutil.rmtree(record["local_dir"])  # module-level import (Linting m3)
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: pytest.fail(
                            "verification must not run on a failed seed"))

    with pytest.raises(RuntimeError, match="local_dir missing"):
        HuggingFaceSource().make_hot(record)
    assert record["hot"] is False


def test_hf_make_hot_local_dir_without_sha_works(monkeypatch):
    """Imported destination-dir records start with NO remote_sha — the
    old flow refused make-hot for them forever ('no downloaded commit
    sha'); the new flow needs no sha to name anything: mirror whatever
    the cold side has (nothing, for imports), copy the model dir, and
    verify at the tracked revision / default branch."""
    import huggingface_hub

    local_dir, record = _make_local_dir("org/ldimport", None)

    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    HuggingFaceSource().make_hot(record)

    hot_ld = os.path.join(config.HOT_MODEL_ROOT, "ld", "ldimport")
    assert os.path.isfile(os.path.join(hot_ld, "weights.safetensors"))
    assert "revision" not in seen, \
        "a sha-less, revision-less record keeps the pre-revision call shape"
    assert record["hot"] is True and record["status"] == "done"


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


def test_hf_make_hot_local_dir_already_under_hot_root_is_already_hot(
        monkeypatch):
    """Approved design item 1: a local_dir that is ALREADY under
    $HOT_MODEL_ROOT serves from its own dir — make-hot makes NO copy
    (no duplicate anywhere), and the verification pass targets the dir
    itself. unhot must NOT remove that dir (it is the user's dir)."""
    import huggingface_hub

    sha = "g" * 40
    local_dir, record = _make_local_dir("org/ldalready", sha,
                                        under_hot_root=True)

    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    HuggingFaceSource().make_hot(record)

    # The files live exactly where the record pointed — the verification
    # pass targeted that dir itself, so nothing was copied anywhere.
    assert seen.get("local_dir") == local_dir, \
        "the verification pass must target the record's own dir"
    assert record["hot"] is True and record["status"] == "done"

    # unhot must NOT remove the user's own dir (it IS the hot copy).
    HuggingFaceSource().unhot(record)
    assert os.path.isfile(os.path.join(local_dir, "weights.safetensors")), \
        "unhot must never remove a local_dir that is itself under the hot root"


def test_hot_local_dir_derivation():
    """hot_local_dir_copy()/hot_local_dir_for(): the make-hot artifact is
    the local_dir's path relative to $MODEL_ROOT, re-rooted under
    $HOT_MODEL_ROOT; a local_dir already under $HOT_MODEL_ROOT is its
    own hot dir; poisoned outside-root values derive NOTHING (the
    derivation's containment guards — the traversal class the old
    _write_hot_refs' ref-name guard defended)."""
    from hf_ui.sources.huggingface import hot_local_dir_copy, hot_local_dir_for

    # Nested local_dir under $MODEL_ROOT -> mirrored nesting under $HOT.
    assert hot_local_dir_copy(os.path.join(config.MODEL_ROOT, "a", "b")) \
        == os.path.join(config.HOT_MODEL_ROOT, "a", "b")
    assert hot_local_dir_for(os.path.join(config.MODEL_ROOT, "foo")) \
        == os.path.join(config.HOT_MODEL_ROOT, "foo")

    # Already under $HOT_MODEL_ROOT: no artifact, the dir itself.
    hot_side = os.path.join(config.HOT_MODEL_ROOT, "my-model")
    assert hot_local_dir_copy(hot_side) is None
    assert hot_local_dir_for(hot_side) == hot_side

    # Poisoned values derive nothing (never a copy/delete destination).
    assert hot_local_dir_copy("/etc/passwd") is None
    assert hot_local_dir_for("/etc/passwd") is None
    traversal = os.path.join(config.MODEL_ROOT, "..", "..", "etc")
    assert hot_local_dir_copy(traversal) is None
    assert hot_local_dir_for(traversal) is None
    assert hot_local_dir_copy(config.MODEL_ROOT) is None, \
        "the root itself is never a local_dir (strict containment)"


def test_hot_size_local_dir_record(monkeypatch):
    """hot_size() for local_dir records measures the HOT model dir (the
    artifact, or the record's own dir when it is under the hot root) —
    None when the hot copy does not exist (never made hot / unhot'd).
    Never a fake 0."""
    import huggingface_hub

    from hf_ui.util import dir_size

    sha = "h" * 40
    _local_dir, record = _make_local_dir("org/ldsize", sha)
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: "")

    src = HuggingFaceSource()
    assert src.hot_size(record) is None, \
        "never made hot -> unmeasurable (None), not a fake 0"

    src.make_hot(record)
    hot_ld = os.path.join(config.HOT_MODEL_ROOT, "ld", "ldsize")
    assert src.hot_size(record) == dir_size(hot_ld) > 0

    src.unhot(record)
    assert src.hot_size(record) is None


def test_start_delete_removes_hot_local_dir_artifact(monkeypatch):
    """Delete of a local_dir record removes ALL THREE of its artifacts:
    the user's local_dir, the mirrored hot HF cache repo dir, and the
    make-hot artifact (the plain model dir under $HOT_MODEL_ROOT)."""
    import huggingface_hub

    sha = "i" * 40
    local_dir, record = _make_local_dir("org/lddel", sha)
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: local_dir)

    src = HuggingFaceSource()
    src.make_hot(record)
    hot_ld = os.path.join(config.HOT_MODEL_ROOT, "ld", "lddel")
    assert os.path.isdir(hot_ld)

    src.start_delete(record)

    assert not os.path.exists(local_dir), \
        "the record's own local_dir must be removed"
    assert not os.path.isdir(hot_ld), \
        "the make-hot artifact must be removed on delete"
    hot_repo = os.path.join(config.HF_HOME_HOT, "hub",
                            repo_dir_name("org/lddel"))
    assert not os.path.isdir(hot_repo), \
        "the mirrored hot cache repo dir must be removed on delete"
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
    # F7 (themed review): no trailing newline (real hf writes
    # refs via write_text(commit_hash)).
    with open(p, "w") as f:
        f.write(sha)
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

def test_seed_hot_local_dir_refuses_outside_root_local_dir():
    """_seed_hot_local_dir's containment refusal (its
    reserved-path twin was pinned, but the containment arm had never
    executed): a poisoned record carrying an outside-root local_dir
    is refused before anything is copied into the hot root."""
    record = state_mod.new_record(
        id="org--ldcont", source="huggingface", name="org/ldcont",
        repo_id="org/ldcont", status="done",
        local_dir="/etc/passwd", remote_sha="a" * 40)
    hot = os.path.join(config.HF_HOME_HOT, "hub", "org--ldcont")
    artifact = os.path.join(config.HOT_MODEL_ROOT, "etc")
    with pytest.raises(RuntimeError,
                       match="not inside a permitted model root"):
        HuggingFaceSource()._seed_hot_local_dir(
            record, "/etc/passwd", hot, None)
    # The refusal precedes any FS mutation of the hot dir or the root.
    assert not os.path.exists(hot)
    assert not os.path.exists(artifact)


def test_unhot_and_delete_derive_nothing_for_outside_root_local_dir(
        tmp_path):
    """unhot/delete derive the hot artifact from the persisted
    local_dir (delete after its R8-ArchM2 policy gate) — the
    derivation's containment guards (the traversal class the old
    _write_hot_refs' ref-name guard defended) guarantee an
    outside-root value derives NOTHING, so unhot removes nothing
    outside the hot cache repo dir — and start_delete's policy gate
    (strict mode) refuses the SAME poisoned value with RuntimeError
    (containment refusal) before ANY rmtree: pin that unhot's new
    warn-and-skip gate did not weaken delete.

    Test-hygiene round: pytest's tmp_path instead of the leaked,
    never-removed fixed /tmp/hf-ui-h2-sentinel-dir; DELETE arm added.
    """
    from hf_ui.sources.huggingface import hot_local_dir_copy

    sentinel = str(tmp_path / "sentinel-dir")
    os.makedirs(sentinel, exist_ok=True)
    with open(os.path.join(sentinel, "victim"), "wb") as f:
        f.write(b"x")

    record = state_mod.new_record(
        id="org--ldpoison", source="huggingface", name="org/ldpoison",
        repo_id="org/ldpoison", status="done", local_dir=sentinel)
    assert hot_local_dir_copy(sentinel) is None, \
        "an outside-root local_dir must derive NO artifact"

    src = HuggingFaceSource()
    src.unhot(record)
    assert os.path.isfile(os.path.join(sentinel, "victim")), \
        "unhot must never rmtree a poisoned outside-root local_dir"

    # DELETE arm: the SAME poisoned record makes start_delete raise
    # (containment refusal, before any rmtree) — unhot's new gate must
    # not have weakened delete's strict refusal.
    with pytest.raises(RuntimeError,
                       match=r"refusing to delete .*not under MODEL_ROOT "
                             r"or HOT_MODEL_ROOT"):
        src.start_delete(record)
    assert os.path.isfile(os.path.join(sentinel, "victim")), \
        "the containment refusal must precede every rmtree"


def test_unhot_does_not_remove_a_local_dir_that_is_the_hot_copy():
    """A record whose local_dir IS under $HOT_MODEL_ROOT serves from its
    own dir — unhot removes the hot cache repo dir but must NOT rmtree
    the user's own dir (lossless semantics)."""
    local_dir = os.path.join(config.HOT_MODEL_ROOT, "my-model")
    os.makedirs(local_dir, exist_ok=True)
    with open(os.path.join(local_dir, "w.bin"), "wb") as f:
        f.write(b"x" * 8)

    record = state_mod.new_record(
        id="org--ldown", source="huggingface", name="org/ldown",
        repo_id="org/ldown", status="done", local_dir=local_dir)
    try:
        HuggingFaceSource().unhot(record)
        assert os.path.isfile(os.path.join(local_dir, "w.bin")), \
            "unhot must never remove a local_dir that is itself under " \
            "the hot root"
    finally:
        # Test-hygiene round: the trailing rmtree cleanup runs via
        # try/finally so it happens even when the assertion fails.
        shutil.rmtree(local_dir, ignore_errors=True)


# -------------------------------------------------------- review fixes
# Pins for the review round's fixes to unhot()/start_delete() and the
# local_dir make-hot path: the shared artifact-removal helper with its
# policy gate (_remove_hot_local_dir_artifact), the hot-root-FIRST
# ordering of hot_local_dir_copy() (Ponytail N1), the selective
# cold-subtree mirror (F4), config.roots_conflict() (High-2), and the
# offline no-pin message (Security LOW-1).


def test_unhot_poisoned_reserved_local_dir_skips_artifact_removal(
        caplog):
    """Security M-1 fix: a poisoned state.json local_dir that IS a
    reserved hf-ui infrastructure path (config.HF_HOME_COLD) must NOT
    make unhot rmtree it — the new policy gate in the shared
    _remove_hot_local_dir_artifact helper (the L-3/H1 job-time
    re-validation, now applied to the unhot site too) refuses the
    artifact removal with a WARNING (unhot is a synchronous
    request-path op: refuse + skip, never raise) and still settles
    record['hot']=False."""
    victim_dir = config.HF_HOME_COLD
    os.makedirs(victim_dir, exist_ok=True)
    victim = os.path.join(victim_dir, "victim.bin")
    with open(victim, "wb") as f:
        f.write(b"x")

    record = state_mod.new_record(
        id="org--ldpoison1", source="huggingface", name="org/ldpoison1",
        repo_id="org/ldpoison1", status="done", local_dir=victim_dir)
    record["hot"] = True

    with caplog.at_level("WARNING", logger="hf_ui.huggingface"):
        HuggingFaceSource().unhot(record)   # must NOT raise

    assert record["hot"] is False, \
        "the policy refusal must not stop the hot=False settlement"
    assert os.path.isdir(victim_dir) and os.path.isfile(victim), \
        "unhot must not rmtree a reserved infrastructure local_dir"
    assert any("reserved" in m for m in caplog.messages), \
        "the refusal must be logged as a warning"


def test_unhot_equal_roots_self_delete_refusal(monkeypatch, tmp_path):
    """High-2: MODEL_ROOT == HOT_MODEL_ROOT -> the record's own dir is
    its own 'hot copy'; unhot must leave the user's dir intact
    (self-delete refusal — either hot_local_dir_copy's hot-root-first
    derivation returns None or the helper's artifact==local_dir
    equality refusal fires) and still settle record['hot']=False."""
    root = str(tmp_path / "shared-root")
    monkeypatch.setattr(config, "MODEL_ROOT", root)
    monkeypatch.setattr(config, "HOT_MODEL_ROOT", root)
    local_dir = os.path.join(root, "my-model")
    os.makedirs(local_dir, exist_ok=True)
    victim = os.path.join(local_dir, "weights.bin")
    with open(victim, "wb") as f:
        f.write(b"x")

    record = state_mod.new_record(
        id="org--ldself", source="huggingface", name="org/ldself",
        repo_id="org/ldself", status="done", local_dir=local_dir)
    record["hot"] = True

    HuggingFaceSource().unhot(record)

    assert os.path.isfile(victim), \
        "MODEL_ROOT == HOT_MODEL_ROOT: unhot must not rmtree the record's own dir"
    assert record["hot"] is False


def test_start_delete_poisoned_local_dir_still_raises():
    """Pin: unhot's new gate must NOT have weakened delete — the SAME
    poisoned persisted local_dir (reserved config.HF_HOME_COLD) still
    makes start_delete raise RuntimeError with the pre-existing exact
    wording BEFORE any rmtree (strict=True renders the policy refusal
    as the existing raise)."""
    victim_dir = config.HF_HOME_COLD
    os.makedirs(victim_dir, exist_ok=True)
    with open(os.path.join(victim_dir, "victim.bin"), "wb") as f:
        f.write(b"x")

    record = state_mod.new_record(
        id="org--ldpoison2", source="huggingface", name="org/ldpoison2",
        repo_id="org/ldpoison2", status="done", local_dir=victim_dir)

    with pytest.raises(RuntimeError,
                       match=r"refusing to delete .*reserved hf-ui "
                             r"infrastructure path"):
        HuggingFaceSource().start_delete(record)
    assert os.path.isdir(victim_dir), \
        "the refusal must precede every rmtree"


def test_hot_local_dir_copy_hot_root_check_precedes_model_root(
        monkeypatch, tmp_path):
    """Ponytail N1 ordering: when $HOT_MODEL_ROOT is NESTED under
    $MODEL_ROOT, a local_dir under BOTH roots derives NO artifact —
    the hot-root containment is checked FIRST (pre-fix the
    MODEL_ROOT-first check derived a phantom artifact from the hot
    dir's own path)."""
    model_root = str(tmp_path / "models")
    hot_root = os.path.join(model_root, "hot")
    os.makedirs(hot_root, exist_ok=True)
    monkeypatch.setattr(config, "MODEL_ROOT", model_root)
    monkeypatch.setattr(config, "HOT_MODEL_ROOT", hot_root)

    from hf_ui.sources.huggingface import hot_local_dir_copy

    under_both = os.path.join(hot_root, "my-model")
    assert hot_local_dir_copy(under_both) is None, \
        "a local_dir under the (nested) hot root must derive NO artifact"

    # A local_dir strictly under MODEL_ROOT only still derives the
    # mirrored artifact (the escape check still passes).
    assert hot_local_dir_copy(os.path.join(model_root, "plain")) \
        == os.path.join(hot_root, "plain")


def test_hf_make_hot_local_dir_mirrors_only_refs_and_trees(monkeypatch):
    """F4: the mirror step copies ONLY the existing refs/ and trees/
    subtrees of the cold repo dir — a cold repo dir that also holds a
    cache-mode blob store (blobs/) must NOT be mirrored into the hot
    home (TB-scale doubling for a payload local_dir serving never
    reads); a subdir that is absent (trees/) is skipped silently."""
    import huggingface_hub

    sha = "9" * 40
    local_dir, record = _make_local_dir("org/ldselective", sha)
    cold_repo = os.path.join(config.HF_HOME_COLD, "hub",
                             repo_dir_name("org/ldselective"))
    blobs = os.path.join(cold_repo, "blobs", "73")
    os.makedirs(blobs, exist_ok=True)
    with open(os.path.join(blobs, "marker.bin"), "wb") as f:
        f.write(b"blob-bytes")
    trees = os.path.join(cold_repo, "trees")
    os.makedirs(trees, exist_ok=True)
    with open(os.path.join(trees, "some-tree.json"), "w") as f:
        f.write("{}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: local_dir)

    HuggingFaceSource().make_hot(record)

    hot_repo = os.path.join(config.HF_HOME_HOT, "hub",
                            repo_dir_name("org/ldselective"))
    assert os.path.isfile(os.path.join(hot_repo, "refs", "main")), \
        "refs/ must still be mirrored"
    assert os.path.isfile(
        os.path.join(hot_repo, "trees", "some-tree.json")), \
        "trees/ must still be mirrored"
    assert not os.path.exists(os.path.join(hot_repo, "blobs")), \
        "F4: the cache-mode blob store must NOT be mirrored"


def test_hf_make_hot_local_dir_seed_copy_keeps_symlinks(monkeypatch):
    """H1 (themed review): the SEED copytree must pass symlinks=True
    (like BOTH sibling copy sites in huggingface.py). Pre-H1 the
    copytree followed symlinks (the default): a BROKEN symlink in the
    user's model dir hard-failed make_hot for a dir that made-hot
    successfully pre-rework, and a LIVE symlink to a shared weights
    file silently materialized the FULL target into the artifact
    (disk doubling in this project's TB-scale shared-weight
    workflow). With symlinks=True the link is copied AS a link —
    pinned for both shapes: a live link to a file OUTSIDE local_dir
    (no materialization) and a broken link (copied, not followed)."""
    import huggingface_hub

    sha = "e" * 40
    local_dir, record = _make_local_dir("org/ldlink", sha)

    # A file OUTSIDE local_dir (shared weights), linked into it.
    shared = os.path.join(config.MODEL_ROOT, "ld", "shared-weights.bin")
    os.makedirs(os.path.dirname(shared), exist_ok=True)
    with open(shared, "wb") as f:
        f.write(b"shared" * 100)
    os.symlink(shared, os.path.join(local_dir, "shared.safetensors"))
    # A BROKEN link — following it (symlinks=False) is a hard failure.
    os.symlink(os.path.join(local_dir, "no-such-file.bin"),
               os.path.join(local_dir, "broken.safetensors"))

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: local_dir)

    HuggingFaceSource().make_hot(record)

    hot_ld = os.path.join(config.HOT_MODEL_ROOT, "ld", "ldlink")
    live_hot = os.path.join(hot_ld, "shared.safetensors")
    assert os.path.islink(live_hot), \
        "H1: the seed copy must copy the symlink AS a link (symlinks=True)"
    assert os.readlink(live_hot) == shared, \
        "the copied link must keep its original target"
    broken_hot = os.path.join(hot_ld, "broken.safetensors")
    assert os.path.islink(broken_hot), \
        "H1: a broken symlink must be copied as a link, not followed " \
        "(following it hard-failed make_hot pre-H1)"


def test_verify_hot_local_dir_offline_no_pin_sets_message(monkeypatch):
    """Security LOW-1: offline (HF_HUB_OFFLINE=True at call time) + a
    record with NO commit sha -> the branch-name path makes hf
    silently return the existing dir (nothing checked); the record
    must say so in record['message'] instead of settling done in
    silence (exact wording asserted). Round-5 wording fix (H4-e):
    this pin fires the notice via the REF-FILE-MISSING sub-case —
    no refs/<branch> file exists in the HOT repo dir, so the
    asserted parenthetical ('needs the network or a cached
    refs/<branch> + tree listing') reads literally: nothing is
    cached. A poisoned-but-PRESENT ref file (present but its RAW
    value cannot index a cached tree listing) is a different
    sub-case rendering the same shared message — pinned by the
    H2-b siblings
    test_verify_hot_local_dir_offline_trailing_newline_ref_claims_
    skipped and test_verify_hot_local_dir_offline_non_sha_ref_
    claims_skipped."""
    import huggingface_hub
    from huggingface_hub import constants as hf_constants

    local_dir, record = _make_local_dir("org/ldnopin", None)
    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)

    HuggingFaceSource()._verify_hot_local_dir(record, "org/ldnopin",
                                              local_dir, None)

    assert "revision" not in seen, \
        "a sha-less, revision-less record keeps the pre-revision call shape"
    assert record["message"] == (
        "offline: verification pass skipped (no commit sha "
        "on record - branch-name resolution needs the network or "
        "a cached refs/<branch> + tree listing)"), \
        record["message"]


def test_verify_hot_local_dir_offline_check_ran_no_skip_claim(
        monkeypatch):
    """Bugs-replay L2: offline + no commit sha + refs/<revision>
    resolvable in the HOT repo dir + the commit's tree listing
    cached in the hot dir's own .cache -> hf's offline branch-name
    path DID run the presence check (and it passed, since
    snapshot_download returned) — the record must NOT claim the
    pass was skipped. The inverse (refs resolvable but no cached
    listing) keeps the skip message: hf 'does nothing and keeps
    returning the folder as-is' when the listing is uncached."""
    import huggingface_hub
    from huggingface_hub import constants as hf_constants

    sha = "c" * 40
    local_dir, record = _make_local_dir("org/ldran", None, revision="main")
    repo_dir = os.path.join(config.HF_HOME_HOT, "hub",
                           repo_dir_name("org/ldran"))
    refs = os.path.join(repo_dir, "refs")
    os.makedirs(refs, exist_ok=True)
    with open(os.path.join(refs, "main"), "w", encoding="utf-8") as f:
        f.write(sha)
    trees = os.path.join(local_dir, ".cache", "huggingface", "trees")
    os.makedirs(trees, exist_ok=True)
    with open(os.path.join(trees, sha + ".json"), "w") as f:
        f.write("{}")

    def fake_snapshot_download(**kw):
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)

    HuggingFaceSource()._verify_hot_local_dir(record, "org/ldran",
                                              local_dir, None)
    assert not record.get("message"), \
        f"the check ran and passed - no 'skipped' claim expected: " \
        f"{record.get('message')!r}"

    # Inverse: refs resolvable but NO cached listing -> hf did
    # nothing (no check ran) -> the skip message stays.
    os.remove(os.path.join(trees, sha + ".json"))
    record2 = state_mod.new_record(
        id="org--ldran2", source="huggingface", name="org/ldran2",
        repo_id="org/ldran2", status="done", local_dir=local_dir,
        remote_sha=None, revision="main")
    HuggingFaceSource()._verify_hot_local_dir(record2, "org/ldran",
                                              local_dir, None)
    assert "verification pass skipped" in (record2.get("message") or "")


def test_verify_hot_local_dir_offline_revision_none_resolves_main_no_skip_claim(
        monkeypatch):
    """H2-a (themed review): a sha-less, REVISION-LESS record calls
    snapshot_download WITHOUT a revision kwarg (pre-revision call
    shape), and the library resolves that to
    constants.DEFAULT_REVISION ("main") INTERNALLY. The app's
    'did the pass run?' heuristic must treat None as "main" too: when
    the hot repo dir carries refs/main (exact sha, no trailing
    newline — real hf shape) and the commit's tree listing is cached
    in the hot copy's own .cache, hf's presence check genuinely RAN
    (and passed — snapshot_download returned) -> NO skip claim.
    Pre-H2 code never inspected refs when revision was falsy and
    claimed 'pass skipped' dishonestly."""
    import huggingface_hub
    from huggingface_hub import constants as hf_constants

    sha = "7" * 40
    local_dir, record = _make_local_dir("org/ldnone", None)
    repo_dir = os.path.join(config.HF_HOME_HOT, "hub",
                           repo_dir_name("org/ldnone"))
    refs = os.path.join(repo_dir, "refs")
    os.makedirs(refs, exist_ok=True)
    with open(os.path.join(refs, "main"), "w", encoding="utf-8") as f:
        f.write(sha)   # real hf shape: no trailing newline
    trees = os.path.join(local_dir, ".cache", "huggingface", "trees")
    os.makedirs(trees, exist_ok=True)
    with open(os.path.join(trees, sha + ".json"), "w") as f:
        f.write("{}")

    def fake_snapshot_download(**kw):
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)

    HuggingFaceSource()._verify_hot_local_dir(record, "org/ldnone",
                                              local_dir, None)
    assert "verification pass skipped" not in (record.get("message") or ""), \
        f"the check ran (refs/main + listing present) - no skip claim " \
        f"expected: {record.get('message')!r}"


def test_verify_hot_local_dir_offline_trailing_newline_ref_claims_skipped(
        monkeypatch):
    """H2-b (themed review): poisoned ref — a trailing NEWLINE after
    the sha. The library reads refs/<branch> RAW (no strip) and uses
    the value VERBATIM as the tree-listing filename — the trailing
    newline poisons the lookup ("sha\\n.json" misses), so hf's
    presence check is SILENTLY SKIPPED (canary case 6 pins the
    library side). The app's heuristic reads the ref RAW too, and
    this test is NOT the regex-failure path: SHA_RE's '$' matches
    just BEFORE the final newline, so the poisoned value still
    matches (the ref content is a syntactically valid sha). The miss
    is the next step — the RAW value is used verbatim as the
    tree-listing filename, and 'sha\\n.json' does not exist (only
    'sha.json' does) -> ran=False -> 'pass skipped'. Claiming 'ran'
    (and settling done in silence) for such a ref is exactly the
    dishonest-done failure mode this message exists to prevent.
    Pre-H2 code stripped the ref value and would have claimed
    'ran'."""
    import huggingface_hub
    from huggingface_hub import constants as hf_constants

    sha = "9" * 40
    local_dir, record = _make_local_dir("org/ldbadref", None,
                                        revision="main")
    repo_dir = os.path.join(config.HF_HOME_HOT, "hub",
                           repo_dir_name("org/ldbadref"))
    refs = os.path.join(repo_dir, "refs")
    os.makedirs(refs, exist_ok=True)
    with open(os.path.join(refs, "main"), "w", encoding="utf-8") as f:
        f.write(sha + "\n")   # the POISONED shape: trailing newline
    trees = os.path.join(local_dir, ".cache", "huggingface", "trees")
    os.makedirs(trees, exist_ok=True)
    with open(os.path.join(trees, sha + ".json"), "w") as f:
        f.write("{}")

    def fake_snapshot_download(**kw):
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)

    HuggingFaceSource()._verify_hot_local_dir(record, "org/ldbadref",
                                              local_dir, None)
    assert "verification pass skipped" in (record.get("message") or ""), \
        f"the ref the library cannot index must claim skipped: " \
        f"{record.get('message')!r}"


def test_verify_hot_local_dir_offline_non_sha_ref_claims_skipped(
        monkeypatch):
    """H2-b (themed review, round 2): the REGEX-FAILURE path the
    sibling trailing-newline pin does NOT take — refs/main holding a
    NON-SHA value ('not-a-sha') fails the heuristic's SHA_RE check
    outright, so the tree-listing lookup is never even attempted
    (NO trees/ file is created at all) and ran=False -> the same
    'pass skipped' message. (The trailing-newline sibling reaches
    ran=False the other way: its value still matches SHA_RE, and it
    is the RAW-value-as-filename lookup that misses.)"""
    import huggingface_hub
    from huggingface_hub import constants as hf_constants

    local_dir, record = _make_local_dir("org/ldnonsa", None,
                                        revision="main")
    repo_dir = os.path.join(config.HF_HOME_HOT, "hub",
                           repo_dir_name("org/ldnonsa"))
    refs = os.path.join(repo_dir, "refs")
    os.makedirs(refs, exist_ok=True)
    with open(os.path.join(refs, "main"), "w", encoding="utf-8") as f:
        f.write("not-a-sha")

    def fake_snapshot_download(**kw):
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)

    HuggingFaceSource()._verify_hot_local_dir(record, "org/ldnonsa",
                                              local_dir, None)
    assert "verification pass skipped" in (record.get("message") or ""), \
        f"the non-sha ref value must claim skipped: " \
        f"{record.get('message')!r}"


def test_verify_hot_local_dir_honors_include_allow_patterns(monkeypatch):
    """Tests m2: the local_dir verify pass honors the record's include
    file filter — snapshot_download gets allow_patterns = the record's
    include patterns (the same expression as start_download), and None
    when the record has no include (the pre-include call shape)."""
    import huggingface_hub

    local_dir, record = _make_local_dir("org/ldpat", "a" * 40)
    record["include"] = ["*.safetensors"]
    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    HuggingFaceSource()._verify_hot_local_dir(record, "org/ldpat",
                                              local_dir, None)
    assert seen["allow_patterns"] == ["*.safetensors"], seen

    local_dir2, record2 = _make_local_dir("org/ldpat2", "b" * 40)
    seen2 = {}

    def fake_snapshot_download2(**kw):
        seen2.update(kw)
        return local_dir2

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download2)
    HuggingFaceSource()._verify_hot_local_dir(record2, "org/ldpat2",
                                              local_dir2, None)
    assert seen2["allow_patterns"] is None, seen2


def test_config_roots_conflict_matrix(monkeypatch, tmp_path):
    """High-2: config.roots_conflict() — None for distinct sibling
    roots; non-None (a one-line human reason naming the relation) for
    equal roots, HOT nested under MODEL, and MODEL nested under
    HOT."""
    a = str(tmp_path / "a")
    b = str(tmp_path / "b")
    os.makedirs(a)
    os.makedirs(b)

    monkeypatch.setattr(config, "MODEL_ROOT", a)
    monkeypatch.setattr(config, "HOT_MODEL_ROOT", b)
    assert config.roots_conflict() is None, "distinct sibling roots"

    # Equal roots.
    monkeypatch.setattr(config, "HOT_MODEL_ROOT", a)
    assert config.roots_conflict() is not None, "equal roots"

    # HOT nested under MODEL.
    monkeypatch.setattr(config, "HOT_MODEL_ROOT", os.path.join(a, "hot"))
    reason = config.roots_conflict()
    assert reason is not None and "HOT_MODEL_ROOT" in reason \
        and "MODEL_ROOT" in reason, reason

    # MODEL nested under HOT.
    monkeypatch.setattr(config, "MODEL_ROOT", os.path.join(b, "models"))
    monkeypatch.setattr(config, "HOT_MODEL_ROOT", b)
    reason = config.roots_conflict()
    assert reason is not None and "MODEL_ROOT" in reason \
        and "HOT_MODEL_ROOT" in reason, reason


# ----------------------------- review Tests m3 residual-branch pins (make-hot rework)
def test_hf_make_hot_local_dir_mirrors_refs_from_case_variant_cold_dir(
        monkeypatch):
    """Review Tests m3 (i) / R8-F4: the canonical lowercased cold repo
    dir is ABSENT but a case-variant dir exists on disk (an
    original-case download outside hf-ui leaves the dir in its
    original case) -> _seed_hot_local_dir's mirror step resolves the
    variant via _resolve_cold_repo_dir and carries its refs/ into the
    hot home — offline branch-name resolution for a sha-less
    local_dir record depends on exactly this mirror."""
    import huggingface_hub

    sha = "c" * 40
    local_dir, record = _make_local_dir("org/ldvariant", None)

    variant = os.path.join(config.HF_HOME_COLD, "hub",
                           "models--Org--Ldvariant")
    os.makedirs(os.path.join(variant, "refs"), exist_ok=True)
    with open(os.path.join(variant, "refs", "main"), "w",
              encoding="utf-8") as f:
        f.write(sha)

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: local_dir)

    HuggingFaceSource().make_hot(record)

    hot_repo = os.path.join(config.HF_HOME_HOT, "hub",
                            repo_dir_name("org/ldvariant"))
    assert os.path.isfile(os.path.join(hot_repo, "refs", "main")), \
        "the case-variant cold dir's refs/ must be mirrored into the hot home"


def test_verify_hot_local_dir_non_sha_remote_sha_falls_back_to_branch(
        monkeypatch):
    """Review Tests m3 (ii): a poisoned/hand-edited state.json can
    carry a remote_sha that is NOT a commit sha — _verify_hot_local_dir
    must fall through to the record's tracked revision instead of
    passing the poisoned value to snapshot_download as the pin (a
    phantom pin would 'verify' against a commit that never existed)."""
    import huggingface_hub

    local_dir, record = _make_local_dir("org/ldpoisonsha", "d" * 40,
                                        revision="main-gs128")
    record["remote_sha"] = "NOT-A-SHA"

    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    HuggingFaceSource()._verify_hot_local_dir(record, "org/ldpoisonsha",
                                              local_dir, None)

    assert seen.get("revision") == "main-gs128", \
        "the non-sha remote_sha must fall through to the tracked revision"
    assert seen.get("revision") != "NOT-A-SHA"


def test_hot_size_local_dir_self_dir_and_poisoned_value():
    """Review Tests m3 (iii): hot_size() on a local_dir record whose
    dir is ALREADY under $HOT_MODEL_ROOT measures that dir itself
    (approved no-copy design: the record's own dir IS the hot copy —
    there is no separate artifact to measure); a poisoned OUTSIDE-root
    local_dir is unmeasurable -> None (the never-a-fake-0 convention,
    R12-SecL4)."""
    self_dir = os.path.join(config.HOT_MODEL_ROOT, "ldself")
    os.makedirs(self_dir, exist_ok=True)
    with open(os.path.join(self_dir, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 1024)

    rec_self = state_mod.new_record(
        id="org--ldselfsize", source="huggingface", name="org/ldselfsize",
        repo_id="org/ldselfsize", status="done", local_dir=self_dir)
    assert HuggingFaceSource().hot_size(rec_self) == 1024, \
        "a self-dir local_dir record measures its own dir"

    rec_poisoned = state_mod.new_record(
        id="org--ldpoisonsz", source="huggingface", name="org/ldpoisonsz",
        repo_id="org/ldpoisonsz", status="done",
        local_dir="/outside/both/roots")
    assert HuggingFaceSource().hot_size(rec_poisoned) is None, \
        "a poisoned outside-root local_dir is unmeasurable, never a fake 0"


def test_hot_size_null_byte_and_nonstring_local_dir_unmeasurable():
    """Bugs LOW (themed review, round 3): hot_size() on a record whose
    local_dir is a NUL-containing STRING (hand-edited state.json from
    before the load-heal existed) is UNMEASURABLE -> None: the
    derivation helper's NUL guard yields no artifact instead of
    feeding the value to os.path.realpath() (ValueError -> 500 on
    every GET /api/models poll). Non-string local_dir (an int) is the
    sibling class: hot_size's isinstance guard skips the local_dir
    branch entirely (previously TypeError -> 500) and falls back to
    the cache-mode measurement, which is None here (no hot repo
    dir). Neither case raises."""
    rec_null = state_mod.new_record(
        id="org--ldnullsz", source="huggingface", name="org/ldnullsz",
        repo_id="org/ldnullsz", status="done",
        local_dir=os.path.join(config.MODEL_ROOT, "x\x00y"))
    assert HuggingFaceSource().hot_size(rec_null) is None, \
        "a NUL-containing local_dir is unmeasurable (None), never a raise"

    rec_int = state_mod.new_record(
        id="org--ldintld", source="huggingface", name="org/ldintld",
        repo_id="org/ldintld", status="done", local_dir=123)
    assert HuggingFaceSource().hot_size(rec_int) is None, \
        "a non-string local_dir is unmeasurable (None), never a raise"


def test_unhot_with_no_hot_side_artifacts_is_idempotent():
    """Review Tests m3 (iv): unhot on a record whose hot side does not
    exist at all — the hot cache repo dir absent (canonical AND
    case-variant) and the make-hot artifact never created — must not
    raise and still settles hot=False + hot_size_bytes=0, leaving the
    user's local_dir and the cold side intact. The /unhot route has no
    duplicate-click short-circuit (only the busy-status guard), so a
    double unhot reaches exactly this path."""
    local_dir, record = _make_local_dir("org/ldidem", "e" * 40)
    record["hot"] = True
    record["hot_size_bytes"] = 12345

    HuggingFaceSource().unhot(record)   # must NOT raise

    assert record["hot"] is False
    assert record["hot_size_bytes"] == 0
    assert os.path.isfile(os.path.join(local_dir, "weights.safetensors")), \
        "unhot must never remove the record's own local_dir"
    cold_repo = os.path.join(config.HF_HOME_COLD, "hub",
                             repo_dir_name("org/ldidem"))
    assert os.path.isdir(cold_repo), \
        "unhot must never touch the cold side"



def test_hf_make_hot_reserved_artifact_parent_refused():
    """C1 (themed review): local_dir=$MODEL_ROOT/huggingface was
    legal per the entry policy (containment OK, not reserved — only
    $MODEL_ROOT/huggingface/.cache is reserved), but round-2 F1's
    ancestor check now refuses it at entry (kind='reserved_ancestor'
    — Arch Minor 6, round 3), so this test DIRECTLY EXERCISES the
    source-level backstop with a value the entry policy can no
    longer create (a hand-edited state.json record). Its DERIVED
    make-hot artifact $HOT_MODEL_ROOT/huggingface is the PARENT of
    the default HF_HOME_HOT ($HOT_MODEL_ROOT/huggingface/.cache):
    merging model files into it (and a later unhot's rmtree of it)
    would destroy hf-ui's own hot-side infrastructure. make_hot must
    refuse LOUDLY before copying anything — the source-level backstop
    (the job/route-layer check_hot_artifact_destination gates the
    same case on every production path)."""
    local_dir = os.path.join(config.MODEL_ROOT, "huggingface")
    os.makedirs(local_dir, exist_ok=True)
    with open(os.path.join(local_dir, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)
    record = state_mod.new_record(
        id="org--ldreserved", source="huggingface",
        name="org/ldreserved", repo_id="org/ldreserved", status="done",
        local_dir=local_dir, remote_sha="a" * 40, revision=None)

    with pytest.raises(RuntimeError,
                       match="reserved infrastructure path"):
        HuggingFaceSource().make_hot(record)

    # NOTE: the artifact dir itself may exist — make_hot's own
    # hot-home setup creates $HF_HOME_HOT (= $HOT_MODEL_ROOT/
    # huggingface/.cache), whose PARENT is exactly this dir. The C1
    # guarantee is that no USER MODEL FILES were merged into it (and,
    # at the removal sites, that it is never rmtree'd).
    artifact = os.path.join(config.HOT_MODEL_ROOT, "huggingface")
    assert not os.path.exists(os.path.join(artifact, "weights.safetensors")), \
        "the refused seed must not have copied any model file into " \
        "the reserved-adjacent artifact"
    assert not record.get("hot"), \
        "a refused make_hot must not settle hot=True"


def test_remove_hot_artifact_reserved_parent_strict_raises():
    """C1 (themed review): _remove_hot_local_dir_artifact(strict=True)
    — start_delete's arm — refuses LOUDLY when the DERIVED artifact
    would destroy a reserved infrastructure path (local_dir=
    $MODEL_ROOT/huggingface derives artifact $HOT_MODEL_ROOT/
    huggingface, the PARENT of the default HF_HOME_HOT). The local_dir
    itself passes the entry policy; only the derived DESTINATION is
    reserved-adjacent — the containment check alone cannot see this."""
    from hf_ui.local_dir import _remove_hot_local_dir_artifact

    local_dir = os.path.join(config.MODEL_ROOT, "huggingface")
    os.makedirs(local_dir, exist_ok=True)

    with pytest.raises(RuntimeError,
                       match="reserved infrastructure path"):
        _remove_hot_local_dir_artifact("org/x", local_dir, strict=True)


def test_remove_hot_artifact_reserved_parent_nonstrict_warns_and_skips(
        caplog):
    """C1 (themed review): _remove_hot_local_dir_artifact(strict=False)
    — unhot's arm — refuses the same reserved-ancestor artifact by
    LOGGING A WARNING and SKIPPING: the artifact's files SURVIVE
    (unhot still settles hot=False at its call site). This is the arm
    that protects the synchronous unhot request path."""
    from hf_ui.local_dir import _remove_hot_local_dir_artifact

    local_dir = os.path.join(config.MODEL_ROOT, "huggingface")
    os.makedirs(local_dir, exist_ok=True)
    artifact = os.path.join(config.HOT_MODEL_ROOT, "huggingface")
    os.makedirs(artifact, exist_ok=True)
    sentinel = os.path.join(artifact, "sentinel.txt")
    with open(sentinel, "w", encoding="utf-8") as f:
        f.write("data that must survive the refusal")

    with caplog.at_level("WARNING"):
        _remove_hot_local_dir_artifact("org/x", local_dir, strict=False)

    assert os.path.isfile(sentinel), \
        "a non-strict refusal must SKIP the removal (files survive)"
    assert any("reserved infrastructure path" in m for m in caplog.messages), \
        "the non-strict refusal must log the reason"


def test_start_delete_f1_ancestor_of_custom_hf_home_cold_refused(
        monkeypatch):
    """F1 (themed review, round 2): the documented custom-layout probe
    scenario at the rmtree site — HF_HOME_COLD=$MODEL_ROOT/store/
    hf-cache (a documented custom cold cache nested inside an
    ordinary user dir; the config module constant is read at CALL
    time by check_persisted_local_dir's reserved check, so the
    monkeypatch is effective) + local_dir=$MODEL_ROOT/store.
    Pre-F1, every check on the delete path passed (store is strictly
    inside $MODEL_ROOT, not itself reserved), and
    start_delete's rmtree(local_dir) would have DESTROYED the shared
    cold HF home (the sentinel under store/hf-cache is ANOTHER
    record's cold-cache content) and then settled success on a
    delete that tore down hf-ui's own infrastructure. The inverse
    predicate (find_reserved_infra_in on the SOURCE dir, raised
    after the check_persisted_local_dir verdict block and BEFORE the
    first rmtree) must refuse with the reserved-infrastructure
    wording and remove NOTHING."""
    custom_cold = os.path.join(config.MODEL_ROOT, "store", "hf-cache")
    monkeypatch.setattr(config, "HF_HOME_COLD", custom_cold)

    local_dir = os.path.join(config.MODEL_ROOT, "store")
    os.makedirs(local_dir, exist_ok=True)
    sentinel_model = os.path.join(local_dir, "weights.safetensors")
    with open(sentinel_model, "wb") as f:
        f.write(b"x" * 16)
    # The custom cold home's content (ANOTHER record's cold cache) —
    # the rmtree the refusal must prevent.
    sentinel_cold = os.path.join(custom_cold, "hub", "another.bin")
    os.makedirs(os.path.dirname(sentinel_cold), exist_ok=True)
    with open(sentinel_cold, "wb") as f:
        f.write(b"cold cache content that must survive")

    record = state_mod.new_record(
        id="org--f1probe", source="huggingface", name="org/f1probe",
        repo_id="org/f1probe", status="done", local_dir=local_dir)

    with pytest.raises(RuntimeError,
                       match="reserved hf-ui infrastructure path"):
        HuggingFaceSource().start_delete(record)

    assert os.path.isfile(sentinel_model), \
        "the refusal must precede EVERY rmtree (local_dir's own " \
        "files were not removed)"
    assert os.path.isfile(sentinel_cold), \
        "the shared cold HF home's content must survive"
    assert os.path.isdir(local_dir), \
        "local_dir itself must survive the refused delete"


def test_remove_hot_artifact_inside_reserved_strict_raises(monkeypatch):
    """ARM X (themed review, round 2): the 'artifact IS inside a
    reserved path' arm of _remove_hot_local_dir_artifact — sibling
    of the reserved-PARENT arms pinned above. UNREACHABLE under the
    DEFAULT layout: any local_dir that passes the source gate
    derives artifact $HOT_MODEL_ROOT/<relpath>, and getting that
    artifact inside the default HF_HOME_HOT ($HOT_MODEL_ROOT/
    huggingface/.cache) would put the local_dir itself inside the
    default HF_HOME_COLD ($MODEL_ROOT/huggingface/.cache) — which
    the source gate (check_persisted_local_dir's reserved check)
    refuses FIRST. REACHABLE under a CUSTOM layout: with HF_HOME_COLD
    monkeypatched to a disjoint dir, local_dir=
    $MODEL_ROOT/huggingface/.cache/sub passes the source gate and
    its artifact $HOT_MODEL_ROOT/huggingface/.cache/sub sits
    INSIDE the default HF_HOME_HOT -> the strict arm must raise the
    exact reserved wording before any rmtree."""
    from hf_ui.local_dir import _remove_hot_local_dir_artifact

    monkeypatch.setattr(config, "HF_HOME_COLD",
                        os.path.join(config.MODEL_ROOT, "coldcache"))
    local_dir = os.path.join(config.MODEL_ROOT, "huggingface", ".cache",
                            "sub")
    os.makedirs(local_dir, exist_ok=True)
    artifact = os.path.join(config.HOT_MODEL_ROOT, "huggingface",
                           ".cache", "sub")
    os.makedirs(artifact, exist_ok=True)

    with pytest.raises(RuntimeError,
                       match="reserved hf-ui infrastructure path"):
        _remove_hot_local_dir_artifact("org/x", local_dir, strict=True)


def test_remove_hot_artifact_inside_reserved_nonstrict_warns_and_skips(
        monkeypatch, caplog):
    """ARM X (themed review, round 2), non-strict arm (unhot's
    caller): the same custom-layout artifact-inside-reserved case
    must LOG A WARNING and SKIP — the artifact's files SURVIVE
    (unhot still settles hot=False at its call site)."""
    from hf_ui.local_dir import _remove_hot_local_dir_artifact

    monkeypatch.setattr(config, "HF_HOME_COLD",
                        os.path.join(config.MODEL_ROOT, "coldcache"))
    local_dir = os.path.join(config.MODEL_ROOT, "huggingface", ".cache",
                            "sub")
    os.makedirs(local_dir, exist_ok=True)
    artifact = os.path.join(config.HOT_MODEL_ROOT, "huggingface",
                           ".cache", "sub")
    os.makedirs(artifact, exist_ok=True)
    sentinel = os.path.join(artifact, "sentinel.txt")
    with open(sentinel, "w", encoding="utf-8") as f:
        f.write("data that must survive the refusal")

    with caplog.at_level("WARNING"):
        _remove_hot_local_dir_artifact("org/x", local_dir, strict=False)

    assert os.path.isfile(sentinel), \
        "the non-strict ARM-X refusal must SKIP the removal " \
        "(files survive)"
    assert any("reserved hf-ui infrastructure path" in m for m in
               caplog.messages), \
        "the non-strict refusal must log the reason"


def test_hf_make_hot_artifact_inside_reserved_refused(monkeypatch):
    """ARM X (themed review, round 2), SEED site: _seed_hot_local_dir
    refuses to seed INTO an artifact that IS inside a reserved path
    — same custom-layout reachability as the removal-site arm above
    (default layout: the source gate's own reserved check refuses
    the local_dir first; custom layout with disjoint HF_HOME_COLD:
    local_dir=$MODEL_ROOT/huggingface/.cache/sub passes the source
    gate and its artifact $HOT_MODEL_ROOT/huggingface/.cache/sub is
    inside the default HF_HOME_HOT). make_hot must refuse LOUDLY
    before copying anything — the record must not claim hot."""
    monkeypatch.setattr(config, "HF_HOME_COLD",
                        os.path.join(config.MODEL_ROOT, "coldcache"))

    local_dir = os.path.join(config.MODEL_ROOT, "huggingface", ".cache",
                            "sub")
    os.makedirs(local_dir, exist_ok=True)
    with open(os.path.join(local_dir, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)
    record = state_mod.new_record(
        id="org--ldinside", source="huggingface",
        name="org/ldinside", repo_id="org/ldinside", status="done",
        local_dir=local_dir, remote_sha="a" * 40, revision=None)

    with pytest.raises(RuntimeError,
                       match="refusing to seed hot artifact"):
        HuggingFaceSource().make_hot(record)

    artifact = os.path.join(config.HOT_MODEL_ROOT, "huggingface",
                           ".cache", "sub")
    assert not os.path.exists(os.path.join(artifact, "weights.safetensors")), \
        "the refused seed must not have copied any model file"
    assert not record.get("hot"), \
        "a refused make_hot must not settle hot=True"


def test_remove_hot_artifact_nul_and_nonstring_local_dir_noop(monkeypatch,
                                                             tmp_path):
    """Security LOW-2 (themed review, round 4): a NUL-containing or
    NON-STRING persisted local_dir (hand-edited state.json past the
    load-heal) has no derivable artifact —
    _remove_hot_local_dir_artifact must return early (no raise, no
    rmtree anywhere) instead of feeding the value to realpath() (a
    NUL string raises ValueError there) or the path derivation
    (non-str would TypeError). Round 3 added the non-string guard;
    round 4 completes the documented poison class with the NUL
    string — this pin covers both sides of the guard."""
    from hf_ui.local_dir import _remove_hot_local_dir_artifact

    # A user model dir that the early return must leave untouched --
    user_dir = os.path.join(config.MODEL_ROOT, "nul-ld")
    os.makedirs(user_dir, exist_ok=True)
    sentinel = os.path.join(user_dir, "weights.safetensors")
    with open(sentinel, "wb") as f:
        f.write(b"x" * 16)
    # And a would-be artifact dir that must be left untouched too --
    artifact = os.path.join(config.HOT_MODEL_ROOT, "nul-ld")
    os.makedirs(artifact, exist_ok=True)
    artifact_file = os.path.join(artifact, "weights.safetensors")
    with open(artifact_file, "wb") as f:
        f.write(b"x" * 16)

    # NUL string (pre-round-4: ValueError from realpath) ----------
    _remove_hot_local_dir_artifact("org/x", "a\x00b", strict=True)
    # Non-string (round-3 guard) ----------------------------------
    _remove_hot_local_dir_artifact("org/x", 12345, strict=True)

    assert os.path.isfile(sentinel), \
        "the early return must rmtree NOTHING (user dir intact)"
    assert os.path.isfile(artifact_file), \
        "the early return must rmtree NOTHING (artifact dir intact)"


def test_valid_git_ref_name_predicate_arms():
    """Security LOW-3 (themed review, round 4): util.valid_git_ref_name
    is the SINGLE shared owner of the git-ref-shape allowlist (the
    entry point in add_model + the job-time sites in
    sources/huggingface all validate with it). The allowlist's
    documented shape: [A-Za-z0-9._/-]+, no '..', not absolute, <=
    255 chars. The traversal arm ('../x') is pinned at the add route
    in tests/api/test_api_paths.py; this pin covers the remaining
    predicate arms (absolute / length / allowlist charset) plus the
    positive control shapes (a valid sha / branch name / tag)."""
    from hf_ui.util import valid_git_ref_name

    assert valid_git_ref_name("/x") is False, \
        "absolute paths are refused (the refs/<revision> read would " \
        "be rooted, not relative)"
    assert valid_git_ref_name("a" * 256) is False, \
        ">255 chars are refused"
    assert valid_git_ref_name("a$b") is False, \
        "chars outside [A-Za-z0-9._/-] are refused"
    assert valid_git_ref_name("../x") is False, "traversal is refused"
    assert valid_git_ref_name("") is False, "empty is refused"
    assert valid_git_ref_name(None) is False, "None is refused"

    # Positive controls ------------------------------------------
    assert valid_git_ref_name("ab" * 20) is True, \
        "a valid sha shape passes"
    assert valid_git_ref_name("main") is True, "a branch name passes"
    assert valid_git_ref_name("feature/x.y") is True, \
        "nested branch shapes pass"
    assert valid_git_ref_name("v1.0.0") is True, "a tag passes"
    assert valid_git_ref_name("a" * 255) is True, "exactly 255 passes"


def test_valid_git_ref_name_total_over_non_strings():
    """Security LOW-1 (themed review, round 7): hand-edited
    state.json non-string revision values are refused, never
    crashed — the predicate is TOTAL: the isinstance head makes
    int / dict / bytes / None all return False without raising
    (pre-round-7 the truthy non-strings crashed inside the
    predicate — TypeError from len(123), AttributeError from the
    dict's missing startswith, TypeError from
    b"main".startswith("/") — while None already short-circuited
    on bool()). String behavior is unchanged: "main" still
    passes."""
    from hf_ui.util import valid_git_ref_name

    assert valid_git_ref_name(123) is False, \
        "an int revision is refused without raising"
    assert valid_git_ref_name(None) is False, \
        "None is refused without raising"
    assert valid_git_ref_name({"x": 1}) is False, \
        "a dict revision is refused without raising"
    assert valid_git_ref_name(b"main") is False, \
        "bytes are refused without raising"
    assert valid_git_ref_name("main") is True, \
        "string behavior is unchanged (round-4 pin)"


def test_start_download_poisoned_revision_raises_runtime_error():
    """Security LOW-3 (themed review, round 4): a hand-persisted
    traversal-shaped revision (a direct state.json write that
    bypasses entry validation) must raise RuntimeError at the
    job-time guard — BEFORE snapshot_download is invoked (the guard
    fires first, so this pin needs no library fake). The message
    carries the job-time wording ('persisted value; entry
    validation bypassed'), distinct from the entry-time wording."""
    record = state_mod.new_record(
        id="org--poisoned-rev", source="huggingface",
        name="org/poisoned-rev", repo_id="org/poisoned-rev",
        status="pending", revision="../x")
    with pytest.raises(RuntimeError, match="not a valid git ref name"):
        HuggingFaceSource().start_download(record)


def test_verify_hot_local_dir_poisoned_revision_raises_runtime_error():
    """Security LOW-3 (themed review, round 4 fix site; round-5 H4-a
    execution pin): the JOB-TIME revision guard at the
    _verify_hot_local_dir site (huggingface.py ~line 1036) — the
    twin of start_download's guard (pinned in
    test_start_download_poisoned_revision_raises_runtime_error) for
    the VERIFICATION pass: a sha-less record (remote_sha=None/
    absent) with a hand-persisted traversal-shaped revision (a
    direct state.json write bypassing entry validation) must raise
    RuntimeError 'not a valid git ref name' BEFORE snapshot_download
    is invoked (the guard fires first, so this pin needs no library
    fake). A 40-hex remote_sha short-circuits the guard — the sha
    is the semantically safer pin — hence the sha-less record."""
    record = state_mod.new_record(
        id="org--poisoned-verify", source="huggingface",
        name="org/poisoned-verify", repo_id="org/poisoned-verify",
        status="done", revision="../x")
    with pytest.raises(RuntimeError, match="not a valid git ref name"):
        HuggingFaceSource()._verify_hot_local_dir(
            record, "org/poisoned-verify",
            os.path.join(config.HOT_MODEL_ROOT, "poisoned-verify"),
            None)


def test_verify_hot_cache_poisoned_revision_raises_runtime_error():
    """A2 (Security LOW-1, themed review, round 6): the JOB-TIME
    revision guard at the cache-mode VERIFICATION pass —
    _verify_hot_cache (huggingface.py ~line 815) — the third
    snapshot_download(revision=...) site (after start_download, pinned
    in test_start_download_poisoned_revision_raises_runtime_error, and
    _verify_hot_local_dir, pinned in
    test_verify_hot_local_dir_poisoned_revision_raises_runtime_error).
    Unlike its local_dir-mode sibling this pass reads the record's
    revision field VERBATIM — there is no remote_sha sha-
    short-circuit on this site — so a hand-persisted traversal-shaped
    revision (a direct state.json write bypassing entry validation,
    the record carrying NO 40-hex remote_sha) must raise RuntimeError
    'not a valid git ref name' BEFORE snapshot_download is invoked
    (verified by reading the guard's position: the raise precedes the
    call, so this pin needs no library fake and no network)."""
    record = state_mod.new_record(
        id="org--poisoned-cache", source="huggingface",
        name="org/poisoned-cache", repo_id="org/poisoned-cache",
        status="done", revision="../x")
    with pytest.raises(RuntimeError, match="not a valid git ref name"):
        HuggingFaceSource()._verify_hot_cache(
            record, "org/poisoned-cache", None, "local cold copy")


def test_verify_hot_cache_nonstring_revision_raises_runtime_error():
    """Sec LOW-1 (themed review, round 7): a record carrying a
    NON-STRING revision (an int in a hand-edited state.json that
    bypassed entry validation and the load-heal) drives the
    cache-mode verification pass (_verify_hot_cache) to the SAME
    clean RuntimeError "not a valid git ref name" — NOT the
    TypeError pre-round-7 raised from SHA_RE.match on the
    non-string value BEFORE valid_git_ref_name was ever
    consulted. Driven through the same seam as the round-6
    sibling pin for this site (test_verify_hot_cache_poisoned_
    revision_raises_runtime_error) — the guard precedes
    snapshot_download, so no library fake and no network are
    needed. All three revision-guard sites in
    sources/huggingface.py now use this single valid_git_ref_name
    expression shape."""
    record = state_mod.new_record(
        id="org--poisoned-nons", source="huggingface",
        name="org/poisoned-nons", repo_id="org/poisoned-nons",
        status="done", revision=123)
    with pytest.raises(RuntimeError, match="not a valid git ref name"):
        HuggingFaceSource()._verify_hot_cache(
            record, "org/poisoned-nons", None, "local cold copy")


def test_start_download_nul_local_dir_raises_not_usable_path():
    """Security LOW-1 (themed review, round 4 fix site; round-5
    H4-b execution pin): the job-time kind="invalid" (NUL)
    RuntimeError renderings were never driven in the suite — this is
    site (i): start_download's persisted-value re-check refuses a
    NUL-byte local_dir (a direct state.json write bypassing the
    load-heal) with 'not a usable path (invalid bytes in persisted
    value)' BEFORE snapshot_download is invoked (the verdict fires
    on the as-stored value before any library call, so this pin
    needs no library fake)."""
    record = state_mod.new_record(
        id="org--nul1", source="huggingface", name="org/nul1",
        repo_id="org/nul1", status="pending", local_dir="x\x00y")
    with pytest.raises(RuntimeError, match="not a usable path"):
        HuggingFaceSource().start_download(record)


def test_start_delete_nul_local_dir_raises_not_usable_path():
    """Security LOW-1 (themed review, round 4 fix site; round-5
    H4-b execution pin), site (ii): start_delete's require_rm_safe
    gate refuses a NUL-byte local_dir with 'refusing to delete
    ...: not a usable path (invalid bytes in persisted value)'
    BEFORE any rmtree (the verdict fires on the as-stored value,
    so no filesystem is touched and nothing to assert beyond the
    raise)."""
    record = state_mod.new_record(
        id="org--nul2", source="huggingface", name="org/nul2",
        repo_id="org/nul2", status="done", local_dir="x\x00y")
    with pytest.raises(RuntimeError,
                       match="refusing to delete .*not a usable path"):
        HuggingFaceSource().start_delete(record)


def test_seed_hot_local_dir_nul_local_dir_raises_not_usable_path():
    """Security LOW-1 (themed review, round 4 fix site; round-5
    H4-b execution pin), site (iii): _seed_hot_local_dir's
    re-validation refuses a NUL-byte local_dir with 'local_dir ...
    is not a usable path (invalid bytes in persisted value)'
    BEFORE any cold->hot copy is attempted (the verdict fires on
    the as-stored value, before the copytree)."""
    record = state_mod.new_record(
        id="org--nul3", source="huggingface", name="org/nul3",
        repo_id="org/nul3", status="done", local_dir="x\x00y")
    with pytest.raises(RuntimeError, match="not a usable path"):
        HuggingFaceSource()._seed_hot_local_dir(
            record, "x\x00y",
            os.path.join(config.HOT_MODEL_ROOT, "nul3"), None)


def test_start_delete_artifact_side_preflight_refusal(monkeypatch):
    """Tests M3 (themed review, round 4): start_delete's ARTIFACT-side
    pre-rmtree refusal (Security-LOW-1, themed review round 3) — the
    derived artifact's reserved-infrastructure collision is checked
    BEFORE the source-dir rmtree. Reachable only under a CUSTOM
    layout: with HF_HOME_COLD monkeypatched to a disjoint dir,
    local_dir=$MODEL_ROOT/huggingface passes the source-side gate
    (nothing reserved lies under it anymore) and its artifact
    $HOT_MODEL_ROOT/huggingface is the PARENT of the default
    HF_HOME_HOT -> the preflight must raise naming the artifact
    BEFORE any rmtree. (Under the DEFAULT layout the source-side
    gate fires first instead — pinned in
    test_start_delete_default_layout_reserved_ancestor_source_gate.)"""
    monkeypatch.setattr(config, "HF_HOME_COLD",
                        os.path.join(config.MODEL_ROOT, "coldcache-disjoint"))

    local_dir = os.path.join(config.MODEL_ROOT, "huggingface")
    os.makedirs(local_dir, exist_ok=True)
    sentinel = os.path.join(local_dir, "weights.safetensors")
    with open(sentinel, "wb") as f:
        f.write(b"x" * 16)

    record = state_mod.new_record(
        id="org--artpreflight", source="huggingface",
        name="org/artpreflight", repo_id="org/artpreflight",
        status="done", local_dir=local_dir)

    with pytest.raises(RuntimeError, match="refusing to delete") as exc:
        HuggingFaceSource().start_delete(record)

    # The message names the ARTIFACT ($HOT_MODEL_ROOT/huggingface)
    # and the reserved path it would destroy ------------------------
    msg = str(exc.value)
    assert os.path.join(config.HOT_MODEL_ROOT, "huggingface") in msg, \
        f"the refusal must name the artifact dir: {msg!r}"
    assert "it would destroy the reserved infrastructure path" in msg, \
        f"the refusal must say WHAT it would destroy: {msg!r}"

    assert os.path.isfile(sentinel), \
        "the preflight must precede the source-dir rmtree"
    assert os.path.isdir(local_dir), \
        "local_dir itself must survive the refused delete"


def test_start_delete_default_layout_reserved_ancestor_source_gate():
    """Tests M3 (themed review, round 4), DEFAULT layout firing order:
    with local_dir=$MODEL_ROOT/huggingface and the stock layout
    (HF_HOME_COLD=$MODEL_ROOT/huggingface/.cache), the SOURCE-side
    require_rm_safe gate (check_persisted_local_dir's
    reserved_ancestor arm) fires FIRST — its message names the
    user's local_dir and the reserved path under it
    ($MODEL_ROOT/huggingface/.cache = HF_HOME_COLD), and local_dir
    still exists after the raise. This documents the actual firing
    order: in the default layout EVERY value whose derived artifact
    collides with reserved infrastructure is itself reserved or
    reserved-ancestor, so the artifact-side preflight (pinned in
    test_start_delete_artifact_side_preflight_refusal) is unreachable
    there — the arm is live under custom layouts only."""
    local_dir = os.path.join(config.MODEL_ROOT, "huggingface")
    os.makedirs(local_dir, exist_ok=True)
    sentinel = os.path.join(local_dir, "weights.safetensors")
    with open(sentinel, "wb") as f:
        f.write(b"x" * 16)

    record = state_mod.new_record(
        id="org--defaultld", source="huggingface",
        name="org/defaultld", repo_id="org/defaultld",
        status="done", local_dir=local_dir)

    with pytest.raises(RuntimeError, match="refusing to delete") as exc:
        HuggingFaceSource().start_delete(record)

    msg = str(exc.value)
    assert local_dir in msg, \
        f"the source-side gate names the local_dir: {msg!r}"
    assert config.HF_HOME_COLD in msg, \
        f"the message names the reserved path under it: {msg!r}"
    assert os.path.isfile(sentinel), \
        "the refusal must precede EVERY rmtree"
    assert os.path.isdir(local_dir), \
        "local_dir must still exist after the raise"
