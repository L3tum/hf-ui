"""Library-semantics canary (Arch M-2): the REAL huggingface_hub offline
local_dir-mode snapshot_download.

This file pins huggingface_hub 1.31.0's REAL offline local_dir-mode
`snapshot_download` semantics against the actual installed library — no
monkeypatching of snapshot_download/HfApi/http internals other than the
offline flag. The app's offline make-hot semantics for sha-pinned records
(hf_ui/sources/huggingface.py) depend on exactly this behavior:

  * revision=<40-hex sha> + local_dir mode: the tree listing at
    local_dir/.cache/huggingface/trees/<sha>.json enumerates the files;
  * offline, files present on disk are accepted as-is (content
    UNVERIFIED);
  * offline, a listed file missing from the dir raises
    huggingface_hub.errors.LocalEntryNotFoundError with a GENERIC message
    that does NOT name the missing file;
  * no tree listing at all -> the listing fetch requires network ->
    OfflineModeIsEnabled (a ConnectionError subclass) propagates — NOT a
    silent pass.

The BRANCH-NAME offline path (revision="main", not a sha) — what
sha-less records hit through the app's offline make-hot verification —
resolves the commit from the hub cache's own refs/<branch> file:

  * revision=None is resolved to constants.DEFAULT_REVISION ("main")
    INSIDE snapshot_download before any resolution happens;
  * refs/<branch> is read RAW (f.read(), no strip) and the value is used
    VERBATIM as the tree-listing filename (trees/<value>.json) under the
    local_dir's OWN .cache/huggingface — a trailing newline poisons the
    lookup ("sha\\n.json" misses);
  * listing found + a listed file missing -> IncompleteSnapshotError
    NAMING the missing file(s) (up to 3) + snapshot_path attribute =
    the local_dir;
  * listing NOT found (no refs file, or the raw ref value fails the
    filename lookup) -> snapshot_download logs a warning and returns
    the existing local_dir UNCHANGED — nothing checked, NO exception
    (cases 5 and 6 pin both arms of this silent pass).

On a future huggingface_hub version change that alters any of these
semantics, this test fails LOUDLY and the app's offline make-hot
semantics must be re-verified (and the e2e fake in
tests/e2e/test_e2e_offline.py re-checked) before upgrading.

Fully offline: the offline flag makes any HTTP request raise
OfflineModeIsEnabled at the event-hook layer, so no network access is
possible. The fake hub cache dir is passed explicitly as cache_dir=, so
nothing touches the real ~/.cache either.
"""
import hashlib
import json

import huggingface_hub.constants as hf_constants
import pytest
from huggingface_hub import errors as hf_errors
from huggingface_hub import snapshot_download

# Fixed 40-hex revision (any valid sha works — offline, nothing is
# resolved against the Hub; the value only selects the listing filename).
PINNED_SHA = "0123456789abcdef0123456789abcdef01234567"

CONFIG_CONTENT = b'{"model_type": "canary"}\n'
# Deterministic "weights" content: a few hundred bytes.
MODEL_CONTENT = bytes(range(256)) * 2  # 512 bytes
CONFIG_BLOB_ID = "ab" * 20
MODEL_BLOB_ID = "cd" * 20


@pytest.fixture
def offline(monkeypatch):
    """Force offline mode via the constant the request-time hook reads.

    Mechanism verified empirically against the installed 1.31.0 source:
    constants.py:192 binds HF_HUB_OFFLINE from the env at IMPORT time,
    but constants.is_offline_mode() (constants.py:211) returns that
    module attribute at CALL time, and utils/_http.py's
    hf_request_event_hook() — installed on every session via
    event_hooks={"request": [hf_request_event_hook]} — calls
    constants.is_offline_mode() on every request and raises
    OfflineModeIsEnabled. Patching the module attribute therefore takes
    effect at request time with no env change; monkeypatch.setenv would
    NOT work (the constant is not re-read from os.environ after import).
    """
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)


@pytest.fixture
def hf_cache_dir(tmp_path):
    """Fake HF hub cache dir — passed explicitly as cache_dir= so the
    test never touches the real ~/.cache/huggingface."""
    d = tmp_path / "hub-cache"
    d.mkdir()
    return d


def _tree_listing() -> dict:
    """Real-format tree listing, as written by
    huggingface_hub._tree_cache.write_tree_cache. TreeCacheEntry.from_json
    REQUIRES 'size' and 'blob_id' (KeyError -> whole listing treated as
    ABSENT with a warning); 'lfs_sha256'/'lfs_size' are the LFS keys."""
    return {
        "format_version": 1,
        "files": {
            "config.json": {
                "size": len(CONFIG_CONTENT),
                "blob_id": CONFIG_BLOB_ID,
            },
            "model.safetensors": {
                "size": len(MODEL_CONTENT),
                "blob_id": MODEL_BLOB_ID,
                "lfs_sha256": hashlib.sha256(MODEL_CONTENT).hexdigest(),
                "lfs_size": len(MODEL_CONTENT),
            },
        },
    }


def _populate(local_dir, *, listing: bool = True) -> None:
    """Write the two repo files into local_dir (+ the tree listing)."""
    (local_dir / "config.json").write_bytes(CONFIG_CONTENT)
    (local_dir / "model.safetensors").write_bytes(MODEL_CONTENT)
    if listing:
        trees = local_dir / ".cache" / "huggingface" / "trees"
        trees.mkdir(parents=True)
        (trees / f"{PINNED_SHA}.json").write_text(
            json.dumps(_tree_listing()), encoding="utf-8"
        )


def _download(hf_cache_dir, local_dir, revision=PINNED_SHA) -> str:
    """Call the REAL snapshot_download exactly the way the app's
    _verify_hot_local_dir does (sha revision + local_dir mode). A
    REGEX_COMMIT_HASH revision short-circuits commit_hash resolution, so
    NO api.repo_info call is made on this path (observed: no such
    request/exception). revision="main" exercises the BRANCH-NAME
    offline path instead: api.repo_info raises OfflineModeIsEnabled
    (caught, api_call_error set), then commit_hash comes from the hub
    cache's refs/<branch> file."""
    return snapshot_download(
        repo_id="canary/repo",
        revision=revision,
        cache_dir=str(hf_cache_dir),
        local_dir=str(local_dir),
    )


def _write_ref(hf_cache_dir, branch: str, value: str) -> None:
    """Write <cache>/models--canary--repo/refs/<branch> with EXACTLY
    `value` (no newline added here — callers control the bytes; real
    hf writes refs via write_text(commit_hash), i.e. NO trailing
    newline). NOTE: _download passes cache_dir= directly (no "/hub"
    suffix, unlike the app which passes $HF_HOME_HOT/hub), so the
    storage folder is <cache_dir>/models--canary--repo (repo_folder_name).
    """
    refs = hf_cache_dir / "models--canary--repo" / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / branch).write_text(value, encoding="utf-8")


def test_offline_complete_dir_is_accepted_as_is(
    offline, hf_cache_dir, tmp_path
):
    """Case 1 (complete dir): all listed files present ->
    snapshot_download succeeds offline and returns the local_dir. The
    files are accepted as-is with no content verification."""
    local_dir = tmp_path / "model-dir-complete"
    local_dir.mkdir()
    _populate(local_dir)

    result = _download(hf_cache_dir, local_dir)

    # Library contract (_snapshot_download.py:546): returns
    # str(os.path.realpath(local_dir)) — under pytest's tmp_path (no
    # symlink layer) that is str(local_dir) itself.
    assert result == str(local_dir)


def test_offline_missing_file_raises_generic_local_entry_not_found(
    offline, hf_cache_dir, tmp_path
):
    """Case 2 (one file missing): model.safetensors deleted from a fresh
    local_dir -> LocalEntryNotFoundError whose message does NOT name the
    missing file (pins the generic-message semantics the app's offline
    make-hot error path relies on)."""
    local_dir = tmp_path / "model-dir-missing"
    local_dir.mkdir()
    _populate(local_dir)
    (local_dir / "model.safetensors").unlink()

    with pytest.raises(hf_errors.LocalEntryNotFoundError) as excinfo:
        _download(hf_cache_dir, local_dir)

    msg = str(excinfo.value)
    assert "model.safetensors" not in msg  # filename is NOT in the message
    # The exact generic message emitted by _raise_on_head_call_error
    # (file_download.py, offline branch) as of 1.31.0:
    assert "cannot find the requested files in the local cache" in msg


def test_offline_no_tree_listing_raises_offline_mode_is_enabled(
    offline, hf_cache_dir, tmp_path
):
    """Case 3 (no tree listing at all): fresh local_dir with the files
    but NO .cache/huggingface/trees dir -> the listing fetch
    (api.list_repo_tree) needs the network -> OfflineModeIsEnabled
    PROPAGATES (snapshot_download raises the ConnectionError subclass,
    it does NOT silently pass). Observed empirically: the exact class
    raised is OfflineModeIsEnabled itself (not a LocalEntryNotFoundError
    or other wrap) with the event-hook message below."""
    local_dir = tmp_path / "model-dir-nolist"
    local_dir.mkdir()
    _populate(local_dir, listing=False)

    with pytest.raises(hf_errors.OfflineModeIsEnabled) as excinfo:
        _download(hf_cache_dir, local_dir)

    # Exact class observed as of 1.31.0: OfflineModeIsEnabled
    # (subclass of ConnectionError), raised by hf_request_event_hook.
    assert type(excinfo.value) is hf_errors.OfflineModeIsEnabled
    msg = str(excinfo.value)
    # Event-hook message (utils/_http.py):
    assert "offline mode is enabled" in msg
    # Observed URL in the message is the api.list_repo_tree listing
    # endpoint -> the failure is the listing fetch itself, not some
    # later repo_info/file call.
    assert "/tree/" + PINNED_SHA in msg


def test_offline_branch_name_cached_listing_missing_file_raises_incomplete_snapshot(
    offline, hf_cache_dir, tmp_path
):
    """Case 4 (branch-name offline, listing cached, file missing):
    revision="main" (a BRANCH NAME) + refs/main = the exact sha + the
    tree listing cached in local_dir's OWN .cache/huggingface/trees/ +
    model.safetensors missing from the dir -> the presence check RUNS
    and fails with IncompleteSnapshotError — which, unlike case 2's
    sha-pinned GENERIC LocalEntryNotFoundError message, NAMES the
    missing file and carries the snapshot_path attribute (= the
    local_dir). This is the 'the check actually ran and failed' arm of
    the branch-name offline path."""
    local_dir = tmp_path / "model-dir-branch-missing"
    local_dir.mkdir()
    _populate(local_dir)
    (local_dir / "model.safetensors").unlink()
    _write_ref(hf_cache_dir, "main", PINNED_SHA)

    with pytest.raises(hf_errors.IncompleteSnapshotError) as excinfo:
        _download(hf_cache_dir, local_dir, revision="main")

    msg = str(excinfo.value)
    # IncompleteSnapshotError (errors.py) carries snapshot_path — the
    # local_dir the incomplete snapshot lives in.
    assert excinfo.value.snapshot_path == str(local_dir)
    # _raise_if_incomplete_snapshot (1.31.0) names up to 3 missing files:
    assert "model.safetensors" in msg
    assert "is incomplete" in msg
    # Offline reason arm: api_call_error was the OfflineModeIsEnabled
    # raised by the repo_info attempt.
    assert "The Hub could not be reached (OfflineModeIsEnabled" in msg


def test_offline_branch_name_no_listing_silently_returns_existing_dir(
    offline, hf_cache_dir, tmp_path
):
    """Case 5 (branch-name offline, NO listing anywhere): revision="main"
    + refs/main = the exact sha + all files present + NO
    .cache/huggingface/trees listing -> read_tree_cache returns None ->
    _raise_if_incomplete_snapshot 'cannot tell, so do nothing' ->
    snapshot_download logs a warning and returns the existing local_dir
    UNCHANGED with NO exception. Nothing was checked — this is the
    silent-pass the app's 'did the pass run?' heuristic must detect."""
    local_dir = tmp_path / "model-dir-branch-nolist"
    local_dir.mkdir()
    _populate(local_dir, listing=False)
    _write_ref(hf_cache_dir, "main", PINNED_SHA)

    result = _download(hf_cache_dir, local_dir, revision="main")

    assert result == str(local_dir)


def test_offline_branch_name_ref_trailing_newline_silently_returns_existing_dir(
    offline, hf_cache_dir, tmp_path
):
    """Case 6 (branch-name offline, POISONED ref): revision="main" +
    refs/main = sha + "\\n" (deliberate trailing newline) + the listing
    IS cached at trees/<sha>.json + model.safetensors missing -> the
    library reads the ref RAW and uses the value verbatim as the
    listing filename ("sha\\n.json" misses) -> 'cannot tell, so do
    nothing' -> the existing local_dir is returned WITHOUT raising,
    even though a clean ref would have raised IncompleteSnapshotError
    (case 4). This pins the EXACT input the app-side heuristic (which
    reads the ref file raw) must treat as 'the check never ran'."""
    local_dir = tmp_path / "model-dir-branch-badref"
    local_dir.mkdir()
    _populate(local_dir)
    (local_dir / "model.safetensors").unlink()
    _write_ref(hf_cache_dir, "main", PINNED_SHA + "\n")

    result = _download(hf_cache_dir, local_dir, revision="main")

    # No exception — the presence check silently never ran.
    assert result == str(local_dir)
