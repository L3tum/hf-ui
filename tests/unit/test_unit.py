"""Unit tests for state, jobs, stats, and source helpers (no network)."""
import os
import threading
import time

import pytest

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.jobs import JobRunner
from hf_ui.sources.base import slugify
from hf_ui.sources.civitai import CivitaiSource
from hf_ui.sources.huggingface import HuggingFaceSource, _downloaded_commit_sha, repo_dir_name
from hf_ui.util import iso_value, now_iso


# ---------------------------------------------------------------- state
def test_state_corrupt_file_is_backed_up():
    path = config.STATE_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("{not valid json!!")
    store = state_mod.StateStore(path)
    assert store.models() == {}
    baks = [p for p in os.listdir(os.path.dirname(path)) if ".corrupt-" in p]
    assert baks, "corrupt state file must be preserved as a .bak"


def test_state_upsert_update_remove_roundtrip(tmp_path):
    d = str(tmp_path)
    path = os.path.join(d, "state.json")
    store = state_mod.StateStore(path)
    rec = state_mod.new_record(id="a--b", source="huggingface", name="a/b")
    store.upsert(rec)
    store.update("a--b", status="done", size_bytes=123)
    assert store.get("a--b")["status"] == "done"
    assert store.get("a--b")["size_bytes"] == 123
    # persistence: a fresh store instance sees the data
    store2 = state_mod.StateStore(path)
    assert store2.get("a--b")["status"] == "done"
    store.remove("a--b")
    assert state_mod.StateStore(path).get("a--b") is None


def test_new_record_has_schema_fields():
    rec = state_mod.new_record(id="x")
    for field in ("source", "files", "hot", "status", "size_bytes",
                  "hot_size_bytes", "remote_sha", "update_available",
                  "last_update_check"):
        assert field in rec


def test_new_record_defaults_note_to_none():
    """Model-note feature: every new record starts without a note
    (None = no note; the UI renders nothing for it)."""
    rec = state_mod.new_record(id="x")
    assert rec["note"] is None


def test_state_update_note_persists_and_roundtrips(tmp_path):
    """Model-note feature: StateStore.update(mid, note=...) is a
    field-level write — it sets/overwrites/clears the note without
    touching other fields, and the value survives a store
    re-instantiation (i.e. is persisted to disk, not just memory)."""
    d = str(tmp_path)
    path = os.path.join(d, "state.json")
    store = state_mod.StateStore(path)
    store.upsert(state_mod.new_record(id="a--b", source="huggingface",
                                      name="a/b"))
    assert store.get("a--b")["note"] is None

    store.update("a--b", note="the good one")
    assert store.get("a--b")["note"] == "the good one"
    assert store.get("a--b")["status"] == "pending", \
        "the field-level update must not touch other fields"

    store.update("a--b", note="replaced")
    assert store.get("a--b")["note"] == "replaced"

    store.update("a--b", note=None)
    assert store.get("a--b")["note"] is None

    store.update("a--b", note="persisted")
    assert state_mod.StateStore(path).get("a--b")["note"] == "persisted"


# ---------------------------------------------------------------- jobs

def test_job_runner_rejects_duplicate_running_key():
    r = JobRunner(max_workers=1)
    gate = threading.Event()
    started = threading.Event()

    def work():
        started.set()
        gate.wait(timeout=5)

    assert r.submit("k", work) is True
    started.wait(timeout=5)
    assert "k" in r.running_keys()
    assert r.submit("k", work) is False      # busy -> skip
    assert r.submit("other", work) is True   # different key -> ok
    gate.set()
    r.shutdown(wait=True)


def test_job_runner_rejects_running_key_and_reuses_completed(monkeypatch):
    """Behavioral contract of submit() (Tests N5: no white-box into
    r._futures/r._lock): a running key is rejected (False); after the
    job finishes the same key is submittable again (finished futures
    are pruned on submit)."""

    r = JobRunner(max_workers=2)
    gate = threading.Event()

    def blocked():
        gate.wait(timeout=5)

    try:
        assert r.submit("k", blocked) is True
        assert r.submit("k", blocked) is False, "running key must be rejected"
        gate.set()
        deadline = time.time() + 5
        while time.time() < deadline and "k" in r.running_keys():
            time.sleep(0.01)
        assert "k" not in r.running_keys()
        # P1-6: no sleep needed here — submit() prunes finished futures
        # under the lock, so once the key is out of running_keys() it is
        # guaranteed reusable.
        assert r.submit("k", lambda: None) is True, \
            "completed key must be reusable"
    finally:
        gate.set()
        r.shutdown(wait=True)


def test_job_runner_submit_after_shutdown_refused():
    """Submit on a shut-down runner returns False (Arch m6 tests
    rely on this refusal path)."""
    from hf_ui.jobs import JobRunner
    r = JobRunner(max_workers=1)
    r.shutdown(wait=True)
    assert r.submit("k-dead", lambda: None) is False


# ---------------------------------------------------------------- stats
def test_iso_value_handles_datetime_and_none():
    from datetime import datetime, timezone

    dt = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert "2024-01-02" in iso_value(dt)
    assert iso_value(None) is None
    # S2 (round 7): the `iso_value("plain") == "plain"` pin went away with
    # the unreachable str(v) branch — callers pass datetimes only.


def test_civitai_record_size_is_cold_only(monkeypatch, tmp_path):
    """H7 contract: record_size() must NOT double-count the hot copy."""

    cold = os.path.join(str(tmp_path), "cold")
    hot = os.path.join(str(tmp_path), "hot")
    model_dir = "55-size-test"
    for base, size in ((cold, 1000), (hot, 2000)):
        d = os.path.join(base, model_dir)
        os.makedirs(d)
        with open(os.path.join(d, "f.bin"), "wb") as f:
            f.write(b"x" * size)
    # Ponytail S2: monkeypatch.setattr, not manual save/restore — a
    # failed assertion mid-try would otherwise leave config mutated.
    monkeypatch.setattr(config, "CIVITAI_DIR_COLD", cold)
    monkeypatch.setattr(config, "CIVITAI_DIR_HOT", hot)
    src = CivitaiSource("https://civitai.com")
    rec = state_mod.new_record(id="civitai-55-size-test", source="civitai.com",
                               name="size-test", civitai_dir=model_dir, hot=True)
    assert src.record_size(rec) == 1000, "must count cold bytes only"
    from hf_ui import sizes
    assert sizes.hot_size(rec) == 2000


# ---------------------------------------------------------------- helpers
def test_slugify_roundtrip():
    assert slugify("My Cool Model (v2)") == "my-cool-model-v2"
    assert slugify("") == "model"  # intentional fallback


def test_repo_dir_name():
    assert repo_dir_name("org/my-model") == "models--org--my-model"


def test_download_commit_sha_from_refs(monkeypatch, tmp_path):
    # _downloaded_commit_sha(repo_id, result): refs/main read from cold cache

    fake_home = str(tmp_path)
    repo_dir = os.path.join(fake_home, "hub", repo_dir_name("org/x"))
    os.makedirs(os.path.join(repo_dir, "refs"))
    sha = "a" * 40
    with open(os.path.join(repo_dir, "refs", "main"), "w") as f:
        f.write(sha + "\n")
    monkeypatch.setattr(config, "HF_HOME_COLD", fake_home)
    assert _downloaded_commit_sha("org/x", "/whatever/path") == sha


def test_fix_shared_blob_links_repairs_outsider_symlinks(monkeypatch, tmp_path):
    """make-hot must repair repo symlinks that resolve outside the repo dir
    (the Xet case: ../../blobs/73/<hash> -> <hot_home>/hub/blobs/73/<hash>)."""

    tmp = str(tmp_path)
    cold_home, hot_home = os.path.join(tmp, "cold"), os.path.join(tmp, "hot")
    cold_hub, hot_hub = os.path.join(cold_home, "hub"), os.path.join(hot_home, "hub")
    hot_repo = os.path.join(hot_hub, "models--org--x")
    os.makedirs(os.path.join(cold_hub, "blobs"))
    os.makedirs(os.path.join(hot_repo, "snapshots", "abc"))
    with open(os.path.join(cold_hub, "blobs", "shared.bin"), "wb") as f:
        f.write(b"shared")
    # relative symlink exactly like the Xet case: resolves to hot_hub/blobs/shared.bin
    link = os.path.join(hot_repo, "snapshots", "abc", "model.safetensors")
    os.symlink(os.path.join("..", "..", "..", "blobs", "shared.bin"), link)
    assert not os.path.exists(link)  # target missing in the hot hub yet

    monkeypatch.setattr(config, "HF_HOME_COLD", cold_home)
    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    src = HuggingFaceSource()
    src._fix_shared_blob_links(hot_repo)
    # After repair the symlink must resolve and stay inside the hot hub
    assert os.path.exists(link)
    target = os.path.realpath(link)
    assert target.startswith(os.path.realpath(hot_hub) + os.sep), \
        f"symlink escapes hot hub: {target}"
    with open(link, "rb") as fh:
        assert fh.read() == b"shared"


def test_fix_shared_blob_links_refuses_outside_hot_hub(caplog, monkeypatch,
                                                        tmp_path):
    """L-NEW-3 refusal branch: a symlink resolving OUTSIDE the hot hub
    root is refused — logged warning, no repair performed, no exception
    (the link stays dangling)."""
    import logging

    tmp = str(tmp_path)
    cold_home, hot_home = os.path.join(tmp, "cold"), os.path.join(tmp, "hot")
    hub_hot = os.path.join(hot_home, "hub")
    hot_repo = os.path.join(hub_hot, "models--org--y")
    os.makedirs(os.path.join(hot_repo, "snapshots", "abc"))
    # Target resolves outside the hot hub root AND does not exist, so the
    # L-NEW-3 guard (not the early "already present" exit) is exercised.
    outside_target = os.path.join(tmp, "outside", "evil.bin")
    link = os.path.join(hot_repo, "snapshots", "abc", "model.safetensors")
    os.symlink(os.path.relpath(outside_target, os.path.dirname(link)), link)

    monkeypatch.setattr(config, "HF_HOME_COLD", cold_home)
    monkeypatch.setattr(config, "HF_HOME_HOT", hot_home)
    src = HuggingFaceSource()
    with caplog.at_level(logging.WARNING, logger="hf_ui.huggingface"):
        src._fix_shared_blob_links(hot_repo)   # must not raise
    assert any("refusing blob repair outside" in m for m in caplog.messages), \
        "L-NEW-3: the refusal must be logged"
    assert not os.path.exists(link), "refused target must not be created"
    assert not os.path.isfile(outside_target)


def test_unhot_with_unsafe_path_raises():
    """C1 guard: an attacker-recorded civitai_dir='..' must be refused."""
    src = CivitaiSource("https://civitai.com")
    rec = state_mod.new_record(id="civitai-unknown-..", source="civitai.com",
                               name="..", civitai_dir="..")
    with pytest.raises(RuntimeError, match="unsafe"):
        src.unhot(rec)
    with pytest.raises(RuntimeError, match="unsafe"):
        src.start_delete(rec)
    # MODEL_ROOT must still exist
    assert os.path.isdir(config.MODEL_ROOT)


def test_hf_start_delete_refuses_outsider_local_dir(tmp_path):
    outsider = str(tmp_path / "should-not-be-deleted")
    rec = state_mod.new_record(id="org--evil", source="huggingface",
                               name="org/evil", repo_id="org/evil",
                               local_dir=outsider)
    os.makedirs(outsider, exist_ok=True)
    with open(os.path.join(outsider, "marker"), "w") as f:
        f.write("x")
    src = HuggingFaceSource()
    with pytest.raises(RuntimeError, match="refusing"):
        src.start_delete(rec)
    assert os.path.isfile(os.path.join(outsider, "marker"))


# ------------------------------------------------------------- update check
# (M5: the positive path)
class _FakeHfApi:
    def __init__(self, sha):
        self._sha = sha

    def repo_info(self, repo_id, timeout=None):
        # timeout kwarg: R12-SecM1 — check_for_updates passes timeout=30.
        from datetime import datetime, timezone
        from types import SimpleNamespace
        return SimpleNamespace(
            sha=self._sha,
            last_modified=datetime(2024, 5, 1, tzinfo=timezone.utc),
        )


def test_update_check_flags_new_version(monkeypatch, tmp_path):
    """M5: remote sha differs from recorded -> update_available=True."""
    import huggingface_hub

    import hf_ui.sources.huggingface as hf_src
    from hf_ui import update_checks

    # Reset the shared client so the patched HfApi is the one used.
    # (Arch Major 1: the client lives in the HF source module now.)
    monkeypatch.setattr(hf_src, "_HF_API", None)
    monkeypatch.setattr(huggingface_hub, "HfApi",
                        lambda token=None: _FakeHfApi("f" * 40))
    rec = state_mod.new_record(id="org--x", source="huggingface",
                               name="org/x", repo_id="org/x",
                               remote_sha="0" * 40)

    path = os.path.join(str(tmp_path), "s.json")
    monkeypatch.setattr(config, "STATE_FILE", path)
    # force a fresh store bound to the temp path — Round-13 (Test M2):
    # monkeypatch.setattr replaces the manual try/finally reset.
    monkeypatch.setattr(state_mod, "_store", state_mod.StateStore(path))
    state_mod.store().upsert(rec)
    update_checks.check_record(rec, "org--x")
    db = state_mod.store().get("org--x")
    assert db["update_available"] is True
    assert db["last_update_check"], "successful check must stamp the throttle"


def test_update_check_network_failure_marks_unknown(monkeypatch):
    import huggingface_hub

    import hf_ui.sources.huggingface as hf_src
    from hf_ui import update_checks

    # Reset the shared client (a previous test may have cached a fake).
    # (Arch Major 1: the client lives in the HF source module now.)
    monkeypatch.setattr(hf_src, "_HF_API", None)

    def boom(token=None):
        raise ConnectionError("no network")

    monkeypatch.setattr(huggingface_hub, "HfApi", boom)
    rec = state_mod.new_record(id="org--y", source="huggingface",
                               name="org/y", repo_id="org/y",
                               remote_sha="0" * 40)
    update_checks.check_record(rec)
    assert rec["update_available"] is None       # "unknown", not an error
    assert rec["last_update_check"] is None      # failed check must NOT stamp throttle


# ---------------------------------------------------------------- check-all throttle (M7)
def test_check_all_throttle_and_force(monkeypatch, tmp_path):
    from hf_ui import workflows

    calls = []
    # Round-13 (Arch Medium-2): 2-arg call (record + store key).
    monkeypatch.setattr(workflows, "check_record",
                        lambda rec, mid, **kw: calls.append(rec["id"]))

    path = os.path.join(str(tmp_path), "s.json")
    import hf_ui.state as s_mod
    # Round-13 (Test M2): monkeypatch.setattr replaces the manual
    # try/finally reset.
    monkeypatch.setattr(s_mod, "_store", state_mod.StateStore(path))
    st = s_mod.store()
    # R6-Arch-1: now_iso() moved to hf_ui.util (leaf clock module).
    recent = now_iso()
    st.upsert(state_mod.new_record(id="m-recent", source="huggingface",
                                   repo_id="a/b", last_update_check=recent))
    st.upsert(state_mod.new_record(id="m-old", source="huggingface",
                                   repo_id="c/d", last_update_check=None))
    workflows.job_check_all(force=False)
    assert calls == ["m-old"], f"throttled model must be skipped: {calls}"
    workflows.job_check_all(force=True)
    assert sorted(calls) == ["m-old", "m-old", "m-recent"], \
        f"force must check everything: {calls}"


# ---------------------------------------------------------------- CRIT-1 regression

def test_is_safe_model_path_rejects_the_roots_themselves():
    """CRIT-1 regression: accepting the managed root itself would let
    start_delete() run rmtree($MODEL_ROOT) — total data loss in one call."""
    from hf_ui.sources.base import is_safe_model_path

    assert not is_safe_model_path(config.MODEL_ROOT)
    assert not is_safe_model_path(config.HOT_MODEL_ROOT)
    assert not is_safe_model_path("/models")
    # Strict containment still works:
    assert is_safe_model_path(os.path.join(config.MODEL_ROOT, "a", "b"))


# ---------------------------------------------------------- sanitize filename (Tests m4 / L-2)

def test_sanitize_filename_rejects_degenerate_names():
    """Remote-supplied '.'/'..'/empty names would place the stream outside
    the model dir — they must be rejected (caller falls back to file-{i})."""
    from hf_ui.sources.civitai import _sanitize_filename

    assert _sanitize_filename("..") is None
    assert _sanitize_filename(".") is None
    assert _sanitize_filename("....") is None
    assert _sanitize_filename("") is None
    assert _sanitize_filename(None) is None
    assert _sanitize_filename("   ") is None
    # Normalization, not rejection:
    assert _sanitize_filename("../etc/passwd") == "_etc_passwd"
    assert _sanitize_filename("a b") == "a_b"
    assert _sanitize_filename(".hidden") == "hidden"
    assert _sanitize_filename("model-v1.safetensors") == "model-v1.safetensors"


def test_sanitize_filename_caps_length_under_fs_limit():
    """Round-14 review: a remote file name longer than the filesystem's
    255-byte limit used to fail the download mid-stream with
    ENAMETOOLONG — the write target is <name>.part (+ a .part.meta
    sidecar), so even a 253-char name was already illegal. Names are
    now truncated to _MAX_FILENAME_BYTES (200 UTF-8 bytes), leaving
    headroom for the .part/.part.meta suffixes and the dedupe -NN.
    Byte-exact, so a multi-byte name truncates to a LEGAL byte length,
    not a legal char count."""
    from hf_ui.sources.civitai import _MAX_FILENAME_BYTES, _sanitize_filename

    ascii_long = "a" * 400 + ".bin"
    out = _sanitize_filename(ascii_long)
    assert out is not None
    # 200 + ".bin" would exceed the cap: the truncation keeps the head.
    assert len(out.encode("utf-8")) <= _MAX_FILENAME_BYTES
    assert out.startswith("a" * 50)
    # Multi-byte name: 300 'ä' chars = 600 UTF-8 bytes -> truncated to
    # <= 200 BYTES (= 100 chars), not 200 chars (= 400 bytes).
    out2 = _sanitize_filename("ä" * 300)
    assert len(out2.encode("utf-8")) <= _MAX_FILENAME_BYTES
    # A normal short name is untouched.
    assert _sanitize_filename("model.safetensors") == "model.safetensors"


# ---------------------------------------------------------- scrub_error (Security L-4 / Tests B1)

def test_error_redaction_replaces_paths_and_secrets(monkeypatch):
    """scrub_error() is pure string scrubbing — pin the contract: known
    paths become $VAR names, the Civitai API key and the HF token never
    survive (L-NEW-5)."""
    from hf_ui import config
    from hf_ui.util import scrub_error

    msg = f"failed inside {config.MODEL_ROOT}/x and {config.HOT_MODEL_ROOT}/y"
    out = scrub_error(msg)
    assert config.MODEL_ROOT not in out
    assert config.HOT_MODEL_ROOT not in out
    assert "$MODEL_ROOT" in out and "$HOT_MODEL_ROOT" in out

    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-token-123")
    out = scrub_error(
        "GET https://civitai.red/api/download/models/42?token=sekrit-token-123")
    assert "sekrit-token-123" not in out
    assert "[REDACTED]" in out
    # Empty key (unset) leaves text untouched:
    monkeypatch.setattr(config, "CIVITAI_API_KEY", "")
    assert scrub_error("token=sekrit-token-123") == "token=sekrit-token-123"

    # L-NEW-5: HF token gets the same treatment (it can leak into HF Hub
    # error messages/URLs just like the Civitai key):
    monkeypatch.setattr(config, "HF_TOKEN", "hf_sekrit_456")
    out = scrub_error("401 Client Error: Authorization: Bearer hf_sekrit_456")
    assert "hf_sekrit_456" not in out
    assert "[REDACTED]" in out
    monkeypatch.setattr(config, "HF_TOKEN", "")
    assert scrub_error("Bearer hf_sekrit_456") == "Bearer hf_sekrit_456"


# ---------------------------------------------------------------- job wrappers (Tests B3)

def test_job_download_drops_result_when_record_removed_mid_job(monkeypatch,
                                                               tmp_path):
    """If the record is removed mid-job the wrapper must NOT resurrect a
    stale copy (regression would bring deleted records back to life)."""

    import hf_ui.state as s_mod
    from hf_ui import workflows
    from hf_ui.sources.huggingface import HuggingFaceSource

    path = os.path.join(str(tmp_path), "s.json")
    # Round-13 (Test M2): monkeypatch.setattr replaces the manual
    # try/finally reset.
    monkeypatch.setattr(s_mod, "_store", state_mod.StateStore(path))
    st = s_mod.store()
    st.upsert(state_mod.new_record(id="org--gone", source="huggingface",
                                   name="org/gone", repo_id="org/gone"))

    def fake_start_download(_self, record, on_progress=None):
        st.remove("org--gone")          # deleted mid-job
        record["status"] = "done"

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                       fake_start_download)
    workflows.job_download("org--gone")
    assert s_mod.store().get("org--gone") is None, \
        "removed record must not be resurrected by the job's final write"


def test_job_download_persists_error_status_on_failure(monkeypatch, tmp_path):
    """A failed download must leave the record recoverable (status=error,
    not stuck busy) — the CRIT-2-style permanent-deadlock regression."""

    import hf_ui.state as s_mod
    from hf_ui import workflows
    from hf_ui.sources.huggingface import HuggingFaceSource

    path = os.path.join(str(tmp_path), "s.json")
    # Round-13 (Test M2): monkeypatch.setattr replaces the manual
    # try/finally reset.
    monkeypatch.setattr(s_mod, "_store", state_mod.StateStore(path))
    s_mod.store().upsert(state_mod.new_record(
        id="org--fail", source="huggingface", name="org/fail",
        repo_id="org/fail"))

    def fake_start_download(_self, record, on_progress=None):
        raise RuntimeError("simulated network failure")

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                       fake_start_download)
    workflows.job_download("org--fail")
    rec = s_mod.store().get("org--fail")
    assert rec["status"] == "error"
    assert "simulated network failure" in rec["message"]


# ---------------------------------------------------------------- update check (Tests B2)
# NOTE: respx only intercepts httpx transports; the Civitai check now
# goes through CivitaiSource._api_get -> hf_ui.sources.civitai.session,
# so these tests monkeypatch that shared session's .get().


class _FakeResponse:
    def __init__(self, json_body=None, exc=None):
        self._json = json_body
        self._exc = exc

    def raise_for_status(self):
        if self._exc is not None:
            raise self._exc

    def json(self):
        return self._json


def test_check_civitai_flags_updated_version(monkeypatch):
    """The headline update-badge path for Civitai models: remote updatedAt
    differs from the recorded one -> update_available=True.

    Bugs HIGH-2: the payload faked here is the MODEL payload
    (GET /api/v1/models/{id}) — the check fetches the model once and
    diffs the LATEST version (newest createdAt) against the record.
    """
    from hf_ui import update_checks
    from hf_ui.sources.civitai import session as civ_session

    rec = state_mod.new_record(
        id="civitai-42-x", source="civitai.com", name="x",
        civitai_model_id=42, civitai_version_id=7,
        remote_version_updated_at="2024-01-01T00:00:00Z",
        files=[{"name": "m.safetensors", "api_name": "m.safetensors",
                "sha256": "ab" * 32, "size_bytes": 1000}])
    monkeypatch.setattr(civ_session, "get",
                        lambda *a, **k: _FakeResponse(json_body={
                            "id": 42,
                            "modelVersions": [{
                                "id": 7, "index": 1,
                                "createdAt": "2024-02-01T00:00:00Z",
                                "updatedAt": "2024-06-01T00:00:00Z",
                                "files": [{"name": "m.safetensors",
                                           "primary": True,
                                           "hashes": {"SHA256": "ab" * 32},
                                           "sizeKB": 1000 / 1024}],
                            }],
                        }))
    update_checks.check_record(rec)
    assert rec["update_available"] is True
    assert rec["last_update_check"] is not None


def test_check_civitai_same_version_no_update(monkeypatch):
    from hf_ui import update_checks
    from hf_ui.sources.civitai import session as civ_session

    rec = state_mod.new_record(
        id="civitai-42-x", source="civitai.com", name="x",
        civitai_model_id=42, civitai_version_id=7,
        remote_version_updated_at="2024-01-01T00:00:00Z",
        files=[{"name": "m.safetensors", "api_name": "m.safetensors",
                "sha256": "ab" * 32, "size_bytes": 1000}])
    monkeypatch.setattr(civ_session, "get",
                        lambda *a, **k: _FakeResponse(json_body={
                            "id": 42,
                            "modelVersions": [{
                                "id": 7, "index": 1,
                                "createdAt": "2024-01-01T00:00:00Z",
                                "updatedAt": "2024-01-01T00:00:00Z",
                                "files": [{"name": "m.safetensors",
                                           "primary": True,
                                           "hashes": {"SHA256": "ab" * 32},
                                           "sizeKB": 1000 / 1024}],
                            }],
                        }))
    update_checks.check_record(rec)
    assert rec["update_available"] is False


def test_check_civitai_network_failure_marks_unknown(monkeypatch):
    """Network failure -> update_available=None (never True/False).
    Bugs HIGH-2 contract: a failed check must NOT stamp the throttle."""
    import requests

    from hf_ui import update_checks
    from hf_ui.sources.civitai import session as civ_session

    rec = state_mod.new_record(
        id="civitai-42-x", source="civitai.com", name="x",
        civitai_model_id=42, civitai_version_id=7,
        remote_version_updated_at="2024-01-01T00:00:00Z", files=[])
    monkeypatch.setattr(civ_session, "get",
                        lambda *a, **k: (_ for _ in ()).throw(
                            requests.exceptions.ConnectionError("no network")))
    update_checks.check_record(rec)
    assert rec["update_available"] is None
    assert rec["last_update_check"] is None
    assert rec["last_update_check"] is None   # failed check must not stamp the throttle


# ---------------------------------------------------------------- hf_repo_size (Tests M2)

def test_hf_repo_size_counts_shared_blobs_once(tmp_path):
    """Two snapshot files symlinking the same blob are counted once.

    Round-13 (H-2): resolved-dir signature — the repo dir is derived
    via hf_repo_cache_dir(home, repo_id), which this test's layout
    (hub/models--org--shared) matches exactly."""
    from hf_ui.sources.huggingface import hf_repo_cache_dir

    home = str(tmp_path)
    repo_id = "org/shared"
    head = "ab" * 20
    repo_dir = tmp_path / "hub" / "models--org--shared"
    blobs = repo_dir / "blobs"
    blobs.mkdir(parents=True)
    blob = blobs / "blob1"
    blob.write_bytes(b"0" * 100)
    snap = repo_dir / "snapshots" / head
    snap.mkdir(parents=True)
    (snap / "a.safetensors").symlink_to(blob)
    (snap / "b.safetensors").symlink_to(blob)    # same blob, second reference
    (snap / "c.safetensors").write_bytes(b"1" * 50)
    # Round-13 (H-3): hf_repo_size lives in sources/huggingface.py;
    # the stats façade no longer re-exports it.
    from hf_ui.sources.huggingface import hf_repo_size
    assert hf_repo_size(hf_repo_cache_dir(home, repo_id), head) == 150


# ---------------------------------------------------------------- _discover (Tests M1)

def test_discover_finds_untracked_models_on_disk():
    """_discover() reports on-disk models absent from state.

    R12-ArchM2: the function moved out of server.py (transport)
    into hf_ui/discovery.py — behavior unchanged (plus Perf M-2's
    TTL-cached listings)."""
    from hf_ui import discovery

    # HF side: untracked repo cache dir
    repo_cache = os.path.join(config.HF_HOME_COLD, "hub", "models--org--untrk")
    os.makedirs(os.path.join(repo_cache, "snapshots", "ab" * 20), exist_ok=True)
    with open(os.path.join(repo_cache, "snapshots", "ab" * 20,
                           "w.safetensors"), "wb") as f:
        f.write(b"x" * 10)
    # Civitai side
    civ = os.path.join(config.CIVITAI_DIR_COLD, "99-untracked")
    os.makedirs(civ, exist_ok=True)
    with open(os.path.join(civ, "m.safetensors"), "wb") as f:
        f.write(b"y" * 10)

    disc = discovery.discover_untracked(set(), set())
    hf_ids = {d["repo_id"] for d in disc if d["source"] == "huggingface"}
    civ_dirs = {d.get("model_dir") for d in disc if d["source"] == "civitai.com"}
    assert "org/untrk" in hf_ids
    assert "99-untracked" in civ_dirs
    untrk = next(d for d in disc if d.get("model_dir") == "99-untracked")
    assert untrk["model_id"] == 99
    assert untrk["size_bytes"] == 10


# ---------------------------------------------------------------- record_id_for (S3 / m8)

def test_record_id_for_single_owner():
    # R12-ArchM2: record_id_for moved out of server.py into
    # hf_ui.records (the schema/identity module).
    from hf_ui.records import record_id_for

    assert record_id_for("huggingface", repo_id="org/repo") == "org--repo"
    assert (record_id_for("civitai.com", civitai_model_id=42,
                          slug="cool-model") == "civitai-42-cool-model")
    assert record_id_for("civitai.red", slug="x") == "civitai-unknown-x"
