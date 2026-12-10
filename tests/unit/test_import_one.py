"""discovery.import_one() — the per-model import core shared by the
single-import route and the import-all background job (round-15 F-6).

Covers the core's contract: HF success (record stamped + settled via
settle_imported), every precondition refusal byte-identical to the old
inline route's error texts (missing repo, bad repo_id shape,
already-tracked HF + Civitai, model_dir validation rejections incl. the
civitai-root escape, unknown source) — now carried as
ImportRefusal(reason + status_code) instead of bare reason strings
(themed review, Arch Medium-4) — the 429-class budget-exhausted answer
(no record written), and the Civitai best-effort remote fetch
(stamped success + failure-keeps-the-record + non-numeric dir makes no
remote call at all).
"""
import os

import pytest

from hf_ui import config, discovery
from hf_ui import state as state_mod
from hf_ui.sources.base import REMOTE_LOOKUP_SEM
from hf_ui.sources.civitai import CivitaiSource


def _seed_hf_cold_cache(repo_id):
    """Create a minimal on-disk cold HF cache repo (cache-mode layout):
    models--<repo>/{refs/main, snapshots/<sha>/m.bin}."""
    sha = "ab" * 20
    base = os.path.join(config.HF_HOME_COLD, "hub",
                        "models--" + repo_id.replace("/", "--"))
    os.makedirs(os.path.join(base, "snapshots", sha), exist_ok=True)
    os.makedirs(os.path.join(base, "refs"), exist_ok=True)
    with open(os.path.join(base, "refs", "main"), "w") as f:
        f.write(sha + "\n")
    with open(os.path.join(base, "snapshots", sha, "m.bin"), "wb") as f:
        f.write(b"x" * 16)
    return base


def _seed_civitai_dir(name, nbytes=32):
    d = os.path.join(config.CIVITAI_DIR_COLD, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w.bin"), "wb") as f:
        f.write(b"x" * nbytes)
    return d


def test_import_one_hf_success_settles_record():
    """HF success path: the record settles exactly like the old inline
    route did — status done, imported message, refs head stamped,
    measured size, upserted into the store."""
    _seed_hf_cold_cache("org/u1")
    st = state_mod.store()
    rec, refusal = discovery.import_one(st, "huggingface", repo_id="org/u1")
    assert refusal is None
    assert rec["id"] == "org--u1"
    assert rec["status"] == "done"
    assert rec["message"] == "imported (pre-existing model)"
    assert rec["remote_sha"] == "ab" * 20
    assert rec["size_bytes"] == 16
    # settle_imported upserts and returns the STORED copy.
    assert st.get("org--u1") is not None
    assert st.get("org--u1")["source"] == "huggingface"


def test_import_one_hf_repo_not_in_cache():
    """Arch m10 refusal: a repo that is not on disk is not importable."""
    rec, refusal = discovery.import_one(state_mod.store(), "huggingface",
                                        repo_id="org/ghost")
    assert rec is None
    assert refusal.reason == "repo org/ghost not found in the local HF cache"
    assert refusal.status_code == 400


def test_import_one_hf_bad_repo_id_shape():
    rec, refusal = discovery.import_one(state_mod.store(), "huggingface",
                                        repo_id="noslash")
    assert rec is None
    assert refusal.reason == "repo_id 'org/repo' required"
    assert refusal.status_code == 400


def test_import_one_hf_already_tracked():
    """Idempotency refusal (409): a second import of the same repo
    must not double-track it."""
    _seed_hf_cold_cache("org/dup")
    st = state_mod.store()
    st.upsert(state_mod.new_record(id="org--dup", name="org/dup",
                                   source="huggingface", repo_id="org/dup",
                                   status="done"))
    rec, refusal = discovery.import_one(st, "huggingface", repo_id="org/dup")
    assert rec is None
    assert refusal.reason == "model already tracked: org--dup"
    assert refusal.status_code == 409


def test_import_one_hf_blank_local_dir_is_required_field_refusal():
    """defensive-branch pin (discovery.py L373): a BLANK local_dir
    ("" or whitespace — what a client sends instead of omitting the
    field) passes import_one's `if local_dir is not None` dispatch
    into the destination-dir branch, where the
    `(local_dir or "").strip() or None` normalization turns it back
    into None -> the exact required-field refusal. (local_dir=None is
    NOT a refusal — it means cache-mode import; that idiom is pinned
    in tests/unit/test_dest_dirs.py.) No record is written."""
    st = state_mod.store()
    rec, refusal = discovery.import_one(st, "huggingface",
                                        repo_id="org/blank", local_dir="   ")
    assert rec is None
    assert refusal.reason == \
        "local_dir is required to import a destination dir"
    assert refusal.status_code == 400
    assert st.get("org--blank") is None
    # The same guard is the direct-call shape (local_dir=None):
    # _import_hf_local_dir() is defensive even though import_one's
    # dispatch only routes non-None local_dir values at it.
    _, refusal2 = discovery._import_hf_local_dir(st, "org/blank", None)
    assert refusal2.reason == \
        "local_dir is required to import a destination dir"
    assert refusal2.status_code == 400
    assert st.get("org--blank") is None


@pytest.mark.parametrize("bad_dir",
                         ["/abs/path", "sub/dir", "..", ".", "4040-ghost"])
def test_import_one_civitai_model_dir_rejections(bad_dir):
    """C1 validation refusals: model_dir must be a single existing
    directory name directly under $MODEL_ROOT/civitai."""
    rec, refusal = discovery.import_one(state_mod.store(), "civitai.com",
                                        model_dir=bad_dir)
    assert rec is None
    assert refusal.reason == ("model_dir must be an existing directory directly "
                              "under $MODEL_ROOT/civitai")
    assert refusal.status_code == 400


def test_import_one_civitai_escape_rejected(tmp_path):
    """A model_dir that RESOLVES outside the cold civitai root (a
    symlink) is rejected even though the join path isdir()s true."""
    outside = tmp_path / "outside"
    outside.mkdir()
    os.makedirs(config.CIVITAI_DIR_COLD, exist_ok=True)
    os.symlink(str(outside),
               os.path.join(config.CIVITAI_DIR_COLD, "9999-escape"))
    rec, refusal = discovery.import_one(state_mod.store(), "civitai.com",
                                        model_dir="9999-escape")
    assert rec is None
    assert refusal.reason == "model_dir escapes the civitai root"
    assert refusal.status_code == 400


def test_import_one_unknown_source():
    rec, refusal = discovery.import_one(state_mod.store(), "torrent.example")
    assert rec is None
    assert refusal.reason == "cannot import source: torrent.example"
    assert refusal.status_code == 400


def test_import_one_civitai_success_stamps_record(monkeypatch):
    """F4: the best-effort fetch stamps the record at import time —
    version id (newest createdAt wins), files list, measured size."""
    _seed_civitai_dir("4242-test-model")
    payload = {
        "id": 4242,
        "createdAt": "2024-03-01T00:00:00Z",
        "modelVersions": [
            {"id": 77, "index": 2, "updatedAt": "2024-03-01T00:00:00Z",
             "files": [{"name": "w.bin", "primary": True, "sizeKB": 1.0,
                        "hashes": {"SHA256": "ab" * 20}}]},
            {"id": 76, "index": 1, "updatedAt": "2024-02-01T00:00:00Z",
             "files": []},
        ],
    }
    monkeypatch.setattr(CivitaiSource, "fetch_model",
                        lambda self, mid: payload)
    st = state_mod.store()
    rec, refusal = discovery.import_one(st, "civitai.com",
                                        model_dir="4242-test-model")
    assert refusal is None
    assert rec["id"] == "civitai-4242-test-model"
    assert rec["status"] == "done"
    assert rec["civitai_version_id"] == 77
    assert rec["remote_version_updated_at"] == "2024-03-01T00:00:00Z"
    assert rec["files"] and rec["files"][0]["api_name"] == "w.bin"
    assert rec["size_bytes"] == 32
    assert st.get("civitai-4242-test-model") is not None


def test_import_one_civitai_fetch_failure_keeps_unresolved_record(monkeypatch):
    """Best-effort contract: a remote failure must NEVER block a local
    import — the record stays tracked (unresolved) and settles on its
    first successful update check instead."""
    _seed_civitai_dir("5555-flaky")

    def boom(self, mid):
        raise RuntimeError("simulated network blip")

    monkeypatch.setattr(CivitaiSource, "fetch_model", boom)
    st = state_mod.store()
    rec, refusal = discovery.import_one(st, "civitai.com",
                                        model_dir="5555-flaky")
    assert refusal is None
    assert rec["id"] == "civitai-5555-flaky"
    assert rec["status"] == "done"
    assert not rec.get("civitai_version_id")
    assert rec["files"] == []
    assert st.get("civitai-5555-flaky") is not None


def test_import_one_civitai_budget_exhausted_is_429_class():
    """R6-P4 (Security M-3): with the shared remote-lookup budget
    exhausted, the core answers the 429-class refusal and writes NO
    record (the upsert happens after the fetch block)."""
    _seed_civitai_dir("6060-busy")
    held = 0
    while REMOTE_LOOKUP_SEM.acquire(blocking=False):
        held += 1
    try:
        st = state_mod.store()
        rec, refusal = discovery.import_one(st, "civitai.com",
                                            model_dir="6060-busy")
        assert rec is None
        assert refusal.reason == ("too many concurrent imports in flight; "
                                  "retry shortly")
        assert refusal.status_code == 429
        assert st.get("civitai-6060-busy") is None
    finally:
        for _ in range(held):
            REMOTE_LOOKUP_SEM.release()


def test_import_one_civitai_non_numeric_dir_makes_no_remote_call(monkeypatch):
    """R8-T3c: a dir without a numeric id prefix cannot be looked up
    remotely — no fetch is attempted, the record still imports
    (civitai_model_id None, slug = the whole dir name)."""
    _seed_civitai_dir("legacy-nodir")
    calls = []
    monkeypatch.setattr(CivitaiSource, "fetch_model",
                        lambda self, mid: calls.append(mid))
    st = state_mod.store()
    rec, refusal = discovery.import_one(st, "civitai.com",
                                        model_dir="legacy-nodir")
    assert refusal is None
    assert calls == []
    assert rec["civitai_model_id"] is None
    assert rec["civitai_version_id"] is None


def test_import_one_civitai_already_tracked():
    """Idempotency refusal (409) on the Civitai side."""
    _seed_civitai_dir("7777-dup")
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="civitai-7777-dup", name="dup", source="civitai.com",
        civitai_model_id=7777, civitai_dir="7777-dup", status="done"))
    rec, refusal = discovery.import_one(st, "civitai.com",
                                        model_dir="7777-dup")
    assert rec is None
    assert refusal.reason == "model already tracked: civitai-7777-dup"
    assert refusal.status_code == 409
