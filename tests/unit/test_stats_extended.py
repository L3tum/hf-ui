"""P1-2/P1-3/P1-4: unit gaps in stats.py — TTL semantics, Civitai
change detection, and size edge cases.
"""
import os
import time

import hf_ui.sources.civitai as civ
from hf_ui import stats
from hf_ui.sources.civitai import CivitaiSource


# ------------------------------------------------------------------ P1-2: TTL
def test_ttl_lookup_hit_before_expiry():
    stats._ttl_store("k-hit", 42)
    assert stats._ttl_lookup("k-hit", stats.DISCOVER_TTL_SECONDS) == 42


def test_ttl_lookup_miss_after_expiry(monkeypatch):
    """A cache entry older than the requested TTL is a miss."""
    stats._ttl_store("k-expire", 42)
    _real_time = time.time
    monkeypatch.setattr(
        stats.time, "time",
        lambda: _real_time() + stats.DISCOVER_TTL_SECONDS + 1)
    assert stats._ttl_lookup("k-expire", stats.DISCOVER_TTL_SECONDS) is None


def test_ttl_cache_no_speculative_eviction():
    """N3 (Ponytail): the former >512 evict-oldest pass was speculative —
    the cache is bounded by the number of model dirs on disk, which a
    LAN tool does not have thousands of. Entries are simply stored."""
    for i in range(600):
        stats._ttl_store(("flood", i), i)
    assert len([k for k in stats._discover_cache if k[0] == "flood"]) == 600
    stats._discover_cache.clear()


def test_poll_size_ttl_exceeds_ui_active_poll_interval():
    """Perf Major 2 guard: POLL_SIZE_TTL_SECONDS MUST stay strictly above
    the UI active-poll interval (5000 ms = POLL_ACTIVE_MS in
    hf_ui/static/index.html). At TTL == interval a read-only cache hit
    never refreshes its timestamp, so the entry is always expired by the
    next poll -> a full directory walk per cycle for the duration of any
    download (the stat storm this constant exists to prevent). The TTL
    tests above age entries by the constant and pass at ANY value — this
    assertion pins the documented invariant itself.

    The UI constant is read from the real file (the old hardcoded copy
    drifted from the source and would silently let the invariant rot —
    pin-test culture: the pin must track the source of truth)."""
    import re

    html = os.path.join(os.path.dirname(__file__), "..", "..",
                       "hf_ui", "static", "index.html")
    with open(os.path.abspath(html)) as f:
        m = re.search(r"POLL_ACTIVE_MS\s*=\s*(\d+)", f.read())
    assert m, "POLL_ACTIVE_MS must be defined in hf_ui/static/index.html"
    POLL_ACTIVE_MS = int(m.group(1))
    assert stats.POLL_SIZE_TTL_SECONDS * 1000 > POLL_ACTIVE_MS


# ------------------------------------------------- P1-3: civitai change detection
# Bugs HIGH-2: the check moved onto the source —
# CivitaiSource(base).check_for_updates(rec) fetches the MODEL payload
# (GET /api/v1/models/{id}; the payload already carries modelVersions)
# via hf_ui.sources.civitai.session and diffs the latest version against
# the recorded `files` list + updatedAt.
class _FakeModelResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _pin_model(monkeypatch, version_payload):
    def fake_get(url, **kw):
        assert "/api/v1/models/42" in url
        return _FakeModelResponse({"id": 42, "modelVersions": [
            {"id": 1, "index": 1, **version_payload}]})
    monkeypatch.setattr(civ.session, "get", fake_get)


def _version_payload(files, updated_at="2024-02-01T00:00:00Z"):
    return {"updatedAt": updated_at, "files": files}


def _civ_source():
    return CivitaiSource("https://civitai.com")


def test_check_civitai_new_file_detected(monkeypatch):
    rec = {"civitai_model_id": 42, "civitai_version_id": 1,
           "files": [{"api_name": "old.bin", "size_bytes": 1024,
                      "sha256": "aa"}]}
    _pin_model(monkeypatch, _version_payload([
        {"name": "old.bin", "primary": True, "sizeKB": 1.0,
         "hashes": {"SHA256": "aa"}},
        {"name": "new.bin", "primary": True, "sizeKB": 2.0,
         "hashes": {"SHA256": "bb"}}]))
    _civ_source().check_for_updates(rec)
    assert rec["update_available"] is True


def test_check_civitai_sha_change_detected(monkeypatch):
    rec = {"civitai_model_id": 42, "civitai_version_id": 1,
           "files": [{"api_name": "old.bin", "size_bytes": 1024,
                      "sha256": "aa"}]}
    _pin_model(monkeypatch, _version_payload([
        {"name": "old.bin", "primary": True, "sizeKB": 1.0,
         "hashes": {"SHA256": "changed"}}]))
    _civ_source().check_for_updates(rec)
    assert rec["update_available"] is True


def test_check_civitai_size_change_beyond_tolerance(monkeypatch):
    """Size-drift tolerance (10 KB, now owned by civitai.py): a change well
    beyond the tolerance still flags 'new version'."""
    rec = {"civitai_model_id": 42, "civitai_version_id": 1,
           "files": [{"api_name": "old.bin", "size_bytes": 1024,
                      "sha256": "aa"}]}
    _pin_model(monkeypatch, _version_payload([
        {"name": "old.bin", "primary": True, "sizeKB": 8192.0,
         "hashes": {"SHA256": "aa"}}]))   # 8 MiB vs 1 KB
    _civ_source().check_for_updates(rec)
    assert rec["update_available"] is True


def test_check_civitai_size_change_within_tolerance_ignored(monkeypatch):
    """sizeKB is a coarse API field; sub-tolerance drift is API rounding,
    not a new version (size-drift tolerance: 10 KB)."""
    rec = {"civitai_model_id": 42, "civitai_version_id": 1,
           "files": [{"api_name": "old.bin", "size_bytes": 1024,
                      "sha256": "aa"}]}
    _pin_model(monkeypatch, _version_payload([
        {"name": "old.bin", "primary": True, "sizeKB": 1.05,
         "hashes": {"SHA256": "aa"}}]))   # ~1075 B vs 1024 B
    _civ_source().check_for_updates(rec)
    assert rec["update_available"] is False


def test_check_civitai_updated_at_change_detected(monkeypatch):
    """A new version with identical files (rare but possible) is still
    flagged via the version updatedAt stamp."""
    rec = {"civitai_model_id": 42, "civitai_version_id": 1,
           "remote_version_updated_at": "2024-01-01T00:00:00Z",
           "files": [{"api_name": "old.bin", "size_bytes": 1024,
                      "sha256": "aa"}]}
    _pin_model(monkeypatch, _version_payload([
        {"name": "old.bin", "primary": True, "sizeKB": 1.0,
         "hashes": {"SHA256": "aa"}}]))
    _civ_source().check_for_updates(rec)
    assert rec["update_available"] is True


def test_check_civitai_all_unchanged_no_flag(monkeypatch):
    rec = {"civitai_model_id": 42, "civitai_version_id": 1,
           "remote_version_updated_at": "2024-02-01T00:00:00Z",
           "files": [{"api_name": "old.bin", "size_bytes": 1024,
                      "sha256": "aa"}]}
    _pin_model(monkeypatch, _version_payload([
        {"name": "old.bin", "primary": True, "sizeKB": 1.0,
         "hashes": {"SHA256": "aa"}}]))
    _civ_source().check_for_updates(rec)
    assert rec["update_available"] is False


def test_check_civitai_non_primary_files_ignored(monkeypatch):
    """Only the files the downloader would fetch drive the update badge.

    F1 (wrong-fixture fix): the extra file originally LACKED "type";
    the real API shape has "type": "Model" on it — that exact shape is
    what caused the pre-F1 false positive."""
    rec = {"civitai_model_id": 42, "civitai_version_id": 1,
           "files": [{"api_name": "old.bin", "size_bytes": 1024,
                      "sha256": "aa"}]}
    _pin_model(monkeypatch, _version_payload([
        {"name": "old.bin", "primary": True, "sizeKB": 1.0,
         "hashes": {"SHA256": "aa"}},
        {"name": "extra-lora.bin", "primary": False, "type": "Model",
         "sizeKB": 99.0, "hashes": {"SHA256": "cc"}}]))
    _civ_source().check_for_updates(rec)
    assert rec["update_available"] is False


def test_check_civitai_added_non_primary_model_file_no_flag(monkeypatch):
    """F1 regression pin: an ADDED non-primary type=='Model' file next to
    an unchanged primary (same sha/size) must NOT flag 'new version' —
    the downloader only fetches primary files, so the check must compare
    the same set."""
    rec = {"civitai_model_id": 42, "civitai_version_id": 1,
           "remote_version_updated_at": "2024-02-01T00:00:00Z",
           "files": [{"api_name": "old.bin", "size_bytes": 1024,
                      "sha256": "aa"}]}
    _pin_model(monkeypatch, _version_payload([
        {"name": "old.bin", "primary": True, "sizeKB": 1.0,
         "hashes": {"SHA256": "aa"}},
        {"name": "added-lora.bin", "primary": False, "type": "Model",
         "sizeKB": 50.0, "hashes": {"SHA256": "dd"}}]))
    _civ_source().check_for_updates(rec)
    assert rec["update_available"] is False


def test_check_civitai_missing_model_id_returns_none(monkeypatch):
    """Bugs HIGH-2: no civitai_model_id at all -> 'New version' is
    unknowable -> None (UI renders a '?' badge, not a false positive),
    and NO network call."""
    def _explode(*a, **k):
        raise AssertionError("no API call without civitai_model_id")
    monkeypatch.setattr(civ.session, "get", _explode)
    rec = {"files": []}
    _civ_source().check_for_updates(rec)
    assert rec["update_available"] is None


# ------------------------------------------------------------------ F6: HF
# ------------------------------------------------------------------
def test_check_hf_missing_repo_id_does_not_raise():
    """F6: a hand-edited record lacking repo_id used to KeyError ->
    HTTP 500 on /api/models/{id}/check-updates; now the check is skipped
    with update_available=None and no exception."""
    rec = {"id": "x", "source": "huggingface"}
    result = stats.check_record(rec)
    assert result.get("update_available") is None
    assert result.get("last_update_check") is None


def test_check_record_unknown_source_returns_record_unchanged():
    """Arch Major 1/3: check_record dispatches through the registry — an
    unknown/absent source id gets no check and the record comes back
    unchanged (no mutation, no persistence attempt)."""
    rec = {"id": "weird--model", "source": "bogus-source"}
    out = stats.check_record(rec)
    assert out is rec
    assert "update_available" not in rec


# ------------------------------------------------------------- P1-4: size edge cases
def test_dir_size_missing_dir_zero():
    assert stats.dir_size("/nonexistent/hf-ui-test-dir") == 0


def test_dir_size_sums_nested_files(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "a.bin").write_bytes(b"12345")
    (sub / "b.bin").write_bytes(b"1234567890")   # 10 bytes
    assert stats.dir_size(str(tmp_path)) == 15


def test_dir_size_ignores_unreadable_members(tmp_path):
    (tmp_path / "ok.bin").write_bytes(b"123")
    bad = tmp_path / "broken"
    bad.mkdir()

    os.chmod(bad, 0)   # dir exists but is not listable
    try:
        assert stats.dir_size(str(tmp_path)) == 3
    finally:
        os.chmod(bad, 0o755)


# ------------------------------------------------- P1-4b/F7: env parsing
def test_check_interval_empty_env_uses_default(monkeypatch):
    """F7 regression: set-but-empty `HF_UI_CHECK_INTERVAL` (classic
    compose footgun) used to crash at import; malformed values log +
    fall back instead."""
    import hf_ui.stats as s

    monkeypatch.setenv("HF_UI_CHECK_INTERVAL", "")
    assert s._check_interval_seconds() == 6 * 3600
    monkeypatch.setenv("HF_UI_CHECK_INTERVAL", "   ")
    assert s._check_interval_seconds() == 6 * 3600
    monkeypatch.setenv("HF_UI_CHECK_INTERVAL", "not-a-number")
    assert s._check_interval_seconds() == 6 * 3600
    monkeypatch.setenv("HF_UI_CHECK_INTERVAL", "123")
    assert s._check_interval_seconds() == 123
    monkeypatch.delenv("HF_UI_CHECK_INTERVAL", raising=False)
    assert s._check_interval_seconds() == 6 * 3600
