"""P1-2/P1-3/P1-4: unit gaps in sizes.py / update_checks.py /
discovery.py — TTL semantics, Civitai change detection, and size
edge cases.
"""
import os
import time

import hf_ui.sources.civitai as civ
from hf_ui import discovery as discovery_mod
from hf_ui import sizes as sizes_mod
from hf_ui import ttlcache, update_checks
from hf_ui.sources.civitai import CivitaiSource
from hf_ui.util import dir_size


# ------------------------------------------------------------------ P1-2: TTL
def test_ttl_lookup_hit_before_expiry():
    """A stored answer inside its window is served from the cache.

    Arch #6 (themed review): this drove sizes' hand-rolled
    ttl_store/ttl_lookup pair, which is now the shared
    ttlcache.TtlCache — the TTL is declared at the write (set) and the
    read (get) answers it."""
    sizes_mod.discover_cache.set(
        "k-hit", 42, discovery_mod.DISCOVER_TTL_SECONDS)
    assert sizes_mod.discover_cache.get("k-hit") == 42


def _fake_clock(shift: dict):
    """Clock-seam helper (Arch #6): real time plus a per-test offset the
    test can move in one step."""
    return lambda: time.time() + shift["s"]


def test_ttl_lookup_miss_after_expiry(monkeypatch):
    """A cache entry older than its TTL is a miss — round-13 H-2: the
    miss answer is the TTL_MISS sentinel, NOT None (a raw None is a
    cacheable value now).

    Arch #6: the window is exercised through the cache's clock seam.
    The pre-Arch-#6 version monkeypatched the `time` global of the
    sizes module (a stdlib-wide patch that only worked because the
    hand-rolled helper resolved time.time through it); the cache now
    takes its own clock, so the test moves the entry's age instead of
    the world clock — and pins the strictness of the boundary on both
    sides of it."""
    cache = sizes_mod.discover_cache
    shift = {"s": 0.0}
    monkeypatch.setattr(cache, "clock", _fake_clock(shift))
    ttl = discovery_mod.DISCOVER_TTL_SECONDS
    cache.set("k-expire", 42, ttl)
    shift["s"] = ttl - 1
    assert cache.get("k-expire") == 42, \
        "one second inside the window must still be a hit"
    shift["s"] = ttl
    assert cache.get("k-expire") is sizes_mod.TTL_MISS, \
        "an entry at exactly its TTL is expired (strict <, as before)"


def test_ttl_cache_stores_a_library_sized_flood_and_stays_bounded():
    """N3 (Ponytail) stays in force, and Arch #6 (themed review) adds
    the half it lacked: a library-sized flood of 600 entries is simply
    stored (the cache is bounded in practice by the number of model dirs
    on disk, which a LAN tool does not have thousands of) — but the
    entry count is now hard-bounded by ttlcache.MAX_ENTRIES, where the
    four hand-rolled caches grew without limit.

    (The former name of this test pinned 'no speculative eviction' —
    eviction of EXPIRED entries on write is the intended behavioural
    delta of Arch #6 and is pinned in test_ttlcache.py.)"""
    cache = sizes_mod.discover_cache
    for i in range(600):
        cache.set(("flood", i), i, discovery_mod.DISCOVER_TTL_SECONDS)
    assert len([k for k in cache if k[0] == "flood"]) == 600
    assert len(cache) <= ttlcache.MAX_ENTRIES

    # Past the bound the cache sheds its oldest writes instead of
    # growing forever.
    for i in range(ttlcache.MAX_ENTRIES + 200):
        cache.set(("flood2", i), i, discovery_mod.DISCOVER_TTL_SECONDS)
    assert len(cache) <= ttlcache.MAX_ENTRIES, \
        "Arch #6: the measurement cache must not grow without bound"
    assert ("flood2", ttlcache.MAX_ENTRIES + 199) in cache, \
        "eviction takes the OLDEST writes, never the newest"
    cache.clear()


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
    assert sizes_mod.POLL_SIZE_TTL_SECONDS * 1000 > POLL_ACTIVE_MS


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


# ------------------------------------------------------------------ F6: HF
# ------------------------------------------------------------------
def test_check_hf_missing_repo_id_does_not_raise():
    """F6: a hand-edited record lacking repo_id used to KeyError ->
    HTTP 500 on /api/models/{id}/check-updates; now the check is skipped
    with update_available=None and no exception."""
    rec = {"id": "x", "source": "huggingface"}
    result = update_checks.check_record(rec)
    assert result.get("update_available") is None
    assert result.get("last_update_check") is None


def test_check_record_unknown_source_returns_record_unchanged():
    """Arch Major 1/3: check_record dispatches through the registry — an
    unknown/absent source id gets no check and the record comes back
    unchanged (no mutation, no persistence attempt)."""
    rec = {"id": "weird--model", "source": "bogus-source"}
    out = update_checks.check_record(rec)
    assert out is rec
    assert "update_available" not in rec


# ------------------------------------------------------------- P1-4: size edge cases
# Round-13 (H-3): dir_size is util's — these pins used to reach it
# through stats' old module-level import; the util name is the source
# of truth now.

def test_dir_size_missing_dir_zero():
    assert dir_size("/nonexistent/hf-ui-test-dir") == 0


def test_dir_size_sums_nested_files(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "a.bin").write_bytes(b"12345")
    (sub / "b.bin").write_bytes(b"1234567890")   # 10 bytes
    assert dir_size(str(tmp_path)) == 15


def test_dir_size_ignores_unreadable_members(tmp_path):
    (tmp_path / "ok.bin").write_bytes(b"123")
    bad = tmp_path / "broken"
    bad.mkdir()

    os.chmod(bad, 0)   # dir exists but is not listable
    try:
        assert dir_size(str(tmp_path)) == 3
    finally:
        os.chmod(bad, 0o755)


# ------------------------------------------------- P1-4b/F7: env parsing
def test_check_interval_empty_env_uses_default(monkeypatch):
    """F7 regression: set-but-empty `HF_UI_CHECK_INTERVAL` (classic
    compose footgun) used to crash at import; malformed values log +
    fall back instead. F-C (themed project-wide review): parsed values
    <= 0 (would disable the check-all throttle entirely) are malformed
    too and fall back to the default."""
    # Round-13 (H-3): the interval logic moved to update_checks.py.
    import hf_ui.update_checks as s

    monkeypatch.setenv("HF_UI_CHECK_INTERVAL", "")
    assert s._check_interval_seconds() == 6 * 3600
    monkeypatch.setenv("HF_UI_CHECK_INTERVAL", "   ")
    assert s._check_interval_seconds() == 6 * 3600
    monkeypatch.setenv("HF_UI_CHECK_INTERVAL", "not-a-number")
    assert s._check_interval_seconds() == 6 * 3600
    # F-C arms: 0 / negative used to pass through unchanged (throttle off).
    monkeypatch.setenv("HF_UI_CHECK_INTERVAL", "0")
    assert s._check_interval_seconds() == 6 * 3600
    monkeypatch.setenv("HF_UI_CHECK_INTERVAL", "-5")
    assert s._check_interval_seconds() == 6 * 3600
    monkeypatch.setenv("HF_UI_CHECK_INTERVAL", "123")
    assert s._check_interval_seconds() == 123
    monkeypatch.delenv("HF_UI_CHECK_INTERVAL", raising=False)
    assert s._check_interval_seconds() == 6 * 3600


# ---------------------------------------------------- Perf P-1 (round 7):
# poll-path failure: negative cache + one-time warning

def test_poll_record_size_failure_negative_cached_and_warned_once(
        monkeypatch, caplog):
    """Perf P-1 (round 7): a record whose record_size() raises (unknown
    `source` value in a hand-edited state file) used to re-raise and
    log a FULL traceback (log.exception) on EVERY 5 s poll, forever —
    poll_record_size TTL-cached only non-None results. Now: the failure
    is negative-cached for the same POLL_SIZE_TTL_SECONDS window
    (second poll returns None WITHOUT recomputing) and warn-logged
    exactly ONCE per record id (no traceback)."""
    import logging

    from hf_ui import state as state_mod

    st = state_mod.store()
    rec = state_mod.new_record(id="org--bogus-src", source="bogus",
                               name="org/bogus")
    st.upsert(rec)

    calls = {"n": 0}
    real_record_size = sizes_mod.record_size

    def counting(r):
        calls["n"] += 1
        return real_record_size(r)

    # Round-13 (H-3): poll_record_size resolves record_size through the
    # sizes-module name, so the count rides there.
    monkeypatch.setattr(sizes_mod, "record_size", counting)

    with caplog.at_level(logging.WARNING, logger="hf_ui.sizes"):
        v1 = sizes_mod.poll_record_size(rec)
        v2 = sizes_mod.poll_record_size(rec)

    assert v1 is None, "an unmeasurable size stays None (Arch m11)"
    assert v2 is None
    assert calls["n"] == 1, \
        (f"Perf P-1: the second poll inside the TTL window must hit the "
         f"negative cache, record_size invoked {calls['n']}x")
    fails = [r for r in caplog.records
             if "record_size failed" in r.getMessage()]
    assert len(fails) == 1, \
        (f"Perf P-1: exactly ONE 'record_size failed' warning across both "
         f"polls, got {len(fails)}")
    # demoted from exception (full traceback) to a one-line warning
    assert all(r.levelno == logging.WARNING for r in fails)


def test_record_size_warns_again_after_recovery(monkeypatch, caplog):
    """Perf P-1 (round 7) inverse pin: a SUCCESS discards the record id
    from the one-time-warning set (_size_fail_warned.discard), so a
    record that recovers and fails again later can warn once more —
    no permanent silence after the first failure."""
    import logging

    class _FlakySource:
        def __init__(self):
            self.calls = 0

        def record_size(self, rec):
            self.calls += 1
            if self.calls in (1, 3):
                raise RuntimeError("transient IO failure")
            return 7

    monkeypatch.setattr("hf_ui.sources.SOURCES", {"fake": _FlakySource()})
    rec = {"id": "m-flaky", "source": "fake"}

    # Round-13 (H-3): the warning now logs on the hf_ui.sizes logger.
    with caplog.at_level(logging.WARNING, logger="hf_ui.sizes"):
        assert sizes_mod.record_size(rec) is None   # failure #1 -> warning
        assert sizes_mod.record_size(rec) == 7      # success -> id discarded
        assert sizes_mod.record_size(rec) is None   # failure #2 -> warns again

    warns = [r for r in caplog.records
             if "record_size failed" in r.getMessage()]
    assert len(warns) == 2, \
        "a recovered record must be able to warn again on a new failure"
