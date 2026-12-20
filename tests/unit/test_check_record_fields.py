"""R8 pins for update_checks.check_record's persistence contract (R8-F3),
discover_head_commit's negative TTL (R8-L2), and the Minor-1 #4 branch
pins (hot_size unknown source, util.dir_size OSError fallback).

R8-F3: check_record used to persist a FIXED field list (including
files/civitai_version_id) from the REQUEST-TIME snapshot, so a check in
flight during an update job rolled the job's settled files/
civitai_version_id back to their pre-update values. The fix persists
only the fields the check actually changed (pre/post diff — the
pre-snapshot is a DEEP copy since Arch M1, so in-place mutation of
nested structures like record["files"] persists correctly too).
"""
import json
import logging
import os
import time

import hf_ui.sources
from hf_ui import discovery as discovery_mod
from hf_ui import sizes, update_checks
from hf_ui import state as state_mod
from hf_ui.sources.civitai import CivitaiSource
from hf_ui.util import dir_size


def test_check_record_does_not_roll_back_concurrent_update_settle(temp_store,
                                                                 monkeypatch):
    """R8-F3: a check in flight during an update job must persist ONLY
    the fields the check itself changed (last_update_check,
    update_available) — never files/civitai_version_id from its
    request-time snapshot."""
    st = temp_store
    st.upsert(state_mod.new_record(
        id="civitai-42-race", source="civitai.com", name="m42",
        civitai_model_id=42, civitai_version_id=1,
        files=[{"name": "v1.bin", "api_name": "v1.bin", "size_bytes": 10,
                "sha256": None}],
        status="done", update_available=None, last_update_check=None))

    # Latest version id == recorded id -> "already recorded" path ->
    # _version_changed diff (same name, same size, no hashes) ->
    # update_available=False and files untouched by the check.
    payload = {
        "id": 42, "name": "m",
        "modelVersions": [{
            "id": 1,
            "createdAt": "2024-01-01T00:00:00Z",
            "updatedAt": "2024-01-01T00:00:00Z",
            "files": [{"name": "v1.bin", "primary": True,
                       "sizeKB": 10 / 1024}],
        }],
    }

    def fake_fetch(_self, model_id):
        assert model_id == 42
        return payload

    monkeypatch.setattr(CivitaiSource, "fetch_model", fake_fetch)

    # (a) request-time snapshot — what check_one hands to check_record
    rec = st.get("civitai-42-race")
    # (b) the update job's settle lands MID-CHECK (files v1 -> v2,
    #     version 1 -> 2)
    st.update("civitai-42-race",
              files=[{"name": "v2.bin", "api_name": "v2.bin",
                      "size_bytes": 20, "sha256": None}],
              civitai_version_id=2)
    # (c) the in-flight check settles LAST
    update_checks.check_record(rec)

    stored = st.get("civitai-42-race")
    assert stored["civitai_version_id"] == 2, \
        "R8-F3: the check rolled the update job's civitai_version_id back"
    assert stored["files"][0]["name"] == "v2.bin", \
        f"R8-F3: the check rolled files back to v1: {stored['files']!r}"
    assert stored["last_update_check"] is not None, \
        "the check must still stamp last_update_check"
    assert stored["update_available"] is False


def test_settle_on_first_check_still_persists_files_and_version_id(temp_store,
                                                                  monkeypatch):
    """R8-F3 ride-along: when the check WRITES civitai_version_id/files
    (settle on first check), those are changed fields and must still be
    persisted."""
    st = temp_store
    st.upsert(state_mod.new_record(
        id="civitai-7-settle", source="civitai.com", name="m7",
        civitai_model_id=7, civitai_version_id=None, files=[],
        status="done", update_available=None, last_update_check=None))

    payload = {
        "id": 7, "name": "m",
        "modelVersions": [{
            "id": 7,
            "createdAt": "2024-02-01T00:00:00Z",
            "updatedAt": "2024-02-01T00:00:00Z",
            "files": [{"name": "w.bin", "primary": True, "sizeKB": 1024,
                       "hashes": {"SHA256": "ab" * 20}}],
        }],
    }

    monkeypatch.setattr(CivitaiSource, "fetch_model",
                        lambda self, model_id: payload)

    update_checks.check_record(st.get("civitai-7-settle"))

    stored = st.get("civitai-7-settle")
    assert stored["civitai_version_id"] == 7, \
        "settle-on-first-check must persist civitai_version_id"
    assert stored["files"], "settle-on-first-check must persist files"
    f = stored["files"][0]
    assert f["name"] == "w.bin"
    assert f["size_bytes"] == 1024 * 1024   # sizeKB 1024 -> bytes
    assert f["sha256"] == "ab" * 20
    assert stored["update_available"] is False
    assert stored["last_update_check"] is not None


class _FakeSource:
    """A source whose check mutates NOTHING — check_record must then
    not touch the store at all."""

    def check_for_updates(self, record):
        pass


def test_unchanged_check_does_not_write_store(temp_store, monkeypatch):
    """R8-F3 no-op pin: a check that changes nothing must return the
    record unchanged and leave the store's record byte-identical (no
    store.update call at all)."""
    st = temp_store
    st.upsert(state_mod.new_record(
        id="fake-1", source="fakesrc", name="fake",
        update_available=None, last_update_check=None))

    # check_record does `from .sources import SOURCES` at call time, so
    # patching the real registry dict is enough.
    monkeypatch.setitem(hf_ui.sources.SOURCES, "fakesrc", _FakeSource())

    update_calls = []
    real_update = state_mod.StateStore.update

    def spy_update(self, mid, **fields):
        update_calls.append((mid, fields))
        return real_update(self, mid, **fields)

    monkeypatch.setattr(state_mod.StateStore, "update", spy_update)

    original = st.get("fake-1")
    rec = st.get("fake-1")
    ret = update_checks.check_record(rec)

    assert ret == rec, "an unchanged check must return the record unmodified"
    assert update_calls == [], \
        f"a no-change check must not call store.update, got {update_calls!r}"
    assert st.get("fake-1") == original, \
        "the store's record must be byte-identical after a no-change check"


def test_discover_head_commit_negative_ttl(monkeypatch):
    """R8-L2: a None result is cached for HEAD_MISS_TTL_SECONDS (neither
    never nor the full DISCOVER_TTL_SECONDS); successes keep
    DISCOVER_TTL_SECONDS.

    Round-13 (H-2 + H-3): the miss answer is a cached raw None now (the
    _HEAD_MISS sentinel is gone — _ttl_lookup's miss answer is
    _TTL_MISS), and discover_head_commit lives in discovery.py, so the
    count rides the discovery-module name."""
    calls = {"n": 0}

    def fake_none(repo_id):
        calls["n"] += 1
        return None

    monkeypatch.setattr(discovery_mod, "hf_head_commit", fake_none)

    assert discovery_mod.discover_head_commit("org/x") is None
    assert calls["n"] == 1, "the first call must hit the (fake) disk"
    assert discovery_mod.discover_head_commit("org/x") is None
    assert calls["n"] == 1, \
        "R8-L2: the second call must be a negative-cache hit"

    # Arch #6 (themed review): time moves through the cache's own clock
    # seam. The pre-Arch-#6 test rewrote the stored (timestamp, value)
    # tuple inside sizes' cache dict by hand — the cache keeps its
    # storage to itself now, which is the point of the finding.
    shift = {"s": 0.0}
    monkeypatch.setattr(sizes.discover_cache, "clock",
                        lambda: time.time() + shift["s"])

    def age(seconds):
        shift["s"] += seconds

    # Round-13 H-2: the cached miss answer is the raw None itself — the
    # cache answers None (a hit), never the TTL_MISS sentinel.
    assert sizes.discover_cache.get(("hf-head", "org/x")) is None

    age(discovery_mod.HEAD_MISS_TTL_SECONDS - 1)
    assert discovery_mod.discover_head_commit("org/x") is None
    assert calls["n"] == 1, \
        "R8-L2: the None answer lives the whole short window"

    age(2)
    assert discovery_mod.discover_head_commit("org/x") is None
    assert calls["n"] == 2, \
        "a miss-cache entry past its short TTL must re-read"

    # The success path still rides DISCOVER_TTL_SECONDS.
    def fake_ok(repo_id):
        calls["n"] += 1
        return "a" * 40

    monkeypatch.setattr(discovery_mod, "hf_head_commit", fake_ok)
    assert discovery_mod.discover_head_commit("org/y") == "a" * 40
    assert calls["n"] == 3
    assert discovery_mod.discover_head_commit("org/y") == "a" * 40
    assert calls["n"] == 3, "a fresh success must be cached"
    assert sizes.discover_cache.get(("hf-head", "org/y")) == "a" * 40

    age(discovery_mod.DISCOVER_TTL_SECONDS + 1)
    assert discovery_mod.discover_head_commit("org/y") == "a" * 40
    assert calls["n"] == 4, \
        "a success entry past DISCOVER_TTL_SECONDS must re-read"


def test_hot_size_unknown_source_returns_zero():
    """Minor-1 #4(a): hot_size() with an unknown source id returns 0
    without raising (the fall-through branch)."""
    assert sizes.hot_size({"source": "bogus", "repo_id": "x"}) == 0


def test_dir_size_oserror_fallback_returns_zero(tmp_path, monkeypatch):
    """Minor-1 #4(b): util.dir_size() swallows an OSError from
    os.scandir and returns the (zero) total instead of raising."""
    d = tmp_path / "m"
    d.mkdir()
    (d / "f.bin").write_bytes(b"x" * 123)
    assert dir_size(str(d)) == 123, "sanity: the walk works pre-fault"

    def boom(*args, **kwargs):
        raise OSError("scandir boom")

    monkeypatch.setattr(os, "scandir", boom)
    assert dir_size(str(d)) == 0


# ---------------------------------------------------------------------------
# Round-9 pins: Arch M1 (deep pre-snapshot) + Security L-1 / Bugs LOW-1
# (id-less record healed at load time)
# ---------------------------------------------------------------------------

class _InPlaceFilesSource:
    """Arch M1: a source whose check_for_updates mutates
    record["files"] IN PLACE (append) — the natural shape of the
    planned torrent source."""

    def check_for_updates(self, record):
        record["files"].append({"name": "seeded.bin", "api_name": "seeded.bin",
                                "size_bytes": 1, "sha256": None})


def test_check_record_persists_in_place_files_mutation(temp_store,
                                                       monkeypatch):
    """Arch M1: a source that mutates record["files"] IN PLACE must
    have that change persisted. Pre-fix the pre-snapshot was a SHALLOW
    dict (pre["files"] IS record["files"]), so the in-place append
    diffed as "unchanged" and was silently never persisted."""
    st = temp_store
    st.upsert(state_mod.new_record(
        id="fake-99", source="fakesrc-inplace", name="fake",
        files=[{"name": "orig.bin", "api_name": "orig.bin",
                "size_bytes": 5, "sha256": None}],
        status="done", update_available=None, last_update_check=None))

    monkeypatch.setitem(hf_ui.sources.SOURCES, "fakesrc-inplace",
                        _InPlaceFilesSource())

    update_checks.check_record(st.get("fake-99"))

    stored = st.get("fake-99")
    assert [f["name"] for f in stored["files"]] == ["orig.bin", "seeded.bin"], \
        ("Arch M1: the in-place files mutation must persist: "
         f"{stored['files']!r}")


class _StubWriteSource:
    """A source whose check writes one changed top-level field."""

    def check_for_updates(self, record):
        record["last_update_check"] = "2024-03-01T00:00:00Z"


def test_load_heals_idless_record_then_check_record_persists(tmp_path,
                                                             monkeypatch,
                                                             caplog):
    """Security L-1 / Bugs LOW-1: a hand-edited state.json record
    MISSING its "id" field used to hit stats.check_record's
    `st.update(record["id"], **changed)` as an unhandled KeyError ->
    permanent 500 on the check-updates path. The _load() pass now
    heals such records in place (adopting the store's dict key — the
    canonical record id — into record["id"], round-7 status-heal
    style) so check_record persists under the healed id without
    raising. (Round-7 status-heal pin idiom, see
    tests/unit/test_state_schema.py.)"""
    p = str(tmp_path / "state.json")
    no_id = state_mod.new_record(
        source="fakesrc-heal", name="no-id", files=[], status="done",
        update_available=None, last_update_check=None)
    del no_id["id"]   # the record has NO id field at all
    normal = state_mod.new_record(id="org--ok", source="huggingface",
                                  name="org/ok", status="done")
    with open(p, "w") as f:
        json.dump({"version": 1, "models": {"org--no-id": no_id,
                                            "org--ok": normal}}, f)

    with caplog.at_level(logging.WARNING, logger="hf_ui.state"):
        s = state_mod.StateStore(p)   # _load() runs the heal pass

    # The id-less record adopted the store key as its id ...
    healed = s.get("org--no-id")
    assert healed["id"] == "org--no-id"
    # ... the well-formed record was left untouched ...
    assert s.get("org--ok")["id"] == "org--ok"
    # ... the warning was logged in the status-heal style ...
    msgs = [r.getMessage() for r in caplog.records]
    assert any("org--no-id" in m and "id" in m for m in msgs)
    # ... and the heal was persisted so it sticks across restarts.
    with open(p) as f:
        data = json.load(f)
    assert data["models"]["org--no-id"]["id"] == "org--no-id"

    # Security L-1: check_record on the healed record persists under
    # the healed id without KeyError (pre-fix: KeyError('id') -> 500).
    # Tests P2 (themed project-wide review): monkeypatch.setattr
    # replaces the direct `state_mod._store = s` / `= None` pair — the
    # singleton now rides monkeypatch's undo stack, so an assertion
    # failure mid-body can no longer leak the healed store into every
    # later test. (The reset-to-None is kept for fidelity to the
    # original end-state; the autouse _clean_state fixture re-points
    # the singleton for the next test anyway.)
    monkeypatch.setattr(state_mod, "_store", s)
    monkeypatch.setitem(hf_ui.sources.SOURCES, "fakesrc-heal",
                        _StubWriteSource())
    update_checks.check_record(s.get("org--no-id"))
    stored = s.get("org--no-id")
    assert stored["last_update_check"] == "2024-03-01T00:00:00Z", \
        "the check's changed field must persist under the healed id"
    monkeypatch.setattr(state_mod, "_store", None)
