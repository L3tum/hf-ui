"""Round-12 review pins (R12-* findings, unit level).

- R12-SecM1 (Security M-1): HuggingFaceSource.check_for_updates'
  repo_info() call was unbounded — huggingface_hub's default is NO
  timeout, so a wedged huggingface.co would hold an anyio worker
  forever, and Security M-3's _CHECK_SEM counts the call in-flight
  the whole time (a few parallel hung checks exhaust the cap
  permanently). Now passes timeout=30.
- R12-BugsL2 (Bugs LOW-2): job_delete on a record whose `source` key
  is entirely ABSENT (hand-edited state.json) — the same unknown-source
  class as the bogus-value fix — must REMOVE the record (pre-R12 every
  retry settled status='error' and the record could never be deleted
  via the API).
- R12-BugsL3 (Bugs LOW-3): a state.json record whose `id` field
  MISMATCHES the store's dict key is healed in place at load time
  (adopt the key) — pre-R12 only missing/empty ids were healed, and
  the drifted id made `st.update(record["id"], ...)` writes land on a
  different record's key or on a key no record owns.
- R12-SecL4 (Security L-4): hf_repo_size() on a NON-sha head_commit
  returns None (not 0) — a persisted 0 would display "0 B" forever —
  and stats.record_size() passes a source-level None through WITHOUT
  the spurious failure warning + negative-cache entry.
- R12-BugsL4 (Bugs LOW-4): stats.hot_size() on a Civitai record
  missing record["civitai_dir"] resolves the on-disk fallback
  {civitai_model_id}-{slugify(name)} dir — pre-R12 a permanent
  *measured* zero.
- H-1 (round-12 pass re-review; Arch M-1 / Bugs confirmed-LOW /
  Perf L-1 — the three themed reviews that converged on one defect):
  R12-SecL4's None return for unmeasurable heads was stored RAW in
  the poll-path TTL caches — a cached None is indistinguishable from
  "no entry" in _ttl_lookup(), so poll_hot_size() / discover_repo_size()
  recomputed (and re-logged the 'not a git sha' warning) on EVERY
  5-15 s UI poll, forever. Now stored under the _SIZE_UNMEASURABLE
  sentinel and served from the cache like any other value.
- Tests m-1 (round-12 pass re-review): discovery.discover_untracked()
  skips stray non-`models--` entries in the HF hub root (the filter
  line at the former stats.py discovery tail) — pinned.
"""
import json
import logging
import os
import time
from types import SimpleNamespace

import hf_ui.sources.huggingface as hf_src
from hf_ui import config, workflows
from hf_ui import discovery as discovery_mod
from hf_ui import sizes as sizes_mod
from hf_ui import state as state_mod
from hf_ui.sources.civitai import model_dirname
from hf_ui.sources.huggingface import HuggingFaceSource, hf_repo_size

# ---------------------------------------------------------------------------
# R12-SecM1: bounded repo_info in the update check
# ---------------------------------------------------------------------------

def test_hf_check_for_updates_passes_timeout_to_repo_info(monkeypatch):
    """R12-SecM1 (Security M-1): the update check's repo_info() must
    pass timeout=30 — huggingface_hub's default is NO timeout."""
    calls = []

    class _FakeApi:
        def repo_info(self, repo_id, **kw):
            calls.append(kw)
            return SimpleNamespace(sha="a" * 40, created_at=None,
                                   last_modified=None)

    monkeypatch.setattr(hf_src, "_HF_API", _FakeApi())
    rec = state_mod.new_record(id="org--tmo", source="huggingface",
                               name="org/tmo", repo_id="org/tmo",
                               status="done", remote_sha="a" * 40)
    HuggingFaceSource().check_for_updates(rec)

    assert calls, "repo_info() must have been called"
    assert calls[0].get("timeout") == 30, \
        f"R12-SecM1: repo_info must pass timeout=30, got {calls[0]}"


# ---------------------------------------------------------------------------
# R12-BugsL2: unknown-source delete removes the record
# ---------------------------------------------------------------------------

def test_job_delete_missing_source_key_removes_record():
    """R12-BugsL2 (Bugs LOW-2): a record whose `source` key is entirely
    absent (hand-edited state.json) is the same unknown-source class
    as a bogus value — job_delete must REMOVE it (pre-R12 the
    `record["source"]` KeyError was caught by the generic except-branch
    and settled status='error' — which the DELETE route accepts for
    retry, so every retry settled error identically)."""
    st = state_mod.store()
    rec = state_mod.new_record(id="nosrc--del", name="nosrc",
                               status="pending")
    del rec["source"]   # hand-edit: the key is gone entirely
    st.upsert(rec)

    workflows.job_delete("nosrc--del")

    assert st.get("nosrc--del") is None, \
        "a record with no source key must be REMOVED, not settle error"


# ---------------------------------------------------------------------------
# R12-BugsL3: id-mismatch heal at load time
# ---------------------------------------------------------------------------

def test_state_load_heals_id_mismatch(tmp_path):
    """R12-BugsL3 (Bugs LOW-3): a record whose `id` field MISMATCHES its
    store dict key is healed in place at load time (adopt the key) and
    the healed file is persisted — the fix sticks across restarts."""
    path = str(tmp_path / "state.json")
    with open(path, "w") as f:
        json.dump({"version": 1, "models": {
            "org--key": {
                "id": "WRONG--id",   # drifted id field (hand edit)
                "source": "huggingface",
                "name": "org/key",
                "repo_id": "org/key",
                "status": "done",
            }}}, f)

    store = state_mod.StateStore(path)

    assert store.get("org--key")["id"] == "org--key", \
        "R12-BugsL3: the store key must win as the record's id"

    # The healed file was persisted (single write path, as with the
    # pre-existing id-missing heal).
    with open(path) as f:
        on_disk = json.load(f)
    assert on_disk["models"]["org--key"]["id"] == "org--key"


def test_state_load_id_mismatch_heal_covers_missing_id_too(tmp_path):
    """R12-BugsL3 control: the pre-existing missing/empty-id heal
    (Security L-1 / Bugs LOW-1) still fires under the unified
    condition — `rec.get("id") != mid` is True for absent id too."""
    path = str(tmp_path / "state2.json")
    with open(path, "w") as f:
        json.dump({"version": 1, "models": {
            "org--no-id": {
                "source": "huggingface",
                "name": "org/no-id",
                "repo_id": "org/no-id",
                "status": "done",
            }}}, f)

    store = state_mod.StateStore(path)

    assert store.get("org--no-id")["id"] == "org--no-id"


# ---------------------------------------------------------------------------
# R12-SecL4: non-sha head is unmeasurable (None, not a measured 0)
# ---------------------------------------------------------------------------

def test_hf_repo_size_non_sha_head_returns_none(tmp_path):
    """R12-SecL4 (Security L-4): a NON-sha head_commit (hand-edited
    state.json / refs file) is unmeasurable -> None, NOT 0 — pre-R12
    this branch returned 0, which _persist_sizes() persisted as a
    *measured* zero, so the UI displayed '0 B' forever.

    Round-13 (H-2): hf_repo_size takes the RESOLVED repo dir
    (hf_repo_cache_dir(home, repo_id)) instead of (home, repo_id) —
    the lowercased layout is caller knowledge now."""
    home = str(tmp_path)
    repo_dir = hf_src.hf_repo_cache_dir(home, "org/x")
    assert hf_repo_size(repo_dir, "not-a-sha") is None
    # The R11-BugsL4 falsy-head path still returns None as well.
    assert hf_repo_size(repo_dir, None) is None


def test_record_size_source_none_passes_through_without_warning(
        monkeypatch):
    """R12-SecL4 (stats side): a source record_size() that returns None
    means 'not yet measured' — stats.record_size() must pass it
    through WITHOUT logging a spurious 'record_size failed' warning
    or parking the record id in the _size_fail_warned negative cache
    (pre-R12 the int(None) TypeError fell into the except-branch)."""
    rid = "org--none-size"
    sizes_mod._size_fail_warned.discard(rid)

    def fake_record_size(_self, record):
        return None

    monkeypatch.setattr(HuggingFaceSource, "record_size",
                        fake_record_size)

    rec = {"id": rid, "source": "huggingface", "repo_id": "org/x"}
    assert sizes_mod.record_size(rec) is None
    assert rid not in sizes_mod._size_fail_warned, \
        "R12-SecL4: a None measurement is not a failure — the negative " \
        "cache must stay clean"


# ---------------------------------------------------------------------------
# R12-BugsL4: hot_size resolves the Civitai fallback dir
# ---------------------------------------------------------------------------

def test_hot_size_civitai_without_civitai_dir_field_uses_fallback_dir():
    """R12-BugsL4 (Bugs LOW-4): a Civitai record missing
    record["civitai_dir"] (hand-edited state.json) but carrying
    civitai_model_id + name must be measured from the on-disk fallback
    dir {civitai_model_id}-{slugify(name)} — pre-R12 the
    `record.get("civitai_dir")` guard fell through to `return 0` even
    though start_download() had written the bytes to the fallback dir
    (a permanent *measured* zero)."""
    dirname = model_dirname({"civitai_model_id": 77, "name": "Fallback Model"})
    assert dirname == "77-fallback-model"
    d = os.path.join(config.CIVITAI_DIR_HOT, dirname)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "weights.safetensors"), "wb") as f:
        f.write(b"y" * 1024)

    rec = {"source": "civitai.com", "civitai_model_id": 77,
           "name": "Fallback Model"}   # NO civitai_dir field
    assert sizes_mod.hot_size(rec) == 1024, \
        "R12-BugsL4: the fallback dir's contents must be measured"


def test_hot_size_civitai_with_civitai_dir_field_unchanged():
    """R12-BugsL4 control: a record WITH record["civitai_dir"] is
    measured from THAT dir (behavior unchanged by the fallback
    generalization)."""
    d = os.path.join(config.CIVITAI_DIR_HOT, "77-explicit-dir")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "weights.safetensors"), "wb") as f:
        f.write(b"y" * 512)

    rec = {"source": "civitai.com", "civitai_model_id": 77,
           "name": "Explicit Dir", "civitai_dir": "77-explicit-dir"}
    assert sizes_mod.hot_size(rec) == 512


def test_hot_size_civitai_without_any_identity_is_zero():
    """R12-BugsL4 control: a Civitai record with neither civitai_dir
    nor civitai_model_id resolves to the degenerate 'None-model' dir,
    which does not exist -> a genuine 0 (same result as pre-R12's
    fall-through)."""
    rec = {"source": "civitai.com", "name": "No Id"}
    assert sizes_mod.hot_size(rec) == 0


# ---------------------------------------------------------------------------
# R12-queued pass (findings carried to the follow-up pass)
# ---------------------------------------------------------------------------

def test_civitai_progress_goes_to_sink_not_state(monkeypatch):
    """R12-ArchM3 / R12-BugsL3 (queued pass): CivitaiSource.start_download
    reports progress through the on_progress SINK instead of the global
    state singleton — with a live store record for record["id"] present,
    the source performs NO state write (pre-fix it did
    state.store().update(record["id"], message=...) per file)."""
    import hashlib

    import hf_ui.sources.civitai as civ
    from hf_ui import state as state_mod
    from hf_ui.sources.civitai import CivitaiSource
    from tests.fakes import FakeStreamResponse

    payload = b"S\x01fake-bytes" * 1024
    sha = hashlib.sha256(payload).hexdigest()
    files = [{"name": "weights.safetensors", "primary": True,
              "downloadUrl": "https://civitai.com/api/download/models/7",
              "sizeKB": len(payload) / 1024,
              "hashes": {"SHA256": sha}}]
    src = CivitaiSource("https://civitai.com")
    monkeypatch.setattr(src, "fetch_model", lambda mid: {
        "id": 42, "name": "Test Model",
        "createdAt": "2024-01-01T00:00:00Z",
        "modelVersions": [{"id": 7, "index": 1,
                           "updatedAt": "2024-02-01T00:00:00Z",
                           "publishedAt": "2024-02-01T00:00:00Z",
                           "files": files}],
    })
    monkeypatch.setattr(civ.session, "get",
                        lambda url, **kw: FakeStreamResponse([payload]))

    # A live store record for the record's id — pre-fix the source would
    # have written progress into it mid-download.
    st = state_mod.store()
    rec = state_mod.new_record(id="civitai-42-sink-pin",
                               source="civitai.com", name="Sink Pin",
                               civitai_model_id=42,
                               civitai_dir="42-sink-pin")
    st.upsert(rec)
    record = st.get("civitai-42-sink-pin")

    messages = []
    src.start_download(record, on_progress=messages.append)

    assert messages == ["downloading weights.safetensors (1/1)..."], \
        f"progress must flow through the sink, got {messages!r}"
    assert st.get("civitai-42-sink-pin")["message"] == "", \
        "the source layer must not write to the state singleton"


def test_job_download_sink_persists_under_store_key(monkeypatch):
    """R12-BugsL3 (queued pass, hardening): workflows.job_download wires
    the source's on_progress sink to st.update(record_id, ...) — the
    job's CANONICAL store key. A progress message emitted mid-download
    lands on the store-keyed record, never on record["id"]."""
    from hf_ui import state as state_mod
    from hf_ui import workflows
    from hf_ui.sources import civitai as civ_mod

    st = state_mod.store()
    rec = state_mod.new_record(id="civitai-77-store-key",
                               source="civitai.com", name="Sink Test",
                               civitai_model_id=77,
                               civitai_dir="77-sink-test")
    st.upsert(rec)

    writes = []
    real_update = st.update

    def tracking_update(mid, **fields):
        writes.append((mid, dict(fields)))
        return real_update(mid, **fields)
    monkeypatch.setattr(st, "update", tracking_update)

    def fake_start_download(_self, record, on_progress=None):
        assert callable(on_progress), \
            "the job layer must pass a progress sink to start_download"
        on_progress("downloading w.safetensors (1/1)...")
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(civ_mod.CivitaiSource, "start_download",
                        fake_start_download)
    workflows.job_download("civitai-77-store-key")

    assert ("civitai-77-store-key",
            {"message": "downloading w.safetensors (1/1)..."}) in writes, \
        (f"the sink must persist under the canonical store key "
         f"(record_id), saw writes: {writes!r}")


def test_find_civitai_twin_matches_any_civitai_host():
    """R12-ArchM2 (queued pass): the add-route dedup scan moved out of
    server.py into discovery.find_civitai_twin() — same-host AND
    cross-host twins match (R11-BugsI1's ANY-Civitai-host semantics),
    HF records and different ids do not."""
    from hf_ui import discovery

    models = {
        "civitai-42-orig": {"source": "civitai.com",
                            "civitai_model_id": 42},
        "civitai-99-red": {"source": "civitai.red",
                           "civitai_model_id": 99},
        "org--hf-model": {"source": "huggingface",
                          "repo_id": "org/hf-model"},
    }
    assert discovery.find_civitai_twin(models, 42) \
        == models["civitai-42-orig"]
    # R11-BugsI1: the SAME remote model tracked under a DIFFERENT
    # Civitai host is still a twin.
    cross = {"civitai-42-com": {"source": "civitai.com",
                                "civitai_model_id": 42}}
    cross["civitai-42-red"] = {"source": "civitai.red",
                               "civitai_model_id": 42}
    assert discovery.find_civitai_twin(cross, 42) is not None
    assert discovery.find_civitai_twin(models, 99) \
        == models["civitai-99-red"]
    assert discovery.find_civitai_twin(models, 7) is None, \
        "an HF record or a different id must never match"


def test_settle_imported_sets_size_upserts_and_returns():
    """R12-ArchM2 (queued pass): the import-settlement tail moved out of
    server.py into discovery.settle_imported() — it measures the
    record's size, upserts it, and returns the stored record."""

    from hf_ui import discovery
    from hf_ui import state as state_mod

    d = os.path.join(config.CIVITAI_DIR_COLD, "55-settle")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w.safetensors"), "wb") as f:
        f.write(b"z" * 256)

    st = state_mod.store()
    rec = state_mod.new_record(id="civitai-55-settle",
                               source="civitai.com", name="Settle",
                               civitai_model_id=55,
                               civitai_dir="55-settle")
    result = discovery.settle_imported(st, rec, "Civitai model dir: 55-settle")
    assert result["id"] == "civitai-55-settle"
    assert result["size_bytes"] == 256
    assert st.get("civitai-55-settle")["size_bytes"] == 256
    # control: record_size still None for a sourceless record
    rec2 = state_mod.new_record(id="orphan-1", source=None, name="x")
    assert sizes_mod.record_size(rec2) is None


# ---------------------------------------------------------------------------
# H-1: None (unmeasurable) answers are cached like any other value
# ---------------------------------------------------------------------------

def test_poll_hot_size_serves_cached_unmeasurable_value(
        monkeypatch, caplog):
    """H-1 (round-12 pass re-review; the Bugs confirmed-LOW empirical
    repro) + round-13 H-2 (Security LOW-1): pre-round-12, two
    poll_hot_size() calls inside the TTL window invoked hot_size()
    TWICE and logged the 'not a git sha' warning TWICE — the cached
    None read as 'no entry'. Round-12 stored the answer under the
    _SIZE_UNMEASURABLE sentinel; round-13 H-2 retired the sentinel
    entirely — _ttl_lookup()'s miss answer is now _TTL_MISS, so the
    raw None answer caches directly. The pin's semantics survive:
    ONE measurement, ONE warning, the second call returns None from
    the cache."""
    real_hot_size = sizes_mod.hot_size
    calls = {"n": 0}

    def counting_hot_size(rec):
        calls["n"] += 1
        return real_hot_size(rec)

    # Round-13 (H-3): poll_hot_size lives in sizes.py and resolves
    # hot_size through the sizes-module name — the count rides there.
    monkeypatch.setattr(sizes_mod, "hot_size", counting_hot_size)

    # A record with a non-sha remote_sha drives the REAL unmeasurable
    # path (hf_repo_size's sha validator refuses) — no FS access.
    rec = {"id": "org--badhead-hot", "source": "huggingface",
           "repo_id": "org/badhead", "remote_sha": "not-a-sha"}

    with caplog.at_level(logging.WARNING,
                         logger="hf_ui.sources.huggingface"):
        v1 = sizes_mod.poll_hot_size(rec)
        v2 = sizes_mod.poll_hot_size(rec)

    assert v1 is None and v2 is None, \
        "an unmeasurable head stays unmeasurable (None, not a fake 0)"
    assert calls["n"] == 1, \
        (f"H-1: two poll_hot_size calls inside POLL_SIZE_TTL_SECONDS "
         f"must measure ONCE (a cached None is no longer 'no entry'), "
         f"measured {calls['n']}")
    warnings = [r for r in caplog.records
                if "refusing to measure" in r.message]
    assert len(warnings) == 1, \
        (f"H-1: the 'not a git sha' warning must fire once per window, "
         f"not on every poll, got {len(warnings)}")


def test_poll_hot_size_unmeasurable_expiry_recomputes(monkeypatch):
    """H-1 companion + round-13 H-2: the cached None answer caches for
    the window ONLY — an aged-out entry must re-measure (a repaired
    record can become measurable between polls; the answer must not
    cache forever)."""
    real_hot_size = sizes_mod.hot_size
    calls = {"n": 0}

    def counting_hot_size(rec):
        calls["n"] += 1
        return real_hot_size(rec)

    # Round-13 (H-3): the count rides the sizes-module name.
    monkeypatch.setattr(sizes_mod, "hot_size", counting_hot_size)
    rec = {"id": "org--badhead-exp", "source": "huggingface",
           "repo_id": "org/badhead", "remote_sha": "not-a-sha"}

    sizes_mod.poll_hot_size(rec)
    assert calls["n"] == 1

    key = ("poll-hot-size", "huggingface", "org--badhead-exp")
    # Round-13 H-2: the cached answer is the raw None itself now (the
    # _SIZE_UNMEASURABLE sentinel is gone) — a cached None is a HIT,
    # TTL_MISS is the "no entry" answer.
    assert sizes_mod.discover_cache.get(key) is None
    # Arch #6 (themed review): aged through the cache's own clock seam.
    # This test used to reach into sizes' cache dict and rewrite the
    # stored (timestamp, value) tuple; the shared ttlcache.TtlCache
    # keeps its storage private now, and exposes a clock for exactly
    # this kind of deterministic expiry.
    shift = {"s": 0.0}
    monkeypatch.setattr(sizes_mod.discover_cache, "clock",
                        lambda: time.time() + shift["s"])
    shift["s"] = sizes_mod.POLL_SIZE_TTL_SECONDS + 1

    sizes_mod.poll_hot_size(rec)
    assert calls["n"] == 2, \
        "an expired entry must re-measure (not cache forever)"


def test_discover_repo_size_serves_cached_unmeasurable_value(
        monkeypatch, caplog):
    """H-1 (discover path, the Arch M-1 / Perf L-1 repro) + round-13
    H-2: a non-sha head_commit answer of None must be cached — two
    identical calls inside DISCOVER_TTL_SECONDS invoke the real
    hf_repo_size exactly ONCE and log its warning once (pre-round-12
    the cached None read as 'no entry' -> recompute + re-warn on every
    poll; round-13 H-2 caches the raw None directly, the
    _SIZE_UNMEASURABLE sentinel is gone)."""
    # Round-13 (H-2 + H-3): hf_repo_size takes (repo_dir, head) and
    # discover_repo_size now lives in discovery.py, so the count rides
    # the discovery-module name.
    calls = {"n": 0}

    def counting(repo_dir, head_commit):
        calls["n"] += 1
        return hf_repo_size(repo_dir, head_commit)

    monkeypatch.setattr(discovery_mod, "hf_repo_size", counting)

    with caplog.at_level(logging.WARNING,
                         logger="hf_ui.sources.huggingface"):
        v1 = discovery_mod.discover_repo_size(config.HF_HOME_COLD,
                                             "org/badhead-d", "not-a-sha")
        v2 = discovery_mod.discover_repo_size(config.HF_HOME_COLD,
                                             "org/badhead-d", "not-a-sha")

    assert v1 is None and v2 is None
    assert calls["n"] == 1, \
        (f"H-1: the second call inside DISCOVER_TTL_SECONDS must hit "
         f"the sentinel cache, measured {calls['n']}")
    warnings = [r for r in caplog.records
                if "refusing to measure" in r.message]
    assert len(warnings) == 1, \
        (f"H-1: the discover-path warning must fire once per window, "
         f"got {len(warnings)}")


def test_hot_size_no_resolvable_head_returns_none_not_zero():
    """H-1 pass re-review (Bugs LOW potential): an HF record with NO
    resolvable head at all (remote_sha absent AND no local refs head
    in the cold home) used to report hot_size_bytes=0 — a persistent
    'measured 0 B' on the hot side while the cold side showed '—'
    (None) for the same record. Now None: unmeasurable, not
    measured-zero (the cold-side R12-SecL4 semantics applied to the
    hot side)."""
    rec = {"source": "huggingface", "repo_id": "org/nohead",
           "id": "org--nohead"}   # no remote_sha, no on-disk repo
    assert sizes_mod.hot_size(rec) is None


# ---------------------------------------------------------------------------
# Tests m-1: discover_untracked skips stray non-`models--` entries
# ---------------------------------------------------------------------------

def test_discover_untracked_skips_stray_non_models_entries(tmp_path,
                                                           monkeypatch):
    """Tests m-1 (round-12 pass re-review): the startswith('models--')
    filter on the HF hub root listing must exclude stray entries — a
    hand-placed plain file or a dir that does not follow the HF cache
    layout must never surface as a 'discovered' model."""
    from hf_ui import discovery

    cold_home = str(tmp_path / "cold")
    monkeypatch.setattr(config, "HF_HOME_COLD", cold_home)
    monkeypatch.setattr(config, "HF_HOME_HOT",
                        str(tmp_path / "hot"))
    hub = os.path.join(cold_home, "hub")
    os.makedirs(hub)
    # Stray entries: a plain file + a dir that is not a cache entry.
    with open(os.path.join(hub, "README.txt"), "w") as f:
        f.write("stray file")
    os.makedirs(os.path.join(hub, "notes"))
    # The one legitimate entry: a proper models-- dir.
    os.makedirs(os.path.join(hub, "models--org--real"))

    found = discovery.discover_untracked(frozenset(), frozenset(),
                                         frozenset())
    repo_ids = [d["repo_id"] for d in found]
    assert repo_ids == ["org/real"], \
        (f"Tests m-1: only the models-- entry may be discovered "
         f"(stray file + non-layout dir must be skipped), got {repo_ids}")
