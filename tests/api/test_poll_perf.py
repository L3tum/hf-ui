"""S-3: minimal performance-regression guard for the 5 s poll path.

Contract (Perf F10 + M-1): GET /api/models must NOT re-walk the disk
for records whose sizes are already persisted. A record with
`size_bytes`/`hot_size_bytes` set is served from state; only records
with a `None` size (never measured) trigger a live walk. Pinned here
with call counters instead of timing (deterministic, no flake).
"""
import os
import time

from hf_ui import config
from hf_ui import discovery as discovery_mod
from hf_ui import sizes as sizes_mod
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import hf_head_commit as real_hf_head_commit
from hf_ui.sources.huggingface import hf_repo_size as real_hf_repo_size
from hf_ui.util import dir_size as real_dir_size


def _age_size_cache(seconds: float, monkeypatch) -> None:
    """Age the shared measurement TTL cache by `seconds` through the
    cache's own clock seam (Arch #6, themed review). These tests used to
    reach into sizes' cache dict and rewrite the stored
    (timestamp, value) tuple; the cache owns its storage now and
    hf_ui/ttlcache.py exposes a clock precisely so expiry can be
    simulated without sleeping or touching internals."""
    real = time.time
    monkeypatch.setattr(sizes_mod.discover_cache, "clock",
                        lambda: real() + seconds)


def test_poll_serves_persisted_sizes_without_disk_walks(client, monkeypatch):
    """Two consecutive polls of a fully-persisted library perform zero
    size walks. If someone reintroduces an unconditional
    `stats.record_size(rec)` in _enrich/list_models, this fails."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--warm", source="huggingface", name="org/warm",
        repo_id="org/warm", status="done", size_bytes=1234,
        hot_size_bytes=0))

    walks = {"record_size": 0, "hot_size": 0}
    # Round-13 (H-3): the poll paths resolve record_size/hot_size
    # through the sizes-module names, so the counts ride there.
    real_record_size = sizes_mod.record_size
    real_hot_size = sizes_mod.hot_size

    def counting_record_size(rec):
        walks["record_size"] += 1
        return real_record_size(rec)

    def counting_hot_size(rec):
        walks["hot_size"] += 1
        return real_hot_size(rec)

    monkeypatch.setattr(sizes_mod, "record_size", counting_record_size)
    monkeypatch.setattr(sizes_mod, "hot_size", counting_hot_size)

    for _ in range(2):
        r = client.get("/api/models")
        assert r.status_code == 200

    assert walks["record_size"] == 0, \
        "persisted size_bytes must be served from state, not re-walked"
    assert walks["hot_size"] == 0, \
        "persisted hot_size_bytes must be served from state, not re-walked"

    # the API response actually carries the cached numbers
    models = r.json()["models"]
    warm = next(m for m in models if m["id"] == "org--warm")
    assert warm["size_bytes"] == 1234


def test_poll_walks_once_for_never_measured_records(client, monkeypatch):
    """The `size_bytes is None` sentinel means 'not yet measured' and
    MUST trigger a live walk (documented behavior — a future 'fix'
    that serves 0 for unknown sizes would silently report empty
    models). Pinned: one walk per poll, until the size is persisted."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--cold", source="huggingface", name="org/cold",
        repo_id="org/cold", status="done", size_bytes=None))

    walks = {"n": 0}
    # Round-13 (H-3): the count rides the sizes-module name.
    monkeypatch.setattr(sizes_mod, "record_size",
                        lambda rec: walks.__setitem__("n", walks["n"] + 1)
                        or 42)

    r = client.get("/api/models")
    assert r.status_code == 200
    assert walks["n"] == 1, "unknown size must trigger exactly one walk"

    # once persisted (as _persist_sizes does after jobs), the next poll
    # must be walk-free — same contract as test_poll_serves_persisted_*.
    st.update("org--cold", size_bytes=42)
    walks["n"] = 0
    client.get("/api/models")
    assert walks["n"] == 0, "persisted size must stop the re-walk"


def test_poll_walk_is_ttl_cached_within_window(client, monkeypatch):
    """Perf H1 pin: while size_bytes is None (in-flight download), the
    poll path caches its live walk — two polls inside the TTL window
    perform exactly ONE walk, and an expired entry walks again."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--ttl", source="huggingface", name="org/ttl",
        repo_id="org/ttl", status="downloading", size_bytes=None))

    walks = {"n": 0}
    # Round-13 (H-3): the count rides the sizes-module name.
    monkeypatch.setattr(sizes_mod, "record_size",
                        lambda rec: walks.__setitem__("n", walks["n"] + 1)
                        or 99)
    # fresh TTL cache for determinism (module-global across tests)
    sizes_mod.discover_cache.clear()

    client.get("/api/models")
    client.get("/api/models")
    assert walks["n"] == 1, \
        f"two polls inside the TTL window must walk once, walked {walks['n']}"

    # simulate expiry: age the cache entry past POLL_SIZE_TTL_SECONDS
    key = ("poll-size", "huggingface", "org--ttl")
    assert key in sizes_mod.discover_cache
    _age_size_cache(sizes_mod.POLL_SIZE_TTL_SECONDS + 1, monkeypatch)

    client.get("/api/models")
    assert walks["n"] == 2, "an expired TTL entry must walk again"


def test_discover_head_commit_read_once_per_ttl_window(client, monkeypatch):
    """R6-P1: _discover() used to re-read every untracked HF repo's
    local refs head on every 5-15 s poll — the only uncached per-poll
    disk access that scales with library size (NFS/SMB $MODEL_ROOT).
    Two polls of a repo that HAS a refs head must read it exactly
    ONCE (second poll served from the stats TTL cache)."""
    sha = "ab" * 20
    base = os.path.join(config.HF_HOME_COLD, "hub", "models--org--untracked")
    os.makedirs(os.path.join(base, "snapshots", sha), exist_ok=True)
    os.makedirs(os.path.join(base, "refs"), exist_ok=True)
    with open(os.path.join(base, "refs", "main"), "w") as f:
        f.write(sha + "\n")

    reads = {"n": 0}

    def counting(repo_id):
        reads["n"] += 1
        return real_hf_head_commit(repo_id)

    # Round-13 (H-3): discover_head_commit now lives in discovery.py and
    # resolves hf_head_commit through the discovery-module name, so the
    # count rides the discovery-module name (the autouse _clean_ttl_cache
    # fixture guarantees a cold cache).
    monkeypatch.setattr(discovery_mod, "hf_head_commit", counting)

    r = client.get("/api/models")
    assert r.status_code == 200
    assert reads["n"] == 1, "the first poll must read the refs head"

    # the discovered entry actually carries the read head-derived size
    discovered = r.json()["discovered"]
    assert any(d["repo_id"] == "org/untracked" for d in discovered)

    client.get("/api/models")
    assert reads["n"] == 1, \
        f"the second poll must be served from the TTL cache, read {reads['n']}"


# ---------------------------------------------------------------------------
# R6-T5: the discover_* TTL HIT branches (HP-3 per-poll size cache)
# ---------------------------------------------------------------------------

def test_discover_repo_size_serves_second_call_from_ttl_cache(monkeypatch):
    """R6-T5: the TTL HIT branch of stats.discover_repo_size was
    untested — asymmetric with the already-pinned poll_record_size
    twin above. Two identical calls inside DISCOVER_TTL_SECONDS must
    invoke the real hf_repo_size exactly ONCE (the second call is
    served from the shared sizes.discover_cache) and return the same value."""
    sha = "1" * 40
    snap = os.path.join(config.HF_HOME_COLD, "hub", "models--org--ttl-repo",
                        "snapshots", sha)
    os.makedirs(snap, exist_ok=True)
    with open(os.path.join(snap, "w.bin"), "wb") as f:
        f.write(b"x" * 128)

    walks = {"n": 0}

    # Round-13 (H-2): hf_repo_size now takes (repo_dir, head_commit) —
    # the lowercased dir is resolved by the caller, not the function.
    def counting(repo_dir, head_commit):
        walks["n"] += 1
        return real_hf_repo_size(repo_dir, head_commit)

    # Round-13 (H-3): discover_repo_size now lives in discovery.py and
    # resolves hf_repo_size through the discovery-module name (same
    # pattern as the record_size pins above; the autouse _clean_ttl_cache
    # fixture guarantees a cold cache).
    monkeypatch.setattr(discovery_mod, "hf_repo_size", counting)

    v1 = discovery_mod.discover_repo_size(config.HF_HOME_COLD, "org/ttl-repo", sha)
    v2 = discovery_mod.discover_repo_size(config.HF_HOME_COLD, "org/ttl-repo", sha)

    assert v1 == 128, "the first call must measure the real on-disk size"
    assert v1 == v2, "the second call must return the cached value"
    assert walks["n"] == 1, \
        (f"R6-T5: the second call inside DISCOVER_TTL_SECONDS must hit "
         f"the TTL cache, walked {walks['n']}")


def test_discover_dir_size_serves_second_call_from_ttl_cache(monkeypatch):
    """R6-T5: the same pin for stats.discover_dir_size — two identical
    calls inside DISCOVER_TTL_SECONDS must invoke the real dir_size
    exactly ONCE and return the same value both times."""
    d = os.path.join(config.MODEL_ROOT, "ttl-dir")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w.bin"), "wb") as f:
        f.write(b"x" * 128)

    walks = {"n": 0}

    def counting(path):
        walks["n"] += 1
        return real_dir_size(path)

    monkeypatch.setattr(discovery_mod, "dir_size", counting)

    v1 = discovery_mod.discover_dir_size(d)
    v2 = discovery_mod.discover_dir_size(d)

    assert v1 == 128, "the first call must measure the real on-disk size"
    assert v1 == v2, "the second call must return the cached value"
    assert walks["n"] == 1, \
        (f"R6-T5: the second call inside DISCOVER_TTL_SECONDS must hit "
         f"the TTL cache, walked {walks['n']}")


# ---------------------------------------------------------------------------
# Perf M-2 (round-12 review): TTL-cached discover listings
# ---------------------------------------------------------------------------

def test_api_models_listing_cached_across_polls(client, monkeypatch):
    """Perf M-2 (round-12 review, queued pass): pre-M-2 every 5-15 s
    poll of GET /api/models re-listed both cold roots (two full
    readdir sweeps on NFS/SMB $MODEL_ROOT). Two consecutive polls must
    list each cold root exactly ONCE — the second poll's discovered
    section is served from stats.discover_listing's TTL cache."""
    hub = os.path.join(config.HF_HOME_COLD, "hub")
    civ = config.CIVITAI_DIR_COLD
    os.makedirs(hub, exist_ok=True)
    os.makedirs(civ, exist_ok=True)

    hits = {"hub": 0, "civitai": 0}
    real_listdir = os.listdir
    hub_real, civ_real = os.path.realpath(hub), os.path.realpath(civ)

    def counting(path):
        p = os.path.realpath(path)
        if p == hub_real:
            hits["hub"] += 1
        elif p == civ_real:
            hits["civitai"] += 1
        return real_listdir(path)
    monkeypatch.setattr(os, "listdir", counting)

    client.get("/api/models")
    client.get("/api/models")

    assert hits["hub"] == 1, \
        (f"Perf M-2: two polls must list the HF cold root once "
         f"(second poll served from the TTL cache), listed {hits['hub']}")
    assert hits["civitai"] == 1, \
        (f"Perf M-2: two polls must list the civitai cold root once, "
         f"listed {hits['civitai']}")


def test_discover_listing_expiry_rereads_and_missing_root_is_empty(monkeypatch):
    """Perf M-2: the listing TTL expiry half — a cached entry aged past
    DISCOVER_LIST_TTL_SECONDS must be re-listed (a dir copied between
    polls then shows up once the window expires), and a missing root
    yields [] without raising (callers dropped their isdir guards)."""
    root = config.MODEL_ROOT
    # Round-13 (Perf F-2): the listing carries per-entry is-dir flags for
    # both roots, so it takes (cold_root, hot_root); the tuple entries are
    # (name, cold_is_dir, hot_is_dir).
    discovery_mod.discover_listing(root, root)
    key = ("discover-listing", root)
    assert key in sizes_mod.discover_cache
    _age_size_cache(discovery_mod.DISCOVER_LIST_TTL_SECONDS + 1, monkeypatch)

    late = os.path.join(root, "models--org--late-arrival")
    os.makedirs(late, exist_ok=True)
    listing = discovery_mod.discover_listing(root, root)
    assert "models--org--late-arrival" in [e[0] for e in listing], \
        ("an expired listing entry must be re-read from disk — a "
         "dir appearing between polls shows up after the window")

    assert discovery_mod.discover_listing("/nonexistent/hf-ui-m2-pin",
                                          "/nonexistent/hf-ui-m2-pin") == []
