"""S-3: minimal performance-regression guard for the 5 s poll path.

Contract (Perf F10 + M-1): GET /api/models must NOT re-walk the disk
for records whose sizes are already persisted. A record with
`size_bytes`/`hot_size_bytes` set is served from state; only records
with a `None` size (never measured) trigger a live walk. Pinned here
with call counters instead of timing (deterministic, no flake).
"""
import os

from hf_ui import config, stats
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import hf_head_commit as real_hf_head_commit
from hf_ui.sources.huggingface import hf_repo_size as real_hf_repo_size
from hf_ui.util import dir_size as real_dir_size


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
    real_record_size = stats.record_size
    real_hot_size = stats.hot_size

    def counting_record_size(rec):
        walks["record_size"] += 1
        return real_record_size(rec)

    def counting_hot_size(rec):
        walks["hot_size"] += 1
        return real_hot_size(rec)

    monkeypatch.setattr(stats, "record_size", counting_record_size)
    monkeypatch.setattr(stats, "hot_size", counting_hot_size)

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
    monkeypatch.setattr(stats, "record_size",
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
    monkeypatch.setattr(stats, "record_size",
                        lambda rec: walks.__setitem__("n", walks["n"] + 1)
                        or 99)
    # fresh TTL cache for determinism (module-global across tests)
    with stats._discover_cache_lock:
        stats._discover_cache.clear()

    client.get("/api/models")
    client.get("/api/models")
    assert walks["n"] == 1, \
        f"two polls inside the TTL window must walk once, walked {walks['n']}"

    # simulate expiry: age the cache entry past POLL_SIZE_TTL_SECONDS
    key = ("poll-size", "huggingface", "org--ttl")
    with stats._discover_cache_lock:
        ts, val = stats._discover_cache[key]
        stats._discover_cache[key] = (ts - stats.POLL_SIZE_TTL_SECONDS - 1, val)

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

    # Count through the stats-module name that discover_head_commit
    # resolves at call time (module-global import, not from-import
    # inside the function).
    monkeypatch.setattr(stats, "hf_head_commit", counting)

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
    served from stats._discover_cache) and return the same value."""
    sha = "1" * 40
    snap = os.path.join(config.HF_HOME_COLD, "hub", "models--org--ttl-repo",
                        "snapshots", sha)
    os.makedirs(snap, exist_ok=True)
    with open(os.path.join(snap, "w.bin"), "wb") as f:
        f.write(b"x" * 128)

    walks = {"n": 0}

    def counting(home, repo_id, head_commit):
        walks["n"] += 1
        return real_hf_repo_size(home, repo_id, head_commit)

    # Count through the stats-module name that discover_repo_size
    # resolves at call time (same pattern as the record_size pins above;
    # the autouse _clean_ttl_cache fixture guarantees a cold cache).
    monkeypatch.setattr(stats, "hf_repo_size", counting)

    v1 = stats.discover_repo_size(config.HF_HOME_COLD, "org/ttl-repo", sha)
    v2 = stats.discover_repo_size(config.HF_HOME_COLD, "org/ttl-repo", sha)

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

    monkeypatch.setattr(stats, "dir_size", counting)

    v1 = stats.discover_dir_size(d)
    v2 = stats.discover_dir_size(d)

    assert v1 == 128, "the first call must measure the real on-disk size"
    assert v1 == v2, "the second call must return the cached value"
    assert walks["n"] == 1, \
        (f"R6-T5: the second call inside DISCOVER_TTL_SECONDS must hit "
         f"the TTL cache, walked {walks['n']}")
