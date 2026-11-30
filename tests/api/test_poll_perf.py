"""S-3: minimal performance-regression guard for the 5 s poll path.

Contract (Perf F10 + M-1): GET /api/models must NOT re-walk the disk
for records whose sizes are already persisted. A record with
`size_bytes`/`hot_size_bytes` set is served from state; only records
with a `None` size (never measured) trigger a live walk. Pinned here
with call counters instead of timing (deterministic, no flake).
"""
from hf_ui import state as state_mod
from hf_ui import stats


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
