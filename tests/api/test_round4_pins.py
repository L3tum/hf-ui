"""Round-4 review pins (API level): the two untested production paths.

- H-4: the Civitai add-route happy path (resolve -> queued download job ->
  settled status="done" record + file on disk). Until now the second
  source's primary success path was pinned only by unit _search tests +
  the HF-only end-to-end test.
- M-2: the hot-size poll path (stats.poll_hot_size + _enrich's hot
  branch), end-to-end through GET /api/models/{id} with the TTL cache:
  the first poll walks once, the second poll inside the TTL window must
  not walk at all.
"""
import hashlib
import os
import time

import requests

from hf_ui import config, stats
from hf_ui import state as state_mod
from hf_ui.sources.civitai import CivitaiSource


class _FakeStreamResponse:
    """Mimics a requests streaming response (ctx manager + iter_content).

    The _FakeStreamResponse pattern from tests/unit/test_civitai_pipeline.py,
    duplicated here because the two test directories have no shared import
    path (no __init__.py packages)."""

    def __init__(self, chunks, history=(), status_code=200,
                 url="https://cdn.example.com/resp"):
        self._chunks = list(chunks)
        self.history = list(history)
        self.status_code = status_code
        # _stream_to inspects r.url (final destination) for the HTTPS check.
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        yield from self._chunks


# ------------------------------------------------------- H-4: civitai add
def test_civitai_add_route_happy_path_end_to_end(client, monkeypatch):
    """Tests H-4: POST /api/models with a Civitai model id — the full
    production success path at API level: resolve via _fetch_model,
    queued background download job (streamed via session.get), and a
    settled status="done" record with version id, recorded files and the
    file actually on disk under $CIVITAI_DIR_COLD."""
    import hf_ui.sources.civitai as civ

    payload = b"P\x01pin-model-bytes" * 100
    # The Civitai API reports SHA256 in UPPERCASE (F4) — keep it that way.
    sha_upper = hashlib.sha256(payload).hexdigest().upper()
    model_payload = {
        "id": 77, "name": "Pin Model", "createdAt": "2024-01-01T00:00:00Z",
        "modelVersions": [{
            "id": 9, "index": 1,
            "updatedAt": "2024-02-01T00:00:00Z",
            "publishedAt": "2024-02-01T00:00:00Z",
            "files": [{
                "name": "pin.bin", "primary": True,
                # Security M-2: downloadUrl hosts are allowlisted to
                # Civitai first-party (CIVITAI_BASES) — the fixture must
                # use a first-party URL or start_download falls back to
                # the default /api/download/models/{id} URL anyway.
                "downloadUrl": "https://civitai.com/api/download/models/9",
                "sizeKB": 1.0,
                "hashes": {"SHA256": sha_upper},
            }],
        }],
    }
    # Class-level patch: SOURCES["civitai.com"] is a shared instance used
    # by BOTH the route thread (resolve) and the job worker (start_download).
    monkeypatch.setattr(CivitaiSource, "_fetch_model",
                        lambda self, mid: model_payload)

    def fake_get(url, **kw):
        assert url == "https://civitai.com/api/download/models/9", url
        return _FakeStreamResponse([payload])
    monkeypatch.setattr(civ.session, "get", fake_get)

    r = client.post("/api/models", json={"source": "civitai.com", "name": "77"})
    assert r.status_code == 202, r.text
    mid = r.json()["id"]
    assert mid == "civitai-77-pin-model"

    # Wait for the queued download job to settle (same pattern as
    # tests/api/test_api_paths.py): bounded poll of the state store.
    st = state_mod.store()
    deadline = time.time() + 10
    rec = None
    while time.time() < deadline:
        rec = st.get(mid)
        if rec and rec["status"] in ("done", "error"):
            break
        time.sleep(0.05)

    assert rec is not None, "record never appeared in the state store"
    assert rec["status"] == "done", \
        f"H-4: civitai add failed: {rec.get('message')!r} / {rec.get('error')!r}"
    assert rec["civitai_version_id"] == 9, \
        "the resolved version id must be recorded"
    assert rec["files"], "the downloaded file must be recorded"
    assert rec["files"][0]["name"] == "pin.bin"
    assert rec["files"][0]["sha256"] == sha_upper

    dest = os.path.join(config.CIVITAI_DIR_COLD, "77-pin-model", "pin.bin")
    assert os.path.isfile(dest), "the file must exist on disk under the cold root"
    with open(dest, "rb") as f:
        assert f.read() == payload


# ------------------------------------------------------ M-2: hot-size poll
def test_get_model_hot_size_poll_is_ttl_cached(client, monkeypatch):
    """Tests M-2: the _enrich hot branch + stats.poll_hot_size end-to-end.
    A hot record with hot_size_bytes=None triggers ONE live dir walk on
    the first poll; the second poll inside the TTL window (15 s) must be
    served from the cache with zero additional walks."""
    hot_dir = os.path.join(config.CIVITAI_DIR_HOT, "42-x")
    os.makedirs(hot_dir, exist_ok=True)
    blob = b"h" * 1234
    with open(os.path.join(hot_dir, "f.bin"), "wb") as f:
        f.write(blob)

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="civitai-42-x", source="civitai.com", name="x",
        civitai_model_id=42, civitai_dir="42-x",
        status="done", hot=True, hot_size_bytes=None,
        size_bytes=100))   # cold size persisted -> only the hot side walks

    walks = {"n": 0}
    real_hot_size = stats.hot_size

    def counting_hot_size(rec):
        walks["n"] += 1
        return real_hot_size(rec)

    monkeypatch.setattr(stats, "hot_size", counting_hot_size)

    r = client.get("/api/models/civitai-42-x")
    assert r.status_code == 200, r.text
    assert r.json()["hot_size_bytes"] == len(blob), \
        "the first poll must report the measured hot size"
    assert walks["n"] == 1, f"exactly one walk expected, got {walks['n']}"

    r2 = client.get("/api/models/civitai-42-x")
    assert r2.status_code == 200
    assert r2.json()["hot_size_bytes"] == len(blob), \
        "the TTL-cached poll must serve the same number"
    assert walks["n"] == 1, \
        "M-2: second poll inside the TTL window must NOT re-walk the hot dir"
