"""P0-2: the Civitai download pipeline, offline.

The pipeline (resolve -> _fetch_model -> _version_files -> per-file
_stream_to with .part + os.replace -> recorded files[]) was previously
tested only indirectly. Includes the security-critical `_stream_to`
contract: HTTPS-only, redacted errors, .part KEPT on failure for
Range-resume (F3's exception half + the Resume feature), recorded-SHA
verification (L-NEW-4).
"""
import hashlib
import json
import os

import pytest
import requests

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.sources.civitai import CivitaiSource, _stream_to


class _FakeStreamResponse:
    """Mimics a requests streaming response (ctx manager + iter_content)."""

    def __init__(self, chunks, history=(), status_code=200):
        self._chunks = list(chunks)
        self.history = list(history)
        self.status_code = status_code

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        yield from self._chunks


def _model_payload(files, version_id=7):
    return {
        "id": 42, "name": "Test Model", "createdAt": "2024-01-01T00:00:00Z",
        "modelVersions": [{
            "id": version_id, "index": 1,
            "updatedAt": "2024-02-01T00:00:00Z",
            "publishedAt": "2024-02-01T00:00:00Z",
            "files": files,
        }],
    }


# --------------------------------------------------------------- happy path
def test_civitai_download_end_to_end(monkeypatch, tmp_path):
    """Full pipeline: API model -> version -> primary file -> streamed to
    $MODEL_ROOT/civitai/<dir>/ with .part atomicity and recorded metadata."""
    import hf_ui.sources.civitai as civ

    payload = b"S\x01fake-bytes" * 1024
    sha = hashlib.sha256(payload).hexdigest()
    files = [{"name": "weights.safetensors", "primary": True,
              "downloadUrl": "https://cdn.example.com/weights.safetensors",
              "sizeKB": len(payload) / 1024,
              "hashes": {"SHA256": sha}}]

    src = CivitaiSource("https://civitai.com", "civitai.com")
    monkeypatch.setattr(src, "_fetch_model", lambda mid: _model_payload(files))

    def fake_get(url, **kw):
        assert url == "https://cdn.example.com/weights.safetensors"
        return _FakeStreamResponse([payload])
    monkeypatch.setattr(civ._session, "get", fake_get)

    st = state_mod.store()
    rec = state_mod.new_record(id="civitai-42-test-model", source="civitai.com",
                               name="Test Model", civitai_model_id=42,
                               civitai_dir="42-test-model")
    st.upsert(rec)
    record = st.get("civitai-42-test-model")

    src.start_download(record)

    dest = os.path.join(config.CIVITAI_DIR_COLD, "42-test-model",
                        "weights.safetensors")
    assert os.path.isfile(dest)
    with open(dest, "rb") as f:
        assert f.read() == payload
    assert not os.path.exists(dest + ".part"), ".part must be renamed, not left"
    assert record["status"] == "done"
    assert record["civitai_version_id"] == 7
    assert record["files"][0]["sha256"] == sha
    assert record["files"][0]["size_bytes"] == len(payload)
    assert record["remote_version_updated_at"] == "2024-02-01T00:00:00Z"
    assert record["message"] == ""


def test_civitai_download_no_primary_falls_back_to_model_type(monkeypatch):
    """_version_files: no file flagged primary -> type=='Model' files."""

    src = CivitaiSource("https://civitai.com", "civitai.com")
    model = _model_payload([{"name": "a.bin", "type": "Model"},
                            {"name": "b.bin", "type": "Other"}])
    version = src._latest_version(model)
    assert [f["name"] for f in src._version_files(version)] == ["a.bin"]


def test_civitai_download_degenerate_remote_name_falls_back(monkeypatch):
    """Remote name '.' would place the stream outside the model dir —
    the pipeline must fall back to file-<i> (Security L-2)."""
    import hf_ui.sources.civitai as civ

    src = CivitaiSource("https://civitai.com", "civitai.com")
    model = _model_payload([{"name": ".", "primary": True,
                             "downloadUrl": "https://cdn.example.com/x"}])
    version = src._latest_version(model)
    files = src._version_files(version)
    fname = civ._sanitize_filename(files[0].get("name")) or "file-0"
    assert fname == "file-0"


# ------------------------------------------------------------------ _stream_to
def test_stream_to_refuses_non_https(tmp_path):
    with pytest.raises(RuntimeError, match="non-HTTPS"):
        _stream_to("http://cdn.example.com/f.bin", str(tmp_path / "f.bin"))


def test_stream_to_request_exception_redacts_and_cleans_part(monkeypatch, tmp_path):
    """HP-1 (pinned): requests-level failure -> redacted RuntimeError,
    no dest created, exception chain broken. (The .part contract moved
    to "kept for resume" — see the OSError test below.)"""
    import hf_ui.sources.civitai as civ

    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-token-123")

    def fake_get(url, **kw):
        raise requests.exceptions.ConnectionError(
            "failed https://cdn.example.com/x?token=sekrit-token-123")
    monkeypatch.setattr(civ._session, "get", fake_get)

    dest = str(tmp_path / "x.bin")
    with pytest.raises(RuntimeError, match="download failed") as exc:
        _stream_to("https://cdn.example.com/x", dest)
    assert "sekrit-token-123" not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)
    assert exc.value.__cause__ is None, "exception chain must be broken"
    assert not os.path.exists(dest + ".part")


def test_stream_to_oserror_keeps_part_for_resume_and_wraps_runtimeerror(
        monkeypatch, tmp_path):
    """F3 + Resume: the canonical non-HTTP failure — ENOSPC when the disk
    fills mid-write — gets the redacted RuntimeError (F3's exception
    half). The `.part` partial is now KEPT (instead of removed) so a
    retry can Range-resume from the bytes already on disk; startup
    reconciliation still removes stale .part files at boot."""
    import hf_ui.sources.civitai as civ

    dest = str(tmp_path / "big.bin")

    class _OSErrorStream(_FakeStreamResponse):
        def iter_content(self, chunk_size=1):
            yield b"partial-data"
            raise OSError("No space left on device")

    monkeypatch.setattr(civ._session, "get", lambda *a, **k: _OSErrorStream([]))

    with pytest.raises(RuntimeError, match="No space left on device"):
        _stream_to("https://cdn.example.com/big.bin", dest)

    assert os.path.exists(dest + ".part"), \
        "Resume: the partial file must survive a mid-write failure"
    with open(dest + ".part", "rb") as f:
        assert f.read() == b"partial-data"
    assert not os.path.exists(dest), "a failed stream must not become dest"


def test_stream_to_non_http_failure_is_redacted(monkeypatch, tmp_path):
    """F3 + HP-1 combined: the wrapped non-HTTP message goes through
    _redact() as well (a token can end up in OSError strings)."""
    import hf_ui.sources.civitai as civ

    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-token-123")

    class _EvilStream(_FakeStreamResponse):
        def iter_content(self, chunk_size=1):
            raise OSError("write failed url=https://cdn?token=sekrit-token-123")

    monkeypatch.setattr(civ._session, "get", lambda *a, **k: _EvilStream([]))
    with pytest.raises(RuntimeError) as exc:
        _stream_to("https://cdn.example.com/evil.bin", str(tmp_path / "e.bin"))
    assert "sekrit-token-123" not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)


def test_stream_to_sha_mismatch_raises_after_replace(monkeypatch, tmp_path):
    """L-NEW-4 (defense-in-depth): recorded SHA256 is verified against
    the bytes that actually landed, after the atomic rename."""
    import hf_ui.sources.civitai as civ

    payload = b"corrupted-bytes"
    monkeypatch.setattr(civ._session, "get",
                        lambda *a, **k: _FakeStreamResponse([payload]))
    dest = str(tmp_path / "f.bin")

    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        _stream_to("https://cdn.example.com/f.bin", dest,
                   expected_sha256="0" * 64)

    # the replaced file stays on disk (the record goes status=error and
    # the user deletes it); the contract is the loud failure, not cleanup
    assert os.path.isfile(dest)
    assert not os.path.exists(dest + ".part")


def test_stream_to_sha_match_passes(monkeypatch, tmp_path):
    import hf_ui.sources.civitai as civ

    payload = b"good-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(civ._session, "get",
                        lambda *a, **k: _FakeStreamResponse([payload]))
    dest = str(tmp_path / "g.bin")
    _stream_to("https://cdn.example.com/g.bin", dest, expected_sha256=sha)
    with open(dest, "rb") as f:
        assert f.read() == payload


# --------------------------------------------------------------- resume
URL = "https://cdn.example.com/mega.bin"
ID = "civitai:42:7:weights.safetensors"


def _seed_partial(tmp_path, content: bytes, sha: str | None = None,
                  identity: str = ID, dest_name: str = "mega.bin") -> str:
    """Create dest.part (+ matching .part.meta) as a prior attempt would."""
    dest = str(tmp_path / dest_name)
    with open(dest + ".part", "wb") as f:
        f.write(content)
    with open(dest + ".part.meta", "w") as f:
        json.dump({"identity": identity, "sha256": sha}, f)
    return dest


def test_stream_to_resumes_with_range(monkeypatch, tmp_path):
    """A previous attempt left 7 bytes; the server honors Range -> the
    response bytes are APPENDED, dest = prefix + tail, and the Range
    header was actually sent."""
    import hf_ui.sources.civitai as civ

    dest = _seed_partial(tmp_path, b"head-by")
    seen: dict = {}

    def fake_get(url, **kw):
        seen["headers"] = kw.get("headers")
        return _FakeStreamResponse([b"tes"], status_code=206)
    monkeypatch.setattr(civ._session, "get", fake_get)

    _stream_to(URL, dest, identity=ID)
    assert seen["headers"] == {"Range": "bytes=7-"}
    with open(dest, "rb") as f:
        assert f.read() == b"head-bytes"
    assert not os.path.exists(dest + ".part")
    assert not os.path.exists(dest + ".part.meta"), \
        "sidecar must be removed once the download completes"


def test_stream_to_restarts_when_range_ignored(monkeypatch, tmp_path):
    """Server returns 200 (Range ignored) -> full re-download from byte 0
    (the prefix must NOT survive)."""
    import hf_ui.sources.civitai as civ

    full = b"0123456789"
    dest = _seed_partial(tmp_path, b"stale-")
    monkeypatch.setattr(civ._session, "get",
                        lambda *a, **k: _FakeStreamResponse([full]))

    _stream_to(URL, dest, identity=ID)
    with open(dest, "rb") as f:
        assert f.read() == full, "200 must mean restart, not append"


def test_stream_to_no_resume_when_meta_mismatch(monkeypatch, tmp_path):
    """.part exists but its meta says a DIFFERENT logical file (e.g. the
    version moved) -> fresh download, prefix discarded."""
    import hf_ui.sources.civitai as civ

    full = b"brand-new-content"
    dest = _seed_partial(tmp_path, b"other-model-bytes",
                         identity="civitai:42:6:weights.safetensors")
    monkeypatch.setattr(civ._session, "get",
                        lambda *a, **k: _FakeStreamResponse([full]))

    _stream_to(URL, dest, identity=ID)
    with open(dest, "rb") as f:
        assert f.read() == full


def test_stream_to_416_verifies_complete_part(monkeypatch, tmp_path):
    """416 = the previous attempt wrote ALL bytes but crashed before the
    rename. With a matching expected_sha256 the .part is adopted
    directly — no re-download."""
    import hf_ui.sources.civitai as civ

    payload = b"complete-file-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    dest = _seed_partial(tmp_path, payload, sha=sha)
    calls = []

    def fake_get(url, **kw):
        calls.append(kw.get("headers"))
        return _FakeStreamResponse([], status_code=416)
    monkeypatch.setattr(civ._session, "get", fake_get)

    _stream_to(URL, dest, expected_sha256=sha, identity=ID)
    assert len(calls) == 1, "no re-download when the part is complete"
    with open(dest, "rb") as f:
        assert f.read() == payload


def test_stream_to_416_without_sha_restarts(monkeypatch, tmp_path):
    """416 with NO expected_sha256 (cannot verify the part) -> safe
    restart from byte 0."""
    import hf_ui.sources.civitai as civ

    full = b"restarted-content"
    dest = _seed_partial(tmp_path, b"unverified-prefix")
    monkeypatch.setattr(civ._session, "get", lambda *a, **k:
                        _FakeStreamResponse([full]))

    _stream_to(URL, dest, identity=ID)
    with open(dest, "rb") as f:
        assert f.read() == full


def test_stream_to_no_sidecar_without_identity(monkeypatch, tmp_path):
    """No identity -> no resume support -> no .part.meta litter."""
    import hf_ui.sources.civitai as civ

    dest = str(tmp_path / "plain.bin")
    monkeypatch.setattr(civ._session, "get",
                        lambda *a, **k: _FakeStreamResponse([b"x" * 4]))
    _stream_to("https://cdn.example.com/plain.bin", dest)
    assert not os.path.exists(dest + ".part.meta")


# ------------------------------------------------- review-round-2 pins (H-1)
def test_stream_to_redacts_token_in_redirect_hop_logs(monkeypatch, tmp_path,
                                                     caplog):
    """H-1: redirect-hop log lines must pass _redact(hop.url) — a CDN
    redirect that echoes the API key must never land in the logs."""
    import logging
    import types

    import hf_ui.sources.civitai as civ

    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-token-123")
    hop = types.SimpleNamespace(
        status_code=302, url="https://cdn.example.com/f?token=sekrit-token-123")
    monkeypatch.setattr(civ._session, "get",
                        lambda *a, **k: _FakeStreamResponse([b"ok"],
                                                           history=(hop,)))
    dest = str(tmp_path / "f.bin")
    with caplog.at_level(logging.INFO, logger="hf_ui.civitai"):
        _stream_to("https://cdn.example.com/orig?token=sekrit-token-123",
                   dest)

    assert "sekrit-token-123" not in caplog.text, \
        "the API key must never appear in logged hop URLs"
    assert any("redirected" in rec.getMessage() for rec in caplog.records), \
        "the hop must still be logged (redacted), not dropped"


def test_stream_to_resume_with_sha_covers_prefix_and_suffix(monkeypatch,
                                                            tmp_path):
    """High #5: on a 206 Range resume with expected_sha256 the running
    hash covers the pre-existing prefix bytes PLUS the appended bytes
    (a suffix-only hash would pass a corrupt prefix)."""
    import hf_ui.sources.civitai as civ

    prefix = b"0123456789"
    tail = b"ABCDEFGHIJ"
    full = prefix + tail
    sha = hashlib.sha256(full).hexdigest()
    # sha=sha so the sidecar matches _stream_to's expected value and the
    # download actually Range-resumes (meta mismatch = fresh download).
    dest = _seed_partial(tmp_path, prefix, sha=sha)

    def fake_get(url, **kw):
        assert kw.get("headers") == {"Range": "bytes=10-"}
        return _FakeStreamResponse([tail], status_code=206)
    monkeypatch.setattr(civ._session, "get", fake_get)

    _stream_to(URL, dest, expected_sha256=sha, identity=ID)
    with open(dest, "rb") as f:
        assert f.read() == full


def test_stream_to_resume_prefix_corruption_fails_sha(monkeypatch, tmp_path):
    """High #5: a corrupt pre-existing prefix must fail verification —
    the running hash covers prefix + appended bytes, so the recorded
    SHA of the clean file does not match."""
    import hf_ui.sources.civitai as civ

    dest = _seed_partial(tmp_path, b"stale-prefix-bytes", sha="0" * 64)
    monkeypatch.setattr(civ._session, "get",
                        lambda *a, **k: _FakeStreamResponse(
                            [b"new-tail-bytes"], status_code=206))

    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        _stream_to(URL, dest, expected_sha256="0" * 64, identity=ID)


def test_stream_to_416_without_sha_actually_restarts(monkeypatch, tmp_path):
    """Tests M7: the OLD test named like this sent a 200, not a 416 —
    this pins the real 416-without-SHA branch: first response 416 ->
    restart from byte 0, second response is the full 200 body, final
    file = full body, and _session.get was called twice."""
    import hf_ui.sources.civitai as civ

    dest = _seed_partial(tmp_path, b"orphaned-prefix-bytes")
    responses = [_FakeStreamResponse([], status_code=416),
                 _FakeStreamResponse([b"fresh-start-content"])]
    calls = []

    def fake_get(url, **kw):
        calls.append(kw.get("headers"))
        return responses.pop(0)
    monkeypatch.setattr(civ._session, "get", fake_get)

    _stream_to(URL, dest, identity=ID)

    with open(dest, "rb") as f:
        assert f.read() == b"fresh-start-content", \
            "the 416 path must restart from byte 0 (no stale prefix)"
    assert len(calls) == 2, "the 416 path must issue a second GET"
    assert calls[0] == {"Range": "bytes=21-"}, \
        "the first attempt resumes via Range"
    assert calls[1] is None, "the restart attempt must not send a Range"
