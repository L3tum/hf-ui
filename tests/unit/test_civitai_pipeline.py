"""P0-2: the Civitai download pipeline, offline.

The pipeline (resolve -> fetch_model -> select_version_files -> per-file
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
from hf_ui.sources.civitai import (
    CandidatesError,
    CivitaiSource,
    _stream_to,
    select_version_files,  # F1 / Ponytail S1
)
from tests.fakes import EvilStream, FakeStreamResponse, OSErrorStream  # R6-S2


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
              "downloadUrl": "https://civitai.com/api/download/models/7",
              "sizeKB": len(payload) / 1024,
              "hashes": {"SHA256": sha}}]

    src = CivitaiSource("https://civitai.com")
    monkeypatch.setattr(src, "fetch_model", lambda mid: _model_payload(files))

    # Security M-2: downloadUrl hosts must be Civitai first-party (the
    # allowlist) — use the first-party download URL so the pipeline
    # keeps the fixture's URL instead of falling back.
    def fake_get(url, **kw):
        assert url == "https://civitai.com/api/download/models/7", url
        return FakeStreamResponse([payload])
    monkeypatch.setattr(civ.session, "get", fake_get)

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
    """select_version_files: no file flagged primary -> type=='Model'
    files."""

    src = CivitaiSource("https://civitai.com")
    model = _model_payload([{"name": "a.bin", "type": "Model"},
                            {"name": "b.bin", "type": "Other"}])
    version = src.latest_version(model)
    assert [f["name"] for f in select_version_files(version.get("files", []))] == ["a.bin"]


def test_select_version_files_single_source_of_truth():
    """F1: select_version_files is what BOTH the download side and the
    update check (check_for_updates) use — primary files win; fall
    back to type=='Model' ONLY when nothing is flagged primary."""
    from hf_ui.sources.civitai import select_version_files

    files = [
        {"name": "p.bin", "primary": True, "type": "Model"},
        {"name": "n.bin", "primary": False, "type": "Model"},
        {"name": "o.bin", "primary": False, "type": "Other"},
    ]
    assert [f["name"] for f in select_version_files(files)] == ["p.bin"]
    # No primary -> type=='Model' files (the n.bin case above).
    assert [f["name"] for f in select_version_files(files[1:])] == ["n.bin"]
    assert select_version_files([]) == []
    assert select_version_files(None) == []


# ----------------------------------------------------------- latest version
# Bugs HIGH-1: latest_version() selection pins — Civitai's `index` is NOT
# chronological (live-verified against real API data, model 4201: the
# max-index version is "V1.2" created 2023-01-15 while the actual newest
# release is "V5.1 Hyper (VAE)" created 2024-05-12), so newest createdAt
# wins whenever present.

def test_latest_version_prefers_newest_created_at_over_max_index():
    """Bugs HIGH-1: the max-index version is OLDER by createdAt -> the
    newest-createdAt version wins."""
    src = CivitaiSource("https://civitai.com")
    model = {"modelVersions": [
        {"id": 101, "index": 1, "createdAt": "2023-01-15T00:00:00Z"},
        {"id": 202, "index": 99, "createdAt": "2023-06-01T00:00:00Z"},
        {"id": 303, "index": 2, "createdAt": "2024-05-12T00:00:00Z"},
    ]}
    assert src.latest_version(model)["id"] == 303


def test_latest_version_falls_back_to_max_index_without_created_at():
    """Bugs HIGH-1: legacy payloads (no createdAt anywhere) -> max by
    index."""
    src = CivitaiSource("https://civitai.com")
    model = {"modelVersions": [
        {"id": 1, "index": 1},
        {"id": 2, "index": 42},
        {"id": 3, "index": 7},
    ]}
    assert src.latest_version(model)["id"] == 2


def test_latest_version_neither_field_picks_first():
    """Bugs HIGH-1: no createdAt, no index -> versions[0] (the API lists
    newest first)."""
    src = CivitaiSource("https://civitai.com")
    model = {"modelVersions": [{"id": 5}, {"id": 6}]}
    assert src.latest_version(model)["id"] == 5


def test_latest_version_partial_created_at_prefers_dated_versions():
    """Bugs HIGH-1: createdAt present on SOME versions -> the dated
    subset wins over an undated max-index version."""
    src = CivitaiSource("https://civitai.com")
    model = {"modelVersions": [
        {"id": 7, "index": 999},
        {"id": 8, "index": 1, "createdAt": "2024-01-01T00:00:00Z"},
    ]}
    assert src.latest_version(model)["id"] == 8


def test_civitai_download_degenerate_remote_name_falls_back(monkeypatch):
    """Remote name '.' would place the stream outside the model dir —
    the pipeline must fall back to file-<i> (Security L-2)."""
    import hf_ui.sources.civitai as civ

    src = CivitaiSource("https://civitai.com")
    model = _model_payload([{"name": ".", "primary": True,
                             "downloadUrl": "https://cdn.example.com/x"}])
    version = src.latest_version(model)
    files = select_version_files(version.get("files", []))
    fname = civ._sanitize_filename(files[0].get("name")) or "file-0"
    assert fname == "file-0"


# ------------------------------------------------------------------ _stream_to
def test_stream_to_refuses_non_https(tmp_path):
    with pytest.raises(RuntimeError, match="non-HTTPS"):
        _stream_to("http://cdn.example.com/f.bin", str(tmp_path / "f.bin"))


def test_stream_to_refuses_non_https_redacts_token_in_message(monkeypatch,
                                                              tmp_path):
    """M-1: the pre-wrapper 'refusing non-HTTPS' raise used to print the
    raw URL (which start_download appends ?token=<CIVITAI_API_KEY> to)
    into the RuntimeError -> tracebacks/docker logs. The message must be
    redacted."""
    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-token-123")
    dest = str(tmp_path / "f.bin")
    with pytest.raises(RuntimeError, match="non-HTTPS") as exc:
        _stream_to("http://cdn.example.com/f?token=sekrit-token-123", dest)
    assert "[REDACTED]" in str(exc.value)
    assert "sekrit-token-123" not in str(exc.value)


def test_stream_to_redirect_hop_refusal_redacts_token(monkeypatch, tmp_path):
    """M-1 follow-on: the redirect-chain refusal message ALSO carries the
    augmented URL (?token=<key> rides along in the hop chain) — it must
    be redacted exactly like the initial-URL refusal."""
    import hf_ui.sources.civitai as civ

    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-token-123")

    class _Hop:
        url = "http://cdn.example.com/f?token=sekrit-token-123"

    resp = FakeStreamResponse([], history=[_Hop()],
                              url="https://cdn.example.com/f")
    monkeypatch.setattr(civ.session, "get", lambda *a, **k: resp)

    with pytest.raises(RuntimeError, match="non-HTTPS redirect") as exc:
        _stream_to("https://cdn.example.com/f", str(tmp_path / "f.bin"))
    assert "[REDACTED]" in str(exc.value)
    assert "sekrit-token-123" not in str(exc.value)


def test_stream_to_request_exception_redacts_and_cleans_part(monkeypatch, tmp_path):
    """HP-1 (pinned): requests-level failure -> redacted RuntimeError,
    no dest created, exception chain broken. (The .part contract moved
    to "kept for resume" — see the OSError test below.)"""
    import hf_ui.sources.civitai as civ

    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-token-123")

    def fake_get(url, **kw):
        raise requests.exceptions.ConnectionError(
            "failed https://cdn.example.com/x?token=sekrit-token-123")
    monkeypatch.setattr(civ.session, "get", fake_get)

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

    monkeypatch.setattr(civ.session, "get", lambda *a, **k: OSErrorStream([]))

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

    monkeypatch.setattr(civ.session, "get", lambda *a, **k: EvilStream([]))
    with pytest.raises(RuntimeError) as exc:
        _stream_to("https://cdn.example.com/evil.bin", str(tmp_path / "e.bin"))
    assert "sekrit-token-123" not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)


def test_stream_to_sha_mismatch_raises_before_replace(monkeypatch, tmp_path):
    """R6-B3 (supersedes L-NEW-4's post-rename semantics): the recorded
    SHA256 is verified BEFORE the atomic rename — a mismatch deletes
    the untrustworthy .part (+ sidecar) and raises WITHOUT ever writing
    `dest`."""
    import hf_ui.sources.civitai as civ

    payload = b"corrupted-bytes"
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse([payload]))
    dest = str(tmp_path / "f.bin")

    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        _stream_to("https://cdn.example.com/f.bin", dest,
                   expected_sha256="0" * 64, identity=ID)

    assert not os.path.exists(dest), \
        "R6-B3: a mismatch must never (over)write the destination"
    assert not os.path.exists(dest + ".part"), \
        "R6-B3: the untrustworthy tmp must be deleted"
    assert not os.path.exists(dest + ".part.meta"), \
        "R6-B3: the sidecar must be deleted with the tmp"


def test_stream_to_sha_mismatch_keeps_preexisting_good_dest(monkeypatch,
                                                            tmp_path):
    """R6-B3 pin: a pre-existing good `dest` (content X) must SURVIVE a
    mismatched download (served content Y, expected_sha256 = sha256(X))
    — the pre-R6-B3 order os.replace'd first, so `dest` would have been
    left holding the corrupt bytes (dest = Y)."""
    import hf_ui.sources.civitai as civ

    good = b"known-good-bytes"
    served = b"corrupted-served-bytes"
    dest = str(tmp_path / "f.bin")
    with open(dest, "wb") as f:
        f.write(good)
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse([served]))

    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        _stream_to(URL, dest,
                   expected_sha256=hashlib.sha256(good).hexdigest(),
                   identity=ID)

    with open(dest, "rb") as f:
        assert f.read() == good, "the known-good copy must survive"
    assert not os.path.exists(dest + ".part")
    assert not os.path.exists(dest + ".part.meta"), \
        "tmp + sidecar are deleted on mismatch (untrustworthy bytes)"


def test_stream_to_sha_match_passes(monkeypatch, tmp_path):
    import hf_ui.sources.civitai as civ

    payload = b"good-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse([payload]))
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
        return FakeStreamResponse([b"tes"], status_code=206)
    monkeypatch.setattr(civ.session, "get", fake_get)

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
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse([full]))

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
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse([full]))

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
        return FakeStreamResponse([], status_code=416)
    monkeypatch.setattr(civ.session, "get", fake_get)

    _stream_to(URL, dest, expected_sha256=sha, identity=ID)
    assert len(calls) == 1, "no re-download when the part is complete"
    with open(dest, "rb") as f:
        assert f.read() == payload


def test_stream_to_416_adopts_part_with_uppercase_sha(monkeypatch, tmp_path):
    """F4: the Civitai API reports SHA256 in UPPERCASE; the pre-F4
    case-sensitive compare never matched, so an already-complete .part
    was re-downloaded instead of adopted."""
    import hf_ui.sources.civitai as civ

    payload = b"complete-upper-sha-bytes"
    sha = hashlib.sha256(payload).hexdigest().upper()
    dest = _seed_partial(tmp_path, payload, sha=sha)
    calls = []

    def fake_get(url, **kw):
        calls.append(kw.get("headers"))
        return FakeStreamResponse([], status_code=416)
    monkeypatch.setattr(civ.session, "get", fake_get)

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
    monkeypatch.setattr(civ.session, "get", lambda *a, **k:
                        FakeStreamResponse([full]))

    _stream_to(URL, dest, identity=ID)
    with open(dest, "rb") as f:
        assert f.read() == full


def test_stream_to_no_sidecar_without_identity(monkeypatch, tmp_path):
    """No identity -> no resume support -> no .part.meta litter."""
    import hf_ui.sources.civitai as civ

    dest = str(tmp_path / "plain.bin")
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse([b"x" * 4]))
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
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse([b"ok"],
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
        return FakeStreamResponse([tail], status_code=206)
    monkeypatch.setattr(civ.session, "get", fake_get)

    _stream_to(URL, dest, expected_sha256=sha, identity=ID)
    with open(dest, "rb") as f:
        assert f.read() == full


def test_stream_to_resume_prefix_corruption_fails_sha(monkeypatch, tmp_path):
    """High #5: a corrupt pre-existing prefix must fail verification —
    the running hash covers prefix + appended bytes, so the recorded
    SHA of the clean file does not match."""
    import hf_ui.sources.civitai as civ

    dest = _seed_partial(tmp_path, b"stale-prefix-bytes", sha="0" * 64)
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse(
                            [b"new-tail-bytes"], status_code=206))

    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        _stream_to(URL, dest, expected_sha256="0" * 64, identity=ID)


def test_stream_to_416_without_sha_actually_restarts(monkeypatch, tmp_path):
    """Tests M7: the OLD test named like this sent a 200, not a 416 —
    this pins the real 416-without-SHA branch: first response 416 ->
    restart from byte 0, second response is the full 200 body, final
    file = full body, and session.get was called twice."""
    import hf_ui.sources.civitai as civ

    dest = _seed_partial(tmp_path, b"orphaned-prefix-bytes")
    responses = [FakeStreamResponse([], status_code=416),
                 FakeStreamResponse([b"fresh-start-content"])]
    calls = []

    def fake_get(url, **kw):
        calls.append(kw.get("headers"))
        return responses.pop(0)
    monkeypatch.setattr(civ.session, "get", fake_get)

    _stream_to(URL, dest, identity=ID)

    with open(dest, "rb") as f:
        assert f.read() == b"fresh-start-content", \
            "the 416 path must restart from byte 0 (no stale prefix)"
    assert len(calls) == 2, "the 416 path must issue a second GET"
    assert calls[0] == {"Range": "bytes=21-"}, \
        "the first attempt resumes via Range"
    assert calls[1] is None, "the restart attempt must not send a Range"


# ------------------------------------------- Security M-1: redirect chain
def test_stream_to_refuses_http_final_destination(monkeypatch, tmp_path):
    """Security M-1: the FINAL url (after redirects) is http:// ->
    RuntimeError before a single byte is read (wrapped into 'download
    failed' by the existing exception handler)."""
    import hf_ui.sources.civitai as civ

    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse(
                            [b"x"], url="http://plain.example.com/f"))
    dest = str(tmp_path / "f.bin")
    with pytest.raises(RuntimeError, match="non-HTTPS"):
        _stream_to("https://cdn.example.com/f", dest)
    assert not os.path.exists(dest), "no bytes may be written"
    assert not os.path.exists(dest + ".part")


def test_stream_to_refuses_http_redirect_hop(monkeypatch, tmp_path):
    """Security M-1: an http:// hop ANYWHERE in the chain is refused even
    when the final url is https (the compromised-redirecting-CDN case —
    pre-M-1 such a hop was only logged)."""
    import types

    import hf_ui.sources.civitai as civ

    hop = types.SimpleNamespace(
        status_code=302, url="http://evil.internal/f")
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse(
                            [b"x"], history=(hop,),
                            url="https://ok.example.com/f"))
    dest = str(tmp_path / "f.bin")
    with pytest.raises(RuntimeError, match="non-HTTPS"):
        _stream_to("https://cdn.example.com/f", dest)


def test_stream_to_accepts_https_hop_chain(monkeypatch, tmp_path):
    """Security M-1: an all-https chain (redirect hop + final url) passes
    validation and the file lands normally."""
    import types

    import hf_ui.sources.civitai as civ

    hop = types.SimpleNamespace(
        status_code=302, url="https://cdn1.example.com/f")
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse(
                            [b"chain-bytes"], history=(hop,),
                            url="https://cdn2.example.com/f"))
    dest = str(tmp_path / "f.bin")
    _stream_to("https://cdn.example.com/f", dest)
    with open(dest, "rb") as f:
        assert f.read() == b"chain-bytes"


# --------------------------------- start_download guards + edges (Tests L-2/M4)
def test_start_download_refuses_unsafe_cold_dir(monkeypatch):
    """Security L-2: a record with civitai_dir='../escape' is refused by
    the _assert_safe guard on the dest dir — nothing is created or
    written outside the cold root."""
    src = CivitaiSource("https://civitai.com")
    monkeypatch.setattr(src, "fetch_model",
                        lambda mid: _model_payload(
                            [{"name": "a.bin", "primary": True}]))
    record = state_mod.new_record(id="civitai-77-escape",
                                  source="civitai.com", name="escape",
                                  civitai_model_id=77,
                                  civitai_dir="../escape")
    with pytest.raises(RuntimeError,
                       match="unsafe civitai path refused"):
        src.start_download(record)
    assert not os.path.exists(os.path.join(config.MODEL_ROOT, "escape"))


def test_civitai_start_download_no_files_raises(monkeypatch):
    """Tests M4: a version with zero files -> RuntimeError 'no
    downloadable files' before any disk write or download."""
    src = CivitaiSource("https://civitai.com")
    monkeypatch.setattr(src, "fetch_model", lambda mid: _model_payload([]))
    record = state_mod.new_record(id="civitai-42-empty",
                                  source="civitai.com", name="Test Model",
                                  civitai_model_id=42,
                                  civitai_dir="42-test-model")
    with pytest.raises(RuntimeError, match="no downloadable files"):
        src.start_download(record)


def test_civitai_start_download_appends_token_to_url(monkeypatch, tmp_path):
    """Tests M4 / HP-1: with CIVITAI_API_KEY set, the key is appended as
    token=... to the downloadUrl, and the download still succeeds."""
    import hf_ui.sources.civitai as civ

    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-token-123")
    src = CivitaiSource("https://civitai.com")
    files = [{"name": "w.bin", "primary": True,
              "downloadUrl": "https://cdn.example.com/w.bin"}]
    monkeypatch.setattr(src, "fetch_model", lambda mid: _model_payload(files))

    seen: list = []

    def fake_get(url, **kw):
        seen.append(url)
        return FakeStreamResponse([b"token-test-bytes"])
    monkeypatch.setattr(civ.session, "get", fake_get)

    record = state_mod.new_record(id="civitai-42-test-model",
                                  source="civitai.com", name="Test Model",
                                  civitai_model_id=42,
                                  civitai_dir="42-test-model")
    state_mod.store().upsert(record)

    src.start_download(record)

    assert seen, "the downloadUrl must have been fetched"
    assert seen[-1].endswith("token=sekrit-token-123")
    assert record["status"] == "done"
    dest = os.path.join(config.CIVITAI_DIR_COLD, "42-test-model", "w.bin")
    with open(dest, "rb") as f:
        assert f.read() == b"token-test-bytes"


def test_download_url_allowlist_falls_back_to_first_party(monkeypatch,
                                                          tmp_path):
    """Security M-2: a file dict with downloadUrl pointing at
    https://evil.example.com/x.bin (a remote-controlled host) -> the
    download request goes to the default /api/download/models/{id} URL
    instead. The Civitai key is appended to whichever URL is fetched,
    so a foreign host would have received it."""
    import hf_ui.sources.civitai as civ

    payload = b"X\x02" * 100
    sha = hashlib.sha256(payload).hexdigest()
    files = [{"name": "w.bin", "primary": True,
              "downloadUrl": "https://evil.example.com/x.bin",
              "sizeKB": len(payload) / 1024,
              "hashes": {"SHA256": sha}}]

    src = CivitaiSource("https://civitai.com")
    monkeypatch.setattr(src, "fetch_model", lambda mid: _model_payload(files))

    def fake_get(url, **kw):
        assert url == "https://civitai.com/api/download/models/7", url
        return FakeStreamResponse([payload])
    monkeypatch.setattr(civ.session, "get", fake_get)

    record = state_mod.new_record(id="civitai-42-evil", source="civitai.com",
                                  name="Evil URL", civitai_model_id=42,
                                  civitai_dir="42-evil")
    state_mod.store().upsert(record)

    src.start_download(record)

    assert record["status"] == "done"
    dest = os.path.join(config.CIVITAI_DIR_COLD, "42-evil", "w.bin")
    assert os.path.isfile(dest)
    with open(dest, "rb") as f:
        assert f.read() == payload


def test_download_url_allowlist_rejects_nonstandard_port(monkeypatch,
                                                         tmp_path):
    """R6-Sec-L1: a downloadUrl with the allowed HOST but an explicit
    non-443 port (https://civitai.com:8443/file.safetensors) used to pass
    the hostname check — with CIVITAI_API_KEY set, the key then gets
    appended to that URL. It must fall back to the first-party
    /api/download/models/{version_id} URL instead."""
    import hf_ui.sources.civitai as civ

    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-token-123")
    payload = b"P\x03" * 100
    sha = hashlib.sha256(payload).hexdigest()
    files = [{"name": "w.bin", "primary": True,
              "downloadUrl": "https://civitai.com:8443/file.safetensors",
              "sizeKB": len(payload) / 1024,
              "hashes": {"SHA256": sha}}]

    src = CivitaiSource("https://civitai.com")
    monkeypatch.setattr(src, "fetch_model", lambda mid: _model_payload(files))

    seen: list = []

    def fake_get(url, **kw):
        seen.append(url)
        return FakeStreamResponse([payload])
    monkeypatch.setattr(civ.session, "get", fake_get)

    record = state_mod.new_record(id="civitai-42-port", source="civitai.com",
                                  name="Port Test", civitai_model_id=42,
                                  civitai_dir="42-port")
    state_mod.store().upsert(record)

    src.start_download(record)

    assert seen, "the fallback URL must have been fetched"
    # The session must have received the first-party URL + token, NOT
    # the :8443 candidate.
    assert seen[0].startswith("https://civitai.com/api/download/models/7"), \
        f"expected first-party fallback URL, got {seen[0]}"
    assert ":8443" not in seen[0]
    assert seen[0].endswith("token=sekrit-token-123")
    assert record["status"] == "done"


def test_civitai_start_download_prunes_stale_version_files(monkeypatch):
    """F5: when file names change between versions, old-version files
    used to linger in the cold dir (size_bytes inflation + make_hot
    junk); a successful (re-)download now prunes them."""
    import hf_ui.sources.civitai as civ

    src = CivitaiSource("https://civitai.com")
    files = [{"name": "new-name.safetensors", "primary": True,
              "downloadUrl": "https://cdn.example.com/new-name.safetensors"}]
    monkeypatch.setattr(src, "fetch_model", lambda mid: _model_payload(files))
    monkeypatch.setattr(civ.session, "get", lambda *a, **k:
                        FakeStreamResponse([b"new-version-bytes"]))

    dest_dir = os.path.join(config.CIVITAI_DIR_COLD, "42-test-model")
    os.makedirs(dest_dir, exist_ok=True)
    for stale in ("old-name.bin", "old-name.bin.part",
                  "old-name.bin.part.meta"):
        with open(os.path.join(dest_dir, stale), "wb") as f:
            f.write(b"stale")

    record = state_mod.new_record(id="civitai-42-test-model",
                                  source="civitai.com", name="Test Model",
                                  civitai_model_id=42,
                                  civitai_dir="42-test-model")
    state_mod.store().upsert(record)

    src.start_download(record)

    assert os.path.isfile(os.path.join(dest_dir, "new-name.safetensors"))
    for stale in ("old-name.bin", "old-name.bin.part",
                  "old-name.bin.part.meta"):
        assert not os.path.exists(os.path.join(dest_dir, stale)), stale


def test_civitai_start_download_corrupt_part_meta_does_fresh_download(
        monkeypatch, tmp_path):
    """Tests M4: a stale .part plus a NON-JSON .part.meta cannot resume ->
    the download restarts from byte 0 and the final file holds the fresh
    bytes only (no stale prefix)."""
    import hf_ui.sources.civitai as civ

    fresh = b"fresh-download-bytes"
    src = CivitaiSource("https://civitai.com")
    files = [{"name": "w.bin", "primary": True,
              "downloadUrl": "https://cdn.example.com/w.bin"}]
    monkeypatch.setattr(src, "fetch_model", lambda mid: _model_payload(files))

    dest_dir = os.path.join(config.CIVITAI_DIR_COLD, "42-test-model")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, "w.bin")
    with open(dest + ".part", "wb") as f:
        f.write(b"stale-stale-stale")
    with open(dest + ".part.meta", "wb") as f:
        f.write(b"corrupt{{{")

    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: FakeStreamResponse([fresh]))

    record = state_mod.new_record(id="civitai-42-test-model",
                                  source="civitai.com", name="Test Model",
                                  civitai_model_id=42,
                                  civitai_dir="42-test-model")
    state_mod.store().upsert(record)

    src.start_download(record)

    with open(dest, "rb") as f:
        assert f.read() == fresh, \
            "corrupt meta must force a fresh download (no stale prefix)"
    assert not os.path.exists(dest + ".part")
    assert not os.path.exists(dest + ".part.meta")


# --------------------------------------- search resolution (Tests M1/M3)
# The resolution method is CivitaiSource._search (no public `search()`
# exists); the task refers to it as 'search'.

def _fake_api_response(payload):
    """Minimal stand-in for a requests response on the Civitai API path
    (raise_for_status() no-op + json())."""
    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return payload
    return _Resp()


def test_search_no_results_raises_value_error(monkeypatch):
    """Tests M1/M3: {"items": []} -> ValueError 'no Civitai model found'
    (maps to a clean 400 on the add route, not a 500)."""
    import hf_ui.sources.civitai as civ

    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: _fake_api_response({"items": []}))
    src = CivitaiSource("https://civitai.com")
    with pytest.raises(ValueError, match="no Civitai model found"):
        src._search("ghost model")


def test_search_exact_name_shortcut(monkeypatch):
    """Tests M1/M3: a single result is returned outright (id 7) — with
    exactly one candidate the exact-name shortcut cannot lose."""
    import hf_ui.sources.civitai as civ

    item = {"id": 7, "name": "Exact Model", "type": "Checkpoint",
            "modelVersions": [1]}
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: _fake_api_response({"items": [item]}))
    src = CivitaiSource("https://civitai.com")
    result = src._search("Exact Model")
    assert result["id"] == 7


def test_search_single_unambiguous_result(monkeypatch):
    """Tests M1/M3 contract pin: exactly ONE item -> unambiguous -> that
    item is returned even when its name differs from the query (the
    resolution contract is 'single result wins', not a containment
    match)."""
    import hf_ui.sources.civitai as civ

    item = {"id": 9, "name": "Completely Different Name",
            "type": "Checkpoint", "modelVersions": [1]}
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: _fake_api_response({"items": [item]}))
    src = CivitaiSource("https://civitai.com")
    result = src._search("Exact Model")
    assert result["id"] == 9


def test_search_ambiguous_raises_candidates_error(monkeypatch):
    """Tests M1/M3: two results, neither an exact top-name match ->
    CandidatesError whose .candidates carries both items (the payload
    behind the 409 disambiguation modal)."""
    import hf_ui.sources.civitai as civ

    items = [{"id": 11, "name": "Ambig Model A", "type": "Checkpoint",
              "modelVersions": [1]},
             {"id": 22, "name": "Ambig Model B", "type": "Checkpoint",
              "modelVersions": [1]}]
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: _fake_api_response({"items": items}))
    src = CivitaiSource("https://civitai.com")
    with pytest.raises(CandidatesError) as exc:
        src._search("ambig model")
    assert {c["id"] for c in exc.value.candidates} == {11, 22}


# ------------------------------------------------ make_hot / unhot (Tests M2)
def test_civitai_make_hot_copies_and_sets_flags(monkeypatch):
    """Tests M2: make_hot copies $COLD/42-x -> $HOT/42-x and sets the
    record flags (hot=True, status=done, message cleared)."""
    cold = os.path.join(config.CIVITAI_DIR_COLD, "42-x")
    os.makedirs(cold)
    with open(os.path.join(cold, "f.bin"), "wb") as f:
        f.write(b"model-bytes")

    src = CivitaiSource("https://civitai.com")
    record = state_mod.new_record(id="civitai-42-x", source="civitai.com",
                                  name="x", civitai_dir="42-x")
    src.make_hot(record)

    hot_file = os.path.join(config.CIVITAI_DIR_HOT, "42-x", "f.bin")
    assert os.path.isfile(hot_file)
    with open(hot_file, "rb") as f:
        assert f.read() == b"model-bytes"
    assert record["hot"] is True
    assert record["status"] == "done"
    assert record["message"] == ""


def test_civitai_make_hot_skips_part_junk(monkeypatch):
    """F8: make_hot must NOT copy failed-download leftovers
    (*.part / *.part.meta) into the hot dir (nothing cleans the hot
    side)."""
    cold = os.path.join(config.CIVITAI_DIR_COLD, "42-x")
    os.makedirs(cold)
    for name, data in (("w.bin", b"weights"),
                       ("w.bin.part", b"junk"),
                       ("w.bin.part.meta", b"junk-meta")):
        with open(os.path.join(cold, name), "wb") as f:
            f.write(data)

    src = CivitaiSource("https://civitai.com")
    record = state_mod.new_record(id="civitai-42-x", source="civitai.com",
                                  name="x", civitai_dir="42-x")
    src.make_hot(record)

    hot = os.path.join(config.CIVITAI_DIR_HOT, "42-x")
    assert sorted(os.listdir(hot)) == ["w.bin"], \
        "only real model files belong in the hot copy"
    assert record["hot"] is True


def test_civitai_make_hot_missing_cold_dir_raises(monkeypatch):
    """Tests M2: missing (or empty) cold dir -> RuntimeError 'missing or
    empty' before anything is copied."""
    src = CivitaiSource("https://civitai.com")
    record = state_mod.new_record(id="civitai-999-none",
                                  source="civitai.com", name="none",
                                  civitai_dir="999-none")
    with pytest.raises(RuntimeError, match="missing or empty"):
        src.make_hot(record)
    assert not os.path.isdir(os.path.join(config.CIVITAI_DIR_HOT,
                                          "999-none"))


def test_civitai_make_hot_prunes_stale_version_from_hot(monkeypatch):
    """R8-F1: after a version rename (v1.bin -> v2.bin) re-running
    make_hot must NOT keep the stale-version file in the hot dir —
    copytree never deletes hot-only files, so make_hot prunes hot
    against the cold file set."""
    cold = os.path.join(config.CIVITAI_DIR_COLD, "42-renamed")
    hot = os.path.join(config.CIVITAI_DIR_HOT, "42-renamed")
    os.makedirs(cold)
    os.makedirs(hot)
    # cold holds only the NEW version file...
    with open(os.path.join(cold, "v2.bin"), "wb") as f:
        f.write(b"v2-bytes")
    # ...while hot still holds the STALE old-version file + a stale
    # copy of the new one (the post-update state copytree leaves behind).
    for name, data in (("v1.bin", b"v1-bytes"), ("v2.bin", b"old-bytes")):
        with open(os.path.join(hot, name), "wb") as f:
            f.write(data)

    src = CivitaiSource("https://civitai.com")
    record = state_mod.new_record(id="civitai-42-renamed",
                                  source="civitai.com", name="renamed",
                                  civitai_dir="42-renamed")
    src.make_hot(record)

    assert sorted(os.listdir(hot)) == ["v2.bin"], \
        "stale-version file must be pruned from the hot dir"
    assert record["hot"] is True
    assert record["status"] == "done"


def test_civitai_make_hot_part_junk_only_raises(monkeypatch):
    """R8-F2: a cold dir holding ONLY *.part / *.part.meta leftovers
    from a failed download must raise, not settle status=done +
    hot=True on an EMPTY hot dir."""
    cold = os.path.join(config.CIVITAI_DIR_COLD, "42-junk")
    os.makedirs(cold)
    with open(os.path.join(cold, "w.bin.part"), "wb") as f:
        f.write(b"partial")
    with open(os.path.join(cold, "w.bin.part.meta"), "wb") as f:
        f.write(b"meta-junk")

    src = CivitaiSource("https://civitai.com")
    record = state_mod.new_record(id="civitai-42-junk",
                                  source="civitai.com", name="junk",
                                  civitai_dir="42-junk")
    with pytest.raises(RuntimeError, match="no completed files"):
        src.make_hot(record)

    hot = os.path.join(config.CIVITAI_DIR_HOT, "42-junk")
    assert not os.path.isdir(hot), "hot dir must not be created"
    assert record["hot"] is False
    assert record["status"] != "done"


def test_civitai_make_hot_reports_cold_to_hot_progress(monkeypatch):
    """defensive-branch pin (civitai.py L765): once the cold dir has
    PASSED the no-completed-files guard (at least one usable, non-.part
    file), make_hot reports the exact progress line through
    on_progress — the UI's job-progress surface for the make-hot job."""
    cold = os.path.join(config.CIVITAI_DIR_COLD, "42-prog")
    os.makedirs(cold)
    with open(os.path.join(cold, "w.bin"), "wb") as f:
        f.write(b"model-bytes")

    src = CivitaiSource("https://civitai.com")
    record = state_mod.new_record(id="civitai-42-prog", source="civitai.com",
                                  name="prog", civitai_dir="42-prog")
    progress = []
    src.make_hot(record, on_progress=progress.append)

    assert progress == ["copying cold dir to hot root..."], \
        "the cold->hot copy must report its exact progress line"
    assert record["hot"] is True


def test_civitai_unhot_removes_hot_dir_and_resets_size(monkeypatch):
    """Tests M2: unhot removes the hot copy and resets the record's hot
    flags/size."""
    hot = os.path.join(config.CIVITAI_DIR_HOT, "42-x")
    os.makedirs(hot)
    with open(os.path.join(hot, "f.bin"), "wb") as f:
        f.write(b"model-bytes")

    src = CivitaiSource("https://civitai.com")
    record = state_mod.new_record(id="civitai-42-x", source="civitai.com",
                                  name="x", civitai_dir="42-x",
                                  hot=True, hot_size_bytes=11)
    src.unhot(record)

    assert not os.path.exists(hot)
    assert record["hot"] is False
    assert record["hot_size_bytes"] == 0


# ---------------------------------------------------------------- update check (Bugs HIGH-2)
# check_for_updates() fetches the MODEL payload (one API call; the
# payload already carries modelVersions) and diffs the LATEST version
# (newest createdAt, Bugs HIGH-1) against the recorded baseline.
# hf_ui.sources.civitai.session.get is pinned per-test so the whole
# suite stays offline (project convention).

class _FakeCheckResponse:
    def __init__(self, payload, exc=None):
        self._payload = payload
        self._exc = exc

    def raise_for_status(self):
        if self._exc is not None:
            raise self._exc

    def json(self):
        return self._payload


def _pin_check_payload(monkeypatch, model_payload):
    import hf_ui.sources.civitai as civ

    def fake_get(url, **kw):
        assert "/api/v1/models/42" in url, url
        return _FakeCheckResponse(model_payload)

    monkeypatch.setattr(civ.session, "get", fake_get)


def _check_model_payload(latest_version, created_at="2024-01-01T00:00:00Z"):
    return {"id": 42, "createdAt": created_at,
            "modelVersions": [latest_version]}


def _v8_payload(updated_at="2024-05-12T00:00:00Z"):
    return {"id": 8, "index": 2, "createdAt": "2024-05-12T00:00:00Z",
            "updatedAt": updated_at,
            "files": [{"name": "m.safetensors", "primary": True,
                       "hashes": {"SHA256": "ab" * 32},
                       "sizeKB": 1000 / 1024}]}


def test_high2_new_release_flags_update(monkeypatch, tmp_path):
    """Bugs HIGH-2 regression pin: the recorded version id is STALE — a
    newer version id exists upstream -> update_available=True, both on
    the returned record and in the persisted state. This is the case
    the dead stats._check_civitai predecessor could NEVER detect (it
    re-fetched only the recorded version id)."""
    import hf_ui.state as st_mod
    from hf_ui import update_checks

    tmp = str(tmp_path)
    state_path = os.path.join(tmp, "s.json")
    monkeypatch.setattr(config, "STATE_FILE", state_path)
    # Round-13 (Test M2): monkeypatch.setattr replaces the manual
    # try/finally reset (restoration at teardown survives mid-body
    # assertion failures — Tests P2-1).
    monkeypatch.setattr(st_mod, "_store", st_mod.StateStore(state_path))

    rec = st_mod.new_record(
        id="civitai-42-x", source="civitai.com", name="x",
        civitai_model_id=42, civitai_version_id=7,
        remote_version_updated_at="2024-01-01T00:00:00Z",
        files=[{"name": "m.safetensors", "api_name": "m.safetensors",
                "sha256": "ab" * 32, "size_bytes": 1000}])
    st_mod.store().upsert(rec)
    _pin_check_payload(monkeypatch, _check_model_payload(_v8_payload()))
    out = update_checks.check_record(dict(rec), "civitai-42-x")
    assert out["update_available"] is True
    db = st_mod.store().get("civitai-42-x")
    assert db["update_available"] is True
    assert db["last_update_check"], "successful check stamps the throttle"


def test_high2_settles_unresolved_record_on_first_check(monkeypatch, tmp_path):
    """Bugs HIGH-2 contract: an unresolved record (import whose metadata
    fetch failed -> no civitai_version_id) settles on its FIRST update
    check — the latest version id becomes the baseline (id + files +
    updatedAt stamp + publish_date) and update_available=False, because
    a fresh baseline is not 'a new version'."""
    import hf_ui.state as st_mod
    from hf_ui import update_checks

    tmp = str(tmp_path)
    state_path = os.path.join(tmp, "s.json")
    monkeypatch.setattr(config, "STATE_FILE", state_path)
    # Round-13 (Test M2): monkeypatch.setattr replaces the manual
    # try/finally reset (restoration at teardown survives mid-body
    # assertion failures — Tests P2-1).
    monkeypatch.setattr(st_mod, "_store", st_mod.StateStore(state_path))

    rec = st_mod.new_record(id="civitai-42-y", source="civitai.com",
                            name="y", civitai_model_id=42)
    st_mod.store().upsert(rec)
    _pin_check_payload(monkeypatch, _check_model_payload(_v8_payload()))
    out = update_checks.check_record(dict(rec), "civitai-42-y")
    assert out["update_available"] is False
    db = st_mod.store().get("civitai-42-y")
    assert db["civitai_version_id"] == 8
    assert db["remote_version_updated_at"] == "2024-05-12T00:00:00Z"
    assert db["publish_date"] == "2024-01-01T00:00:00Z"
    assert db["files"] == [{"name": "m.safetensors",
                            "api_name": "m.safetensors",
                            "size_bytes": 1000,
                            "sha256": "ab" * 32}]


def test_high2_same_version_identical_files_no_flag(monkeypatch):
    """Bugs HIGH-2: same version id + identical primary-file sha/size +
    unchanged version updatedAt -> update_available=False."""
    from hf_ui import update_checks

    rec = {"id": "civitai-42-s", "source": "civitai.com",
           "civitai_model_id": 42,
           "civitai_version_id": 8,
           "remote_version_updated_at": "2024-05-12T00:00:00Z",
           "files": [{"name": "m.safetensors", "api_name": "m.safetensors",
                      "sha256": "ab" * 32, "size_bytes": 1000}]}
    _pin_check_payload(monkeypatch, _check_model_payload(_v8_payload()))
    out = update_checks.check_record(rec)
    assert out["update_available"] is False


def test_high2_check_failure_never_stamps_throttle(monkeypatch):
    """Bugs HIGH-2 contract: network failure -> update_available=None
    AND last_update_check stays unset (a failed check must not silence
    the 6 h throttle window)."""
    import hf_ui.sources.civitai as civ
    from hf_ui import update_checks

    def _boom(*a, **k):
        raise requests.exceptions.ConnectionError("no network")

    monkeypatch.setattr(civ.session, "get", _boom)
    rec = {"id": "civitai-42-f", "source": "civitai.com",
           "civitai_model_id": 42,
           "civitai_version_id": 8,
           "remote_version_updated_at": "2024-05-12T00:00:00Z",
           "files": [{"name": "m.safetensors", "api_name": "m.safetensors",
                      "sha256": "ab" * 32, "size_bytes": 1000}]}
    out = update_checks.check_record(rec)
    assert out["update_available"] is None
    assert out.get("last_update_check") is None


def test_high2_missing_model_id_no_network(monkeypatch):
    """Bugs HIGH-2: no civitai_model_id at all -> update_available=None
    with ZERO network calls (the record is uncheckable, not a
    false positive)."""
    import hf_ui.sources.civitai as civ
    from hf_ui import update_checks

    def _explode(*a, **k):
        raise AssertionError("no API call without civitai_model_id")

    monkeypatch.setattr(civ.session, "get", _explode)
    rec = {"id": "civitai-42-z", "source": "civitai.com", "name": "z",
           "civitai_model_id": None, "files": []}
    out = update_checks.check_record(rec)
    assert out["update_available"] is None


# ----------------- MEDIUM-2 (round 7): check_for_updates' NEVER-raises tail
# Pre-round-7 ONLY the fetch phase was under `except Exception`; the
# settle-on-first-check branch and the final _version_changed() call ran
# OUTSIDE it, so a malformed payload or a corrupted record (hand-edited
# state.json `files`) surfaced as a RAW Starlette 500 on
# POST /api/models/{id}/check-updates instead of update_available=None.

def _matching_latest_payload():
    """Model payload whose latest (and only) version id matches the
    recorded baseline, so the check reaches the file-diff comparison."""
    return {"id": 42, "createdAt": "2024-01-01T00:00:00Z",
            "modelVersions": [{"id": 8, "index": 2,
                               "createdAt": "2024-05-12T00:00:00Z",
                               "updatedAt": "2024-05-12T00:00:00Z",
                               "files": []}]}


def test_medium2_record_files_dict_settles_none(monkeypatch):
    """MEDIUM-2 (round 7): `files` as a DICT (hand-edited state.json)
    with a matching latest version id -> the file-diff comparison raises
    inside the check path and must settle on update_available=None
    (NEVER raise), with last_update_check stamped (the API outcome
    succeeded)."""
    src = CivitaiSource("https://civitai.com")
    monkeypatch.setattr(src, "fetch_model",
                        lambda mid: _matching_latest_payload())
    rec = {"id": "civitai-42-med2", "source": "civitai.com",
           "civitai_model_id": 42, "civitai_version_id": 8,
           "files": {"not": "a list"}}
    src.check_for_updates(rec)   # must not raise
    assert rec["update_available"] is None
    assert rec.get("last_update_check"), \
        "MEDIUM-2: successful API outcome -> the throttle stamp is present"


def test_medium2_record_files_list_of_strings_settles_none(monkeypatch):
    """MEDIUM-2 (round 7): `files` as a list of NON-dicts (["a-string"])
    -> same settle semantics as the dict case."""
    src = CivitaiSource("https://civitai.com")
    monkeypatch.setattr(src, "fetch_model",
                        lambda mid: _matching_latest_payload())
    rec = {"id": "civitai-42-med2b", "source": "civitai.com",
           "civitai_model_id": 42, "civitai_version_id": 8,
           "files": ["a-string"]}
    src.check_for_updates(rec)   # must not raise
    assert rec["update_available"] is None
    assert rec.get("last_update_check"), \
        "MEDIUM-2: successful API outcome -> the throttle stamp is present"


# --------------------------- resolve() URL-input branch (Tests M4, round 7)
def test_resolve_url_form_input_extracts_model_id(monkeypatch):
    """Tests M4 (round 7): the documented URL-input branch (_URL_RE on
    https://civitai.com/models/123) was never exercised before —
    fetch_model receives 123 and the meta dict carries
    civitai_model_id + name + the slugified civitai_dir."""
    src = CivitaiSource("https://civitai.com")
    fetched: list = []
    monkeypatch.setattr(
        src, "fetch_model",
        lambda mid: fetched.append(mid) or {"id": 123, "name": "Some Model"})
    out = src.resolve("https://civitai.com/models/123")
    assert fetched == [123], "the URL's model id must reach fetch_model"
    assert out["civitai_model_id"] == 123
    assert out["name"] == "Some Model"
    assert out["civitai_dir"] == "123-some-model"
