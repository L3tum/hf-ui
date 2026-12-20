"""Round-5 themed-review fixes, pinned at the unit level.

The round-5 review fixes landed uncommitted in the working tree (see
the session task list); this file pins their unit-level seams — one
test per finding, each docstring citing the finding id it pins. The
API-surface pins live in tests/api/test_round5_pins.py.

Findings pinned here: Security H-1 (bind refusal, pure function + CLI
exit-2), Security L-1 (job traceback scrubbing), Tests M3 (Civitai
duplicate sanitized names), Tests M4a-M4d (HuggingFace source
behavior), m3 (_search multi-item exact-top arm), m5 (_api_get
non-dict JSON), m7 (hf_repo_size non-sha head).

Round-6 pins: R6-Sec-M1 (half-configured auth + H-1 refusal, via
main()'s auth read — Maintainability M10's config.auth_configured()),
R6-Lint-2 (HF_UI_PORT set-but-empty /
malformed -> 8080 without crashing).
"""
import os
import subprocess
import sys

import pytest

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.sources.civitai import CivitaiSource
from tests.fakes import FakeStreamResponse  # R6-S2

# ---------------------------------------------------------------------------
# Security H-1: non-loopback bind refusal in open mode
# ---------------------------------------------------------------------------

def test_bind_refusal_reason_allow_and_refuse_cases():
    """Security H-1: pure-function pin for the bind-refusal policy —
    loopback binds (127.0.0.1 / localhost / ::1) are always allowed;
    a non-loopback bind is refused when auth is unset UNLESS
    HF_UI_ALLOW_OPEN_BIND is explicit (or auth is configured)."""
    from hf_ui.__main__ import bind_refusal_reason

    # loopback hosts are always allowed (open mode OK)
    for host in ("127.0.0.1", "localhost", "::1"):
        assert bind_refusal_reason(host, False, False) is None, host
    # non-loopback in open mode -> refusal reason (a loud string; the
    # round id stays dev-facing in the docstring — assert the
    # operator-facing content instead)
    reason = bind_refusal_reason("0.0.0.0", False, False)
    assert reason is not None
    assert "refusing to bind 0.0.0.0" in reason
    # non-loopback is fine when auth is configured ...
    assert bind_refusal_reason("192.168.1.5", True, False) is None
    # ... or when the open bind is explicitly accepted ...
    assert bind_refusal_reason("0.0.0.0", False, True) is None
    # ... and the two overrides compose.
    assert bind_refusal_reason("0.0.0.0", True, True) is None


def test_cli_open_mode_non_loopback_bind_exits_2():
    """Security H-1 (CLI wiring): `python -m hf_ui --host 0.0.0.0` with
    no auth configured must exit with code 2 (refusal) and never reach
    uvicorn.run — the exit-2 contract is what operators and wrappers
    rely on. Fully offline: the refusal path exits before any
    hf_ui.server import."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("HF_UI_USERNAME", "HF_UI_PASSWORD",
                        "HF_UI_ALLOW_OPEN_BIND")}
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    proc = subprocess.run(
        [sys.executable, "-m", "hf_ui", "--host", "0.0.0.0"],
        env=env, capture_output=True, text=True, timeout=60, cwd=repo_root)
    assert proc.returncode == 2, \
        f"Security H-1: expected exit 2, got {proc.returncode}\n{proc.stderr}"
    assert "refusing to bind" in proc.stderr


# ---------------------------------------------------------------------------
# R6-Sec-M1: half-configured auth must not lift the H-1 open-bind refusal
# (continuation of the H-1 CLI section above — pins main()'s auth read
# (config.auth_configured(), Maintainability M10) with a recorder
# uvicorn.run)
# ---------------------------------------------------------------------------

def _main_with_env_and_argv(monkeypatch, env_updates, argv):
    """Invoke hf_ui.__main__.main() with controlled env + argv and a
    recorder uvicorn.run. Returns (exit_code_or_None, recorded_kwargs):
    exit_code is set when main() refused via sys.exit(2); recorded
    kwargs is None when uvicorn.run was never reached."""
    import hf_ui.__main__ as hfmain

    calls = []

    def fake_uvicorn_run(app, **kw):
        calls.append({"app": app, **kw})

    monkeypatch.setattr(hfmain.uvicorn, "run", fake_uvicorn_run)
    for key, value in env_updates.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, "argv", ["hf_ui"] + argv)
    try:
        hfmain.main()
    except SystemExit as exc:
        return exc.code, (calls[0] if calls else None)
    return None, (calls[0] if calls else None)


def test_username_only_does_not_lift_open_bind_refusal(monkeypatch,
                                                       capsys):
    """R6-Sec-M1: with ONLY HF_UI_USERNAME set (auth HALF-configured),
    `--host 0.0.0.0` must still refuse — the auth gate (auth.
    auth_middleware — Arch Major-1, themed project-wide review; the
    old server._auth_middleware was deleted when
    OIDC wired in) engages Basic auth only when BOTH HF_UI_USERNAME
    and HF_UI_PASSWORD are set, so a USERNAME-only env serves
    UNAUTHENTICATED on all interfaces, exactly the exposure the H-1
    refusal exists to prevent. Pins config.auth_configured()'s single
    read semantic (Maintainability M10: import-time constants — main()
    no longer reads the Basic vars from the process env; the test
    monkeypatches the constants, the same pattern as the OIDC pins
    below); monkeypatched argv + env + recorder uvicorn.run, which
    must never be called."""
    from hf_ui import config as cfg

    monkeypatch.setattr(cfg, "HF_UI_USERNAME", "admin")
    monkeypatch.setattr(cfg, "HF_UI_PASSWORD", "")
    code, call = _main_with_env_and_argv(
        monkeypatch,
        {"HF_UI_USERNAME": "admin", "HF_UI_PASSWORD": None,
         "HF_UI_ALLOW_OPEN_BIND": None},
        ["--host", "0.0.0.0"])
    assert code == 2, "USERNAME-only auth must still be refused (exit 2)"
    assert call is None, "uvicorn.run must never be reached"
    assert "refusing to bind" in capsys.readouterr().err


def test_password_only_does_not_lift_open_bind_refusal(monkeypatch,
                                                       capsys):
    """R6-Sec-M1 (mirror pin): with ONLY HF_UI_PASSWORD set,
    `--host 0.0.0.0` must still refuse — the same half-configured
    state, other var first."""
    from hf_ui import config as cfg

    monkeypatch.setattr(cfg, "HF_UI_USERNAME", "")
    monkeypatch.setattr(cfg, "HF_UI_PASSWORD", "hunter2")
    code, call = _main_with_env_and_argv(
        monkeypatch,
        {"HF_UI_USERNAME": None, "HF_UI_PASSWORD": "hunter2",
         "HF_UI_ALLOW_OPEN_BIND": None},
        ["--host", "0.0.0.0"])
    assert code == 2, "PASSWORD-only auth must still be refused (exit 2)"
    assert call is None, "uvicorn.run must never be reached"
    assert "refusing to bind" in capsys.readouterr().err


def test_both_auth_vars_set_lets_open_bind_through(monkeypatch):
    """R6-Sec-M1 (no over-refusal): with BOTH HF_UI_USERNAME and
    HF_UI_PASSWORD set, `--host 0.0.0.0` must NOT refuse — the `and`
    semantics match the middleware (both set = auth configured), so
    uvicorn.run IS called."""
    from hf_ui import config as cfg

    monkeypatch.setattr(cfg, "HF_UI_USERNAME", "admin")
    monkeypatch.setattr(cfg, "HF_UI_PASSWORD", "hunter2")
    code, call = _main_with_env_and_argv(
        monkeypatch,
        {"HF_UI_ALLOW_OPEN_BIND": None},
        ["--host", "0.0.0.0"])
    assert code is None, "both vars set -> no refusal"
    assert call is not None, "uvicorn.run must be called"
    assert call["host"] == "0.0.0.0"


def test_oidc_configured_lifts_open_bind_refusal(monkeypatch):
    """OIDC wave 2 (Security H-1 update): the refusal now applies only
    when NEITHER mechanism is configured. With all three HF_UI_OIDC_*
    vars set (config.oidc_configured() reads config's module
    constants — captured at import time, so they are monkeypatched
    here, not the process env), `--host 0.0.0.0` must NOT refuse:
    auth is configured (via OIDC), so uvicorn.run IS called."""
    from hf_ui import config as cfg
    monkeypatch.setattr(cfg, "HF_UI_OIDC_ISSUER",
                        "https://idp.example.com")
    monkeypatch.setattr(cfg, "HF_UI_OIDC_CLIENT_ID", "hf-ui")
    monkeypatch.setattr(cfg, "HF_UI_OIDC_CLIENT_SECRET", "shh")
    code, call = _main_with_env_and_argv(
        monkeypatch,
        {"HF_UI_USERNAME": None, "HF_UI_PASSWORD": None,
         "HF_UI_ALLOW_OPEN_BIND": None},
        ["--host", "0.0.0.0"])
    assert code is None, "OIDC configured -> no refusal"
    assert call is not None, "uvicorn.run must be called"
    assert call["host"] == "0.0.0.0"


def test_half_configured_oidc_does_not_lift_refusal(monkeypatch, capsys):
    """OIDC wave 2 (mirror pin): TWO of the three HF_UI_OIDC_* vars is
    the same half-configured state as USERNAME-only Basic — the
    all-or-nothing convention means auth is NOT configured, so
    `--host 0.0.0.0` must still refuse (exit 2)."""
    from hf_ui import config as cfg
    monkeypatch.setattr(cfg, "HF_UI_OIDC_ISSUER",
                        "https://idp.example.com")
    monkeypatch.setattr(cfg, "HF_UI_OIDC_CLIENT_ID", "hf-ui")
    # CLIENT_SECRET stays unset ("" in the test-process default).
    code, call = _main_with_env_and_argv(
        monkeypatch,
        {"HF_UI_USERNAME": None, "HF_UI_PASSWORD": None,
         "HF_UI_ALLOW_OPEN_BIND": None},
        ["--host", "0.0.0.0"])
    assert code == 2, "OIDC secret missing must still be refused"
    assert call is None, "uvicorn.run must never be reached"
    assert "refusing to bind" in capsys.readouterr().err


def test_empty_hf_ui_port_env_falls_back_to_8080(monkeypatch):
    """R6-Lint-2: HF_UI_PORT="" (set-but-empty, classic compose
    footgun) must resolve to the default 8080 instead of crashing
    main() with a raw `int('')` ValueError before argparse runs."""
    code, call = _main_with_env_and_argv(
        monkeypatch, {"HF_UI_PORT": ""}, [])
    assert code is None, "no refusal, no traceback"
    assert call is not None and call["port"] == 8080


def test_malformed_hf_ui_port_env_warns_and_falls_back(monkeypatch,
                                                       capsys):
    """R6-Lint-2: a non-integer HF_UI_PORT (e.g. 'notanumber') must
    warn on stderr and fall back to 8080 — mirroring the F7
    HF_UI_CHECK_INTERVAL behavior in stats.py — not crash."""
    code, call = _main_with_env_and_argv(
        monkeypatch, {"HF_UI_PORT": "notanumber"}, [])
    assert code is None, "malformed HF_UI_PORT must not crash main()"
    assert call is not None and call["port"] == 8080
    err = capsys.readouterr().err
    assert "HF_UI_PORT" in err and "notanumber" in err, \
        "the fallback must be LOUD (stderr warning), not silent"


# ---------------------------------------------------------------------------
# Security L-1: job-failure tracebacks are scrubbed before logging
# ---------------------------------------------------------------------------

def test_job_failure_traceback_redacted_before_logging(monkeypatch, caplog):
    """Security L-1: a job-failure traceback must be scrubbed with the
    SAME scrub_error() pass as the persisted state.json fields BEFORE it
    hits the log — pre-fix only the persisted fields were scrubbed and
    the raw traceback (whose last line carries the exception message,
    e.g. a requests URL with token=<key>) landed in docker logs.

    The secret is composed at raise-time (not a literal in the raising
    frame), so only the exception MESSAGE carries it — the pin
    verifies the scrubbed log marks its position and the secret never
    appears."""
    import logging

    from hf_ui import workflows
    from hf_ui.sources.huggingface import HuggingFaceSource

    secret = "SEKRIT-VALUE-123"
    monkeypatch.setattr(config, "CIVITAI_API_KEY", secret)

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--scrubbed", source="huggingface", name="org/scrubbed",
        repo_id="org/scrubbed", status="pending"))

    def fake_start_download(_self, record, on_progress=None):
        raise RuntimeError(
            "GET https://civitai.com/api/download/models/7?token="
            + config.CIVITAI_API_KEY + " failed")

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)

    with caplog.at_level(logging.ERROR, logger="hf_ui.workflows"):
        workflows.job_download("org--scrubbed")

    assert "[REDACTED]" in caplog.text, \
        "the scrubbed traceback must mark the secret's position"
    assert secret not in caplog.text, \
        "Security L-1: the raw secret must not reach the log"
    # the persisted fields go through the same pass (existing contract —
    # asserted here so the pin is self-contained)
    rec = st.get("org--scrubbed")
    assert rec["status"] == "error"
    assert secret not in (rec["message"] or "") + (rec["error"] or "")


# ---------------------------------------------------------------------------
# Tests M3: Civitai download — duplicate sanitized file names
# ---------------------------------------------------------------------------


def test_civitai_download_duplicate_sanitized_names_deduped(monkeypatch):
    """Tests M3 (Arch m7): two remote file names that sanitize to the
    SAME on-disk name ("a b" and "a_b" both -> "a_b") must not silently
    overwrite each other — the second file lands as "<base>-2"
    ("a_b-2") instead of clobbering the first. Pinned against the exact
    suffix behavior (the docstring's 'a b' + 'a_b' -> 'a_b' + 'a_b-2'
    example)."""
    import hf_ui.sources.civitai as civ

    payload1 = b"first-file-bytes"
    payload2 = b"second-file-bytes"
    files = [
        # no hashes -> no SHA verification (the pin is about naming)
        {"name": "a b", "primary": True,
         "downloadUrl": "https://civitai.com/api/download/models/7",
         "sizeKB": 1.0},
        {"name": "a_b", "primary": True,
         "downloadUrl": "https://civitai.com/api/download/models/7",
         "sizeKB": 1.0},
    ]
    model = {"id": 42, "name": "Dup Model",
             "createdAt": "2024-01-01T00:00:00Z",
             "modelVersions": [{"id": 7, "index": 1,
                                "updatedAt": "2024-02-01T00:00:00Z",
                                "files": files}]}

    src = CivitaiSource("https://civitai.com")
    monkeypatch.setattr(src, "fetch_model", lambda mid: model)
    payloads = [payload1, payload2]

    def fake_get(url, **kw):
        assert url == "https://civitai.com/api/download/models/7", url
        return FakeStreamResponse([payloads.pop(0)])
    monkeypatch.setattr(civ.session, "get", fake_get)

    st = state_mod.store()
    rec = state_mod.new_record(id="civitai-42-dup-test", source="civitai.com",
                               name="Dup Model", civitai_model_id=42,
                               civitai_dir="42-dup-test")
    st.upsert(rec)
    record = st.get("civitai-42-dup-test")

    src.start_download(record)

    dest_dir = os.path.join(config.CIVITAI_DIR_COLD, "42-dup-test")
    with open(os.path.join(dest_dir, "a_b"), "rb") as f:
        assert f.read() == payload1, "first file must keep its bytes"
    with open(os.path.join(dest_dir, "a_b-2"), "rb") as f:
        assert f.read() == payload2, \
            "Tests M3: the colliding second file must land as '<base>-2'"
    assert [f["name"] for f in record["files"]] == ["a_b", "a_b-2"]
    assert [f["api_name"] for f in record["files"]] == ["a b", "a_b"], \
        "recorded names are the ON-DISK names; api_name keeps the remote name"


# ---------------------------------------------------------------------------
# Tests M4: HuggingFaceSource behavior pins (the Civitai twins live in
# test_civitai_pipeline.py)
# ---------------------------------------------------------------------------

def test_hf_make_hot_missing_cold_dir_raises():
    """Tests M4a: make_hot on a repo with NO cold cache dir must raise
    RuntimeError naming the failure — the job_make_hot wrapper settles
    status="error" from that exception (the record must never end up
    hot=True without a hot copy existing)."""
    from hf_ui.sources.huggingface import HuggingFaceSource

    record = state_mod.new_record(
        id="org--ghost-hot", source="huggingface", name="org/ghost-hot",
        repo_id="org/ghost-hot")
    with pytest.raises(RuntimeError, match="cold cache dir missing"):
        HuggingFaceSource().make_hot(record)
    assert record.get("hot") is not True, "no hot flag without a hot copy"


def test_hf_start_delete_removes_cold_and_hot_cache_dirs():
    """Tests M4b: start_delete() must actually remove the HF cache repo
    dirs (cold AND hot), not just flip record flags — pre-fix the hot
    cache leaked on delete."""
    from hf_ui.sources.huggingface import HuggingFaceSource, repo_dir_name

    repo_dir = repo_dir_name("org/victim")
    for home in (config.HF_HOME_COLD, config.HF_HOME_HOT):
        snap = os.path.join(home, "hub", repo_dir, "snapshots", "d" * 40)
        os.makedirs(snap)
        with open(os.path.join(snap, "m.bin"), "wb") as f:
            f.write(b"x" * 16)

    record = state_mod.new_record(
        id="org--victim", source="huggingface", name="org/victim",
        repo_id="org/victim")
    record["hot"] = True

    HuggingFaceSource().start_delete(record)

    for home in (config.HF_HOME_COLD, config.HF_HOME_HOT):
        assert not os.path.exists(os.path.join(home, "hub", repo_dir)), \
            f"Tests M4b: {repo_dir} under {home} must be removed"
    assert record["hot"] is False


def test_hf_record_size_local_dir_mode_walks_local_dir():
    """Tests M4c: with local_dir set, record_size() measures the local
    dir (util.dir_size) — not the (nonexistent) HF cache layout."""
    from hf_ui.sources.huggingface import HuggingFaceSource
    from hf_ui.util import dir_size

    local_dir = os.path.join(config.MODEL_ROOT, "sz-model")
    os.makedirs(local_dir)
    total = 0
    for i, size in enumerate((1000, 500)):
        with open(os.path.join(local_dir, f"f{i}.bin"), "wb") as f:
            f.write(b"x" * size)
        total += size

    record = state_mod.new_record(
        id="org--sz", source="huggingface", name="org/sz",
        repo_id="org/sz", local_dir=local_dir)
    assert HuggingFaceSource().record_size(record) == total
    assert HuggingFaceSource().record_size(record) == dir_size(local_dir), \
        "local_dir mode must measure the local dir"


def test_hf_start_download_repo_info_failure_falls_back_to_local_refs(
        monkeypatch):
    """Tests M4d (documented fallback path): when repo_info() fails at
    download time, publish_date stays None and remote_sha falls back to
    the local refs/main commit sha (cache mode) — the download itself
    still succeeds."""
    import huggingface_hub

    sha = "e" * 40
    repo_base = os.path.join(config.HF_HOME_COLD, "hub", "models--org--fallback")
    snap = os.path.join(repo_base, "snapshots", sha)
    os.makedirs(snap, exist_ok=True)
    with open(os.path.join(snap, "m.bin"), "wb") as f:
        f.write(b"w" * 32)
    refs = os.path.join(repo_base, "refs", "main")
    os.makedirs(os.path.dirname(refs), exist_ok=True)
    with open(refs, "w") as f:
        f.write(sha + "\n")

    def fake_snapshot_download(**kwargs):
        assert kwargs["repo_id"] == "org/fallback"
        return os.path.join(snap, "m.bin")

    class _ExplodingApi:
        def repo_info(self, repo_id):
            raise RuntimeError("network failure")

    import hf_ui.sources.huggingface as hf_src
    # R10-P2: reset the shared client so the patched HfApi is the one used
    # (a prior test's fake may still be cached in _HF_API).
    monkeypatch.setattr(hf_src, "_HF_API", None)
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)
    monkeypatch.setattr(huggingface_hub, "HfApi",
                        lambda *a, **k: _ExplodingApi())

    record = state_mod.new_record(
        id="org--fallback", source="huggingface", name="org/fallback",
        repo_id="org/fallback")
    hf_src.HuggingFaceSource().start_download(record)

    assert record["status"] == "done"
    assert record["publish_date"] is None, \
        "a failed repo_info() must leave publish_date unset"
    assert record["remote_sha"] == sha, \
        "remote_sha must fall back to the local refs/main commit"


# ---------------------------------------------------------------------------
# m3: _search multi-item + top-exact-name arm
# ---------------------------------------------------------------------------

class _FakeApiResponse:
    """Mimics a requests JSON API response."""

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_search_multi_item_exact_top_name_returns_top(monkeypatch):
    """m3: the exact-name shortcut arm with MORE THAN ONE item — the
    first item's name matching the query (case-insensitively) is
    returned directly, no CandidatesError. (The single-item arm is
    already pinned in test_civitai_pipeline.py's
    test_search_exact_name_shortcut; the multi-item + exact-top arm was
    the uncovered branch.)"""
    import hf_ui.sources.civitai as civ

    items = [
        {"id": 1, "name": "Exact Match", "type": "Checkpoint",
         "modelVersions": [1]},
        {"id": 2, "name": "Exact Match Deluxe", "type": "Checkpoint",
         "modelVersions": [1]},
    ]
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: _FakeApiResponse({"items": items}))
    src = CivitaiSource("https://civitai.com")
    result = src._search("exact match")
    assert result["id"] == 1, \
        "m3: exact top-name match must win even with multiple items"


def test_search_non_dict_items_entries_filtered_or_malformed(monkeypatch):
    """Themed review (Bugs LOW-3): upstream `items` elements are not
    guaranteed to be objects — pre-fix a non-dict entry raised
    TypeError/AttributeError inside _search -> 500 on the add route
    (which maps only ValueError/RuntimeError/KeyError/CandidatesError/
    RemoteLookupError to clean statuses). Pins all three arms: a list of
    PURE garbage -> ValueError (the malformed-upstream class -> clean
    400), a mixed list -> the surviving single dict is returned
    directly by the len(items) == 1 arm, and an explicit "items": null
    behaves like empty -> 'no Civitai model found' ValueError."""
    import hf_ui.sources.civitai as civ

    src = CivitaiSource("https://civitai.com")

    # Arm 1: pure garbage (no dict entries at all).
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: _FakeApiResponse({"items": [123, "junk"]}))
    with pytest.raises(ValueError, match="malformed upstream"):
        src._search("anything")

    # Arm 2: mixed garbage + one dict -> the surviving dict wins via the
    # len(items) == 1 arm.
    items = ["junk",
             {"id": 7, "name": "Solo", "type": "Checkpoint",
              "modelVersions": []}]
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: _FakeApiResponse({"items": items}))
    result = src._search("solo")
    assert result["id"] == 7, \
        "Bugs LOW-3: non-dict entries are dropped, the surviving dict wins"

    # Arm 3: explicit "items": null behaves like an empty list.
    monkeypatch.setattr(civ.session, "get",
                        lambda *a, **k: _FakeApiResponse({"items": None}))
    with pytest.raises(ValueError, match="no Civitai model found"):
        src._search("missing")


# ---------------------------------------------------------------------------
# m5: _api_get with non-dict JSON
# ---------------------------------------------------------------------------

def test_api_get_non_dict_json_raises_malformed_value_error(monkeypatch):
    """m5: a 200 response whose JSON is NOT an object (e.g. a list) must
    raise ValueError mentioning 'malformed upstream' — pre-fix it blew up
    later as AttributeError: 'list' object has no attribute 'get' -> 500.
    Arch #7 completion: the class is still a ValueError (this pin holds
    unchanged) but it is now the NAMED MalformedUpstreamError subclass, so
    the add route answers 502 (upstream payload) instead of the 400 this
    docstring used to promise."""
    import hf_ui.sources.civitai as civ

    class _ListResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return [1, 2, 3]

    monkeypatch.setattr(civ.session, "get", lambda *a, **k: _ListResponse())
    src = CivitaiSource("https://civitai.com")
    with pytest.raises(ValueError, match="malformed upstream"):
        src._api_get("/api/v1/models/42")


# ---------------------------------------------------------------------------
# m7: hf_repo_size with a non-sha head_commit
# ---------------------------------------------------------------------------

def test_hf_repo_size_non_sha_head_is_unmeasurable_and_warns(caplog):
    """m7 + R12-SecL4 (round-12 review, Security L-4): a head_commit
    value that is not a 40-char git sha (a mistagged tag like 'v1.2.3',
    or a hand-edited state value) must REFUSE to measure — instead of
    indexing a phantom snapshot dir. R12-SecL4 changed the refusal
    sentinel from 0 to None: the documented contract of
    stats.record_size() is 'returns None — not 0 — when the size
    cannot be measured', and a persisted 0 would display '0 B'
    forever (the size poll path treats a persisted 0 as final). The
    warning is unchanged — the refusal stays LOUD. Pinned at the unit
    level (the only seam that exercises the non-sha branch; the module
    lives in sources/huggingface.py now — stats.py re-exports it
    back-compat)."""
    import logging

    from hf_ui.sources.huggingface import hf_repo_cache_dir, hf_repo_size

    with caplog.at_level(logging.WARNING, logger="hf_ui.huggingface"):
        # Round-13 (H-2): resolved-dir signature.
        size = hf_repo_size(hf_repo_cache_dir(config.HF_HOME_COLD, "org/any"),
                            "not-a-sha")
    assert size is None, \
        "a non-sha head must refuse to measure (None = unmeasurable, " \
        "not a fake measured 0)"
    assert "not a git sha" in caplog.text, \
        "the refusal must be LOUD (a warning), not silent"


# ---------------------------------------------------------------------------
# F3 (themed review) + High-2: the startup roots-conflict WARNING
# ---------------------------------------------------------------------------

def test_startup_roots_conflict_still_starts_without_cli_warning(monkeypatch,
                                                                 capsys,
                                                                 tmp_path):
    """Ponytail D1 (themed review, round 4): with MODEL_ROOT and
    HOT_MODEL_ROOT the SAME directory, main() no longer prints the
    warning on the CLI startup path — the CLI-side duplicate print
    was deleted because the SERVER MODULE owns that print through its
    single startup function (hf_ui/server.py's _startup_warnings, run
    at app lifespan startup — Arch #8, themed review: moved off
    module import; main() only passes the 'hf_ui.server:app' STRING
    to uvicorn, so this in-process pin cannot observe it — and must
    not). The server-side print stays pinned by the subprocess-
    startup suite: tests/api/test_oidc_auth.py's TestStartupWarning
    pins test_roots_conflict_warns_at_startup (the warning fires once
    per lifespan boot) + test_distinct_roots_no_conflict_warning
    (control). This pin: main() STILL starts in the conflicting
    configuration (code None, uvicorn.run reached — serving
    local_dir records directly from $HOT_MODEL_ROOT is an approved
    design, so an equal/nested root pair is warned, not refused)
    and the CLI side prints NO warning (the pre-D1 behavior
    printed 'WARNING:' here). The config constants are forced to
    collide so a future re-addition of a CLI-side print that
    consults config.roots_conflict() would fire and fail this
    pin."""
    from hf_ui import config as cfg

    same = str(tmp_path / "same-root")
    monkeypatch.setattr(cfg, "MODEL_ROOT", same)
    monkeypatch.setattr(cfg, "HOT_MODEL_ROOT", same)
    code, call = _main_with_env_and_argv(
        monkeypatch,
        {"HF_UI_ALLOW_OPEN_BIND": None},
        ["--host", "127.0.0.1"])
    assert code is None, "a roots conflict must not refuse startup"
    assert call is not None, "uvicorn.run must still be reached"
    err = capsys.readouterr().err
    assert "WARNING:" not in err, \
        (f"D1: the CLI side must not print the roots-conflict warning "
         f"(the server-module import owns that print): {err!r}")


def test_startup_distinct_roots_do_not_warn(monkeypatch, capsys,
                                            tmp_path):
    """F3 (themed review) negative control: distinct, non-nested
    roots -> NO WARNING on stderr, uvicorn.run still reached."""
    from hf_ui import config as cfg

    monkeypatch.setattr(cfg, "MODEL_ROOT", str(tmp_path / "m-root"))
    monkeypatch.setattr(cfg, "HOT_MODEL_ROOT", str(tmp_path / "h-root"))
    code, call = _main_with_env_and_argv(
        monkeypatch,
        {"HF_UI_ALLOW_OPEN_BIND": None},
        ["--host", "127.0.0.1"])
    assert code is None
    assert call is not None
    assert "WARNING:" not in capsys.readouterr().err
