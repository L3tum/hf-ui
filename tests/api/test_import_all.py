"""POST /api/discovered/import-all (round-15 F-6): import EVERY
unmanaged on-disk model as one tracked background job.

Contract: always 202 — {"queued": true} when the "import-all" job was
started, which is ALWAYS when the runner accepts it (themed review,
Perf #2: the route no longer pre-scans the discovered list on the
request path — an empty list simply queues and the job itself logs
the no-op summary with the "nothing to import" wording); {"queued":
false, "reason": ...} on runner refusal — themed review (Bugs LOW-3 +
Tests m4): the reason distinguishes the two refusal causes ("import
already running" while a previous job holds the key; "server is
shutting down" when the runner has been shut down). The job reuses
discovery.import_one() per item: expected preconditions arrive as
ImportRefusal and count as skipped (status 409) / failed (any other
status code — themed review, Arch Medium-4: the code, not the reason
text, classifies), EXCEPT a 429 (the shared remote-lookup budget
exhausted by concurrent traffic), which is transient contention and
gets retried in place up to 2 times (3 attempts total) before it
counts as failed (themed review, Arch M2 + Tests m2); an UNEXPECTED
core exception is logged (message scrubbed) and the loop continues,
and the job ends with the
"import-all done: N imported, M skipped (already tracked), K failed"
summary line — suffixed " (nothing to import)" when the discovery
list was empty.
"""
import logging
import os
import threading
import time

from hf_ui import config, discovery, server, workflows
from hf_ui import state as state_mod
from hf_ui.sources.civitai import CivitaiSource
from hf_ui.sources.huggingface import hf_repo_cache_dir


def _seed_hf_cold_cache(repo_id="org/imp"):
    """Create a minimal on-disk cold HF cache repo (cache-mode layout):
    models--<repo>/{refs/main, snapshots/<sha>/m.bin}."""
    sha = "ab" * 20
    base = os.path.join(config.HF_HOME_COLD, "hub",
                        "models--" + repo_id.replace("/", "--"))
    os.makedirs(os.path.join(base, "snapshots", sha), exist_ok=True)
    os.makedirs(os.path.join(base, "refs"), exist_ok=True)
    with open(os.path.join(base, "refs", "main"), "w") as f:
        f.write(sha + "\n")
    with open(os.path.join(base, "snapshots", sha, "m.bin"), "wb") as f:
        f.write(b"x" * 16)
    return base


def _seed_civitai_dir(name, nbytes=64):
    d = os.path.join(config.CIVITAI_DIR_COLD, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w.bin"), "wb") as f:
        f.write(b"x" * nbytes)
    return d


def _wait_for(desc, fn, deadline_s=10.0, interval_s=0.05):
    end = time.time() + deadline_s
    while time.time() < end:
        if fn():
            return
        time.sleep(interval_s)
    raise AssertionError(f"timed out waiting for: {desc}")


def test_import_all_nothing_on_disk_still_queues_and_logs_noop(client,
                                                               caplog):
    """Themed review (Perf #2 / F-6): the route no longer pre-scans the
    discovery list on the request path — nothing on disk STILL queues
    (202 + {"queued": true}), and the job itself logs the no-op
    summary with the "nothing to import" wording.

    (Supersedes the old pin that asserted the route answered
    {"queued": false, "reason": "nothing to import"} — the pre-check
    is gone; the UI's disabled button already keeps users out of the
    empty case, so this API-only path is for curl users.)"""
    caplog.set_level(logging.INFO, logger="hf_ui.workflows")
    r = client.post("/api/discovered/import-all")
    assert r.status_code == 202, r.text
    assert r.json() == {"queued": True}
    _wait_for("no-op import-all job to finish",
              lambda: "import-all" not in server.runner.running_keys())
    assert ("import-all done: 0 imported, 0 skipped (already tracked), "
            "0 failed (nothing to import)") in caplog.text


def test_import_all_queues_and_imports_hf_and_civitai(client, monkeypatch,
                                                      caplog):
    """The happy path: HF + Civitai items on disk -> the job imports
    BOTH through the same per-model core (record shape byte-identical
    to a single-import). Themed review (Perf #2): a second POST
    afterwards — everything is tracked now — STILL queues (the
    pre-check moved into the job), and that job logs the zero-import
    'nothing to import' summary (the discovery list uses the same
    tracked-set inputs as GET /api/models)."""
    _seed_hf_cold_cache("org/all1")
    _seed_civitai_dir("12345-fake-model")
    payload = {
        "id": 12345,
        "createdAt": "2024-01-01T00:00:00Z",
        "modelVersions": [
            {"id": 900, "index": 1, "updatedAt": "2024-01-01T00:00:00Z",
             "files": [{"name": "v1.bin", "primary": True, "sizeKB": 1.0,
                        "hashes": {"SHA256": "ab" * 20}}]},
        ],
    }
    monkeypatch.setattr(CivitaiSource, "fetch_model",
                        lambda self, mid: payload)
    caplog.set_level(logging.INFO, logger="hf_ui.workflows")

    r = client.post("/api/discovered/import-all")
    assert r.status_code == 202, r.text
    assert r.json() == {"queued": True}

    def done():
        data = client.get("/api/models").json()
        return len(data["models"]) == 2 and not data["discovered"]

    _wait_for("import-all to settle both models", done)

    data = client.get("/api/models").json()
    by_id = {m["id"]: m for m in data["models"]}
    hf = by_id["org--all1"]
    assert hf["status"] == "done"
    assert hf["message"] == "imported (pre-existing model)"
    assert hf["remote_sha"] == "ab" * 20
    civ = by_id["civitai-12345-fake-model"]
    assert civ["status"] == "done"
    assert civ["civitai_version_id"] == 900
    # The list endpoint strips `files` (strip_files=True) — check the
    # full record for the stamped file list.
    civ_full = client.get("/api/models/civitai-12345-fake-model").json()
    assert civ_full["files"] and civ_full["files"][0]["api_name"] == "v1.bin"

    # Nothing left unmanaged -> the second POST still queues (themed
    # review: the pre-check moved into the job) and that job logs the
    # zero-import no-op summary.
    r2 = client.post("/api/discovered/import-all")
    assert r2.status_code == 202, r2.text
    assert r2.json() == {"queued": True}
    _wait_for("second no-op import-all job to finish",
              lambda: "import-all" not in server.runner.running_keys())
    assert ("import-all done: 0 imported, 0 skipped (already tracked), "
            "0 failed (nothing to import)") in caplog.text


def test_import_all_refused_while_job_holds_key(client):
    """Runner refusal: with the "import-all" key held by an in-flight
    job (a sentinel here), repeated POSTs all answer 202 +
    {"queued": false, "reason": "import already running"} — the shape
    mirrors check-all's refusal exactly."""
    _seed_hf_cold_cache("org/r1")

    release = threading.Event()

    def blocker():
        release.wait(30)

    assert server.runner.submit("import-all", blocker) is True
    try:
        for _ in range(2):
            r = client.post("/api/discovered/import-all")
            assert r.status_code == 202, r.text
            assert r.json() == {"queued": False,
                                "reason": "import already running"}
    finally:
        release.set()
    _wait_for("sentinel job to finish",
              lambda: "import-all" not in server.runner.running_keys())


def test_import_all_one_item_raises_others_still_import(client, monkeypatch,
                                                        caplog):
    """Failure isolation: an UNEXPECTED exception from the import core
    on one item is logged (message scrubbed) and the loop continues —
    the remaining items still import, the server keeps serving, and the
    failing item leaves no record behind (it stays discovered).

    Themed review (Tests Minor-4): the exception message carries a REAL
    configured secret value so the scrub is actually exercised —
    'secret=LEAKED' matched no scrub pattern, so a regression that
    dropped the scrub (or the now-explicit scrubbed traceback) would
    have gone green."""
    _seed_hf_cold_cache("org/fi1")
    _seed_hf_cold_cache("org/fi2")

    secret = "sekrit-token-123"   # matches the codebase's scrub-pinned value
    monkeypatch.setattr(config, "CIVITAI_API_KEY", secret)

    real = discovery.hf_head_commit_dir

    def boom(repo_dir):
        if os.path.basename(repo_dir).endswith("--fi1"):
            raise RuntimeError(f"unexpected core failure token={secret}")
        return real(repo_dir)

    monkeypatch.setattr(discovery, "hf_head_commit_dir", boom)
    caplog.set_level(logging.INFO, logger="hf_ui.workflows")

    r = client.post("/api/discovered/import-all")
    assert r.status_code == 202, r.text
    assert r.json() == {"queued": True}

    def done():
        data = client.get("/api/models").json()
        return (any(m["id"] == "org--fi2" for m in data["models"])
                and "import-all" not in server.runner.running_keys())

    _wait_for("job to finish despite the fi1 item raising", done)

    data = client.get("/api/models").json()
    ids = [m["id"] for m in data["models"]]
    assert "org--fi2" in ids, "the good item must still import"
    assert "org--fi1" not in ids, "the raising item must leave no record"
    # ...so fi1 is still unmanaged on disk -> still listed as discovered.
    assert any(it.get("repo_id") == "org/fi1" for it in data["discovered"])
    # The server kept serving through the whole job.
    assert client.get("/api/models").status_code == 200

    # The raw traceback tail is what log.exception() used to append
    # UNSCRUBBED (themed review, Arch Medium-5): the secret value must
    # be redacted in the logged traceback text, not just the message.
    assert secret not in caplog.text, "secret leaked into the job log"
    assert "[REDACTED]" in caplog.text
    assert "RuntimeError: unexpected core failure token=[REDACTED]" \
        in caplog.text
    assert ("import-all: org/fi1 raised:") in caplog.text
    assert ("import-all done: 1 imported, 0 skipped (already tracked), "
            "1 failed") in caplog.text


def test_import_all_expected_precondition_reason_counts_as_failed(
        client, monkeypatch, caplog):
    """An item whose precondition fails AT RUNTIME (the repo vanished
    between snapshot and run — e.g. another tool cleaned it up) counts
    as FAILED with its reason logged — it is an expected reason, not an
    exception, so the warning path (not log.exception) fires."""
    st = state_mod.store()
    items = [
        {"source": "huggingface",
         "cache_dir": hf_repo_cache_dir(config.HF_HOME_COLD, "org/vanished"),
         "repo_id": "org/vanished"},
    ]
    monkeypatch.setattr(discovery, "discover_untracked",
                        lambda *a, **kw: list(items))
    caplog.set_level(logging.INFO, logger="hf_ui.workflows")

    workflows.job_import_all()   # run the job body synchronously

    assert st.get("org--vanished") is None
    assert ("import-all: org/vanished not imported: "
            "repo org/vanished not found in the local HF cache") in caplog.text
    assert ("import-all done: 0 imported, 0 skipped (already tracked), "
            "1 failed") in caplog.text


def test_import_all_job_counts_skipped_already_tracked(client, monkeypatch,
                                                       caplog):
    """The SKIPPED counter path: an item that is on disk but already
    tracked by the time the job's import_one() runs (the race with a
    concurrent single-import) counts as skipped — its own log line,
    never a failure."""
    _seed_hf_cold_cache("org/skip1")
    _seed_hf_cold_cache("org/ok1")
    st = state_mod.store()
    st.upsert(state_mod.new_record(id="org--skip1", name="org/skip1",
                                   source="huggingface", repo_id="org/skip1",
                                   status="done"))

    # Deterministic race simulation: the discovery list still carries
    # org/skip1 even though the record already exists.
    items = [
        {"source": "huggingface",
         "cache_dir": hf_repo_cache_dir(config.HF_HOME_COLD, "org/skip1"),
         "repo_id": "org/skip1"},
        {"source": "huggingface",
         "cache_dir": hf_repo_cache_dir(config.HF_HOME_COLD, "org/ok1"),
         "repo_id": "org/ok1"},
    ]
    monkeypatch.setattr(discovery, "discover_untracked",
                        lambda *a, **kw: list(items))
    caplog.set_level(logging.INFO, logger="hf_ui.workflows")

    workflows.job_import_all()   # run the job body synchronously

    assert st.get("org--ok1") is not None
    assert st.get("org--ok1")["status"] == "done"
    assert "import-all: org/skip1 already tracked; skipping" in caplog.text
    assert ("import-all done: 1 imported, 1 skipped (already tracked), "
            "0 failed") in caplog.text


def test_import_all_429_retries_in_place_then_succeeds(client, monkeypatch,
                                                       caplog):
    """Themed review (Arch M2 + Tests m2): a 429 refusal is transient
    contention on the shared REMOTE_LOOKUP_SEM budget (concurrent UI
    traffic), NOT a permanent failure of the item — the job retries
    the same import_one() call in place (up to 2 retries / 3 attempts
    total, sleeping IMPORT_RETRY_DELAY_SECONDS between attempts). Two
    429s then a success -> the item IS imported and the summary
    counts it as imported, never failed."""
    items = [
        {"source": "huggingface", "cache_dir": "models--org--r429",
         "repo_id": "org/r429"},
    ]
    monkeypatch.setattr(discovery, "discover_untracked",
                        lambda *a, **kw: list(items))
    monkeypatch.setattr(workflows, "IMPORT_RETRY_DELAY_SECONDS", 0)

    calls = {"n": 0}

    def flaky_import(st_, source, *, repo_id=None, model_dir=None):
        calls["n"] += 1
        if calls["n"] <= 2:
            return None, discovery.ImportRefusal(
                "too many concurrent imports in flight; retry shortly",
                429)
        return {"id": "org--r429"}, None

    monkeypatch.setattr(discovery, "import_one", flaky_import)
    caplog.set_level(logging.INFO, logger="hf_ui.workflows")

    workflows.job_import_all()   # run the job body synchronously

    assert calls["n"] == 3, "first attempt + 2 retries, then stop"
    assert ("import-all: org/r429: remote-lookup budget exhausted "
            "(429); retry 1/2 in 0 s") in caplog.text
    assert ("import-all: org/r429: remote-lookup budget exhausted "
            "(429); retry 2/2 in 0 s") in caplog.text
    assert ("import-all done: 1 imported, 0 skipped (already tracked), "
            "0 failed") in caplog.text
    assert "not imported" not in caplog.text, \
        "a retried-into-success item leaves no refusal warning"


def test_import_all_persistent_429_counts_failed_with_retry_lines(
        client, monkeypatch, caplog):
    """The retry budget is BOUNDED: a 429 that persists through all 3
    attempts (contention that genuinely does not drain) counts as
    failed — with the two INFO retry lines in between and the
    existing warning for the final refusal."""
    items = [
        {"source": "huggingface", "cache_dir": "models--org--r429p",
         "repo_id": "org/r429p"},
    ]
    monkeypatch.setattr(discovery, "discover_untracked",
                        lambda *a, **kw: list(items))
    monkeypatch.setattr(workflows, "IMPORT_RETRY_DELAY_SECONDS", 0)

    calls = {"n": 0}

    def always_429(st_, source, *, repo_id=None, model_dir=None):
        calls["n"] += 1
        return None, discovery.ImportRefusal(
            "too many concurrent imports in flight; retry shortly", 429)

    monkeypatch.setattr(discovery, "import_one", always_429)
    caplog.set_level(logging.INFO, logger="hf_ui.workflows")

    workflows.job_import_all()   # run the job body synchronously

    assert calls["n"] == 3, "3 attempts total, no further retries"
    assert caplog.text.count("remote-lookup budget exhausted (429)") == 2
    assert ("import-all: org/r429p not imported: too many concurrent "
            "imports in flight; retry shortly") in caplog.text
    assert ("import-all done: 0 imported, 0 skipped (already tracked), "
            "1 failed") in caplog.text


def test_import_all_runner_shutdown_refusal_returns_shutdown_message(
        client, caplog):
    """Themed review (Bugs LOW-3 + Tests m4): JobRunner.submit() refuses
    for TWO distinct reasons — the "import-all" key held by an in-flight
    job, OR the runner being shut down (self._closed -> log line
    'runner is shut down, rejecting job'). The endpoint now answers the
    SHUT-DOWN case with its own distinct message — "server is shutting
    down" — instead of the old misleading "import already running"
    (nothing is running when the runner is closed). The already-running
    message is pinned by test_import_all_refused_while_job_holds_key.
    (Supersedes the old pin
    test_import_all_runner_shutdown_refusal_returns_running_message,
    which recorded the misleading shared message as behavior.)"""
    _seed_hf_cold_cache("org/shutdown1")
    caplog.set_level(logging.INFO, logger="hf_ui.jobs")
    # Arch Major-3 + Ponytail D1 (themed project-wide review): a
    # shut-down runner is PERMANENT — there is no re-open (the old
    # version of this test called server.runner.reset() in a finally to
    # re-open it). The next test's TestClient lifespan cycle creates a
    # FRESH runner at startup (overwriting the module slot), so the
    # rest of the suite never sees this closed instance.
    server.runner.shutdown(wait=False)
    r = client.post("/api/discovered/import-all")
    # FINDING 2 (Arch nit, themed review): the shutdown-window contract is
    # 503 + {"error": ...} on EVERY queue route now — the same envelope
    # add_one already used for "not accepting work". The old pin asserted
    # 202 + {"queued": false, "reason": ...}, which told a client "your
    # request was accepted and merely did nothing" when the truth is that
    # no work will ever be accepted again; the full reasoning lives in
    # tests/api/test_error_envelope.py's shutdown decision note.
    assert r.status_code == 503, r.text
    assert r.json() == {"error": "server is shutting down"}
    # The refusal came from the _closed branch, not the key-held branch:
    # the jobs.py log line names it.
    assert "runner is shut down, rejecting job: import-all" in caplog.text
