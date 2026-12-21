"""Review-round-2 fixes, pinned at the API level.

Pins the unhot endpoint's failure handling (unknown source -> 400 not
500, record untouched), the field-level persistence that no longer
clobbers concurrent field writes, the reserved hot-side infrastructure
paths rejected by POST /api/models, the slugified Civitai import
record-id, the tracked "--" repo that must not leak into "discovered",
the list endpoint no longer shipping files[] metadata, and the
Arch m4 make-hot contract (local_dir records ARE hottable now — seeded
from the destination dir) + the m6 make-hot/add-route refusal contracts.
"""
import os
import time

from hf_ui import config, server
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import HuggingFaceSource

# R6-Arch-1: now_iso() moved to hf_ui.util (leaf clock module).
from hf_ui.util import now_iso
from tests._helpers import wait_record_status


def test_unhot_unknown_source_is_400_not_500(client):
    """An unknown source value in the record is a data-validity failure
    -> clean 400, not a 500 — and the record is left untouched
    (hot still True)."""
    state_mod.store().upsert(
        state_mod.new_record(id="weird--x", source="bogus-source",
                             name="weird", status="done", hot=True))

    r = client.post("/api/models/weird--x/unhot")
    assert r.status_code == 400, f"expected 400, got {r.status_code}: {r.text}"
    assert state_mod.store().get("weird--x")["hot"] is True, \
        "the record must be left untouched on an unknown source"


def test_unhot_record_missing_source_field_is_400_not_500(client):
    """Themed review (Bugs LOW-2): a record dict with NO `source` key at
    all used to raise an uncaught KeyError in the unhot route -> 500;
    it is now the same data-validity class as an unknown source value ->
    clean 400, and the record is left untouched (hot still True)."""
    rec = state_mod.new_record(id="nosource--x", name="nosource",
                               status="done", hot=True)
    del rec["source"]
    state_mod.store().upsert(rec)

    r = client.post("/api/models/nosource--x/unhot")
    assert r.status_code == 400, f"expected 400, got {r.status_code}: {r.text}"
    assert "unknown source" in r.json()["error"], \
        "the 400 body must say the source is unknown (None)"
    assert state_mod.store().get("nosource--x")["hot"] is True, \
        "the record must be left untouched on a missing source field"


def test_unhot_busy_is_409(client):
    """While a download is in flight the hot copy must not be rmtree'd
    from under it."""
    state_mod.store().upsert(
        state_mod.new_record(id="org--busy", source="huggingface",
                             name="org/busy", repo_id="org/busy",
                             status="downloading", hot=True))

    r = client.post("/api/models/org--busy/unhot")
    assert r.status_code == 409, r.text


def test_unhot_success_removes_hot_copy(client):
    """A successful unhot rmtree's the hot copy dir and settles the
    record: hot=False, hot_size_bytes=0."""
    hot_dir = os.path.join(config.CIVITAI_DIR_HOT, "77-gone-hot")
    os.makedirs(hot_dir, exist_ok=True)
    with open(os.path.join(hot_dir, "w.bin"), "wb") as f:
        f.write(b"x" * 8)

    state_mod.store().upsert(
        state_mod.new_record(id="civitai-77-gone-hot", source="civitai.com",
                             name="gone-hot", civitai_model_id=77,
                             civitai_dir="77-gone-hot", status="done",
                             hot=True, hot_size_bytes=1))

    r = client.post("/api/models/civitai-77-gone-hot/unhot")
    assert r.status_code == 200, r.text
    assert not os.path.exists(hot_dir), "the hot copy dir must be removed"
    rec = state_mod.store().get("civitai-77-gone-hot")
    assert rec["hot"] is False
    assert rec["hot_size_bytes"] == 0


def test_unhot_does_not_clobber_concurrent_field_writes(client, monkeypatch):
    """The unhot persistence is FIELD-LEVEL (hot=False, hot_size_bytes=0):
    a field written concurrently during src.unhot() (here: update_available
    from a check_one) must survive — a whole-record upsert of the
    pre-operation snapshot would have clobbered it."""
    state_mod.store().upsert(
        state_mod.new_record(id="org--unhot", source="huggingface",
                             name="org/unhot", repo_id="org/unhot",
                             status="done", hot=True, hot_size_bytes=999))

    def fake_unhot(self, record):
        # A check_one running mid-unhot writes these fields.
        state_mod.store().update("org--unhot", update_available=True,
                                 last_update_check=now_iso())

    monkeypatch.setattr(HuggingFaceSource, "unhot", fake_unhot)

    r = client.post("/api/models/org--unhot/unhot")
    assert r.status_code == 200, r.text

    rec = state_mod.store().get("org--unhot")
    assert rec["hot"] is False
    assert rec["hot_size_bytes"] == 0
    assert rec["update_available"] is True, \
        "a whole-record upsert of the pre-operation snapshot would have " \
        "clobbered the concurrently written field"


def test_add_model_reserved_hot_civitai_dir_400(client):
    """The hot-side Civitai root is reserved infrastructure — a model
    local_dir equal to it would scatter repo-controlled file names into
    $HOT_MODEL_ROOT/civitai."""
    os.makedirs(config.CIVITAI_DIR_HOT, exist_ok=True)
    r = client.post("/api/models",
                    json={"source": "civitai.com", "name": "m",
                          "local_dir": config.CIVITAI_DIR_HOT})
    assert r.status_code == 400, \
        f"reserved hot civitai dir must be rejected: {r.text}"


def test_add_model_reserved_hot_hf_cache_400(client):
    """Same for a path under $HF_HOME_HOT: snapshot_download would merge
    repo-controlled names into the hot HF cache (make_hot's copytree uses
    dirs_exist_ok=True)."""
    target = os.path.join(config.HF_HOME_HOT, "some-model-dir")
    os.makedirs(target, exist_ok=True)
    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/x",
                          "local_dir": target})
    assert r.status_code == 400, \
        f"reserved hot HF cache path must be rejected: {r.text}"


def test_import_civitai_suffix_slugified_matches_add_route(client, monkeypatch):
    """A "42-Test Model" import dir must derive the same record id the
    add route derives for the same remote model ("civitai-42-test-model")
    — otherwise one model gets tracked twice under two ids."""
    import hf_ui.sources.civitai as civ

    monkeypatch.setattr(
        civ.CivitaiSource, "fetch_model",
        lambda self, model_id: {"id": 42, "createdAt": None,
                                "modelVersions": []})

    os.makedirs(os.path.join(config.CIVITAI_DIR_COLD, "42-Test Model"),
                exist_ok=True)

    r = client.post("/api/discovered/import",
                    json={"source": "civitai.com",
                          "model_dir": "42-Test Model"})
    assert r.status_code == 200, r.text
    assert r.json()["id"] == "civitai-42-test-model"


def test_discover_does_not_list_tracked_dashdash_repo(client):
    """A tracked repo whose id itself contains "--" ("a--b--c") plus its
    on-disk cache dir must NOT appear in "discovered": the naive
    "--" -> "/" inverse would fabricate the repo id "a/b--c" and the
    client could import a permanently dead record."""
    state_mod.store().upsert(
        state_mod.new_record(id="a--b--c", source="huggingface",
                             name="a--b--c", repo_id="a--b--c",
                             status="done"))
    os.makedirs(os.path.join(config.HF_HOME_COLD, "hub",
                             "models--a--b--c", "snapshots"),
                exist_ok=True)

    r = client.get("/api/models")
    assert r.status_code == 200
    discovered_repo_ids = [d["repo_id"] for d in r.json()["discovered"]]
    assert "a/b--c" not in discovered_repo_ids, \
        "the lossy '--' -> '/' inverse must not fabricate a repo id"


def test_discover_excludes_tracked_repo_via_repo_id_branch(client):
    """R6-TM1 (review Tests Minor T-M1): _discover's SECOND exclusion
    branch — the naive "--" -> "/" inverse of the on-disk dir name
    checked against the tracked repo_id set — must exclude a tracked
    repo whose record-id does NOT match the dir-name form (the first,
    record-id branch misses it). Without this branch the dir would leak
    into "discovered" and offer an import that fabricates a dead twin
    record."""
    state_mod.store().upsert(
        state_mod.new_record(id="custom-id-not-a-slug", source="huggingface",
                             name="org/x", repo_id="org/x", status="done"))
    os.makedirs(os.path.join(config.HF_HOME_COLD, "hub",
                             "models--org--x", "snapshots"),
                exist_ok=True)

    r = client.get("/api/models")
    assert r.status_code == 200
    discovered_repo_ids = [d["repo_id"] for d in r.json()["discovered"]]
    assert "org/x" not in discovered_repo_ids, \
        "tracked repo (via repo_id branch) leaked into discovered"


def test_discover_excludes_tracked_civitai_dir(client):
    """R6-TM1 (review Tests Minor T-M1): a tracked Civitai model dir that
    also exists on disk must NOT appear in "discovered" (the
    `entry in tracked_civitai_dirs` exclusion) — otherwise the UI offers
    to import it again and the import route answers 409 (the
    duplicate-import -> 409 loop risk)."""
    state_mod.store().upsert(
        state_mod.new_record(id="civitai-77-t", source="civitai.com",
                             name="t", civitai_model_id=77,
                             civitai_dir="77-tracked-model", status="done"))
    os.makedirs(os.path.join(config.CIVITAI_DIR_COLD, "77-tracked-model"),
                exist_ok=True)

    r = client.get("/api/models")
    assert r.status_code == 200
    discovered_dirs = [d["cache_dir"] for d in r.json()["discovered"]]
    assert "77-tracked-model" not in discovered_dirs, \
        "tracked civitai dir leaked into discovered"


def test_list_endpoint_does_not_ship_files_metadata(client):
    """files[] is write-side metadata the UI never reads from the list —
    the poll payload strips it; GET /api/models/{id} still returns the
    full record including files."""
    state_mod.store().upsert(
        state_mod.new_record(id="civitai-1-f", source="civitai.com",
                             name="f", civitai_model_id=1,
                             civitai_dir="1-f", status="done",
                             files=[{"name": "big.bin", "api_name": "big.bin",
                                     "size_bytes": 100, "sha256": "ab" * 32}]))

    r = client.get("/api/models")
    assert r.status_code == 200
    models = r.json()["models"]
    assert models, "the record must appear in the list"
    assert "files" not in models[0], \
        "the list endpoint must not ship files metadata"

    r2 = client.get("/api/models/civitai-1-f")
    assert r2.status_code == 200
    assert r2.json()["files"], "the detail endpoint returns the full record"


def test_make_hot_local_dir_record_accepted_and_settles(client, monkeypatch):
    """Arch m4 (lifted): a local_dir HF model IS make-hottable now —
    a NORMAL local_dir record's make-hot still settles done +
    hot=True: the positive control for the C1 destination gate at
    job_make_hot (now including round 3's containment-aware
    cross-record scans, ARM Y / ARM Z) — this record's derived
    artifact overlaps nobody else's local_dir and nobody's artifact,
    so the gate must let it through. The route queues the job (202)
    and the job settles hot=True + status='done' WITHOUT touching
    the user's local_dir (the model file in the user's dir survives
    — make-hot copies, never moves), offline, against a faked
    verification pass that asserts the hot-hub cache_dir boundary
    (no network in tests)."""
    import huggingface_hub

    local_dir = os.path.join(config.MODEL_ROOT, "sub")
    os.makedirs(local_dir, exist_ok=True)
    with open(os.path.join(local_dir, "model.safetensors"), "wb") as f:
        f.write(b"x" * 8)
    state_mod.store().upsert(
        state_mod.new_record(id="org--localdir", source="huggingface",
                             name="org/localdir", repo_id="org/localdir",
                             status="done", local_dir=local_dir,
                             remote_sha="a" * 40))

    def fake_snapshot_download(**kw):
        # Only the hot-hub verification call carries cache_dir=.
        assert kw.get("cache_dir") == os.path.join(config.HF_HOME_HOT, "hub")
        return "/tmp/fake-hot"

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        fake_snapshot_download)

    r = client.post("/api/models/org--localdir/hot")
    assert r.status_code == 202, r.text

    # The record STARTS at status="done" + hot=False, so terminal
    # status alone is not proof the make-hot job ran (it settles back
    # to "done") — the `also` predicate is the job-ran proof (Tests #9
    # semantics, tests/_helpers.py). Waiting on hot=True ALONE was the
    # flake: hot=True lands in the job's INTERMEDIATE save while the
    # status is still "making_hot", microseconds before the terminal
    # "done" write lands, so the wait must require both.
    rec = wait_record_status("org--localdir", also=lambda r: (
        r.get("hot") is True or r["status"] == "error"))
    assert rec["status"] == "done", f"make-hot must settle done: {rec}"
    assert os.path.isfile(os.path.join(local_dir, "model.safetensors")), \
        "the user's local_dir must survive make-hot (copy, never move)"


def test_make_hot_runner_shutting_down_says_why(client, monkeypatch):
    """Arch m6b + FINDING 2 (Arch nit): when the runner refuses because it
    is shut down, every queue route answers 503 + {"error": "server is
    shutting down"} — the same "not accepting work" envelope add_one uses
    (the old pin asserted 202 + a {"queued": false, "reason": ...} body;
    decision note in tests/api/test_error_envelope.py). The WHY still has
    to be in the message: 'job already running' would be a lie."""
    monkeypatch.setattr(server.runner, "_closed", True)
    state_mod.store().upsert(
        state_mod.new_record(id="org--shutdown", source="huggingface",
                             name="org/shutdown", repo_id="org/shutdown",
                             status="done"))

    r = client.post("/api/models/org--shutdown/hot")
    assert r.status_code == 503, r.text
    assert r.json() == {"error": "server is shutting down"}


def test_make_hot_busy_says_job_already_running(client):
    """Arch m6b: when the runner refuses because a job with the same key
    is still running, the 202 body says 'job already running'."""
    state_mod.store().upsert(
        state_mod.new_record(id="org--busyjob", source="huggingface",
                             name="org/busyjob", repo_id="org/busyjob",
                             status="done"))

    # Occupy the record's job slot with a slow no-op under its key.
    assert server.runner.submit("org--busyjob", lambda: time.sleep(0.5)), \
        "the slow no-op must be accepted (the runner is healthy here)"

    r = client.post("/api/models/org--busyjob/hot")
    assert r.status_code == 202, r.text
    assert r.json() == {"queued": False, "reason": "job already running"}

    # Wait for the slow job to finish so the global runner is left clean
    # (a leaked key would poison later tests' submits).
    deadline = time.time() + 10
    while "org--busyjob" in server.runner.running_keys() \
            and time.time() < deadline:
        time.sleep(0.05)
    assert "org--busyjob" not in server.runner.running_keys(), \
        "the slow no-op must finish before the test ends"


def test_add_model_runner_closed_503_settles_record_to_error(client, monkeypatch):
    """Arch m6a: if the runner refuses the download job (shutting down),
    the add route must settle the just-created record to status='error'
    and answer 503 — not leave it 'pending' until the next boot's
    reconciliation."""
    monkeypatch.setattr(server.runner, "_closed", True)

    r = client.post("/api/models",
                    json={"source": "huggingface", "name": "org/rej"})
    assert r.status_code == 503, r.text
    assert "shutting down" in r.json()["error"]

    rec = state_mod.store().get("org--rej")
    assert rec is not None, "the record must still exist"
    assert rec["status"] == "error"
    assert "shutting down" in rec["message"], \
        "the record's message must say why it was settled to error"
    assert rec["error"] == "job queue closed"
