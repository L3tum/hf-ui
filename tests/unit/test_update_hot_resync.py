"""Round-6 pins for the update-job hot re-sync (R6-B1) and the pre-job
snapshot deepcopy (R6-Arch-3), at the wrapper level.

The end-to-end behavior pins (the hot copy actually re-synced through
the real routes, settle-to-error through the real job pool) live in
tests/e2e/test_e2e_offline.py; these tests exercise `job_download`
with updating=True directly — the real wrapper path, no routing.
"""
import os

from hf_ui import config, workflows
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import HuggingFaceSource
from hf_ui.util import scrub_error


def test_update_hot_resync_failure_settles_error_and_keeps_hot(temp_store,
                                                               monkeypatch):
    """R6-B1 failure path (wrapper level): make_hot raising during the
    update re-sync must settle status='error' with message AND error
    citing the hot resync failure, keep hot=True (the stale hot copy is
    the last working copy), persist sizes, and NOT run
    _persist_job_success (no 'done' settle on a failed resync)."""
    temp_store.upsert(state_mod.new_record(
        id="org--hotfail", source="huggingface", name="org/hotfail",
        repo_id="org/hotfail", status="done", hot=True))

    def fake_start_download(_self, record, on_progress=None):
        record["remote_sha"] = "c" * 40    # the cold update applied
        record["status"] = "done"
        record["message"] = ""

    def fake_make_hot(_self, record, on_progress=None):
        # Partial mutation before the raise — the settle must NOT trust
        # record fields, only the scrubbed exception text.
        record["hot"] = False
        record["message"] = "half-baked"
        raise RuntimeError("resync boom")

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)
    monkeypatch.setattr(HuggingFaceSource, "make_hot", fake_make_hot)

    settled = []
    monkeypatch.setattr(workflows, "_persist_job_success",
                        lambda mid, record, extra=None: settled.append(mid))

    workflows.job_download("org--hotfail", updating=True)

    rec = temp_store.get("org--hotfail")
    assert rec["status"] == "error", f"got {rec['status']!r}"
    assert "hot resync failed" in rec["message"], rec["message"]
    assert "resync boom" in rec["message"], rec["message"]
    assert rec["error"] == rec["message"], \
        "error field must carry the same scrubbed settle string"
    assert rec["hot"] is True, \
        "hot must stay True — the partial make_hot mutation is ignored"
    assert settled == [], "_persist_job_success must not run on failure"
    assert rec["update_available"] is None, \
        "a failed update must not clear the 'new version' badge"
    assert rec["size_bytes"] is not None, \
        "R6-B1: _persist_sizes must run on the failure path too"


def test_in_place_files_mutation_reaches_state_json(temp_store, monkeypatch):
    """R6-Arch-3: a source that appends to record["files"] IN PLACE
    during start_download must see the change persisted — the old
    shallow `before = dict(record)` aliased the list between the
    pre-job snapshot and the record, so the delta comparison saw
    identical objects and dropped the change from state.json."""
    temp_store.upsert(state_mod.new_record(
        id="org--mut", source="huggingface", name="org/mut",
        repo_id="org/mut", status="pending",
        files=[{"name": "v1.bin", "size_bytes": 1}]))

    def fake_start_download(_self, record, on_progress=None):
        record["files"].append({"name": "v2.bin", "size_bytes": 1})
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)

    workflows.job_download("org--mut")

    rec = temp_store.get("org--mut")
    assert [f["name"] for f in rec["files"]] == ["v1.bin", "v2.bin"], \
        f"R6-Arch-3: in-place files mutation lost, got {rec['files']!r}"


def test_redownload_hot_local_dir_record_resyncs_hot(temp_store, monkeypatch):
    """Re-download (updating=False) of a HOT local_dir record must
    re-sync the hot copy: since destination-dir make-hot exists, the
    pre-destination-dir-era skip ('hot record with local_dir —
    impossible combo') is gone, and make_hot re-seeds the hot snapshots
    from the just-refreshed destination dir. hot=True survives a failed
    resync exactly as for cache-mode records."""
    temp_store.upsert(state_mod.new_record(
        id="org--ldhot", source="huggingface", name="org/ldhot",
        repo_id="org/ldhot", status="done", hot=True,
        local_dir=os.path.join(config.MODEL_ROOT, "ldhot")))

    calls = []

    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"
        record["message"] = ""

    def fake_make_hot(_self, record, on_progress=None):
        calls.append("resync")

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)
    monkeypatch.setattr(HuggingFaceSource, "make_hot", fake_make_hot)

    workflows.job_download("org--ldhot", updating=False)

    assert calls == ["resync"], \
        "the hot copy must re-sync from the refreshed local_dir"
    rec = temp_store.get("org--ldhot")
    assert rec["status"] == "done"
    assert rec["hot"] is True
    # A re-download is NOT an update: the badge must be left alone.
    assert rec["update_available"] is None


def test_status_done_not_visible_before_sizes_persist(temp_store, monkeypatch):
    """CI-race pin (2026-12-10): _apply_job_changes used to persist the
    job's status delta (pending -> done) BEFORE _persist_sizes ran, so
    a poll (the e2e _wait_status) could observe status='done' while
    size_bytes was still None. Status transitions must settle only via
    _persist_job_success/_settle_error, which run after the sizes are
    in — the size measurement must see the record still busy."""
    temp_store.upsert(state_mod.new_record(
        id="org--race", source="huggingface", name="org/race",
        repo_id="org/race", status="pending"))

    statuses_at_measure = []
    real_record_size = workflows.record_size

    def spy_record_size(rec):
        statuses_at_measure.append(
            state_mod.store().get("org--race")["status"])
        return real_record_size(rec)

    monkeypatch.setattr(workflows, "record_size", spy_record_size)

    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"
        record["message"] = ""
        record["remote_sha"] = "a" * 40

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)

    workflows.job_download("org--race")

    assert statuses_at_measure == ["downloading"], \
        ("sizes must be measured while the record is still busy — "
         f"observed {statuses_at_measure}")
    rec = temp_store.get("org--race")
    assert rec["status"] == "done"
    assert rec["size_bytes"] is not None


def test_update_hot_resync_refused_settles_error_and_keeps_hot(
        temp_store, monkeypatch):
    """R6-B1 + C1 (themed review, round 2): the REFUSAL path's settle
    semantics (complement to the FAILURE-path pin at the top of this
    file). A HOT record whose local_dir derives an artifact the REAL
    check_hot_artifact_destination refuses (local_dir=
    $MODEL_ROOT/huggingface -> artifact $HOT_MODEL_ROOT/huggingface
    CONTAINS the default HF_HOME_HOT) must settle status='error',
    with the message citing BOTH the cold-update success and the
    refusal ("update applied to cold copy but hot resync failed:
    hot resync refused: ..."), keep hot=True (the stale hot copy is
    the last working copy), set error == message, NEVER call
    make_hot (the refusal precedes the resync), and never run
    _persist_job_success (no 'done' settle may happen). The
    in-code-documented settle semantics of the refusal path are
    NEVER exercised by the suite — a wiring regression there (e.g.
    settling done, or calling make_hot despite the refusal) would
    pass the whole suite green (Tests-#1/Ponytail-N4.2, themed
    review round 2)."""
    local_dir = os.path.join(config.MODEL_ROOT, "huggingface")
    os.makedirs(local_dir, exist_ok=True)
    temp_store.upsert(state_mod.new_record(
        id="org--resyncref", source="huggingface",
        name="org/resyncref", repo_id="org/resyncref", status="done",
        hot=True, local_dir=local_dir))

    def fake_start_download(_self, record, on_progress=None):
        record["remote_sha"] = "c" * 40    # the cold update applied
        record["status"] = "done"
        record["message"] = ""

    def fake_make_hot(_self, record, on_progress=None):
        raise AssertionError(
            "make_hot must NOT be called — the gate refusal precedes "
            "the resync")

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)
    monkeypatch.setattr(HuggingFaceSource, "make_hot", fake_make_hot)

    settled = []
    monkeypatch.setattr(workflows, "_persist_job_success",
                        lambda mid, record, extra=None: settled.append(mid))

    workflows.job_download("org--resyncref", updating=True)

    rec = temp_store.get("org--resyncref")
    assert rec["status"] == "error", f"got {rec['status']!r}"
    assert "update applied to cold copy but hot resync failed" in \
        rec["message"], rec["message"]
    assert "hot resync refused" in rec["message"], \
        "the message must cite the GATE's refusal, not a resync " \
        f"failure: {rec['message']!r}"
    assert scrub_error(config.HF_HOME_HOT) in rec["message"], \
        "the refusal must name the reserved path it would destroy " \
        f"(scrubbed form, as scrubbed by the settle): " \
        f"{rec['message']!r}"
    assert rec["error"] == rec["message"], \
        "the error field must carry the same settle string"
    assert rec["hot"] is True, \
        "hot must stay True — the stale hot copy is the last working copy"
    assert rec["update_available"] is None, \
        "a refused update must not clear the 'new version' badge"
    assert settled == [], \
        "_persist_job_success must never run on the refusal path"
