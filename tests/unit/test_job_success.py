"""P0-3 / F1 regression: the job-SUCCESS persistence contract.

This is the coverage gap that let F1 ship: `job_download`/`job_make_hot`
write a transient status ("updating"/"making_hot") to the store, run the
source (which settles the local record to status="done"), and then persist
only the DELTA vs the pre-job snapshot. For a job on an already-done
record the terminal status EQUALS the pre-job status, so the delta drops
it and the store keeps the transient status forever -> the record is
busy (409 on everything) until a server restart.

These tests pin the contract: after a successful job the STORE (not just
the local record) must hold status="done", a cleared message, and the
record must be actionable again.
"""
from hf_ui import server, workflows
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import HuggingFaceSource


def test_update_on_done_record_settles_to_done_not_updating(temp_store, monkeypatch):
    """F1 headline: Update on an already-done record must end with
    status="done" in the store, not a permanent "updating"."""
    temp_store.upsert(state_mod.new_record(
        id="org--done", source="huggingface", name="org/done",
        repo_id="org/done", status="done",
        message="downloading...",      # leftover from the F1 cosmetic half
        update_available=True))

    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"      # what the real sources do on success
        record["message"] = ""
        record["downloaded_at"] = "2025-01-01T00:00:00+00:00"

    # Ponytail D1: start_update is gone from the protocol — the update
    # job calls start_download directly (workflows.job_download,
    # updating=True).
    monkeypatch.setattr(HuggingFaceSource, "start_download", fake_start_download)
    workflows.job_download("org--done", updating=True)

    rec = temp_store.get("org--done")
    assert rec["status"] == "done", f"F1: record stuck in {rec['status']!r}"
    assert rec["status"] not in server.BUSY_STATUSES, \
        "record must be actionable again (no permanent 409)"
    assert rec["message"] == "", "transient 'downloading...' must not persist"
    assert rec["update_available"] is False, \
        "F5: a successful update clears the 'new version' badge"
    assert rec["downloaded_at"] == "2025-01-01T00:00:00+00:00", \
        "job-changed fields must still be persisted via the delta"


def test_make_hot_on_done_record_settles_to_done(temp_store, monkeypatch):
    """F1 twin for make-hot: 'making_hot' must not survive the job."""
    temp_store.upsert(state_mod.new_record(
        id="org--hot", source="huggingface", name="org/hot",
        repo_id="org/hot", status="done"))

    def fake_make_hot(_self, record, on_progress=None):
        record["hot"] = True
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(HuggingFaceSource, "make_hot", fake_make_hot)
    workflows.job_make_hot("org--hot")

    rec = temp_store.get("org--hot")
    assert rec["status"] == "done", f"F1: record stuck in {rec['status']!r}"
    assert rec["status"] not in server.BUSY_STATUSES
    assert rec["hot"] is True


def test_make_hot_retry_does_not_settle_stale_failure_message(temp_store,
                                                             monkeypatch):
    """Bugs F2 (themed review, round 4): a RETRY after a failed make-hot
    fetches a record whose persisted message is the previous failure
    ('make hot failed: ...'). _persist_job_success settles 'message'
    from the job's dict, so the stale message would ride status=done
    into state.json (and suppress the source's falsy-only notices, e.g.
    the offline-skip notice). job_make_hot clears the dict's message
    at job start (after st.get) — this pin runs the job with a
    source fake that leaves record['message'] UNTOUCHED, so the
    settle value can only come from the job-start clear."""
    temp_store.upsert(state_mod.new_record(
        id="org--retry", source="huggingface", name="org/retry",
        repo_id="org/retry", status="error",
        message="make hot failed: boom",
        error="make hot failed: boom", error_op="make_hot"))

    def fake_make_hot(_self, record, on_progress=None):
        record["hot"] = True
        record["status"] = "done"
        # deliberately leaves record["message"] untouched — the
        # job wrapper's job-start clear is what must settle it

    monkeypatch.setattr(HuggingFaceSource, "make_hot", fake_make_hot)
    workflows.job_make_hot("org--retry")

    rec = temp_store.get("org--retry")
    assert rec["status"] == "done", \
        f"F2: record stuck in {rec['status']!r}"
    assert rec["message"] == "", \
        (f"F2: the stale failure message must not ride status=done "
         f"into state.json, got {rec['message']!r}")
    assert "make hot failed" not in (rec["message"] or ""), \
        "the previous generation's failure message must be gone"
    assert rec["error"] is None
    assert rec["error_op"] is None


def test_fresh_download_success_persists_done_and_clears_message(temp_store,
                                                                 monkeypatch):
    """The cosmetic half of F1: a successful first download must leave
    status="done" and message="" in the store — not 'downloading...'."""
    temp_store.upsert(state_mod.new_record(
        id="org--fresh", source="huggingface", name="org/fresh",
        repo_id="org/fresh", status="pending"))

    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"
        record["message"] = ""
        record["downloaded_at"] = "now"

    monkeypatch.setattr(HuggingFaceSource, "start_download", fake_start_download)
    workflows.job_download("org--fresh")

    rec = temp_store.get("org--fresh")
    assert rec["status"] == "done"
    assert rec["message"] == ""
    assert rec["error"] is None


def test_unknown_source_ends_in_error_not_pending(temp_store, monkeypatch):
    """F10: `get_source(record['source'])` used to run OUTSIDE the try —
    a bogus source value (hand-edited state.json) killed the job silently
    and left the record 'pending'/busy forever. It must end in
    status='error' with a legible message."""
    temp_store.upsert(state_mod.new_record(
        id="bogus--id", source="bogus-source", name="bogus",
        status="pending"))

    workflows.job_download("bogus--id")

    rec = temp_store.get("bogus--id")
    assert rec["status"] == "error"
    assert "unknown source" in rec["message"]


def test_failed_download_persists_size_bytes(temp_store, monkeypatch):
    """Perf M-1 / Arch M1: a failed record must NOT keep
    size_bytes=None FOREVER — otherwise every 5 s poll re-walks the
    model directory. Round-13 (H-2 semantics): for an HF repo with NO
    snapshot on disk the answer is genuinely UNMEASURABLE, so the
    except branch's _persist_sizes() call now persists nothing
    (size_bytes stays None — the old code persisted a *measured* 0,
    which would display '0 B' forever on a repo that has no files at
    all). What stops the poll storm is different now: poll_record_size
    TTL-caches the None answer for POLL_SIZE_TTL_SECONDS (round-12 H-1
    sentinel, raw-cached by round-13 H-2), and the unmeasurable path
    itself performs no FS walk (falsy head -> immediate None), so the
    per-window cost is ~3 syscalls, not a directory walk."""
    temp_store.upsert(state_mod.new_record(
        id="org--fail2", source="huggingface", name="org/fail2",
        repo_id="org/fail2"))

    def fake_start_download(_self, record, on_progress=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(HuggingFaceSource, "start_download", fake_start_download)
    workflows.job_download("org--fail2")

    rec = temp_store.get("org--fail2")
    assert rec["status"] == "error"
    assert rec["size_bytes"] is None, \
        ("an HF record with no snapshot on disk is UNMEASURABLE (None) — "
         "persisting a measured 0 would display '0 B' forever; the poll "
         "storm is bounded by poll_record_size's TTL cache instead")


def test_update_available_not_cleared_by_plain_download(temp_store, monkeypatch):
    """F5 scope check: only an UPDATE job clears update_available — a
    plain download job must not clobber a badge a check just set."""
    temp_store.upsert(state_mod.new_record(
        id="org--badge", source="huggingface", name="org/badge",
        repo_id="org/badge", status="pending", update_available=True))

    def fake_start_download(_self, record, on_progress=None):
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(HuggingFaceSource, "start_download", fake_start_download)
    workflows.job_download("org--badge")

    rec = temp_store.get("org--badge")
    assert rec["update_available"] is True


def test_download_success_persists_sizes_before_done(temp_store, monkeypatch):
    """MEDIUM-2 pin: _persist_sizes() must run BEFORE
    _persist_job_success() on the download success path."""
    calls = []
    monkeypatch.setattr(workflows, "_persist_sizes",
                        lambda mid, **kw: calls.append("sizes"))
    monkeypatch.setattr(workflows, "_persist_job_success",
                        lambda mid, record, extra=None, **kw:
                        calls.append("done"))

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--order", source="huggingface", name="org/order",
        repo_id="org/order", status="downloading"))

    def fake_start_download(_self, rec, on_progress=None):
        rec["status"] = "done"
        rec["message"] = ""
    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)

    workflows.job_download("org--order")
    assert calls == ["sizes", "done"], \
        f"MEDIUM-2: sizes must persist before done, got {calls}"


def test_persist_sizes_skips_state_save_when_nothing_measurable(
        temp_store, monkeypatch):
    """Round-14 review: when BOTH sizes are unmeasurable (a hot HF record
    whose head is not a sha — e.g. a hot-resync-failed error record),
    _persist_sizes() used to call st.update() with an EMPTY fields dict,
    paying a full serialize+fsync state save that changes no field. The
    update must be skipped entirely."""
    temp_store.upsert(state_mod.new_record(
        id="org--cold", source="huggingface", name="org/cold",
        repo_id="org/cold", hot=True,
        remote_sha="notasha"))   # non-sha head -> record_size AND hot_size None

    calls = []
    orig = temp_store.update

    def spy(mid, **fields):
        calls.append((mid, fields))
        return orig(mid, **fields)

    monkeypatch.setattr(temp_store, "update", spy)
    workflows._persist_sizes("org--cold")
    assert calls == [], \
        "an empty measurement result must not trigger a state save"
