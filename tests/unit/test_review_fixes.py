"""Review-round-2 fixes, pinned at the unit level.

Pins _job_delete's unknown-source handling (R12-BugsL2: the record is
now REMOVED — pre-R12 it settled status="error", but the DELETE route
accepts error-state records for retry, so every retry settled error
identically and the record could never be deleted via the API),
stats.record_size() reporting None (not a fake 0) for an unmeasurable
source, and StateStore writing updates to disk immediately
(flush()/_FLUSH_DELAY removed).
"""
import json

from hf_ui import state as state_mod
from hf_ui import stats, workflows
from hf_ui.sources.huggingface import HuggingFaceSource


def test_job_delete_unknown_source_removes_record():
    """R12-BugsL2 (round-12 review, Bugs LOW-2): a hand-edited (or
    corrupt) source value used to end in status="error" (the F10
    contract) — but the DELETE route accepts error-state records for
    retry, so EVERY retry settled error identically: the record could
    never be deleted via the API (manual state.json surgery only).
    There is nothing source-specific to clean up for a source this
    build doesn't know, so _job_delete now REMOVES the record instead
    of settling it."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(id="bogus--del", source="bogus-source",
                                   name="bogus", status="pending"))

    workflows._job_delete("bogus--del")

    assert st.get("bogus--del") is None, \
        "R12-BugsL2: an unknown-source record must be REMOVED so the " \
        "API-level delete finally succeeds"
    assert "bogus--del" not in st.models()


def test_job_delete_failure_keeps_record(monkeypatch):
    """A start_delete() that raises (e.g. rmtree exploded) must leave the
    record in the store with status="error" — the record survives."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(id="org--del-fail", source="huggingface",
                                   name="org/del-fail", repo_id="org/del-fail",
                                   status="pending"))

    def boom(_self, record):
        raise RuntimeError("rmtree exploded")

    monkeypatch.setattr(HuggingFaceSource, "start_delete", boom)

    workflows._job_delete("org--del-fail")

    rec = st.get("org--del-fail")
    assert rec is not None, "the record must survive a failed delete"
    assert rec["status"] == "error"
    assert "delete failed" in rec["message"]


def test_record_size_failure_returns_none():
    """An unknown source is not "measured zero" — record_size() must
    report None so callers can tell unmeasured from a genuine 0."""
    assert stats.record_size({"id": "x", "source": "bogus-source"}) is None


def test_state_update_writes_immediately_no_flush(tmp_path):
    """update() writes straight to disk (no coalesced background write):
    the value is visible by reading the JSON file directly, with no
    flush() call anywhere in the flow."""
    store = state_mod.StateStore(str(tmp_path / "s.json"))
    store.upsert(state_mod.new_record(id="m1"))
    store.update("m1", message="progress")

    with open(store.path) as f:
        assert json.load(f)["models"]["m1"]["message"] == "progress"
    assert not hasattr(store, "flush"), \
        "flush() is gone: updates land on disk immediately"
    assert not hasattr(store, "_FLUSH_DELAY"), \
        "the coalesced-write delay is gone with flush()"
