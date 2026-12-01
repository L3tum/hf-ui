"""Review-round-2 fixes, pinned at the unit level.

Pins _job_delete settling unknown sources to status="error" instead of
leaving the record stuck "deleting", stats.record_size() reporting
None (not a fake 0) for an unmeasurable source, and StateStore writing
updates to disk immediately (flush()/_FLUSH_DELAY removed).
"""
import json

from hf_ui import state as state_mod
from hf_ui import stats, workflows
from hf_ui.sources.huggingface import HuggingFaceSource


def test_job_delete_unknown_source_settles_to_error():
    """A hand-edited (or corrupt) source value must end in status="error"
    — get_source() raises inside the job's try, not leave the record
    stuck in status="deleting" forever."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(id="bogus--del", source="bogus-source",
                                   name="bogus", status="pending"))

    workflows._job_delete("bogus--del")

    rec = st.get("bogus--del")
    assert rec is not None, "the record must survive a failed delete"
    assert rec["status"] == "error"
    assert "unknown source" in rec["message"]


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
