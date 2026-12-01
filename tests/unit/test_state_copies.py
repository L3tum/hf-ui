"""Arch M7: StateStore used to return SHALLOW copies — dict(r) with the
`files` list (and the dicts inside it) still ALIASED between the store
and every caller, and upsert() stored dict(record), aliasing the
caller's `files` list BACK INTO the store. Safe while every consumer is
read-only; a latent corruption path for any future writer. Records are
now deep-copied at every store<->caller boundary (get / models /
update / upsert).
"""
from hf_ui import state as state_mod

MID = "org--deep"


def _seed(files):
    st = state_mod.store()
    rec = state_mod.new_record(id=MID, source="huggingface",
                               name="org/deep", repo_id="org/deep",
                               status="done", files=files)
    st.upsert(rec)
    return st


def test_mutating_a_returned_record_does_not_touch_the_store():
    """(a) get() hands out deep copies: appending to the returned
    files list AND mutating a file dict in place must not change the
    stored data."""
    st = _seed([{"name": "a.bin", "size_bytes": 1}])

    got = st.get(MID)
    got["files"].append({"name": "ghost.bin", "size_bytes": 999})
    got["files"][0]["name"] = "mutated.bin"

    assert st.get(MID)["files"] == [{"name": "a.bin", "size_bytes": 1}], \
        "a mutation through a get() record must not leak into the store"

    listed = st.models()[MID]
    listed["files"].append({"name": "ghost2.bin"})
    listed["files"][0]["size_bytes"] = 42
    assert st.get(MID)["files"] == [{"name": "a.bin", "size_bytes": 1}], \
        "a mutation through a models() record must not leak into the store"


def test_upsert_stores_a_copy_not_the_callers_list():
    """(b) upsert() must snapshot the record: mutating the ORIGINAL
    record's files list (or a file dict in place) afterwards must not
    change stored data."""
    st = state_mod.store()
    rec = state_mod.new_record(id="org--up", source="huggingface",
                               name="org/up", repo_id="org/up",
                               status="done",
                               files=[{"name": "b.bin", "size_bytes": 2}])
    st.upsert(rec)

    rec["files"].append({"name": "after.bin"})
    rec["files"][0]["size_bytes"] = 12345

    assert st.get("org--up")["files"] == [{"name": "b.bin", "size_bytes": 2}], \
        "a mutation through the original record must not leak into the store"


def test_update_return_value_is_a_copy():
    """update()'s return value is a deep copy too."""
    st = _seed([{"name": "c.bin", "size_bytes": 3}])

    returned = st.update(MID, message="hi")
    returned["files"].append({"name": "ghost3.bin"})
    returned["files"][0]["name"] = "mutated3.bin"

    stored = st.get(MID)
    assert stored["files"] == [{"name": "c.bin", "size_bytes": 3}], \
        "a mutation through update()'s return value must not leak in"
    assert stored["message"] == "hi", "the update itself must still apply"
