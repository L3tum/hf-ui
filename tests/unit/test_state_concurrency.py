"""P1-5: StateStore lock under concurrent writers.

If the lock ever regressed (or were removed for "performance"), the
atomic-write tmp file + os.replace could interleave a torn read, or
field-merges could lose updates. Eight threads x 50 field updates must
leave both the in-memory view and the on-disk file fully consistent.
"""
import json
import os
import tempfile
import threading

from hf_ui import state as state_mod


def test_concurrent_updates_keep_state_consistent():
    path = os.path.join(tempfile.mkdtemp(), "s.json")
    st = state_mod.StateStore(path)
    st.upsert(state_mod.new_record(id="org--conc", source="huggingface",
                                   name="org/conc", repo_id="org/conc"))

    errors = []

    def worker(i):
        try:
            for j in range(50):
                st.update("org--conc", **{f"field_{i}_{j % 5}": f"{i}-{j}"})
        except Exception as e:  # noqa: BLE001 - collect for the assertion
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"exceptions under concurrency: {errors}"

    # in-memory view: every (thread, field-slot) pair holds its LAST write
    rec = st.get("org--conc")
    for i in range(8):
        for slot in range(5):
            assert rec[f"field_{i}_{slot}"] == f"{i}-{45 + slot}", \
                f"lost update: field_{i}_{slot} = {rec[f'field_{i}_{slot}']!r}"

    # on-disk file: valid JSON (no torn tmp/replace), same content
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    disk_rec = data["models"]["org--conc"]
    for i in range(8):
        for slot in range(5):
            assert disk_rec[f"field_{i}_{slot}"] == f"{i}-{45 + slot}"


def test_concurrent_upserts_of_distinct_records():
    """Disjoint ids -> all records survive (no lost upserts)."""
    path = os.path.join(tempfile.mkdtemp(), "s.json")
    st = state_mod.StateStore(path)

    def upserter(i):
        for j in range(20):
            st.upsert(state_mod.new_record(
                id=f"org--t{i}-{j}", source="huggingface",
                name=f"org/t{i}/{j}", repo_id=f"org/t{i}/{j}"))

    threads = [threading.Thread(target=upserter, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    ids = {k for k in st.models()}
    assert ids == {f"org--t{i}-{j}" for i in range(4) for j in range(20)}
