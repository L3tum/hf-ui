"""P1-5: StateStore lock under concurrent writers.

If the lock ever regressed (or were removed for "performance"), the
atomic-write tmp file + os.replace could interleave a torn read, or
field-merges could lose updates. Eight threads x 50 field updates must
leave both the in-memory view and the on-disk file fully consistent.

Arch #4 (themed review) note on the field names: the 40 write targets
used to be synthetic (`field_0_0`, ...). `update()` now refuses a key
that hf_ui/schema.py FIELDS does not name (an unknown key is always a
programmer error — see the save-path policy there), so the stress test
writes REAL fields with values derived from the schema's own declared
types. Same load (8 threads x 50 merges), same guarantee, and one thing
more than before: every write also has to pass the gate under
contention.
"""
import json
import os
import threading

from hf_ui import schema
from hf_ui import state as state_mod

# `id` is the record's identity (and `update(id=...)` is refused as
# re-parenting), `status` is an enum, and `local_dir` is a real path
# owned by the local-dir policy — none is a legal merge target here.
NOT_A_STRESS_TARGET = {"id", "status", "local_dir"}
WRITABLE = [f for f in schema.FIELDS if f.name not in NOT_A_STRESS_TARGET]
assert len(WRITABLE) == 24, (
    "the record schema changed: re-slice the pool (8 threads x 3 fields)")
PER_THREAD = 3                       # 8 threads x 3 = the 24 writable fields
assert len(WRITABLE) == PER_THREAD * 8


def _value_for(field: schema.Field, i: int, j: int):
    """A value for `field` that satisfies its own rule and is unique to
    (thread i, iteration j) — so the last write is identifiable."""
    if bool in field.types:
        return bool(j % 2)
    if str in field.types:
        return f"{i}-{j}"
    if int in field.types:
        return i * 100 + j
    if field.elem and dict in field.elem:
        return [{"name": f"{i}-{j}"}]
    if field.elem and str in field.elem:
        return [f"{i}-{j}"]
    raise AssertionError(f"no value builder for field {field.name!r}")


def test_concurrent_updates_keep_state_consistent(tmp_path):
    path = os.path.join(str(tmp_path), "s.json")
    st = state_mod.StateStore(path)
    st.upsert(state_mod.new_record(id="org--conc", source="huggingface",
                                   name="org/conc", repo_id="org/conc"))

    errors = []
    # Each thread owns three fields no other thread touches, so the
    # expected final value of every field is exactly the last value its
    # owner wrote. Distinct keys written by distinct threads: a plain
    # dict is safe to fill from the workers.
    last_written: dict[str, object] = {}

    def worker(i):
        mine = WRITABLE[i * PER_THREAD:(i + 1) * PER_THREAD]
        try:
            for j in range(50):
                field = mine[j % PER_THREAD]
                value = _value_for(field, i, j)
                st.update("org--conc", **{field.name: value})
                last_written[field.name] = value
        except Exception as e:  # collect for the assertion
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"exceptions under concurrency: {errors}"

    # in-memory view: every (thread, field) pair holds its LAST write
    rec = st.get("org--conc")
    assert set(last_written) == {f.name for f in WRITABLE}, \
        "every writable field must have been exercised"
    for name, expected in last_written.items():
        assert rec[name] == expected, f"lost update: {name}"

    # on-disk file: valid JSON (no torn tmp/replace), same content
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    disk_rec = data["models"]["org--conc"]
    for name, expected in last_written.items():
        assert disk_rec[name] == expected, f"lost write to disk: {name}"


def test_concurrent_upserts_of_distinct_records(tmp_path):
    """Disjoint ids -> all records survive (no lost upserts)."""
    path = os.path.join(str(tmp_path), "s.json")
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
