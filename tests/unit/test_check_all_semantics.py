"""P2-5: pin the intentional BUSY-vs-MUTATING distinction.

BUSY_STATUSES drives the 409 guard on destructive ops and includes
"pending" (a job is about to start). MUTATING_STATUSES is BUSY minus
"pending": check-all skips only records whose files are actively being
written — a "pending" record is safe to check (nothing has written yet)
and an "error" record is not busy at all. If these sets were ever merged
or drifted, either pending records would go un-checked forever or
check-all would race a job that is mid-write.

P2-6 additionally pins check-all's internals: the throttle gate
(force bypasses it), the unparseable-timestamp fallback, and
failure isolation between records.
"""
from datetime import datetime, timedelta, timezone

from hf_ui import server, workflows
from hf_ui import state as state_mod


def test_mutating_is_busy_minus_pending():
    assert server.BUSY_STATUSES - {"pending"} == server.MUTATING_STATUSES
    assert "pending" in server.BUSY_STATUSES
    assert "pending" not in server.MUTATING_STATUSES
    assert "error" not in server.BUSY_STATUSES


def test_check_all_skips_mutating_but_checks_pending_and_error(monkeypatch):
    st = state_mod.store()
    # sorted(BUSY_STATUSES) = [deleting, downloading, making_hot,
    #                          pending, updating]
    for i, status in enumerate(sorted(server.BUSY_STATUSES)):
        st.upsert(state_mod.new_record(
            id=f"org--s{i}", source="huggingface", name=f"org/s{i}",
            repo_id=f"org/s{i}", status=status))
    st.upsert(state_mod.new_record(id="org--err", source="huggingface",
                                   name="org/err", repo_id="org/err",
                                   status="error"))

    checked = []
    # Round-13 (Arch Medium-2): check_record now receives the
    # canonical store key as its second argument (workflows passes
    # the models-dict key); the spy pins the record only. The audit
    # rework added an actor keyword the spy ignores.
    monkeypatch.setattr(workflows, "check_record",
                        lambda r, mid, **kw: checked.append(r["id"]))

    workflows.job_check_all(force=True)

    assert sorted(checked) == ["org--err", "org--s3"], \
        f"pending (s3) + error must be checked, mutating statuses skipped: {checked}"
    # and the derived set agrees with the store-level behavior
    for i, status in enumerate(sorted(server.BUSY_STATUSES)):
        assert (f"org--s{i}" in checked) == (status not in server.MUTATING_STATUSES)


# --------------------------------------------------------------- P2-6 internals

def test_check_all_throttle_skips_recent_unless_forced(monkeypatch):
    """The CHECK_INTERVAL_SECONDS throttle: a record checked moments
    ago is skipped on a normal run but NOT on force=True; a record
    never checked (or checked long ago) is always checked."""
    st = state_mod.store()
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    old_iso = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat(
        timespec="seconds")
    st.upsert(state_mod.new_record(id="recent", source="huggingface",
                                   repo_id="org/recent", status="done",
                                   last_update_check=now_iso))
    st.upsert(state_mod.new_record(id="stale", source="huggingface",
                                   repo_id="org/stale", status="done",
                                   last_update_check=old_iso))
    st.upsert(state_mod.new_record(id="never", source="huggingface",
                                   repo_id="org/never", status="done"))

    checked = []
    # Round-13 (Arch Medium-2): 2-arg call (record + store key);
    # the audit rework added an actor keyword the spy ignores.
    monkeypatch.setattr(workflows, "check_record",
                        lambda r, mid, **kw: checked.append(r["id"]))

    workflows.job_check_all(force=False)
    assert sorted(checked) == ["never", "stale"], \
        f"recently-checked record must be throttled: {checked}"

    checked.clear()
    workflows.job_check_all(force=True)
    assert sorted(checked) == ["never", "recent", "stale"], \
        "force must bypass the throttle"


def test_check_all_unparseable_timestamp_is_checked(monkeypatch):
    """A garbage `last_update_check` (manual state edit, old build) must
    not crash the run or be treated as 'just checked' — the record is
    simply checked."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(id="garbled", source="huggingface",
                                   repo_id="org/garbled", status="done",
                                   last_update_check="yesterday-ish"))

    checked = []
    # Round-13 (Arch Medium-2): 2-arg call (record + store key);
    # the audit rework added an actor keyword the spy ignores.
    monkeypatch.setattr(workflows, "check_record",
                        lambda r, mid, **kw: checked.append(r["id"]))

    workflows.job_check_all(force=False)   # must not raise ValueError
    assert checked == ["garbled"]


def test_check_all_one_failing_record_does_not_stop_others(monkeypatch):
    """Failure isolation: check_record raising for one record is
    logged, and the remaining records still get checked."""
    st = state_mod.store()
    for i in range(3):
        st.upsert(state_mod.new_record(id=f"org--f{i}", source="huggingface",
                                       repo_id=f"org/f{i}", status="done"))

    checked = []

    # Round-13 (Arch Medium-2): 2-arg call (record + store key);
    # the audit rework added an actor keyword the spy ignores.
    def flaky(r, mid, **kw):
        if r["id"] == "org--f1":
            raise RuntimeError("remote exploded")
        checked.append(r["id"])
    monkeypatch.setattr(workflows, "check_record", flaky)

    workflows.job_check_all(force=True)    # must not raise

    assert sorted(checked) == ["org--f0", "org--f2"], \
        "the failing record must not stop its siblings"
