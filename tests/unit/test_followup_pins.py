"""Follow-up branch pins from the round-8 review (R8-Archm3, R8-T3a,
R8-T3b) — pure test additions, no source changes.

- R8-Archm3: record-schema drift tripwire — ModelRecord (TypedDict
  owner) and state.new_record() (default-field owner) must list the
  same persisted fields; `busy` is the one sanctioned divergence.
  Arch #4 (themed review, High) extended it to the third owner, and
  the one that now matters: hf_ui/schema.py FIELDS.
- R8-T3a: job_check_all(force=False) with NOTHING due — the
  previously-uncovered `if due:`-false branch must skip the fan-out.
- R8-T3b: CivitaiSource.unhot() with an ABSENT hot dir — the
  `os.path.isdir(hot)` False branch must not raise.
"""
import os

from hf_ui import schema, workflows
from hf_ui import state as state_mod
from hf_ui.config import CIVITAI_DIR_HOT
from hf_ui.records import KNOWN_STATUSES, ModelRecord
from hf_ui.sources.civitai import CivitaiSource
from hf_ui.util import now_iso


def test_record_schema_owners_agree():
    """R8-Archm3 + Arch #4: the record shape has three owners — the
    `ModelRecord` TypedDict (what mypy sees), hf_ui/schema.py FIELDS
    (what the store enforces at both edges) and state.new_record()
    (what a fresh record contains). They must name the same persisted
    fields; the only allowed divergence is `busy` (server._enrich adds
    it for the UI; it is never persisted).

    WHY the schema is now the load-bearing side of this test: with
    `total=False` the TypedDict cannot make any field required, and
    `update(**fields)` takes `Any`, so the annotation can never fail a
    build over a missing or wrong-typed field. FIELDS is what actually
    refuses such a write, so if a field is added to ModelRecord but not
    to FIELDS, the store would RAISE on it (schema.enforce_save treats
    an unlisted key as a programmer error) — that is a 500 waiting for
    whoever adds the field, and this test is what stops it."""
    persisted = set(ModelRecord.__annotations__.keys()) - {"busy"}
    assert set(state_mod.new_record().keys()) == persisted
    # Arch #4: the runtime table is the third owner, and the one the
    # store consults.
    assert set(schema.PERSISTED_KEYS) == persisted, (
        "hf_ui/schema.py FIELDS and records.ModelRecord disagree: "
        f"schema-only={sorted(set(schema.PERSISTED_KEYS) - persisted)}, "
        f"typing-only={sorted(persisted - set(schema.PERSISTED_KEYS))}")
    assert set(state_mod.new_record().keys()) == set(schema.PERSISTED_KEYS)
    # `busy` must stay UI-only: if it ever entered the schema it would
    # become persistable, and the enriched copy (which always carries
    # it) could leak it into state.json.
    assert "busy" not in schema.PERSISTED_KEYS


def test_schema_defaults_match_new_record():
    """Arch #4: not just the key set — the fresh-record VALUES must
    equal the schema defaults, and every required field must be
    non-None in a fresh record.

    WHY it matters: _load fills absent fields from these same defaults,
    so a default that is wrong (e.g. `hot` defaulting to None, or
    `status` to a value outside KNOWN_STATUSES) would be written into
    every hand-edited record on the next save and then rejected by the
    save gate."""
    fresh = state_mod.new_record()
    # The two fields a fresh record cannot know: the caller supplies
    # them (`new_record(id=..., source=...)`), so None is their honest
    # placeholder. `id` is enforced by the save gate — a record with no
    # id cannot be keyed in `models` (test_upsert_without_id_raises);
    # a None `source` is allowed at rest (check_record no-ops and
    # job_download settles status="error", the app's designed answer).
    caller_supplied = {"id", "source"}
    for f in schema.FIELDS:
        assert fresh[f.name] == schema.record_defaults()[f.name]
        if f.required and f.name not in caller_supplied:
            assert fresh[f.name] is not None, (
                f"{f.name} is required but defaults to None")
        # CROSS-EDGE property: a load-time heal must write a value the
        # SAVE gate accepts. Otherwise the two edges fight — _load heals
        # a field into a shape the next write of that record refuses,
        # and the field can never be persisted again. (id and status are
        # healed by their own rules, which write the store key and
        # "error" respectively, not a table default.)
        if f.heal == schema.HEAL_DEFAULT:
            assert f.reject(f.heal_target()) is None, (
                f"{f.name}: the load heal target violates its own rule")
    # The status default is the one value that is also a BUSY status —
    # pin the vocabulary the heal relies on.
    assert fresh["status"] == "pending" and fresh["status"] in KNOWN_STATUSES
    assert fresh["files"] == [] and fresh["hot"] is False
    # Distinct objects: two fresh records must not share a mutable
    # default (a shared `files` list would alias across records).
    a, b = schema.record_defaults(), schema.record_defaults()
    a["files"].append({"name": "x"})
    assert b["files"] == [], "the list default must be per-record"


def test_check_all_nothing_due_runs_no_check(temp_store, monkeypatch):
    """R8-T3a: force=False with every record fresh (last_update_check
    inside the throttle window) and non-mutating must leave `due` empty,
    so `if due:` is False and no check runs. The spy RAISES on any call
    so an accidental check fails loudly; `calls` pins "never called"."""
    temp_store.upsert(state_mod.new_record(
        id="org--fresh1", source="huggingface", name="org/fresh1",
        status="done", last_update_check=now_iso()))
    temp_store.upsert(state_mod.new_record(
        id="org--fresh2", source="huggingface", name="org/fresh2",
        status="done", last_update_check=now_iso()))

    calls = []

    def spy(*_a, **_k):
        calls.append(1)
        raise AssertionError("check_record must not run when nothing is due")

    monkeypatch.setattr(workflows, "check_record", spy)
    workflows.job_check_all(force=False)
    assert calls == [], "nothing was due, so check_record must not run"


def test_civitai_unhot_absent_hot_dir():
    """R8-T3b: unhot() on a record whose hot dir does not exist
    exercises the False branch of `if os.path.isdir(hot):` — no
    rmtree, no exception — and still resets hot/hot_size_bytes on
    the record."""
    src = CivitaiSource("https://civitai.com")
    rec = {"civitai_dir": "999-absent", "source": "civitai.com",
           "hot": True, "hot_size_bytes": 123}
    assert not os.path.isdir(os.path.join(CIVITAI_DIR_HOT, "999-absent")), \
        "precondition: the hot dir must NOT exist for this pin"
    src.unhot(rec)
    assert rec["hot"] is False
    assert rec["hot_size_bytes"] == 0
