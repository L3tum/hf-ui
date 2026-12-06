"""Follow-up branch pins from the round-8 review (R8-Archm3, R8-T3a,
R8-T3b) — pure test additions, no source changes.

- R8-Archm3: record-schema drift tripwire — ModelRecord (TypedDict
  owner) and state.new_record() (default-field owner) must list the
  same persisted fields; `busy` is the one sanctioned divergence.
- R8-T3a: _job_check_all(force=False) with NOTHING due — the
  previously-uncovered `if due:`-false branch must skip the fan-out.
- R8-T3b: CivitaiSource.unhot() with an ABSENT hot dir — the
  `os.path.isdir(hot)` False branch must not raise.
"""
import os
import tempfile

import pytest

from hf_ui import state as state_mod
from hf_ui import stats as stats_mod
from hf_ui import workflows
from hf_ui.config import CIVITAI_DIR_HOT
from hf_ui.records import ModelRecord
from hf_ui.sources.civitai import CivitaiSource
from hf_ui.util import now_iso


@pytest.fixture()
def temp_store(monkeypatch):
    """Point the global state singleton at a throwaway file.

    Round-13 (Test M2): monkeypatch.setattr replaces the manual
    try/finally reset — the original singleton is restored at fixture
    teardown even when an assertion fails mid-body (Tests P2-1)."""
    path = os.path.join(tempfile.mkdtemp(), "s.json")
    monkeypatch.setattr(state_mod, "_store", state_mod.StateStore(path))
    yield state_mod.store()


def test_record_schema_owners_agree():
    """R8-Archm3: the TypedDict annotations and new_record()'s default
    dict must name the same persisted fields — adding a field to one
    owner without the other fails this test. The only allowed
    divergence is `busy` (server._enrich adds it for the UI; it is
    never persisted)."""
    assert set(state_mod.new_record().keys()) \
        == set(ModelRecord.__annotations__.keys()) - {"busy"}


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

    monkeypatch.setattr(stats_mod, "check_record", spy)
    workflows._job_check_all(force=False)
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
