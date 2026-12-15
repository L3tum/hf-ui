"""P2-3: StateStore schema / backup edge cases.

The `_load()` paths (corrupt JSON, wrong schema, unknown version,
missing version) and the corrupt-file backup mechanism previously had
zero direct coverage.
"""
import glob
import json
import logging
import os

import pytest

from hf_ui.state import StateStore, new_record


def _write(path: str, text: str):
    with open(path, "w") as f:
        f.write(text)


def test_corrupt_json_is_backed_up_and_starts_fresh(tmp_path):
    """Garbage state file -> moved aside as `.corrupt-*.bak`, the store
    starts empty, and can be written again."""
    p = str(tmp_path / "state.json")
    _write(p, "{definitely not json")

    s = StateStore(p)
    assert s.models() == {}
    assert not os.path.exists(p), "the corrupt original must be moved, not read"

    baks = glob.glob(p + ".corrupt-*.bak")
    assert len(baks) == 1

    s.upsert(new_record(id="m1", name="after-recovery"))
    assert s.get("m1")["name"] == "after-recovery"


def test_valid_json_wrong_schema_is_backed_up(tmp_path):
    """Valid JSON but `models` is not a dict -> same backup path."""
    p = str(tmp_path / "state.json")
    _write(p, json.dumps({"version": 1, "models": ["not", "a", "dict"]}))

    s = StateStore(p)
    assert s.models() == {}
    assert len(glob.glob(p + ".corrupt-*.bak")) == 1


def test_top_level_not_a_dict_is_backed_up(tmp_path):
    p = str(tmp_path / "state.json")
    _write(p, "[1, 2, 3]")

    s = StateStore(p)
    assert s.models() == {}
    assert len(glob.glob(p + ".corrupt-*.bak")) == 1


def test_future_version_loads_as_is_with_warning(tmp_path, caplog):
    """Arch Minor 10: an unknown version is surfaced (warning) but the
    data is still loaded — this build must not destroy a newer file
    just because it doesn't understand the version number."""
    p = str(tmp_path / "state.json")
    rec = new_record(id="m9", name="future")
    _write(p, json.dumps({"version": 2, "models": {"m9": rec}}))

    s = StateStore(p)
    assert s.get("m9")["name"] == "future"
    assert not glob.glob(p + ".corrupt-*.bak"), \
        "a merely-unrecognized version is NOT corruption"
    assert any("version" in r.getMessage() for r in caplog.records)


def test_missing_version_defaults_to_one(tmp_path):
    """A file with records but no `version` key loads and is normalized
    to version 1 on the next write."""
    p = str(tmp_path / "state.json")
    rec = new_record(id="m1", name="legacy")
    _write(p, json.dumps({"models": {"m1": rec}}))

    s = StateStore(p)
    assert s.get("m1")["name"] == "legacy"

    s.upsert(new_record(id="m2", name="new"))
    with open(p) as f:
        assert json.load(f)["version"] == 1


def test_two_corruptions_same_second_keep_both_backups(tmp_path):
    """Edge: the backup name is timestamped at second granularity; two
    unreadable files restored in the same second must NOT silently
    overwrite each other's backup."""
    p = str(tmp_path / "state.json")
    _write(p, "corrupt-1")
    StateStore(p)
    assert len(glob.glob(p + ".corrupt-*.bak")) == 1

    _write(p, "corrupt-2")
    StateStore(p)

    baks = glob.glob(p + ".corrupt-*.bak")
    assert len(baks) == 2, "the first backup must survive the second corruption"
    contents = []
    for b in baks:
        with open(b) as f:
            contents.append(f.read())
    assert "corrupt-1" in contents and "corrupt-2" in contents


def test_load_drops_non_dict_entries_and_persists_healed_file(tmp_path, caplog):
    """Bugs MEDIUM-1: non-object entries in `models` (None / strings /
    numbers / nested lists) used to survive load and then make
    models() raise TypeError at startup. They are now dropped at load
    time (heal path — NOT the corrupt-backup path) and the cleaned
    file is persisted so the fix sticks across restarts."""
    p = str(tmp_path / "state.json")
    rec = new_record(id="m1", name="valid")
    _write(p, json.dumps({
        "version": 1,
        "models": {
            "m1": rec,
            "bad-none": None,
            "bad-str": "junk",
            "bad-list": ["a", "b"],
            "bad-int": 42,
        },
    }))

    with caplog.at_level(logging.WARNING, logger="hf_ui.state"):
        s = StateStore(p)

    # exactly the one valid record survives — no TypeError
    assert set(s.models()) == {"m1"}
    assert s.models()["m1"]["name"] == "valid"

    # this is a heal, not a corruption: no .corrupt-*.bak was created
    assert not glob.glob(p + ".corrupt-*.bak")

    # the state file on disk was REWRITTEN and now contains only the
    # valid entry
    with open(p) as f:
        data = json.load(f)
    assert len(data["models"]) == 1
    assert set(data["models"]) == {"m1"}

    # each dropped entry was warn-logged
    assert any("bad-str" in r.getMessage() for r in caplog.records)
    assert any("bad-none" in r.getMessage() for r in caplog.records)


def test_load_all_valid_unchanged(tmp_path):
    """A well-formed all-object file loads and is NOT rewritten —
    guards against needless rewrites on every boot."""
    p = str(tmp_path / "state.json")
    r1 = new_record(id="m1", name="one")
    r2 = new_record(id="m2", name="two")
    text = json.dumps({"version": 1, "models": {"m1": r1, "m2": r2}}, indent=2)
    _write(p, text)

    s = StateStore(p)

    assert set(s.models()) == {"m1", "m2"}
    with open(p) as f:
        assert f.read() == text, "a clean file must not be rewritten"


# ------------------------------------------------ Bugs MEDIUM-1 (round 7):
# malformed `status` values (the startup crash-loop variant of MEDIUM-1)

def test_load_heals_unhashable_list_status(tmp_path, caplog):
    """Bugs MEDIUM-1 (round 7): a record whose `status` is a JSON array
    (hand-edited state.json — the README invites hand-editing) used to
    survive load and then make `rec.get("status") in BUSY_STATUSES`
    raise TypeError during startup reconciliation -> uvicorn never
    binds -> `restart: unless-stopped` turns it into an infinite Docker
    crash-loop. It is now healed to status='error' at load time (the
    heal path — NOT the corrupt-backup path) and the cleaned file is
    persisted so the fix sticks across restarts."""
    p = str(tmp_path / "state.json")
    rec = new_record(id="m1", name="list-status")
    rec["status"] = ["downloading"]
    _write(p, json.dumps({"version": 1, "models": {"m1": rec}}))

    with caplog.at_level(logging.WARNING, logger="hf_ui.state"):
        s = StateStore(p)

    loaded = s.get("m1")
    assert loaded["status"] == "error"
    assert loaded["error"], "the healed record must carry an explanation"
    assert "malformed status" in loaded["error"]
    assert "downloading" in loaded["error"]

    # the exact membership check that used to raise TypeError now
    # evaluates cleanly ('error' is not a busy status -> False)
    from hf_ui.records import BUSY_STATUSES
    assert (loaded.get("status") in BUSY_STATUSES) is False

    # a heal is NOT a corruption backup: no .corrupt-*.bak was created
    assert not glob.glob(p + ".corrupt-*.bak")

    # the healed file was persisted (re-read from disk)
    with open(p) as f:
        data = json.load(f)
    assert data["models"]["m1"]["status"] == "error"
    assert data["models"]["m1"]["error"]

    # the bad record was warn-logged (record id + the bad value)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("m1" in m and "downloading" in m for m in msgs)


def test_load_heals_dict_status(tmp_path, caplog):
    """Bugs MEDIUM-1 (round 7): `status` as a JSON object — same
    treatment as the list variant above."""
    p = str(tmp_path / "state.json")
    rec = new_record(id="m2", name="dict-status")
    rec["status"] = {"weird": 1}
    _write(p, json.dumps({"version": 1, "models": {"m2": rec}}))

    with caplog.at_level(logging.WARNING, logger="hf_ui.state"):
        s = StateStore(p)

    loaded = s.get("m2")
    assert loaded["status"] == "error"
    assert loaded["error"] and "weird" in loaded["error"]

    with open(p) as f:
        data = json.load(f)
    assert data["models"]["m2"]["status"] == "error"
    assert data["models"]["m2"]["error"]
    assert not glob.glob(p + ".corrupt-*.bak")

    msgs = [r.getMessage() for r in caplog.records]
    assert any("m2" in m and "weird" in m for m in msgs)


def test_load_heals_unknown_string_status(tmp_path, caplog):
    """Bugs MEDIUM-1 (round 7): a STRING that the app never writes
    ('queued') is malformed too — healed to 'error' the same way."""
    p = str(tmp_path / "state.json")
    rec = new_record(id="m3", name="queued-status")
    rec["status"] = "queued"
    _write(p, json.dumps({"version": 1, "models": {"m3": rec}}))

    with caplog.at_level(logging.WARNING, logger="hf_ui.state"):
        s = StateStore(p)

    loaded = s.get("m3")
    assert loaded["status"] == "error"
    assert loaded["error"] and "queued" in loaded["error"]

    with open(p) as f:
        data = json.load(f)
    assert data["models"]["m3"]["status"] == "error"
    assert not glob.glob(p + ".corrupt-*.bak")

    msgs = [r.getMessage() for r in caplog.records]
    assert any("m3" in m and "queued" in m for m in msgs)


def test_load_heals_missing_status_key(tmp_path, caplog):
    """Bugs MEDIUM-1 (round 7): a record with NO status key at all
    (`rec.get("status")` -> None, not in KNOWN_STATUSES) is healed too."""
    p = str(tmp_path / "state.json")
    rec = new_record(id="m4", name="no-status")
    del rec["status"]
    _write(p, json.dumps({"version": 1, "models": {"m4": rec}}))

    with caplog.at_level(logging.WARNING, logger="hf_ui.state"):
        s = StateStore(p)

    loaded = s.get("m4")
    assert loaded["status"] == "error"
    assert loaded["error"] and "None" in loaded["error"]

    with open(p) as f:
        data = json.load(f)
    assert data["models"]["m4"]["status"] == "error"

    msgs = [r.getMessage() for r in caplog.records]
    assert any("m4" in m for m in msgs)


def test_load_heals_non_string_local_dir(tmp_path, caplog):
    """Bugs-replay M1-M3: a record whose `local_dir` is a NON-STRING
    (hand-edited state.json — the README documents state.json as
    hand-writable) is healed at load time to None ("no local_dir"),
    so the make-hot rework's local_dir consumers — hot_size()'s poll
    chain (realpath TypeError -> 500 on every GET /api/models poll),
    find_local_dir_overlap's containment-aware ownership scan (the
    entry points' single-owner lookup for local_dir assignment +
    destination-dir import — non-string values are skipped by the
    scan, so a poisoned record would be silently invisible to it),
    and start_delete's policy
    gate (non-retryable TypeError settle = a permanent stuck-delete
    loop) — see the value they already treat as 'nothing to do'."""
    p = str(tmp_path / "state.json")
    rec = new_record(id="ldint", name="int-local-dir")
    rec["local_dir"] = 42
    _write(p, json.dumps({"version": 1, "models": {"ldint": rec}}))

    with caplog.at_level(logging.WARNING, logger="hf_ui.state"):
        s = StateStore(p)

    loaded = s.get("ldint")
    assert loaded["local_dir"] is None

    with open(p) as f:
        data = json.load(f)
    assert data["models"]["ldint"]["local_dir"] is None

    msgs = [r.getMessage() for r in caplog.records]
    assert any("ldint" in m for m in msgs)


def test_load_heals_null_byte_local_dir(tmp_path, caplog):
    """Bugs LOW (themed review, round 3): a record whose `local_dir`
    is a NUL-byte STRING value (hand-edited state.json from before
    the load-heal existed) passes the non-string check above but
    kills every consumer — realpath() raises ValueError -> 500 on
    every GET /api/models poll, plus stuck unhot/delete (the same
    class the non-string heal fixes). Healed the same way: cleared
    in place to None ("no local_dir"), the healed file is persisted
    (re-read from disk), and the warning names the record id. Same
    heal-not-backup path as the non-string case: no .corrupt-*.bak."""
    p = str(tmp_path / "state.json")
    rec = new_record(id="ldnul", name="null-local-dir")
    rec["local_dir"] = "/models/a\x00b"
    _write(p, json.dumps({"version": 1, "models": {"ldnul": rec}}))

    with caplog.at_level(logging.WARNING, logger="hf_ui.state"):
        s = StateStore(p)

    loaded = s.get("ldnul")
    assert loaded["local_dir"] is None

    with open(p) as f:
        data = json.load(f)
    assert data["models"]["ldnul"]["local_dir"] is None

    msgs = [r.getMessage() for r in caplog.records]
    assert any("ldnul" in m for m in msgs)


def test_load_all_seven_valid_statuses_untouched(tmp_path):
    """Bugs MEDIUM-1 (round 7) inverse pin: every status the app writes
    (KNOWN_STATUSES — the 7-value vocabulary) loads UNTOUCHED: no heal,
    no error field set, no needless rewrite of a clean file."""
    from hf_ui.records import KNOWN_STATUSES

    assert len(KNOWN_STATUSES) == 7, "the vocabulary pin drifted"
    p = str(tmp_path / "state.json")
    models = {}
    for i, status in enumerate(sorted(KNOWN_STATUSES)):
        rec = new_record(id=f"m{i}", name=f"rec-{i}")
        rec["status"] = status
        models[f"m{i}"] = rec
    text = json.dumps({"version": 1, "models": models}, indent=2)
    _write(p, text)

    s = StateStore(p)
    for i, status in enumerate(sorted(KNOWN_STATUSES)):
        loaded = s.get(f"m{i}")
        assert loaded["status"] == status, status
        assert loaded["error"] is None, status

    with open(p) as f:
        assert f.read() == text, "a file of valid statuses must not be rewritten"


# ------------------------------------------------- Tests M3 (round 7):
# StateStore failure-path pins

def test_corrupt_backup_replace_failure_still_starts_fresh(
        tmp_path, monkeypatch, caplog):
    """Tests M3 (round 7): if os.replace() ITSELF fails while moving the
    corrupt file aside, _load() must still start fresh — the OSError
    must NOT escape the StateStore constructor (an escaping exception
    would crash-loop startup exactly like the malformed-status bug it
    sits next to)."""
    p = str(tmp_path / "state.json")
    _write(p, "{definitely not json")

    def boom(_src, _dst):
        raise OSError("simulated os.replace failure")

    monkeypatch.setattr(os, "replace", boom)

    with caplog.at_level(logging.WARNING, logger="hf_ui.state"):
        s = StateStore(p)   # must not raise

    assert s.models() == {}
    # the failed backup was surfaced (exception-level log) and the
    # unreadable original was left in place (nowhere to move it to)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("could not be backed up" in m for m in msgs)
    assert os.path.exists(p)


def test_save_write_failure_unlinks_tmp_and_propagates(tmp_path, monkeypatch):
    """Tests M3 (round 7): on a save write failure (fsync
    raising here — H-1 round-13: fsync now runs in
    _commit_snapshot() WITHOUT the data lock held, but the
    temp-file cleanup + propagation contract is unchanged),
    the `.state-*.tmp` temp file must be unlinked and
    the exception must propagate to the caller (upsert) — swallowing it
    would leave a stale temp file AND a silently-lost write."""
    p = str(tmp_path / "state.json")
    s = StateStore(p)

    def boom(_fd):
        raise OSError("simulated os.fsync failure")

    monkeypatch.setattr(os, "fsync", boom)

    with pytest.raises(OSError):
        s.upsert(new_record(id="m1", name="lost-write"))

    assert glob.glob(os.path.join(str(tmp_path), ".state-*.tmp")) == [], \
        "the temp file must be unlinked on write failure"
