"""P2-3: StateStore schema / backup edge cases.

The `_load()` paths (corrupt JSON, wrong schema, unknown version,
missing version) and the corrupt-file backup mechanism previously had
zero direct coverage.
"""
import glob
import json
import logging
import os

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
