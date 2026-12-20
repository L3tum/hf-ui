"""Arch #4 (themed review, High): the declarative schema at the state
boundary — hf_ui/schema.py — pinned from the OUTSIDE.

`state.json` IS this app's library record (there is no database) and
README.md documents it as hand-editable, so both edges of `StateStore`
need a declared rule set:

  * LOAD (`StateStore._load` -> `schema.sanitize_loaded_record`) heals
    untrusted values, because the next reader of a wrong-typed field was
    previously the code that crashed on it.
  * SAVE (`upsert`/`update` -> `schema.enforce_save`) refuses to persist
    what the store cannot vouch for, because anything written here is
    believed forever.

SPLIT OF DUTIES with tests/unit/test_state_schema.py (which stays green
and unedited): that file owns the corruption/backup mechanics and the
per-message pins of the heal passes this module replaced (status,
local_dir, id).  THIS file owns the *rule table* — coverage of every
field, the two documented policies, and the data-safety limits that
motivated them.

Policies pinned here (rationale lives in the schema.py module docstring,
next to the code that implements them):
  unknown key on LOAD  -> keep verbatim + warn once, never a rewrite;
  unknown key on SAVE  -> raise SchemaViolation (a KeyError subclass),
                          before anything mutates;
  wrong-typed VALUE    -> LOAD: heal to the declared value;
                          SAVE: log ERROR, drop that one key, apply the
                          rest (a UI mutation must not become a 500).
"""
import glob
import json
import logging
import os

import pytest

from hf_ui import schema
from hf_ui.records import KNOWN_STATUSES, ModelRecord
from hf_ui.state import StateStore, new_record


def _write(path, text):
    with open(path, "w") as f:
        f.write(text)


def _load(tmp_path, models, caplog=None, version=1):
    """Write `models` as a state file and load it, capturing the heal
    warnings the schema emits."""
    path = str(tmp_path / "state.json")
    _write(path, json.dumps({"version": version, "models": models}))
    if caplog is None:
        return StateStore(path)
    with caplog.at_level(logging.WARNING, logger="hf_ui.schema"):
        return StateStore(path)


def _wrong_value(f: schema.Field):
    """A value of the wrong TYPE for `f`, derived from its own rule."""
    if bool in f.types:
        return "truthy-string"          # bool fields refuse everything else
    if int in f.types:
        return "not-a-count"
    if str in f.types:
        return 12345
    if list in f.types:
        return "not-a-list"
    raise AssertionError(f"no wrong-value builder for {f.name!r}")


# ---------------------------------------------------------------------------
# The table itself: one rule per persisted field, no gaps
# ---------------------------------------------------------------------------

def test_every_persisted_field_has_a_declared_rule():
    """Arch #4: the schema must be COMPLETE, not just present — a field
    missing from FIELDS is a field the store cannot validate (and, on
    the save path, refuses outright), so completeness is the property
    that makes the gate safe to put on the only write path.

    Key-set agreement between `ModelRecord`, `FIELDS` and
    `new_record()` is owned by
    tests/unit/test_followup_pins.py::test_record_schema_owners_agree;
    this pins that each entry actually declares something usable."""
    assert len(schema.FIELDS) == 27, "one entry per persisted field"
    assert len(set(schema.BY_NAME)) == len(schema.FIELDS), \
        "a field name must not be declared twice"
    for f in schema.FIELDS:
        assert f.types, f"{f.name} declares no type"
        assert f.heal in (schema.HEAL_DEFAULT, schema.HEAL_ADOPT_KEY,
                          schema.HEAL_STATUS_ERROR), f.name
        # `files`/`include` are the only list fields, and a list rule
        # without an element type would let `files: ["x"]` through.
        assert (f.elem is not None) == (list in f.types), f.name
    # The one enum is the status vocabulary, imported (not copied) from
    # records.py so the two cannot drift.
    assert schema.BY_NAME["status"].enum == frozenset(KNOWN_STATUSES)
    # `busy` is UI-only (server._enrich): it must stay outside the
    # persisted set, or the enriched copy could leak it into the file.
    assert "busy" not in schema.PERSISTED_KEYS
    assert "busy" in ModelRecord.__annotations__


# ---------------------------------------------------------------------------
# LOAD edge: each field's wrong type
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(schema.PERSISTED_KEYS))
def test_each_field_heals_its_own_wrong_type(name, tmp_path, caplog):
    """Arch #4, one parameter per persisted field: a hand-edited value
    of the wrong type for THAT field is healed to the value its rule
    declares, the record still loads, and the sibling fields are
    untouched.

    The expectations are derived from the schema rather than written out
    27 times, so the pin cannot rot when a field is added: a new field
    with no rule fails the completeness test above, and a new field with
    a rule is covered here automatically.

    Three fields deliberately deviate from "heal to the default", and
    each deviation is a decision, not an accident:
      * `id`      -> the store key (Bugs LOW-3: the dict key is the
                     canonical identity; a default of None would make the
                     record unreachable);
      * `status`  -> "error" + an explanation (Bugs MEDIUM-1: the record
                     is real but its state is unknown, so it must not
                     look idle/done);
      * `added_at`-> "" (a load heal must not invent a timestamp and
                     silently re-sort the operator's library list).
    """
    f = schema.BY_NAME[name]
    rec = new_record(id="m1", name="hand-edited", status="done",
                     size_bytes=7, note="keep me")
    rec[name] = _wrong_value(f)

    store = _load(tmp_path, {"m1": rec}, caplog)
    loaded = store.get("m1")

    assert loaded is not None, "a bad field must never cost the whole record"
    if name == "id":
        assert loaded["id"] == "m1"
    elif name == "status":
        assert loaded["status"] == "error"
        assert "malformed status" in loaded["error"]
    elif name == "added_at":
        assert loaded["added_at"] == ""
    else:
        assert loaded[name] == f.heal_target(), f"{name} did not heal"

    # The sibling fields the operator did not break survive verbatim:
    if name not in ("name", "note"):
        assert loaded["name"] == "hand-edited"
        assert loaded["note"] == "keep me", "sibling fields must survive"

    # Every heal is reported, naming the record, the field and why.
    msgs = [r.getMessage() for r in caplog.records]
    assert any("m1" in m and name in m for m in msgs), msgs

    # ...and the repair is persisted, so it survives the next restart.
    with open(str(tmp_path / "state.json")) as fh:
        on_disk = json.load(fh)["models"]["m1"]
    assert on_disk[name] == loaded[name]


def test_load_heals_every_wrong_typed_field_but_keeps_the_record(
        tmp_path, caplog):
    """Arch #4 load edge at full mess: several fields damaged at once in
    one record — the realistic hand-edit — and the record still loads as
    a USABLE record with its good fields intact.

    This is the finding's core: `size_bytes: "lots"` used to survive
    `**_load**` untouched and was discovered by whichever consumer did
    arithmetic on it (a 500 on the 5 s poll), because `_load` only had
    bespoke rules for status/id/local_dir.
    """
    good = new_record(id="m-ok", name="fine", status="done")
    bad = new_record(id="m-bad", name="hand-edited", status="done")
    bad.update({
        "size_bytes": "lots",           # str where int|None
        "hot_size_bytes": {"b": 1},     # dict where int|None
        "update_available": "yes",      # str where bool|None
        "revision": 7,                  # int where str|None
        "remote_sha": ["abc"],          # list where str|None
        "publish_date": 1700000000,     # int where str|None
    })
    store = _load(tmp_path, {"m-ok": good, "m-bad": bad}, caplog)

    rec = store.get("m-bad")
    assert rec is not None, "a bad field must never cost the whole record"
    for field in ("size_bytes", "hot_size_bytes", "update_available",
                  "revision", "remote_sha", "publish_date"):
        assert rec[field] is None, f"{field} must heal to unset/None"
    assert store.get("m-ok")["name"] == "fine"
    assert rec["name"] == "hand-edited" and rec["status"] == "done"

    msgs = [r.getMessage() for r in caplog.records]
    for field in ("size_bytes", "hot_size_bytes", "update_available",
                  "revision", "remote_sha", "publish_date"):
        assert any("m-bad" in m and field in m for m in msgs), field

    with open(str(tmp_path / "state.json")) as f:
        disk = json.load(f)["models"]["m-bad"]
    assert "lots" not in json.dumps(disk)


def test_load_heals_hot_to_false_never_true(tmp_path):
    """Arch #4: `hot` gates DESTRUCTIVE work — the hot artifact dir is
    app-claimed, so delete/unhot rmtree whatever is there. A wrong-typed
    value therefore heals to the declared falsy default and NOT via
    `bool(value)`: the operator's `"hot": "false"` is a TRUTHY string,
    and coercing it to True would authorize a recursive delete they
    explicitly denied. Destructive intent needs an affirmative,
    type-correct True."""
    rec = new_record(id="m-hot", status="done")
    rec["hot"] = "false"
    rec["hot_size_bytes"] = "12"
    store = _load(tmp_path, {"m-hot": rec})

    assert store.get("m-hot")["hot"] is False
    assert store.get("m-hot")["hot_size_bytes"] is None


def test_load_heals_non_list_and_non_string_list_bodies(tmp_path, caplog):
    """Arch #4: list fields are typed through and through — `include` is
    list[str]|None, `files` is list[dict]. A whole-list type error heals
    to the declared default; a list carrying a few unusable elements
    keeps the operator's USABLE ones (bad data costs as little as
    possible: one element, never the record)."""
    rec = new_record(id="m-lists", status="done")
    rec["include"] = "single-value-not-a-list"
    rec["files"] = [{"name": "keep.safetensors"}, "junk", 42]
    store = _load(tmp_path, {"m-lists": rec}, caplog)

    loaded = store.get("m-lists")
    assert loaded["include"] is None
    assert loaded["files"] == [{"name": "keep.safetensors"}]
    msgs = [r.getMessage() for r in caplog.records]
    assert any("include" in m for m in msgs)
    assert any("files" in m for m in msgs)


def test_a_bool_is_refused_where_int_or_str_is_declared(tmp_path, caplog):
    """`bool` is a SUBCLASS of `int` in Python, so a plain
    `isinstance(value, (int, type(None)))` check admits `true` — and
    `size_bytes: true` then does ARITHMETIC as 1 byte, in the UI's size
    column, in `hot + size` sums and in the update-available diff.

    Both edges therefore reject a bool for a non-bool field: the load
    edge heals it to the declared default, the save edge drops the key
    and logs (so a payload flag can never be persisted as a count)."""
    rec = new_record(id="m-bool", status="done", size_bytes=10,
                     civitai_model_id=5, note="keep")
    rec.update(size_bytes=True, civitai_model_id=False, note=True)
    store = _load(tmp_path, {"m-bool": rec}, caplog)

    loaded = store.get("m-bool")
    assert loaded["size_bytes"] is None, "True must not load as a byte count"
    assert loaded["civitai_model_id"] is None
    assert loaded["note"] is None

    other = StateStore(str(tmp_path / "save.json"))
    other.upsert(new_record(id="m-save", status="done", size_bytes=99))
    with caplog.at_level(logging.ERROR, logger="hf_ui.schema"):
        ret = other.update("m-save", size_bytes=True, hot_size_bytes=0)
    assert ret["size_bytes"] == 99, "the bool write is dropped, rest applies"
    assert ret["hot_size_bytes"] == 0, "a real int still lands in the same write"


def test_the_bool_element_guard_is_not_dead_code():
    """The same subclass trap one level down, pinned against the rule
    rather than a field: `Field.bad_elements` must treat `True` as a
    violator for an int-element list (`[True, 5]` would otherwise
    persist a bool where a count is expected).

    No field declares an int element today — `include` is list[str] and
    `files` is list[dict], both of which reject a bool via `isinstance`
    alone — so this is the only thing standing between a future
    `elem=(int,)` field and the trap. Written as a direct rule call so
    the guard cannot be deleted as "unreachable"."""
    int_list = schema.Field(name="counts", types=(list,), elem=(int,))

    assert int_list.bad_elements([True, 5, False]) == [True, False]
    assert int_list.bad_elements([1, 2]) == []
    # ...and an element type that DOES admit bool keeps it (the other
    # side of the guard's condition):
    assert schema.Field(name="flags", types=(list,),
                        elem=(bool,)).bad_elements([True, False]) == []
    # The two fields that DO exist reject a bool element by type:
    assert schema.BY_NAME["include"].bad_elements([True, "*.safetensors"]) \
        == [True]
    assert schema.BY_NAME["files"].bad_elements([True]) == [True]


def test_a_list_field_with_no_element_rule_accepts_any_element():
    """`elem=None` means "a list of anything", and `elem_ok` must not
    read a MISSING element rule as "nothing matches": that would make
    every element of such a field look corrupt, and the load edge would
    silently drop them all. Today every list field declares an `elem`,
    so this is the guard that keeps a future `types=(list,)` field from
    wiping itself on load."""
    any_list = schema.Field(name="bag", types=(list,))

    assert any_list.bad_elements([1, "x", None, True]) == []
    assert any_list.reject([1, "x"]) is None


# ---------------------------------------------------------------------------
# LOAD edge: envelope and whole-file shapes
# ---------------------------------------------------------------------------

def test_minimal_record_loads_unchanged_and_absent_optionals_stay_absent(
        tmp_path):
    """Missing OPTIONAL fields are the normal case for a hand-written
    file, and the deliberate decision is to leave them missing.

    `_load` has never invented keys (`server._enrich` and the routes
    read optionals with `.get()`), and filling them here would be an
    observable change to a file that is not damaged — fatally so for
    `added_at`, whose fresh default is `now_iso()`: a hand-added record
    would be stamped with today and re-sort the operator's library list.
    Completeness where it matters lives on the write side — every
    app-created record goes through `new_record()`, which fills every
    default from this same table.

    Because nothing was HEALED, the file is also not rewritten
    (R11-PonytailS1: write only when healing occurred), so a clean
    hand-edited file keeps its bytes and mtime."""
    minimal = {"id": "org--repo", "source": "huggingface",
               "name": "org/repo", "status": "done"}
    text = json.dumps({"version": 1, "models": {"org--repo": minimal}},
                      indent=2)
    path = str(tmp_path / "state.json")
    _write(path, text)

    rec = StateStore(path).get("org--repo")

    assert rec == minimal, "a valid record must load key-for-key unchanged"
    assert "added_at" not in rec and "files" not in rec, \
        "absent optionals must not be invented"
    # The two fields whose ABSENCE is itself the defect are the only
    # ones the loader adds, and both are healed, not defaulted:
    with open(path) as f:
        assert f.read() == text, "a minimal-but-valid file must not be rewritten"


def test_absent_id_and_status_are_healed_not_left_absent(tmp_path):
    """The exemption spelled out: a record with neither `id` nor
    `status` gets exactly those two fields, healed by their own rules
    (Bugs LOW-1 adopts the store key; Bugs MEDIUM-1 settles "error"
    with an explanation) — while every other optional stays absent."""
    store = _load(tmp_path, {"org--x": {"name": "no id, no status"}})
    rec = store.get("org--x")

    assert rec["id"] == "org--x"
    assert rec["status"] == "error" and "malformed status" in rec["error"]
    assert "added_at" not in rec and "hot" not in rec
    with open(str(tmp_path / "state.json")) as f:
        disk = json.load(f)["models"]["org--x"]
    assert disk["id"] == "org--x" and disk["status"] == "error"


def test_readme_documented_state_file_shape_loads_cleanly(tmp_path, caplog):
    """README §State file documents the file as
    `state.json = {"version": 1, "models": {<id>: <record>}}` and tells
    the operator "You can read it by hand; records carry `source`,
    `repo_id` / `civitai_model_id`, `files[]`, `hot`, `status`, `note`
    (free-form user note; `null` = none), `remote_sha`,
    `update_available`, etc."

    That documented shape is the contract an operator may edit against,
    so it must load with NO heal, NO rewrite and no field renamed or
    dropped: a schema that disagreed with the README would be a schema
    that breaks the documented workflow."""
    path = str(tmp_path / "state.json")
    text = json.dumps({
        "version": 1,
        "models": {
            "org--sdxl": {
                "id": "org--sdxl",
                "source": "huggingface",
                "repo_id": "org/sdxl",
                "civitai_model_id": None,
                "files": [{"name": "sd_xl_base_1.0.safetensors",
                           "size": 7000000000}],
                "hot": True,
                "status": "done",
                "note": None,
                "remote_sha": "0" * 40,
                "update_available": False,
            },
            "civitai-12345-pony": {
                "id": "civitai-12345-pony",
                "source": "civitai.com",
                "civitai_model_id": 12345,
                "civitai_version_id": 67890,
                "civitai_dir": "12345-pony",
                "files": [],
                "hot": False,
                "status": "done",
                "note": "queue this one",
                "update_available": None,
            },
        },
    }, indent=2)
    _write(path, text)

    with caplog.at_level(logging.WARNING, logger="hf_ui.schema"):
        store = StateStore(path)

    hf = store.get("org--sdxl")
    civ = store.get("civitai-12345-pony")
    # The documented fields, exactly as written:
    assert hf["repo_id"] == "org/sdxl" and hf["hot"] is True
    assert hf["note"] is None and hf["remote_sha"] == "0" * 40
    assert hf["update_available"] is False
    assert civ["civitai_model_id"] == 12345 and civ["civitai_dir"] == "12345-pony"
    assert civ["note"] == "queue this one"
    # Nothing else was added: the loader invents no keys (only `id` and
    # `status` would be healed in, and both records carry them).
    assert set(hf) == {"id", "source", "repo_id", "civitai_model_id",
                       "files", "hot", "status", "note", "remote_sha",
                       "update_available"}
    assert set(civ) == {"id", "source", "civitai_model_id",
                        "civitai_version_id", "civitai_dir", "files",
                        "hot", "status", "note", "update_available"}
    # A valid file produces no warning and no write:
    assert caplog.records == [], [r.getMessage() for r in caplog.records]
    with open(path) as f:
        assert f.read() == text


def test_record_two_of_five_being_corrupt_costs_only_that_record(tmp_path,
                                                                 caplog):
    """Data-safety rule from the finding: ONE bad record must not cost
    the operator the other N-1.

    Record #2 of five is not an object at all (`"oops"`) — the worst
    shape a JSON value can have here, since a record is read as a dict
    everywhere. It is dropped (pre-existing behaviour, kept: nothing can
    heal a value that is not an object) and the other four — including
    one with a healable bad field — load and persist."""
    models = {
        "m1": new_record(id="m1", name="one", status="done"),
        "m2": "oops",
        "m3": new_record(id="m3", name="three", status="done",
                         size_bytes="huge"),
        "m4": new_record(id="m4", name="four", status="downloading"),
        "m5": new_record(id="m5", name="five", status="error",
                         error="disk full"),
    }
    store = _load(tmp_path, models, caplog)

    assert sorted(store.models()) == ["m1", "m3", "m4", "m5"]
    assert store.get("m1")["name"] == "one"
    assert store.get("m3")["size_bytes"] is None, "healed, not dropped"
    assert store.get("m3")["name"] == "three"
    assert store.get("m4")["status"] == "downloading"
    assert store.get("m5")["error"] == "disk full"

    msgs = [r.getMessage() for r in caplog.records]
    assert any("m2" in m for m in msgs), "the dropped record must be reported"
    with open(str(tmp_path / "state.json")) as f:
        assert sorted(json.load(f)["models"]) == ["m1", "m3", "m4", "m5"]


def test_json_garbage_is_backed_up_not_truncated(tmp_path):
    """Envelope-level damage (here: a half-written file) keeps the
    pre-Arch#4 contract, which the schema deliberately does not change:
    the unreadable original is MOVED ASIDE, never overwritten in place,
    and the store starts empty."""
    path = str(tmp_path / "state.json")
    _write(path, '{"version": 1, "models": {"m1": {"id": "m1", "na')
    store = StateStore(path)
    assert store.models() == {}
    assert not os.path.exists(path), "the corrupt file must be moved, not kept"
    baks = glob.glob(path + ".corrupt-*.bak")
    assert len(baks) == 1
    with open(baks[0]) as f:
        assert f.read().startswith('{"version": 1'), "content preserved"


def test_empty_state_file_is_treated_as_damage(tmp_path):
    """An empty (0-byte) file is NOT "no state yet": a file that exists
    but has no JSON is a truncated write, and the safe reading is
    corruption — back it up and start fresh, so the bytes stay
    recoverable. A missing file remains the ordinary first-run case
    (no backup, no warning)."""
    path = str(tmp_path / "state.json")
    _write(path, "")
    store = StateStore(path)
    assert store.models() == {}
    assert len(glob.glob(path + ".corrupt-*.bak")) == 1

    absent_dir = tmp_path / "first"
    absent = str(absent_dir / "state.json")
    fresh = StateStore(absent)
    assert fresh.models() == {}
    assert not os.path.exists(absent), "a first run must not create the file"
    assert glob.glob(str(absent_dir / "*.corrupt-*.bak")) == [], \
        "nothing exists to back up"


@pytest.mark.parametrize("top_level", [[1, 2, 3], "text", 7, None, True])
def test_non_dict_top_level_is_corruption_not_a_silent_empty_library(
        tmp_path, top_level):
    """`_load` may only read a mapping; anything else is backed up as
    corruption rather than half-parsed into an empty library that a
    subsequent save would then overwrite the operator's file with."""
    path = str(tmp_path / "state.json")

    _write(path, json.dumps(top_level))
    store = StateStore(path)

    assert store.models() == {}
    assert len(glob.glob(path + ".corrupt-*.bak")) == 1


def test_unknown_version_loads_and_warns(tmp_path, caplog):
    """The envelope's `version` is informational (Arch L-4): a value
    this build does not know is surfaced but NOT discarded — a newer
    build's file must survive a rollback, which is also why unknown
    record keys are kept on load."""
    rec = new_record(id="m9", name="future", status="done")
    with caplog.at_level(logging.WARNING, logger="hf_ui.state"):
        store = _load(tmp_path, {"m9": rec}, version=2)

    assert store.get("m9")["name"] == "future"
    assert any("version" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# LOAD policy: unknown / foreign keys — KEEP + WARN ONCE
# ---------------------------------------------------------------------------

def test_unknown_key_on_load_is_kept_warned_and_never_rewrites(
        tmp_path, caplog):
    """Arch #4 LOAD policy, stated in schema.py's docstring: a key the
    schema does not name is KEPT verbatim, warned about exactly once per
    file, and never counts as healing.

    WHY keep: `state.json` is the operator's file, so a foreign key is
    what hand-editing produces (a private tag, a note, a field from
    their own tooling); dropping it would destroy data the app never
    wrote, on a boot nobody asked for. And the `version != 1` warning
    already concedes that a NEWER build may add fields — a load that
    dropped unknown keys would silently delete that build's data on
    rollback. Keeping is safe because nothing reads a key it does not
    name.

    The write path deliberately differs (see the save-gate tests below):
    there, a key name can only come from app code."""
    rec = new_record(id="m-anon", name="annotated", status="done")
    rec["owner"] = "maria"            # the operator's own tag
    rec["queue_rank"] = 3
    text = json.dumps({"version": 1, "models": {"m-anon": rec}}, indent=2)
    _write(str(tmp_path / "state.json"), text)

    with caplog.at_level(logging.WARNING, logger="hf_ui.schema"):
        store = StateStore(str(tmp_path / "state.json"))

    assert store.get("m-anon")["owner"] == "maria"
    assert store.get("m-anon")["queue_rank"] == 3
    with open(str(tmp_path / "state.json")) as f:
        assert f.read() == text, \
            "an unknown key alone must not rewrite a clean file"
    unknown = [r.getMessage() for r in caplog.records
               if "unknown record key" in r.getMessage()]
    assert len(unknown) == 1, f"exactly one warning per file: {unknown}"
    assert "owner" in unknown[0] and "queue_rank" in unknown[0]

    # Kept keys ride along through a later durable write (the file is
    # serialized from memory), so the operator's annotation is not lost
    # the first time the app touches the record.
    store.update("m-anon", note="touched")
    with open(str(tmp_path / "state.json")) as f:
        after = json.load(f)["models"]["m-anon"]
    assert after["owner"] == "maria" and after["note"] == "touched"


# ---------------------------------------------------------------------------
# SAVE edge: RAISE on an unknown key, DROP a wrong-typed value
# ---------------------------------------------------------------------------

def test_update_with_unknown_key_raises_and_changes_nothing(tmp_path):
    """SAVE policy, half 1: an UNKNOWN KEY raises `SchemaViolation`
    before anything mutates.

    No external input can invent a key name — key names come from app
    code (`new_record(**fields)`, `update(**fields)`) — so this is always
    a programmer error, and a typo'd field name is the classic instance:
    the write half-lands, the feature quietly stops working, and the next
    reader of the record discovers it. That is precisely the failure mode
    Arch #4 is about, so the loud answer is the right one here. The
    accepted cost (a route passing a stray key would 500) is bounded by
    the API suite covering every mutation route.

    The raise must precede the mutation: a rejected write leaves record,
    store and file untouched."""
    path = str(tmp_path / "state.json")
    store = StateStore(path)
    store.upsert(new_record(id="m1", name="orig", status="done", note="old"))
    before = store.get("m1")

    with pytest.raises(schema.SchemaViolation, match="stat us"):
        store.update("m1", **{"stat us": "done"})
    with pytest.raises(schema.SchemaViolation, match="created"):
        store.update("m1", created_at="2026-01-01")

    assert store.get("m1") == before, "a rejected write must be all-or-nothing"
    with open(path) as f:
        assert json.load(f)["models"]["m1"] == before


def test_update_refuses_a_wrong_typed_value_but_applies_the_rest(
        tmp_path, caplog):
    """SAVE policy, half 2: a WRONG-TYPED VALUE is refused (ERROR) and
    that one key dropped; the rest of the write still applies and
    persists.

    WHY this differs from the unknown-key rule: values, unlike key
    names, DO come from the network — sources/huggingface.py and
    sources/civitai.py stamp record fields straight from API payloads.
    An upstream shape change is not reliably a programmer error, so
    raising would 500 add/import/check on someone else's deploy AND
    throw away the other valid fields of the same write — against the
    app's posture that a UI mutation must not become a 500. Dropping one
    unverifiable field costs at most one derived badge until the next
    good write, and keeps the unverifiable value OUT of state.json; the
    load rules heal the same class for hand-edits, so no consumer sees it
    either way.

    ERROR level (not WARNING) is deliberate: the drop has to be as loud
    in `docker logs` as the traceback it replaces."""
    path = str(tmp_path / "state.json")
    store = StateStore(path)
    store.upsert(new_record(id="m1", status="done", note="old",
                            size_bytes=1234))

    with caplog.at_level(logging.ERROR, logger="hf_ui.schema"):
        ret = store.update("m1", size_bytes="huge", note="new note")

    assert ret["note"] == "new note", "valid fields must still land"
    assert ret["size_bytes"] == 1234, "the refused field keeps its old value"
    assert any("REFUSING" in r.getMessage() and "size_bytes" in r.getMessage()
               for r in caplog.records)
    with open(path) as f:
        disk = json.load(f)["models"]["m1"]
    assert disk["size_bytes"] == 1234, "the bad value never reaches the file"
    assert disk["note"] == "new note"


def test_save_gate_refuses_an_unknown_status_and_a_bad_list_element(
        tmp_path, caplog):
    """The value half of the policy covers VALUE violations, not just
    type violations: `status` is enum-checked against records.KNOWN_STATUSES,
    and a list field whose elements violate `elem` is refused whole
    (half a files list would misreport the model's contents).

    Both drop the key instead of raising, for the same reason as the
    type case: the offending value can come from a payload, and the
    rest of the write is still good."""
    path = str(tmp_path / "state.json")
    store = StateStore(path)
    store.upsert(new_record(id="m1", status="done", files=[{"name": "a.saf"}]))

    with caplog.at_level(logging.ERROR, logger="hf_ui.schema"):
        store.update("m1", status="banana", note="kept")
        store.update("m1", files=[{"name": "b.saf"}, "junk"])

    rec = store.get("m1")
    assert rec["status"] == "done", "an invalid status must not stick"
    assert rec["note"] == "kept", "the same write's valid field lands"
    assert rec["files"] == [{"name": "a.saf"}], "the old list stands"
    assert sum("REFUSING" in r.getMessage() for r in caplog.records) == 2


def test_upsert_rejects_unknown_key_missing_id_and_reparenting(tmp_path):
    """The whole-record edge uses the same gate, three ways:
      * a stray key raises — this is how an enriched API copy (the
        UI-only `busy` that server._enrich adds) is kept out of the file;
      * a record with no id raises instead of being stored under a `null`
        key, and it stays a KeyError subclass so any catcher of the old
        `record["id"]` KeyError still works;
      * `update(mid, id=other)` raises: writing a different id onto a
        record is Bugs LOW-3's cross-record contamination on purpose."""
    path = str(tmp_path / "state.json")
    store = StateStore(path)

    with pytest.raises(schema.SchemaViolation, match="busy"):
        store.upsert({**new_record(id="m1", status="done"), "busy": True})
    assert store.models() == {}, "a rejected upsert must not write at all"

    with pytest.raises(schema.SchemaViolation, match="non-empty string id"):
        store.upsert(new_record(status="done"))
    assert store.models() == {}

    store.upsert(new_record(id="m1", status="done"))
    with pytest.raises(schema.SchemaViolation, match="store key"):
        store.update("m1", id="m2")
    assert set(store.models()) == {"m1"}, "no re-parenting via a field write"
    assert isinstance(schema.SchemaViolation("x"), KeyError), \
        "must stay a KeyError: upsert used to fail with KeyError on a " \
        "missing id, and callers/tests may still catch that"


def test_upsert_refuses_a_wrong_typed_field_but_still_stores(tmp_path,
                                                             caplog):
    """An upserted record with one unverifiable field lands WITHOUT that
    field: the store is the operator's library, so the safe direction for
    a field that gates destructive hot-artifact work is "absent", which
    every consumer reads as falsy."""
    path = str(tmp_path / "state.json")
    store = StateStore(path)

    with caplog.at_level(logging.ERROR, logger="hf_ui.schema"):
        store.upsert({**new_record(id="m1", status="done"), "hot": "yes"})

    rec = store.get("m1")
    assert rec["status"] == "done"
    assert not rec.get("hot"), "the stored record must not read as hot"
    assert any("REFUSING" in r.getMessage() for r in caplog.records)
    with open(path) as f:
        disk = json.load(f)["models"]["m1"]
    assert "yes" not in json.dumps(disk)


def test_every_field_round_trips_through_the_save_gate(tmp_path):
    """Arch #4 completeness pin, save side: for EVERY declared field, a
    realistic value passes the gate and comes back off disk unchanged.

    WHY: the gate now sits on the only path into state.json, so a rule
    that is too strict — rejecting a type the app itself writes — would
    silently drop a real field from every write. That must fail here, not
    as a mysteriously missing value in a running app."""
    realistic = {
        "id": "org--repo", "source": "huggingface", "name": "org/repo",
        "repo_id": "org/repo", "civitai_model_id": None,
        "civitai_version_id": None, "civitai_dir": None,
        "local_dir": "/models/org/repo", "include": ["*.safetensors"],
        "revision": "main", "note": "n", "files": [{"name": "a.saf"}],
        "hot": True, "status": "done", "message": "ok",
        "added_at": "2026-01-01T00:00:00+00:00",
        "downloaded_at": "2026-01-02T00:00:00+00:00",
        "size_bytes": 10, "hot_size_bytes": 0,
        "publish_date": "2025-12-31T00:00:00Z",
        "remote_last_modified": "Wed, 01 Jan 2026 00:00:00 GMT",
        "remote_sha": "ab" * 20,
        "remote_version_updated_at": "2026-01-01T00:00:00Z",
        "last_update_check": "2026-01-03T00:00:00+00:00",
        "update_available": False, "error": None, "error_op": None,
    }
    assert set(realistic) == set(schema.PERSISTED_KEYS), \
        "this pin must cover every persisted field"

    path = str(tmp_path / "state.json")
    store = StateStore(path)
    store.upsert(dict(realistic))          # type: ignore[arg-type]

    assert store.get("org--repo") == realistic
    with open(path) as f:
        assert json.load(f)["models"]["org--repo"] == realistic

    # And each field, one at a time, survives a delta write.
    for field, value in realistic.items():
        if field == "id":
            continue                        # re-parenting is refused
        ret = store.update("org--repo", **{field: value})
        assert ret[field] == value, f"{field} was refused by its own rule"
