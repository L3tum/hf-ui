"""`hf_ui/set_local_dir.py` — the set-local-dir command core (Arch #2 /
Ponytail S2, themed project-wide review).

The HTTP branches of this command have always been pinned at the route
(tests/api/test_dest_dir_api.py, which drove ~190 lines of policy living
inside `server.set_local_dir`). This file pins the MODULE contract the
extraction created, i.e. the things only true of the core:

  * plain values in, `(value, None)` / `(None, refusal)` out — expected
    preconditions never raise (add_one / import_one idiom);
  * `refusal.status_code` rides with the reason at the source, so
    re-wording a message can never move a status code (Arch Medium-4);
  * a refusal writes NOTHING — no state field, no artifact removal, no
    discovery-cache bump;
  * the value carries `clear_hot`, which is how the route knows the
    settle also wrote hot=False + hot_size_bytes=0 (finding 6a) without
    re-deriving that from the record.

Equivalence of the move itself was established with a one-time 17-branch
capture harness (status, body, persisted fields, audit lines, log lines,
artifact-dir existence) run against the route before the move and against
the extracted core after: identical on all 17. The harness could not stay
in-tree — unlike unit/test_zzz_scratch_premove_capture.py it kept no copy
of the old body, so after the move there is nothing left to run it
against. The durable half of that evidence is this file plus the route
tests in tests/api/test_dest_dir_api.py.
"""
import os

import pytest

from hf_ui import config, discovery
from hf_ui import state as state_mod
from hf_ui.set_local_dir import SetLocalDirRefusal, set_local_dir_one


def _seed(mid, **fields):
    fields.setdefault("source", "huggingface")
    fields.setdefault("name", mid.replace("--", "/"))
    if fields.get("repo_id") is None:
        fields.pop("repo_id", None)
    else:
        fields.setdefault("repo_id", fields["name"])
    fields.setdefault("status", "done")
    state_mod.store().upsert(state_mod.new_record(id=mid, **fields))
    return state_mod.store().get(mid)


def _dir(rel, nbytes=8):
    d = os.path.join(config.MODEL_ROOT, rel)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w.bin"), "wb") as f:
        f.write(b"x" * nbytes)
    return d


def _artifact_of(local_dir):
    return os.path.join(config.HOT_MODEL_ROOT,
                        os.path.relpath(local_dir, config.MODEL_ROOT))


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    # The command must stay fully offline: no remote call, no download.
    import socket

    def _blocked(*a, **k):
        raise AssertionError("set_local_dir_one must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", _blocked)


# ------------------------------------------------------- refusal contract

def test_non_huggingface_record_is_refused_without_touching_anything():
    rec = _seed("civitai--x", source="civitai.com", civitai_model_id=1,
                name="x", repo_id=None)
    value, refusal = set_local_dir_one(rec, os.path.join(config.MODEL_ROOT,
                                                         "whatever"))
    assert value is None
    assert (refusal.status_code, refusal.reason) == (
        400, "local_dir is only supported for Hugging Face models")
    assert state_mod.store().get("civitai--x")["local_dir"] is None


def test_every_refusal_carries_its_status_with_its_reason():
    """The table this command speaks (Arch Medium-4 rationale): shape
    and policy refusals are the client's (400), ownership / busy /
    hot-derivation conflicts are 409. Pinning the pairs together is what
    stops a future wording change from silently re-numbering the API."""
    busy = _seed("org--busy", status="downloading")
    hot = _seed("org--hot", hot=True, local_dir=_dir("a/hot"))
    cases = [
        (busy, None, 409, "model is busy"),
        (hot, os.path.join(config.MODEL_ROOT, "a/other"), 409,
         "unhot the record before"),
        (_seed("org--c"), "/etc", 400, "must resolve to a path under"),
        (_seed("org--n"), "/models/x\x00y", 400, "is not a valid path"),
        (_seed("org--r"), os.path.join(config.CIVITAI_DIR_COLD, "y"), 400,
         "must not be under hf-ui's own"),
        (_seed("org--m"), os.path.join(config.MODEL_ROOT, "a/nope"), 400,
         "must be an existing directory"),
    ]
    for rec, val, code, fragment in cases:
        value, refusal = set_local_dir_one(rec, val)
        assert value is None, (val, value)
        assert isinstance(refusal, SetLocalDirRefusal)
        assert refusal.status_code == code, f"{val!r}: {refusal}"
        assert fragment in refusal.reason, f"{val!r}: {refusal}"


def test_ownership_conflicts_are_409_and_persist_nothing():
    """F-1 (nested local_dirs are mutually destructive on delete/update)
    and H2 (claiming another record's DERIVED artifact)."""
    parent = _dir("a/parent")
    _seed("org--owner", local_dir=parent)
    kid = os.path.join(parent, "kid")
    os.makedirs(kid, exist_ok=True)
    claimer = _seed("org--claimer")

    value, refusal = set_local_dir_one(claimer, kid)
    assert (value, refusal.status_code) == (None, 409)
    assert "overlaps the local_dir of record org--owner" in refusal.reason
    assert state_mod.store().get("org--claimer")["local_dir"] is None

    art = _artifact_of(parent)
    os.makedirs(art, exist_ok=True)
    value, refusal = set_local_dir_one(claimer, art)
    assert (value, refusal.status_code) == (None, 409)
    assert "overlaps the hot artifact of record org--owner" in refusal.reason
    assert state_mod.store().get("org--claimer")["local_dir"] is None


# -------------------------------------------------------- success contract

def test_assignment_settles_the_value_and_reports_clear_hot_false():
    d = _dir("a/assign")
    rec = _seed("org--set")
    value, refusal = set_local_dir_one(rec, d)
    assert refusal is None
    assert value == {"local_dir": d, "clear_hot": False}, value
    assert state_mod.store().get("org--set")["local_dir"] == d


def test_a_relative_value_is_anchored_under_the_models_root():
    """The documented client contract (a bare "gguf/my-model" means
    "under $MODEL_ROOT") is normalized by the core, so what the route
    returns, persists, and audits is the absolute path."""
    _dir("a/relative")
    rec = _seed("org--rel")
    value, _ = set_local_dir_one(rec, "a/relative")
    assert value["local_dir"] == os.path.join(config.MODEL_ROOT, "a/relative")


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_the_three_empty_spellings_all_mean_clear(raw):
    d = _dir("a/clear")
    rec = _seed("org--clear", local_dir=d)
    value, refusal = set_local_dir_one(rec, raw)
    assert refusal is None and value["local_dir"] is None
    assert state_mod.store().get("org--clear")["local_dir"] is None


def test_clearing_a_hot_record_reports_clear_hot_and_resets_the_hot_fields():
    """Bugs MEDIUM-1 (the artifact must go) + finding 6a (the route must
    be able to audit the hot-side writes it did not itself make)."""
    d = _dir("a/hot1")
    art = _artifact_of(d)
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "w.bin"), "wb") as f:
        f.write(b"x" * 8)
    rec = _seed("org--h", hot=True, local_dir=d, hot_size_bytes=8)

    value, refusal = set_local_dir_one(rec, None)
    assert refusal is None
    assert value == {"local_dir": None, "clear_hot": True}
    after = state_mod.store().get("org--h")
    assert after["local_dir"] is None and after["hot"] is False
    assert after["hot_size_bytes"] == 0
    assert not os.path.isdir(art), "the derived artifact must be removed"


def test_clearing_a_cache_mode_hot_record_keeps_its_hot_state():
    """Round-8 F1 regression, at the core: a record WITHOUT local_dir
    serves from $HF_HOME_HOT, which this command never touches, so the
    hot fields must survive (clearing them lied about serving state and
    made /update's hot-resync skip permanent)."""
    rec = _seed("org--cache", hot=True, hot_size_bytes=8)
    value, _ = set_local_dir_one(rec, None)
    assert value == {"local_dir": None, "clear_hot": False}
    after = state_mod.store().get("org--cache")
    assert after["hot"] is True and after["hot_size_bytes"] == 8


def test_clearing_while_hot_is_refused_before_the_rmtree_when_the_gate_says_no():
    """A1 (round 6): ARM Y — another record's local_dir nested inside
    the derived artifact. The refusal must precede the removal, or the
    clear destroys that record's files while telling the client no."""
    d = _dir("a/hot2")
    art = _artifact_of(d)
    kid = os.path.join(art, "kid")
    os.makedirs(kid, exist_ok=True)
    rec = _seed("org--g", hot=True, local_dir=d, hot_size_bytes=8)
    _seed("org--gkid", local_dir=kid)

    value, refusal = set_local_dir_one(rec, None)
    assert value is None and refusal.status_code == 409
    assert refusal.reason.startswith("clear refused: ")
    assert os.path.isdir(kid), "a refused clear must not remove anything"
    after = state_mod.store().get("org--g")
    assert after["local_dir"] == d and after["hot"] is True


# ------------------------------------------------------- side-effect seam

def test_the_discovery_listing_cache_is_bumped_on_a_real_change(monkeypatch):
    """The assigned dir must leave the import panel / enter the assign
    dropdown immediately, not one listing TTL later."""
    seen = []
    monkeypatch.setattr(discovery, "invalidate_discover_listing",
                        lambda: seen.append(True))
    rec = _seed("org--bump")
    set_local_dir_one(rec, _dir("a/bump"))
    assert seen == [True]


def test_a_refusal_bumps_nothing(monkeypatch):
    seen = []
    monkeypatch.setattr(discovery, "invalidate_discover_listing",
                        lambda: seen.append(True))
    rec = _seed("org--nobump", status="downloading")
    set_local_dir_one(rec, _dir("a/nobump"))
    assert seen == []


def test_mid_defaults_to_the_record_id_for_the_exclude_scan():
    """The route passes mid explicitly (it knows the id from the path);
    the core must not need it to exclude the record from its own
    ownership scans — otherwise re-setting a record's own dir 409s
    against itself."""
    d = _dir("a/same")
    rec = _seed("org--same", local_dir=d)
    value, refusal = set_local_dir_one(rec, d)     # no mid kwarg
    assert refusal is None, refusal
    assert value["local_dir"] == d
