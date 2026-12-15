"""The local_dir policy function itself (H1, themed project-wide
review).

Pins check_local_dir's normalize -> containment -> reserved ->
existence -> non-empty pipeline and find_local_dir_overlap's
containment-aware single-owner scan DIRECTLY (offline — no app import
needed beyond the hf_ui modules). The API-level suites pin the same policy RENDERED as
HTTP (the add route / set-local-dir route / destination-dir import);
this file pins the policy owner so a future site re-assembly cannot
drift from it silently.
"""
import os

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.local_dir import (
    LocalDirVerdict,
    check_local_dir,
    check_persisted_local_dir,
    find_local_dir_overlap,
)

# ------------------------------------------------------------ normalize

def test_blank_and_none_inputs_are_no_path_ok():
    # No path = nothing to validate (the add-route idiom: an
    # omitted/blank local_dir means cache-mode, not a refusal).
    for raw in ("", "   ", None):
        v = check_local_dir(raw)
        assert v == LocalDirVerdict(None, True, None)
        assert v.path is None and v.ok is True and v.kind is None


def test_relative_input_resolves_under_model_root():
    v = check_local_dir("gguf/foo")
    assert v.path == os.path.join(config.MODEL_ROOT, "gguf", "foo")
    assert v.ok is True and v.kind is None


def test_persisted_policy_checks_stored_value_as_is():
    """H1 follow-up (post-review fix): the job-time policy
    (check_persisted_local_dir) checks the stored value AS-IS — NO
    normalization — byte-identically to the pre-H1 per-site checks
    (`record.get("local_dir")` was never stripped at job time)."""
    # A relative value in a persisted record: CWD-resolved by the
    # predicates' realpaths (pytest runs from the repo root) -> under
    # neither managed root -> containment refusal. The SAME value through
    # the entry-point policy is anchored under $MODEL_ROOT and would pass
    # — that contrast is exactly why the two functions exist.
    rel = "definitely-not-under-any-managed-root"
    v = check_persisted_local_dir(rel)
    assert not v.ok and v.kind == "containment"
    assert v.path == rel  # raw as-stored: NOT re-anchored, NOT stripped
    v2 = check_local_dir(rel)
    assert v2.ok is True and v2.path == os.path.join(config.MODEL_ROOT, rel)


def test_persisted_policy_refuses_whitespace_only_stored_value():
    """The byte-identity case that motivated check_persisted_local_dir:
    the pre-H1 job-time code ran `if local_dir and not
    is_safe_model_path(local_dir)` on the UNSTRIPPED record value, so a
    whitespace-only stored local_dir ("   " is truthy) was CHECKED and
    refused by containment — while the entry-point contract reads a blank
    client value as "omitted". check_persisted_local_dir must reproduce
    the job-time behavior exactly."""
    v = check_persisted_local_dir("   ")
    assert not v.ok and v.kind == "containment" and v.path == "   "
    # Entry-point policy reads the same input as "no path" (omitted).
    v2 = check_local_dir("   ")
    assert v2.ok is True and v2.path is None and v2.kind is None


def test_persisted_policy_falsy_values_are_no_path_ok():
    # The old sites' `if local_dir:` guard: None / "" = nothing to check.
    for raw in (None, ""):
        v = check_persisted_local_dir(raw)
        assert v.ok is True and v.kind is None


def test_persisted_policy_reserved_and_missing_kinds():
    # Reserved infrastructure sub-path (L-NEW-2): same refusal as
    # pre-H1, byte-identical.
    p = os.path.join(config.MODEL_ROOT, "civitai")
    v = check_persisted_local_dir(p)
    assert not v.ok and v.kind == "reserved"
    # require_existing: the _seed_hot site's os.path.isdir gate.
    missing = os.path.join(config.MODEL_ROOT, "not-there")
    v2 = check_persisted_local_dir(missing, require_existing=True)
    assert not v2.ok and v2.kind == "missing"
    # A real dir inside the root: ok (the normal-record case — entry
    # points persist exactly this shape).
    ok_dir = os.path.join(config.MODEL_ROOT, "persisted-ok")
    os.makedirs(ok_dir, exist_ok=True)
    v3 = check_persisted_local_dir(ok_dir, require_existing=True)
    assert v3.ok is True and v3.path == ok_dir


def test_check_persisted_local_dir_truthy_non_str_is_invalid():
    """H3 (themed review, round 5; the Sec L4 non-str-totality
    class, flagged at Arch M1): check_persisted_local_dir now
    refuses truthy NON-STR values (e.g. 42 — a hand-edited state.json
    upserted past the load-heal) with kind='invalid' instead of
    raising TypeError inside os.path.realpath — the family's
    poison-class convention (refuse, never crash). Falsy values
    (None / 0 / '') keep the 'unset' ok contract from the `if not
    raw:` guard."""
    v = check_persisted_local_dir(42)
    assert not v.ok and v.kind == "invalid" and v.path == 42
    for raw in (None, 0, ""):
        v = check_persisted_local_dir(raw)
        assert v.ok is True and v.kind is None and v.path is None, raw


def test_persisted_nul_string_and_truthy_non_str_refuse_invalid():
    """Security LOW-1 (themed review, round 4) + H3 (round 5): the
    poison class (a NUL-byte STRING or a truthy NON-STR value) refuses
    with kind='invalid' on BOTH policy functions — check_local_dir's
    entry-point contract (client value -> the sites' 400 'not a valid
    path' rendering) and check_persisted_local_dir's job-time
    contract (persisted value -> the sites' 'not a usable path'
    RuntimeError wording). Clean values still pass (control)."""
    # Entry-point policy: the client-value contract ---------------
    v = check_local_dir("x\x00y")
    assert not v.ok and v.kind == "invalid" and v.path == "x\x00y"
    # Job-time policy: the persisted-value contract ---------------
    v2 = check_persisted_local_dir("x\x00y")
    assert not v2.ok and v2.kind == "invalid"
    v3 = check_persisted_local_dir(42)
    assert not v3.ok and v3.kind == "invalid"
    # Control: a clean value passes both --------------------------
    d = os.path.join(config.MODEL_ROOT, "clean-control")
    os.makedirs(d, exist_ok=True)
    assert check_local_dir(d).ok is True
    assert check_persisted_local_dir(d).ok is True


def test_check_persisted_local_dir_require_rm_safe_arm():
    """Arch F-3 (themed review, round 4 mechanism; round-5 H4-d
    execution pin): require_rm_safe=True is the
    rmtree-site flag (today only start_delete) — a value that
    CONTAINS reserved infrastructure refuses with kind=
    'reserved_ancestor' (the kind is exactly that condition). The
    default-layout arm: local_dir=$MODEL_ROOT/huggingface contains
    the default HF_HOME_COLD ($MODEL_ROOT/huggingface/.cache). A
    clean value stays ok — the flag adds the arm, not a new refusal
    class."""
    v = check_persisted_local_dir(os.path.join(config.MODEL_ROOT,
                                              "huggingface"),
                                 require_rm_safe=True)
    assert not v.ok and v.kind == "reserved_ancestor"
    d = os.path.join(config.MODEL_ROOT, "plain-rm")
    os.makedirs(d, exist_ok=True)
    v2 = check_persisted_local_dir(d, require_rm_safe=True)
    assert v2.ok is True and v2.kind is None


def test_whitespace_is_stripped():
    target = os.path.join(config.MODEL_ROOT, "pad")
    v = check_local_dir("   " + target + "   ")
    assert v.path == target
    assert v.ok is True and v.kind is None


# ---------------------------------------------------------- containment

def test_containment_refuses_outside_paths():
    v = check_local_dir("/etc/passwd")
    assert not v.ok and v.kind == "containment"
    assert v.path == "/etc/passwd"


def test_containment_refuses_the_roots_themselves():
    # Strict containment: a managed root itself is never a model dir
    # (accepting it would let start_delete() rmtree the whole root).
    for root in (config.MODEL_ROOT, config.HOT_MODEL_ROOT):
        v = check_local_dir(root)
        assert not v.ok and v.kind == "containment", root


def test_path_inside_model_root_is_ok():
    d = os.path.join(config.MODEL_ROOT, "real-subdir")
    os.makedirs(d, exist_ok=True)
    v = check_local_dir(d)
    assert v.ok is True and v.kind is None and v.path == d


# ------------------------------------------------------------- reserved

def test_reserved_subpath_refused():
    # config.is_reserved_model_path(): $MODEL_ROOT/civitai is one of
    # hf-ui's own infrastructure sub-paths (L-NEW-2) — refused even
    # though it passes containment.
    p = os.path.join(config.MODEL_ROOT, "civitai")
    assert config.is_reserved_model_path(p)
    v = check_local_dir(p)
    assert not v.ok and v.kind == "reserved"


def test_check_local_dir_refuses_ancestor_of_reserved_infra_custom_layout(
        monkeypatch):
    """F1 (themed review, round 2): the ENTRY-side inverse predicate —
    a local_dir that is an ANCESTOR of reserved infrastructure
    (documented custom HF_HOME_COLD=$MODEL_ROOT/store/hf-cache +
    local_dir=$MODEL_ROOT/store) is refused because its rmtree would
    destroy the shared cold HF home. Arch Minor 6 (themed review,
    round 3): the ancestor class carries its OWN kind now —
    kind='reserved_ancestor' (was 'reserved') — so the refusal sites
    can word the two directions honestly ('must not contain ...' vs
    'must not be under ...'). The config module constant is read at
    CALL time by reserved_model_paths(), so the monkeypatch is
    effective for the call."""
    monkeypatch.setattr(
        config, "HF_HOME_COLD",
        os.path.join(config.MODEL_ROOT, "store", "hf-cache"))
    v = check_local_dir(os.path.join(config.MODEL_ROOT, "store"))
    assert not v.ok and v.kind == "reserved_ancestor"


def test_check_local_dir_refuses_ancestor_of_reserved_infra_default_layout():
    """F1 (themed review, round 2), default layout: local_dir=
    $MODEL_ROOT/huggingface is LEGAL per containment + reserved
    (only $MODEL_ROOT/huggingface/.cache is reserved) but is the
    ANCESTOR of the default HF_HOME_COLD -> refused. Arch Minor 6
    (themed review, round 3): refused with kind='reserved_ancestor'
    (was 'reserved'). This also closes the zombie-record case: the
    entry value is refused now, so its derived artifact (permanently
    refused at job time by the C1 gate) can no longer be created
    through the API."""
    v = check_local_dir(os.path.join(config.MODEL_ROOT, "huggingface"))
    assert not v.ok and v.kind == "reserved_ancestor"


def test_check_local_dir_ordinary_dir_still_ok_with_ancestor_check():
    """F1 (themed review, round 2) control: an ordinary user dir
    under $MODEL_ROOT passes the new ancestor-of-reserved step too
    (the check only fires when a reserved path lies UNDER the
    value)."""
    d = os.path.join(config.MODEL_ROOT, "some-model")
    os.makedirs(d, exist_ok=True)
    v = check_local_dir(d, require_existing=True)
    assert v.ok is True and v.kind is None and v.path == d


# --------------------------------------------------- existence / empty

def test_require_existing_missing_dir():
    v = check_local_dir(os.path.join(config.MODEL_ROOT, "does-not-exist"),
                        require_existing=True)
    assert not v.ok and v.kind == "missing"


def test_require_existing_present_dir():
    d = os.path.join(config.MODEL_ROOT, "exists")
    os.makedirs(d, exist_ok=True)
    v = check_local_dir(d, require_existing=True)
    assert v.ok is True and v.kind is None


def test_require_nonempty_empty_dir():
    d = os.path.join(config.MODEL_ROOT, "empty-dir")
    os.makedirs(d, exist_ok=True)
    v = check_local_dir(d, require_nonempty=True)
    assert not v.ok and v.kind == "empty"


def test_require_nonempty_dir_with_one_file():
    d = os.path.join(config.MODEL_ROOT, "nonempty-dir")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)
    v = check_local_dir(d, require_nonempty=True)
    assert v.ok is True and v.kind is None


def test_existence_is_checked_before_emptiness():
    # The destination-dir import's exact combination (both flags): a
    # non-existent dir is "missing" (not "empty"), pinning the
    # existence-first order.
    v = check_local_dir(os.path.join(config.MODEL_ROOT, "absent"),
                        require_existing=True, require_nonempty=True)
    assert not v.ok and v.kind == "missing"


# -------------------------------------------- find_local_dir_overlap

def test_find_local_dir_overlap_skips_non_string_local_dir():
    """F4 (themed review), retargeted to the surviving scan in round
    5 (the equality-only find_local_dir_owner was deleted as dead
    code — zero call sites, superseded by this containment-aware
    scan): the isinstance guard — a NON-STRING local_dir value (an
    int in a hand-edited state.json; state.py's load-heal clears such
    values on LOAD, but this scan runs over whatever store/view the
    caller passes) is treated as UNSET rather than fed to
    os.path.realpath() (which would raise TypeError on non-str). The
    scan must also still find the STRING record's claim when a
    non-str record is present."""
    from types import SimpleNamespace

    d = os.path.join(config.MODEL_ROOT, "f4-dest")
    os.makedirs(d, exist_ok=True)
    view = {
        "org--bad": {"id": "org--bad", "local_dir": 12345},
        "org--good": {"id": "org--good", "local_dir": d},
    }
    st = SimpleNamespace(models=lambda strip_files=False: view)

    # The int-valued record is skipped (never fed to realpath); the
    # string record's claim is still found.
    assert find_local_dir_overlap(st, d) == "org--good"

    # ONLY a non-str claim -> no owner (and no TypeError).
    view2 = {"org--bad2": {"id": "org--bad2", "local_dir": 12345}}
    st2 = SimpleNamespace(models=lambda strip_files=False: view2)
    assert find_local_dir_overlap(st2, d) is None


def test_scans_skip_nul_string_values_both_sides(temp_store):
    """Security LOW-2 (themed review, round 4): NUL-string values
    raise ValueError in os.path.realpath — the scan family's
    documented poison-class convention is SKIP, NEVER CRASH, on
    BOTH sides: the candidate value (client/job-time input) and
    STORE-SIDE values (a hand-edited dict upserted past the
    load-heal — StateStore.upsert stores the dict verbatim, no heal
    at write time). Completes the F4 non-string convention (pinned
    in test_find_local_dir_overlap_skips_non_string_local_dir) for
    the NUL-string class across the scan family's two surviving scans
    (the equality-only find_local_dir_owner was deleted in round 5).

    Round-6 (Tests Major, themed review): the original assertions
    passed for the wrong reason — in this store the healthy record
    territory-matches FIRST (insertion order), so both scans return
    before ever visiting the NUL record and the STORE-SIDE skip
    lines of BOTH scans were never executed (demonstrated: the suite
    stayed green with find_artifact_overlap's store-side skip line
    deleted). The added cases below make the poisoned/odd record the
    ONLY store entry the scan must visit (the views are the scan's
    only store interface — the same SimpleNamespace idiom as the F4
    pin above), so every store-side arm now executes:
    (a) ONLY the NUL record, no healthy record — the scan must visit
        the NUL value to conclude; without find_local_dir_overlap's
        skip line the value reaches os.path.realpath (ValueError:
        embedded null character — the regression that would crash
        check_hot_artifact_destination's ARM Y / ARM W calls against
        a poisoned store); find_artifact_overlap's skip line is the
        first guard the scan applies to the value (its downstream
        hot_local_dir_for carries its own NUL guard, so the scan-
        level guard's regression surfaces through the sibling scan,
        not here); (b) the local_dir=None arm — a cache-mode record's
        unset claim (the `not ld` half of the guard);
    (c) the outside-root clean-string arm — a record whose local_dir
        is outside both roots (its territory derives to None for
        find_artifact_overlap; a no-overlap no-op for
        find_local_dir_overlap) -> None without raising."""
    from hf_ui.local_dir import find_artifact_overlap, find_local_dir_overlap

    st = temp_store
    d = os.path.join(config.MODEL_ROOT, "good")
    os.makedirs(d, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--good", source="huggingface", name="org/good",
        repo_id="org/good", status="done", local_dir=d))
    # Store-side NUL value (hand-edited state.json past the heal) --
    st.upsert({"id": "org--nulpersist",
               "local_dir": os.path.join(config.MODEL_ROOT, "a\x00b")})

    # Candidate-side NUL: no crash, no owner found (both scans).
    assert find_local_dir_overlap(st, "x\x00y") is None
    assert find_artifact_overlap(st, "x\x00y") is None

    # Store-side NUL record is SKIPPED; the good record's claim is
    # still found by both scans.
    assert find_local_dir_overlap(st, d) == "org--good"
    assert find_artifact_overlap(st, os.path.join(config.HOT_MODEL_ROOT,
                                                 "good")) == "org--good"

    # Round-6 (Tests Major): the store-side skip lines executed by
    # ONLY-NUL/odd-entry stores — the assertions above return on the
    # healthy record before visiting the NUL record (insertion
    # order), so they prove nothing about the skip lines themselves.
    from types import SimpleNamespace
    # (a) ONLY the NUL record (no healthy record): the scan must visit
    #     the NUL value to conclude. find_local_dir_overlap pre-guard
    #     would feed it to os.path.realpath (ValueError: embedded null
    #     character); find_artifact_overlap's skip line is the first
    #     guard the scan applies. Both must return None without
    #     raising.
    nul_view = {"org--nulpersist": {"id": "org--nulpersist",
                                   "local_dir": os.path.join(
                                       config.MODEL_ROOT, "a\x00b")}}
    nul_st = SimpleNamespace(models=lambda strip_files=False: nul_view)
    assert find_local_dir_overlap(
        nul_st, os.path.join(config.MODEL_ROOT, "probe")) is None
    assert find_artifact_overlap(
        nul_st, os.path.join(config.HOT_MODEL_ROOT, "probe")) is None
    # (b) The local_dir=None arm: a cache-mode record (unset claim —
    #     the `not ld` half of the guard) -> None without touching it.
    cache_view = {"org--cacheonly": {"id": "org--cacheonly",
                                    "local_dir": None}}
    cache_st = SimpleNamespace(models=lambda strip_files=False: cache_view)
    assert find_local_dir_overlap(
        cache_st, os.path.join(config.MODEL_ROOT, "probe")) is None
    assert find_artifact_overlap(
        cache_st, os.path.join(config.HOT_MODEL_ROOT, "probe")) is None
    # (c) The outside-root clean-string arm: a clean value OUTSIDE both
    #     roots (territory derives to None for find_artifact_overlap;
    #     no-overlap no-op for find_local_dir_overlap) -> None without
    #     raising.
    outside_view = {"org--outside": {"id": "org--outside",
                                     "local_dir": "/var/outside-root"}}
    outside_st = SimpleNamespace(
        models=lambda strip_files=False: outside_view)
    assert find_local_dir_overlap(
        outside_st, os.path.join(config.MODEL_ROOT, "probe")) is None
    assert find_artifact_overlap(
        outside_st, os.path.join(config.HOT_MODEL_ROOT, "probe")) is None
