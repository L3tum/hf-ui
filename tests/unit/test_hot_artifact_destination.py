"""C1 (themed review): the destination-side gate for the make-hot
ARTIFACT derived from a record's persisted local_dir
(local_dir.check_hot_artifact_destination — moved from workflows.py
in themed review round 4), pinned directly.

The gate runs at EVERY mutation entry point (job_make_hot /
job_download's R6-B1 hot-resync sub-step / job_delete / the synchronous
unhot route) before the source call that would merge into (make_hot)
or rmtree (unhot/delete) the derived destination
$HOT_MODEL_ROOT/<local_dir's path relative to $MODEL_ROOT>. Refusal
classes pinned here:
  (a) reserved — the artifact IS/INSIDE a reserved path, or rmtree of
      the artifact would DESTROY a reserved path (find_reserved_infra_in;
      default-layout example: local_dir=$MODEL_ROOT/huggingface's
      artifact $HOT_MODEL_ROOT/huggingface is the PARENT of the
      default HF_HOME_HOT — the VALUE itself is refused at ENTRY by
      the round-2 F1 reserved-ancestor arm now, so the example
      illustrates the artifact-side refusal class for pre-existing /
      hand-edited records only);
  (b) ARM Y (themed review round 3, Security M-1): ANOTHER record's
      local_dir OVERLAPS the artifact in EITHER containment direction
      (equals / under / containing — find_local_dir_overlap, excluding
      the record's own id): make_hot would merge/overwrite that record's
      user files, unhot/delete would rmtree them (the round-2
      equality-only scan missed the two containment directions);
  (c) ARM Z (themed review round 3, Bugs MEDIUM trigger 1): this
      record's local_dir overlaps ANOTHER record's derived artifact
      (find_artifact_overlap's reverse-direction scan) — the
      "newcomer claims the incumbent's artifact" configuration, where
      this record's own unhot/delete would rmtree the other record's
      hot copy.
The e2e pin of the cross-record scenario end-to-end lives in
tests/e2e/test_e2e_offline.py (through the real routes + job
wrappers); the source-level config-only BACKSTOPS (no store access)
live in tests/unit/test_hf_source.py.
"""
import os

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.local_dir import check_hot_artifact_destination, find_reserved_infra_in


def _record(mid: str, repo_id: str, local_dir: str):
    return state_mod.new_record(
        id=mid, source="huggingface", name=repo_id, repo_id=repo_id,
        status="done", local_dir=local_dir, remote_sha="b" * 40)


def test_cross_record_artifact_collision_refuses_both_records(temp_store):
    """C1 (themed review) + ARM Y / ARM Z (themed review round 3):
    record B's local_dir is $HOT_MODEL_ROOT/foo (the approved
    'already hot' class — its own dir IS its hot copy), record A's
    local_dir is $MODEL_ROOT/foo. A's derived artifact is
    $HOT_MODEL_ROOT/foo — EXACTLY B's local_dir, so A is refused by
    ARM Y (the containment-aware cross-record scan): make-hot of A
    would merge/overwrite B's user files (copytree dirs_exist_ok=True);
    unhot/delete of A would rmtree B's files. Round 3 added the
    reverse arm: B's local_dir IS A's derived artifact (the "newcomer
    claims the incumbent's artifact" shape), so B is refused by ARM Z
    too — B passing its own gate and later rmtree'ing A's artifact on
    delete would destroy A's hot copy while A still claims hot=True.
    BOTH records are now refused, each naming the other's id."""
    b_ld = os.path.join(config.HOT_MODEL_ROOT, "foo")
    a_ld = os.path.join(config.MODEL_ROOT, "foo")
    os.makedirs(a_ld, exist_ok=True)
    os.makedirs(b_ld, exist_ok=True)

    rec_a = _record("org--a", "org/a", a_ld)
    rec_b = _record("org--b", "org/b", b_ld)
    temp_store.upsert(rec_a)
    temp_store.upsert(rec_b)

    reason_a = check_hot_artifact_destination(temp_store, rec_a)
    assert reason_a is not None, \
        "A's artifact is B's claimed local_dir — the gate must refuse"
    assert "overlaps the local_dir of record" in reason_a, \
        f"ARM Y's stable substring must be rendered: {reason_a!r}"
    assert "org--b" in reason_a, \
        f"the refusal must name the owner record's id: {reason_a!r}"

    reason_b = check_hot_artifact_destination(temp_store, rec_b)
    assert reason_b is not None, \
        "B's local_dir is A's derived artifact — ARM Z must refuse"
    assert "overlaps the hot copy of record" in reason_b, \
        f"ARM Z's stable substring must be rendered: {reason_b!r}"
    assert "org--a" in reason_b, \
        f"the refusal must name A's record id: {reason_b!r}"


def test_artifact_under_other_local_dir_refused(temp_store):
    """ARM Y (themed review round 3, Security M-1), containment
    direction 1: record B claims local_dir=$HOT_MODEL_ROOT/foo and
    record A's local_dir is $MODEL_ROOT/foo/sub, so A's derived
    artifact is $HOT_MODEL_ROOT/foo/sub — NESTED INSIDE B's claimed
    dir. make-hot would merge A's files into B's dir (copytree
    dirs_exist_ok=True). The round-2 equality-only scan missed this
    (artifact != B's local_dir); the containment-aware scan must
    refuse, naming B."""
    b_ld = os.path.join(config.HOT_MODEL_ROOT, "foo")
    a_ld = os.path.join(config.MODEL_ROOT, "foo", "sub")
    os.makedirs(a_ld, exist_ok=True)
    os.makedirs(b_ld, exist_ok=True)

    rec_a = _record("org--anest", "org/anest", a_ld)
    rec_b = _record("org--bnest", "org/bnest", b_ld)
    temp_store.upsert(rec_a)
    temp_store.upsert(rec_b)

    reason = check_hot_artifact_destination(temp_store, rec_a)
    assert reason is not None, \
        "an artifact UNDER another record's local_dir must be refused"
    assert "overlaps the local_dir of record" in reason, \
        f"ARM Y's stable substring must be rendered: {reason!r}"
    assert "org--bnest" in reason, \
        f"the refusal must name B's record id: {reason!r}"


def test_artifact_containing_other_local_dir_refused(temp_store):
    """ARM Y (themed review round 3, Security M-1), containment
    direction 2: record A's local_dir is $MODEL_ROOT/foo (derived
    artifact $HOT_MODEL_ROOT/foo) and record B claims
    local_dir=$HOT_MODEL_ROOT/foo/sub — B's dir NESTED INSIDE A's
    artifact. A's unhot/delete rmtree would destroy B's user files
    while B still claims them. The round-2 equality-only scan missed
    this too; the containment-aware scan must refuse, naming B."""
    a_ld = os.path.join(config.MODEL_ROOT, "foo")
    b_ld = os.path.join(config.HOT_MODEL_ROOT, "foo", "sub")
    os.makedirs(a_ld, exist_ok=True)
    os.makedirs(b_ld, exist_ok=True)

    rec_a = _record("org--acont", "org/acont", a_ld)
    rec_b = _record("org--bcont", "org/bcont", b_ld)
    temp_store.upsert(rec_a)
    temp_store.upsert(rec_b)

    reason = check_hot_artifact_destination(temp_store, rec_a)
    assert reason is not None, \
        "an artifact CONTAINING another record's local_dir must be refused"
    assert "overlaps the local_dir of record" in reason, \
        f"ARM Y's stable substring must be rendered: {reason!r}"
    assert "org--bcont" in reason, \
        f"the refusal must name B's record id: {reason!r}"


def test_local_dir_equal_to_other_record_artifact_refused(temp_store):
    """ARM Z (themed review round 3, Bugs MEDIUM trigger 1): record
    S's local_dir is $MODEL_ROOT/x (S's derived make-hot artifact is
    $HOT_MODEL_ROOT/x) and record R claims local_dir=$HOT_MODEL_ROOT/x
    — R's own dir IS S's artifact territory (the "newcomer claims the
    incumbent's artifact" configuration). Without the reverse arm, R
    would pass its own gate (the scans exclude its own id) and
    rmtree S's artifact on delete while S still claims hot=True. ARM
    Z must refuse R, naming S."""
    s_ld = os.path.join(config.MODEL_ROOT, "x")
    r_ld = os.path.join(config.HOT_MODEL_ROOT, "x")
    os.makedirs(s_ld, exist_ok=True)
    os.makedirs(r_ld, exist_ok=True)

    rec_s = _record("org--s", "org/s", s_ld)
    rec_r = _record("org--r", "org/r", r_ld)
    temp_store.upsert(rec_s)
    temp_store.upsert(rec_r)

    reason = check_hot_artifact_destination(temp_store, rec_r)
    assert reason is not None, \
        "a local_dir that equals another record's artifact must be refused"
    assert "overlaps the hot copy of record" in reason, \
        f"ARM Z's stable substring must be rendered: {reason!r}"
    assert "org--s" in reason, \
        f"the refusal must name S's record id: {reason!r}"


def test_local_dir_under_hot_root_nobody_artifact_passes(temp_store):
    """Round-3 positive control: a record whose local_dir is under
    $HOT_MODEL_ROOT and is NOBODY's derived artifact (the approved
    already-hot class) is not self-refused — ARM Y and ARM Z both
    exclude the record's own id from their scans, so with no other
    record present the gate returns None and make-hot may serve the
    dir in place."""
    ld = os.path.join(config.HOT_MODEL_ROOT, "bar")
    os.makedirs(ld, exist_ok=True)

    rec = _record("org--bar", "org/bar", ld)
    temp_store.upsert(rec)

    assert check_hot_artifact_destination(temp_store, rec) is None


def test_reserved_ancestor_artifact_refused(temp_store):
    """C1 (themed review), refusal class (a-contains): local_dir=
    $MODEL_ROOT/huggingface PASSES the entry policy (containment OK,
    not reserved — only $MODEL_ROOT/huggingface/.cache is reserved),
    but its derived artifact $HOT_MODEL_ROOT/huggingface CONTAINS the
    default HF_HOME_HOT ($HOT_MODEL_ROOT/huggingface/.cache). Merging
    into it / rmtree'ing it would destroy hf-ui's own hot-side
    infrastructure — the gate must name the reserved path."""
    a_ld = os.path.join(config.MODEL_ROOT, "huggingface")
    os.makedirs(a_ld, exist_ok=True)

    rec_a = _record("org--a2", "org/a2", a_ld)
    temp_store.upsert(rec_a)

    reason = check_hot_artifact_destination(temp_store, rec_a)
    assert reason is not None, \
        "an artifact containing a reserved path must be refused"
    assert config.HF_HOME_HOT in reason, \
        f"the refusal must name the reserved path: {reason!r}"


def test_cache_mode_record_has_no_artifact(temp_store):
    """C1 (themed review): a record WITHOUT local_dir (cache mode) has
    no derived artifact -> the gate returns None (nothing to protect).
    The cache-mode path's protections live elsewhere (the HF cache
    layout is app-managed, not user-derived)."""
    rec = state_mod.new_record(
        id="org--c", source="huggingface", name="org/c",
        repo_id="org/c", status="done", remote_sha="c" * 40)
    temp_store.upsert(rec)

    assert check_hot_artifact_destination(temp_store, rec) is None


def test_poisoned_outside_root_local_dir_returns_none(temp_store):
    """C1 (themed review): a poisoned local_dir OUTSIDE both managed
    roots derives NO artifact (hot_local_dir_for returns None) -> the
    gate returns None: that class of value is refused by the
    SOURCE-LEVEL policy gates (check_persisted_local_dir at
    seed/remove sites) with a containment refusal — the two layers
    partition the failure space deliberately (this gate answers
    'is the derived destination safe?', the policy gates answer 'is
    the stored value safe?')."""
    rec = _record("org--p", "org/p", "/etc/passwd")
    temp_store.upsert(rec)

    assert check_hot_artifact_destination(temp_store, rec) is None


def test_find_reserved_infra_in_equal_ancestor_disjoint():
    """C1 (themed review): find_reserved_infra_in answers 'would
    rmtree(artifact) destroy a reserved path?': artifact == a reserved
    path -> that path; artifact is an ANCESTOR of a reserved path
    (default layout: $HOT_MODEL_ROOT/huggingface contains HF_HOME_HOT)
    -> that path; a disjoint artifact -> None."""
    # Equal: the artifact IS a reserved path.
    assert find_reserved_infra_in(config.HF_HOME_HOT) == config.HF_HOME_HOT

    # Ancestor: the default HF_HOME_HOT is
    # $HOT_MODEL_ROOT/huggingface/.cache, so its parent
    # $HOT_MODEL_ROOT/huggingface contains it.
    parent = os.path.dirname(config.HF_HOME_HOT)
    assert find_reserved_infra_in(parent) == config.HF_HOME_HOT

    # Disjoint: an ordinary user dir under MODEL_ROOT.
    ordinary = os.path.join(config.MODEL_ROOT, "some-model")
    assert find_reserved_infra_in(ordinary) is None


def test_reserved_inside_artifact_refused(temp_store):
    """C1 (themed review), refusal class (a) — the INSIDE arm,
    round 2 (Tests-#2 / Linting-m-3 / Ponytail-N4.1): a record whose
    local_dir is itself INSIDE a reserved path (local_dir=
    $MODEL_ROOT/huggingface/.cache/sub — inside the DEFAULT
    HF_HOME_COLD) derives an artifact that is likewise inside a
    reserved path ($HOT_MODEL_ROOT/huggingface/.cache/sub — inside
    the DEFAULT HF_HOME_HOT). The entry policy would refuse the
    local_dir value itself, so this arm is reachable in the default
    layout only via a HAND-EDITED state.json that bypassed entry —
    but the gate is pure config+store and does NOT run the source
    policy gate, so ANY local_dir value can exercise it. The
    sibling reserved-PARENT arms are pinned 3x in test_hf_source.py;
    the inside arm was never pinned."""
    a_ld = os.path.join(config.MODEL_ROOT, "huggingface", ".cache",
                        "sub")
    os.makedirs(a_ld, exist_ok=True)

    rec_a = _record("org--a-inside", "org/a-inside", a_ld)
    temp_store.upsert(rec_a)

    artifact = os.path.join(config.HOT_MODEL_ROOT, "huggingface",
                            ".cache", "sub")
    reason = check_hot_artifact_destination(temp_store, rec_a)
    assert reason is not None, \
        "an artifact INSIDE a reserved path must be refused"
    assert "inside a reserved" in reason, \
        f"the arm's exact wording must be rendered: {reason!r}"
    assert artifact in reason, \
        f"the refusal must name the artifact: {reason!r}"


def test_non_string_local_dir_returns_none(temp_store):
    """Security-LOW-1 (themed review, round 2): a NON-STRING local_dir
    (an int in a hand-edited state.json that bypassed state.py's
    load-heal) has no derivable artifact — the gate treats it as
    UNSET and returns None instead of feeding the value to the path
    derivation (which would TypeError on a non-str)."""
    rec = state_mod.new_record(
        id="org--nons", source="huggingface", name="org/nons",
        repo_id="org/nons", status="done", local_dir=12345)
    temp_store.upsert(rec)

    assert check_hot_artifact_destination(temp_store, rec) is None


# ------------------------------------------------- ARM W (F-1, round 4)

def test_arm_w_nested_local_dirs_refused_both_directions(temp_store):
    """F-1 (themed review, round 4): ARM W — the SOURCE-side mirror of
    ARM Y: two records whose local_dirs NEST in the same root
    ($MODEL_ROOT/a vs $MODEL_ROOT/a/b) are mutually destructive at
    mutation time — deleting either record rmtree's the other's
    user files. The round-4 containment-aware ENTRY scan stops NEW
    configurations at creation; ARM W catches hand-edited state.json
    and pre-existing nested pairs at every mutation entry point.
    Both directions are refused, each naming the OTHER record's id.
    (The gate moved from hf_ui.workflows to hf_ui.local_dir in round
    4 — the module-level import targets its true home.)"""
    outer = os.path.join(config.MODEL_ROOT, "a")
    inner = os.path.join(outer, "b")
    os.makedirs(inner, exist_ok=True)

    rec_outer = _record("org--wouter", "org/wouter", outer)
    rec_inner = _record("org--winner", "org/winner", inner)
    temp_store.upsert(rec_outer)
    temp_store.upsert(rec_inner)

    reason_outer = check_hot_artifact_destination(temp_store, rec_outer)
    assert reason_outer is not None
    assert "overlaps the local_dir of record" in reason_outer
    assert "org--winner" in reason_outer, \
        f"the outer record's refusal must name the inner record: " \
        f"{reason_outer!r}"

    reason_inner = check_hot_artifact_destination(temp_store, rec_inner)
    assert reason_inner is not None
    assert "overlaps the local_dir of record" in reason_inner
    assert "org--wouter" in reason_inner, \
        f"the inner record's refusal must name the outer record: " \
        f"{reason_inner!r}"

    # L2 (themed review, round 5): the refusal now names the
    # recovery step — pre-round-5 the overlap pair froze against
    # every mutation op with no hint of the unlock.
    l2_clause = "; to resolve, reassign or clear that record's local_dir"
    assert l2_clause in reason_outer, \
        f"ARM W's L2 recovery-step clause must be rendered: " \
        f"{reason_outer!r}"
    assert l2_clause in reason_inner, \
        f"ARM W's L2 recovery-step clause must be rendered: " \
        f"{reason_inner!r}"


def test_arm_w_sibling_local_dirs_gate_silent(temp_store):
    """F-1 (themed review, round 4) control: SIBLING local_dirs
    ($MODEL_ROOT/a vs $MODEL_ROOT/b) overlap in NEITHER containment
    direction — ARM W is silent and, with no other arm firing, the
    gate returns None."""
    d_a = os.path.join(config.MODEL_ROOT, "sib-a")
    d_b = os.path.join(config.MODEL_ROOT, "sib-b")
    os.makedirs(d_a, exist_ok=True)
    os.makedirs(d_b, exist_ok=True)

    rec_a = _record("org--siba", "org/siba", d_a)
    rec_b = _record("org--sibb", "org/sibb", d_b)
    temp_store.upsert(rec_a)
    temp_store.upsert(rec_b)

    assert check_hot_artifact_destination(temp_store, rec_a) is None
    assert check_hot_artifact_destination(temp_store, rec_b) is None


# ------------------------------------------------ ARM Z both directions

def test_arm_z_local_dir_under_other_artifact_refused(temp_store):
    """ARM Z (themed review round 3, Bugs MEDIUM trigger 1),
    under-direction: this record's local_dir lying UNDER another
    record's DERIVED hot artifact — deleting THIS record would
    rmtree the incumbent's artifact dir while the incumbent still
    claims hot=True. Refused, naming the incumbent's id.
    (incumbent local_dir=$MODEL_ROOT/parent -> artifact =
    $HOT_MODEL_ROOT/parent; newcomer local_dir =
    $HOT_MODEL_ROOT/parent/nested.)
    F2 (themed review, round 7) — the recovery step is now
    reassign/clear, since unhot can never remove another
    record's territory from the scan (territory derivation is
    flag-independent)."""
    parent = os.path.join(config.MODEL_ROOT, "parent")
    os.makedirs(parent, exist_ok=True)

    inc = _record("org--inc", "org/inc", parent)
    inc["hot"] = True
    temp_store.upsert(inc)

    # Newcomer's local_dir is UNDER the incumbent's artifact -------
    artifact_sub = os.path.join(config.HOT_MODEL_ROOT, "parent", "nested")
    os.makedirs(artifact_sub, exist_ok=True)
    newbie = _record("org--new", "org/new", artifact_sub)
    temp_store.upsert(newbie)

    reason = check_hot_artifact_destination(temp_store, newbie)
    assert reason is not None, \
        "ARM Z must refuse the newcomer (its delete would rmtree " \
        "the incumbent's artifact)"
    assert "overlaps the hot copy of record" in reason
    assert "org--inc" in reason, \
        f"the refusal must name the incumbent's id: {reason!r}"

    # L2 (themed review, round 5): the refusal now names the
    # recovery step — pre-round-5 the overlap pair froze against
    # every mutation op with no hint of the unlock.
    assert "; to resolve, reassign or clear that record's " \
        "local_dir" in reason, \
        f"ARM Z's L2 recovery-step clause must be rendered: {reason!r}"


def test_arm_z_local_dir_containing_other_artifact_refused(temp_store):
    """ARM Z (themed review round 3, Bugs MEDIUM trigger 1),
    containing direction: this record's local_dir CONTAINING another
    record's DERIVED hot artifact — this record's delete would
    rmtree the incumbent's artifact while it still claims hot=True.
    Refused, naming the incumbent's id. (incumbent local_dir =
    $MODEL_ROOT/wrap-src/x -> artifact =
    $HOT_MODEL_ROOT/wrap-src/x; newcomer local_dir =
    $HOT_MODEL_ROOT/wrap-src.)
    F2 (themed review, round 7) — the recovery step is now
    reassign/clear, since unhot can never remove another
    record's territory from the scan (territory derivation is
    flag-independent)."""
    inc_dir = os.path.join(config.MODEL_ROOT, "wrap-src")
    os.makedirs(os.path.join(inc_dir, "x"), exist_ok=True)

    inc = _record("org--inc2", "org/inc2", os.path.join(inc_dir, "x"))
    inc["hot"] = True
    temp_store.upsert(inc)

    contender = os.path.join(config.HOT_MODEL_ROOT, "wrap-src")
    os.makedirs(contender, exist_ok=True)
    newbie = _record("org--new2", "org/new2", contender)
    temp_store.upsert(newbie)

    reason = check_hot_artifact_destination(temp_store, newbie)
    assert reason is not None, \
        "ARM Z must refuse the record whose dir contains the " \
        "incumbent's artifact (its delete would rmtree it)"
    assert "overlaps the hot copy of record" in reason
    assert "org--inc2" in reason, \
        f"the refusal must name the incumbent's id: {reason!r}"

    # L2 (themed review, round 5): the refusal now names the
    # recovery step — pre-round-5 the overlap pair froze against
    # every mutation op with no hint of the unlock.
    assert "; to resolve, reassign or clear that record's " \
        "local_dir" in reason, \
        f"ARM Z's L2 recovery-step clause must be rendered: {reason!r}"
