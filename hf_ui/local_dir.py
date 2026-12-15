"""The local_dir validation policy — ONE policy owner (H1).

H1 (themed project-wide review): the security-critical local_dir
validation was hand-assembled at SIX sites (add_model.add_one,
server.set_local_dir, discovery._import_hf_local_dir, and the three
job-time re-checks in sources/huggingface.py — start_download /
_seed_hot_local_dir / start_delete), and had drifted in scope
(existence checks present at some sites only; the single-owner scan
duplicated with different wording). The six sites are now thin
renderers of this module: the CHECKS are one function (check_local_dir
+ the cross-record owner scans), and the refusal TEXT stays at the sites
because entry points speak HTTP-user language (400/409 refusals) and
job-time sites speak operational language (RuntimeError before
touching the filesystem) — the verdict carries the KIND of refusal,
each site renders its own wording for it.

THREE policies, one module — because the two input classes have two
different contracts (pre-H1, each was hand-assembled at its sites):

check_local_dir — ENTRY-POINT policy (client-supplied values):
  normalize (strip; "" and whitespace-only = omitted)
  -> invalid-path refusal (a NUL byte in the value -> kind="invalid";
     Security LOW-1, round 4: every downstream realpath would raise
     ValueError -> an unauthenticated HTTP 500)
  -> anchor relative input under $MODEL_ROOT (the documented client
     contract: a bare "gguf/my-model" means "under the models root")
  -> strict containment (sources.base.is_safe_model_path: STRICTLY
     inside $MODEL_ROOT or $HOT_MODEL_ROOT — never a managed root
     itself, so start_delete() can never rmtree the root)
  -> reserved-path refusal (config.is_reserved_model_path: hf-ui's
     own state/civitai/cache sub-paths are not model dirs — L-NEW-2)
  -> ancestor-of-reserved rejection (find_reserved_infra_in: a
     local_dir whose rmtree would DESTROY reserved infrastructure —
     F1, themed review round 2; kind="reserved_ancestor", distinct
     from "reserved" so sites can word the two directions honestly —
     Arch Minor 6, round 3)
  -> optional existence (os.path.isdir)
  -> optional non-empty (scandir, OSError treated as empty).

check_hot_artifact_destination — the mutation-time artifact-
destination gate (Arch F-2, themed review round 4 — moved here from
workflows.py, its policy home: every dependency is local to this
module or config): the make-hot ARTIFACT is derived from the
record's persisted local_dir, so no route-time check has ever seen
the derived path — the gate (arms X/X'/Y/Z/W) runs at every mutation
entry point (job_make_hot / job_download's R6-B1 hot-resync sub-step
/ job_delete / the synchronous unhot route / the set-local-dir
clear-while-hot branch — A1, round 6) immediately before the
source call that would merge into (make_hot) or rmtree (unhot /
delete) that destination.

check_persisted_local_dir — JOB-TIME policy (values persisted in
  state.json): NO normalization — the value is checked AS STORED,
  byte-identically to the pre-H1 per-site checks (the predicates'
  realpaths resolve CWD-relative; a whitespace-only stored value is
  checked and refused, not read as "omitted"). Entry points persist
  check_local_dir().path (always absolute), so this function sees
  either an absolute path (same verdict check_local_dir would give)
  or a poisoned/hand-edited value, refused exactly as the old code
  refused it. Optional existence (the _seed_hot site's os.path.isdir
  gate).

Leaf module on purpose: stdlib + .config + .sources.base only. The
sources.base import is DEFERRED to call time (see check_local_dir):
hf_ui/sources/__init__.py eagerly imports .huggingface (registry
instantiation) and huggingface.py imports THIS module for its job-time
re-checks, so a module-level import from either side is a cycle.
"""
import logging
import os
import shutil
from dataclasses import dataclass

from . import config

log = logging.getLogger("hf_ui.local_dir")


@dataclass(frozen=True, slots=True)
class LocalDirVerdict:
    """Result of the local_dir policy check.

    path: the path as checked — normalized (relative input resolved
          against $MODEL_ROOT) for check_local_dir; raw as-stored for
          check_persisted_local_dir; None when the input was empty/None
          (or whitespace-only, for check_local_dir).
    ok:   True when path passes containment + reserved-path (plus any
          requested existence/non-empty) checks.
    kind: None when ok; otherwise "invalid" | "containment" |
          "reserved" | "reserved_ancestor" | "missing" | "empty" —
          WHICH policy step refused (sites render their own message
          wording per kind). "invalid" = a NUL byte in the value
          (Security LOW-1, round 4: unusable by every downstream
          predicate; the kind exists so the sites word it as "not a
          valid path", not "must resolve under ...").
    """
    path: str | None
    ok: bool
    kind: str | None


def check_local_dir(raw: str | None, *, require_existing: bool = False,
                    require_nonempty: bool = False) -> LocalDirVerdict:
    """THE entry-point local_dir policy in one place (H1, themed
    project-wide review): normalize (strip; relative -> under
    $MODEL_ROOT) -> invalid-path refusal (a NUL byte in the value ->
    kind="invalid"; Security LOW-1, themed review round 4) ->
    strict containment (sources.base.is_safe_model_path)
    -> reserved-path refusal (config.is_reserved_model_path) ->
    ancestor-of-reserved refusal (find_reserved_infra_in: the value's
    own rmtree would destroy reserved infrastructure — F1, themed
    review round 2; now yields kind="reserved_ancestor") ->
    optional existence (os.path.isdir) -> optional non-empty
    (scandir, OSError treated as empty).

    This is the CLIENT-VALUE contract: an omitted/blank local_dir means
    "no destination dir" (cache-mode), and a relative destination is
    read as "under the models root". JOB-TIME sites (re-validating a
    value persisted in state.json) use check_persisted_local_dir
    instead — see its docstring for why the two contracts differ.

    Sites keep their own message wording: entry points render this as
    HTTP refusals (the add route / set-local-dir route / destination-dir
    import); each site renders its own wording per kind."""
    # Deferred import (import cycle): a module-level
    # `from .sources.base import is_safe_model_path` would trigger
    # hf_ui/sources/__init__.py, which eagerly imports .huggingface —
    # and huggingface.py imports THIS module for its job-time
    # re-checks. At call time every module is fully loaded, so the
    # lazy bind is just a sys.modules lookup.
    from .sources.base import is_safe_model_path
    path = (raw or "").strip() or None
    if path is None:
        # No path = nothing to validate (the add-route idiom: an
        # omitted/blank local_dir means cache-mode, not a refusal).
        return LocalDirVerdict(None, True, None)
    # Security LOW-1 (themed review, round 4): a NUL byte makes the
    # value unusable by every downstream predicate (realpath raises
    # ValueError -> an unauthenticated HTTP 500 instead of the clean
    # 400 this policy layer is designed for). Distinct kind so the
    # sites word it honestly ("not a valid path", not "must resolve
    # under ...").
    if "\x00" in path:
        return LocalDirVerdict(path, False, "invalid")
    # A RELATIVE local_dir is resolved against $MODEL_ROOT instead of
    # erroring out (UI request): the process CWD is an arbitrary
    # container path, so a bare "gguf/my-model" would otherwise be
    # refused by the containment check (realpath(CWD-relative) is under
    # neither root). The natural reading of a relative destination is
    # "under the models root" — normalize here, in the policy function
    # itself, so the record stores an absolute path and every downstream
    # consumer (snapshot_download local_dir=, start_delete's rmtree
    # guard) sees the same resolved location.
    if not os.path.isabs(path):
        path = os.path.join(config.MODEL_ROOT, path)
    if not is_safe_model_path(path):
        return LocalDirVerdict(path, False, "containment")
    if config.is_reserved_model_path(path):
        # L-NEW-2: reserved infrastructure sub-paths are not model
        # dirs — a malicious repo's file names could otherwise scatter
        # files into the state dir / civitai root / HF caches.
        return LocalDirVerdict(path, False, "reserved")
    # F1 (themed review, round 2): the reserved check above answers
    # "is local_dir INSIDE a reserved path?" — but delete's
    # rmtree(local_dir) destroys everything UNDER it too, so an
    # ANCESTOR of reserved infrastructure (documented custom
    # HF_HOME_COLD=$MODEL_ROOT/store/hf-cache + local_dir=
    # $MODEL_ROOT/store) passed every entry check and still rmtrees
    # the shared cold HF home. The same inverse predicate the artifact
    # side uses (find_reserved_infra_in) applied to the entry value.
    # Arch Minor 6 (themed review, round 3): the sites must honestly
    # distinguish "IS under reserved infrastructure"
    # (kind="reserved") from "CONTAINS reserved infrastructure"
    # (kind="reserved_ancestor") — pre-round-3 both rendered the
    # misleading "must not be under ..." message.
    if find_reserved_infra_in(path) is not None:
        return LocalDirVerdict(path, False, "reserved_ancestor")
    if require_existing and not os.path.isdir(path):
        return LocalDirVerdict(path, False, "missing")
    if require_nonempty:
        # The empty-check idiom the import branch always used: an
        # unlistable dir is treated as EMPTY (refused, not crashed).
        try:
            with os.scandir(path) as it:
                empty = next(it, None) is None
        except OSError:
            empty = True
        if empty:
            return LocalDirVerdict(path, False, "empty")
    return LocalDirVerdict(path, True, None)


def check_persisted_local_dir(raw: str | None, *,
                              require_existing: bool = False,
                              require_rm_safe: bool = False
                              ) -> LocalDirVerdict:
    """THE job-time local_dir policy: re-validate a value PERSISTED in
    state.json BEFORE the job touches the filesystem (start_download /
    _seed_hot_local_dir / start_delete — the L-3/H1 re-validation that
    exists because a poisoned/hand-edited state.json can carry a
    poisoned local_dir).

    Byte-identical to the pre-H1 per-site semantics, on purpose: NO
    normalization. The old code checked `record.get("local_dir")`
    AS-IS — the predicates' realpaths resolve CWD-relative, the truthy
    guard was the site's own `if local_dir:`, and a whitespace-only
    stored value was CHECKED (and refused by containment), not read as
    "omitted" the way check_local_dir reads a blank client value.
    Entry points persist check_local_dir().path (always absolute), so a
    job-time value that is not a valid absolute path inside a managed
    root is, by construction, a poisoned input — and this refuses it
    exactly as the old code did.

    A NUL byte in the stored value is kind="invalid" (Security LOW-1,
    themed review round 4 — a persisted NUL value is the hand-edited-
    state.json class this function exists for, and it is unusable by
    every downstream predicate: realpath would raise ValueError at the
    site instead of the clean refusal this policy layer is designed
    for). H3 (themed review, round 5) — the function's TRUE contract
    for the poison class: a NUL-byte string OR a truthy NON-STR value
    (an int from a hand-edited state.json upserted past the
    load-heal) -> kind="invalid" refusal; falsy non-str (None/0)
    stays 'ok' in the guard above. Feeding a truthy non-str to
    realpath() would raise TypeError — the poison class is refused,
    never crashed on.

    `require_existing` = the _seed_hot site's os.path.isdir gate (the
    copy source must exist). `require_rm_safe` = 'safe to rmtree the
    value itself' (the F1 inverse predicate, round 2; Arch F-3,
    themed review round 4): today's composition — sites that rmtree
    the value itself must additionally compose find_reserved_infra_in(
    value) — becomes ONE FLAG for rmtree sites: when set, a value that
    CONTAINS reserved infrastructure refuses with kind=
    "reserved_ancestor" instead of ok (the kind is exactly this
    condition — the value CONTAINS reserved infrastructure). Only
    start_delete() is the rmtree site (it also runs the artifact-side
    check before the source rmtree — Security-LOW-1, round 3). Sites
    render their own RuntimeError wording per kind, exactly as the
    pre-H1 sites did.

    (Linting m1, themed review: the make-hot rework added a FOURTH
    job-time consumer — _remove_hot_local_dir_artifact, the unhot +
    delete artifact step — which re-runs this same gate on the
    persisted local_dir before touching the derived artifact.)"""
    # Deferred import (import cycle): see check_local_dir's note —
    # hf_ui/sources/__init__.py eagerly imports .huggingface, which
    # imports THIS module.
    from .sources.base import is_safe_model_path
    if not raw:
        # The old sites' `if local_dir:` guard: None or "" = no value
        # = nothing to validate (the sites' own guard already skips
        # these; this keeps the function total).
        return LocalDirVerdict(None, True, None)
    # Security LOW-1 (themed review, round 4): a persisted NUL value
    # is the hand-edited-state.json class this function exists for —
    # and it is unusable by every downstream predicate (realpath
    # would raise ValueError at the site instead of the clean refusal
    # this policy layer is designed for). Distinct kind so the job-
    # time sites word it honestly ("not a usable path").
    # H3 (themed review, round 5): truthy NON-STR values (a hand-
    # edited state.json that bypassed the load-heal) refuse as
    # kind="invalid" instead of feeding realpath() -> TypeError —
    # the family's poison-class convention (refuse, never crash).
    # Falsy non-str (None/0) stays 'ok' in the guard above.
    if not isinstance(raw, str) or "\x00" in raw:
        return LocalDirVerdict(raw, False, "invalid")
    if not is_safe_model_path(raw):
        # Checked AS-IS (CWD-resolved by the predicate's realpath) —
        # a relative or traversal value in a persisted record resolves
        # wherever the process CWD says it does, and fails containment
        # unless that happens to land inside a managed root.
        return LocalDirVerdict(raw, False, "containment")
    if config.is_reserved_model_path(raw):
        return LocalDirVerdict(raw, False, "reserved")
    # Arch F-3 (themed review, round 4): 'safe to rmtree the value
    # itself' as ONE FLAG (was: sites composing find_reserved_infra_in
    # by hand — today only start_delete): the inverse predicate —
    # rmtree(value) would DESTROY reserved infrastructure — refuses
    # with kind="reserved_ancestor" (the kind is exactly this
    # condition: the value CONTAINS reserved infrastructure — the
    # contains-direction honest kind, Arch Minor 6, round 3).
    if require_rm_safe and find_reserved_infra_in(raw) is not None:
        return LocalDirVerdict(raw, False, "reserved_ancestor")
    if require_existing and not os.path.isdir(raw):
        return LocalDirVerdict(raw, False, "missing")
    return LocalDirVerdict(raw, True, None)


def find_reserved_infra_in(artifact: str) -> str | None:
    """C1 (themed review): the INVERSE of config.is_reserved_model_path.

    is_reserved_model_path answers 'is this path INSIDE a reserved
    one?'; this answers 'would rmtree(artifact) DESTROY a reserved
    one?' — i.e. realpath(artifact) equals a reserved path, or a
    reserved path lies UNDER it (realpath(p) starts with
    realpath(artifact) + os.sep). The make-hot ARTIFACT destination is
    derived from the record's own (validated) local_dir, so the
    artifact can sit ABOVE a reserved path even though the local_dir
    itself passes the entry policy: in the default layout
    local_dir=$MODEL_ROOT/huggingface is legal (only
    $MODEL_ROOT/huggingface/.cache is reserved), but its artifact
    $HOT_MODEL_ROOT/huggingface CONTAINS the default HF_HOME_HOT
    ($HOT_MODEL_ROOT/huggingface/.cache) — rmtree'ing the artifact
    would destroy the shared hot HF home.

    Returns the reserved path that would be destroyed (so callers can
    name it in the refusal message), or None when rmtree(artifact)
    touches no reserved path. Realpath-computed both sides, like
    config.is_reserved_model_path."""
    a = os.path.realpath(artifact)
    for root in config.reserved_model_paths():
        rbase = os.path.realpath(root)
        if rbase == a or rbase.startswith(a + os.sep):
            return root
    return None


def reserved_infra_collision(path: str) -> str | None:
    """The reserved-infra collision predicate for artifact
    destinations (Arch M1 + Ponytail S1, themed review round 3) —
    shared by every artifact-destination site (the mutation gate in
    workflows, _seed_hot_local_dir's backstop,
    _remove_hot_local_dir_artifact's backstop, start_delete's
    pre-rmtree artifact check): previously each spelled out
    `config.is_reserved_model_path(artifact) or
    find_reserved_infra_in(artifact)` by hand, and a new
    reserved class would have needed the change copied to every
    site.

    Returns the colliding reserved path, or None:
    - merge direction: `path` equals or lies under a reserved path
      (copytree(dirs_exist_ok=True) into `path` would merge files
      into hf-ui's own directories) -> that reserved path;
    - destroy direction: rmtree(`path`) would destroy a reserved
      path (`path` equals or contains it) -> that reserved path.
    Callers that need direction-specific wording check
    config.is_reserved_model_path(path) themselves (True only in
    the merge direction)."""
    rp = os.path.realpath(path)
    for reserved in config.reserved_model_paths():
        rbase = os.path.realpath(reserved)
        if rp == rbase or rp.startswith(rbase + os.sep):
            return reserved
    return find_reserved_infra_in(path)


def is_hot_root_or_under(rp: str) -> bool:
    """Whether an ALREADY-REALPATHed path is the hot root itself or
    lies under it — the 'already hot / self-serving' predicate
    (Arch F-4, themed review round 4: was hand-derived at three
    derivation sites). Takes the realpath'd value because every call
    site already has it (no second realpath call)."""
    hot_root = os.path.realpath(config.HOT_MODEL_ROOT)
    return rp == hot_root or rp.startswith(hot_root + os.sep)


def hot_local_dir_copy(local_dir: str) -> str | None:
    """The make-hot ARTIFACT for a record whose local_dir is strictly
    under $MODEL_ROOT: the same relative path under $HOT_MODEL_ROOT
    (e.g. /models/foo -> /hot_models/foo).

    The HOT-root containment is checked FIRST (Ponytail N1 ordering):
    None when the local_dir realpath IS the hot root or lies under it
    (the record's own dir IS the hot copy; there is no separate
    artifact) — checked BEFORE the MODEL_ROOT containment, so the
    answer is still None for an already-hot dir even when
    $HOT_MODEL_ROOT is NESTED under $MODEL_ROOT (a MODEL_ROOT-first
    check would have derived a phantom artifact from the hot dir's
    own path). None also for values OUTSIDE both roots (a
    poisoned/hand-edited state.json value — deriving a copy/delete
    destination from such a value would be a filesystem primitive
    pointed anywhere, so the derivation refuses instead of guessing)
    and when the derived path would escape $HOT_MODEL_ROOT (a
    pathologically nested root configuration)."""
    # Bugs LOW + Security-LOW-2 (themed review, round 3): a
    # non-string or NUL-containing value (hand-edited state.json
    # that slipped past the load-heal) would make realpath() raise
    # ValueError/TypeError -> 500 on every poll; treat it as "no
    # artifact" like the outside-root class.
    if not isinstance(local_dir, str) or "\x00" in local_dir:
        return None
    rp = os.path.realpath(local_dir)
    if is_hot_root_or_under(rp):
        return None
    model_root = os.path.realpath(config.MODEL_ROOT)
    if not rp.startswith(model_root + os.sep):
        return None
    derived = os.path.join(config.HOT_MODEL_ROOT,
                           os.path.relpath(rp, model_root))
    dreal = os.path.realpath(derived)
    if not is_hot_root_or_under(dreal):
        return None
    return derived


def hot_local_dir_for(local_dir: str) -> str | None:
    """The hot-side model dir a local_dir record serves files from.

    Under $MODEL_ROOT -> the mirrored path under $HOT_MODEL_ROOT (the
    make-hot artifact). Already under $HOT_MODEL_ROOT -> local_dir
    ITSELF (approved design: such a model can already be considered
    hot — no copy, verification runs against the dir in place).
    None for values under NEITHER root (poisoned state.json).

    Callers on the make-hot path pass a local_dir that already passed
    the persisted-policy re-validation (check_persisted_local_dir), so
    None there is unreachable; unhot/delete use hot_local_dir_copy()
    directly, where no prior validation exists."""
    # Bugs LOW + Security-LOW-2 (themed review, round 3): a
    # non-string or NUL-containing value (hand-edited state.json
    # that slipped past the load-heal) would make realpath() raise
    # ValueError/TypeError -> 500 on every poll; treat it as "no
    # artifact" like the outside-root class.
    if not isinstance(local_dir, str) or "\x00" in local_dir:
        return None
    artifact = hot_local_dir_copy(local_dir)
    if artifact is not None:
        return artifact
    rp = os.path.realpath(local_dir)
    if is_hot_root_or_under(rp):
        return local_dir
    return None


def find_local_dir_overlap(st, path: str, *,
                           exclude_id: str | None = None) -> str | None:
    """Containment-aware single-owner scan (themed review round 3,
    Security M-1 + Bugs MEDIUM): the id of ANOTHER record whose
    local_dir OVERLAPS `path` — equals it, lies under it, or
    contains it — or None. THE scan the ENTRY points use (F-1,
    themed review round 4: two records with NESTED local_dirs would
    be mutually destructive on delete/update, so creation is
    refused — equality is no longer the entry policy; the
    equality-only primitive find_local_dir_owner was deleted in
    round 5, leaving this scan as the only owner lookup) — and what
    the mutation-time artifact gate's ARM Y
    / ARM W use, because both containment directions are equally
    destructive: an artifact UNDER another record's local_dir gets
    merged into that record's dir by make-hot's
    copytree(dirs_exist_ok=True), and an artifact CONTAINING it gets
    rmtree'd by the other record's delete while it still claims its
    files. Non-string local_dir values are skipped (same
    convention as the sibling scans)."""
    # Security LOW-2 (themed review, round 4): NUL-string values
    # raise ValueError in realpath — the family's documented
    # poison-class convention (skip, never crash), same as the
    # non-string skip below.
    if not isinstance(path, str) or "\x00" in path:
        return None
    rp = os.path.realpath(path)
    for other in st.models(strip_files=True).values():
        if exclude_id is not None and other.get("id") == exclude_id:
            continue
        ld = other.get("local_dir")
        # Store-side NUL values: same poison class (Security LOW-2,
        # round 4) — a hand-edited dict upserted past the load-heal;
        # realpath would raise ValueError on them.
        if not ld or not isinstance(ld, str) or "\x00" in ld:
            continue
        oreal = os.path.realpath(ld)
        if (oreal == rp
                or oreal.startswith(rp + os.sep)
                or rp.startswith(oreal + os.sep)):
            return other["id"]
    return None


def find_artifact_overlap(st, local_dir: str, *,
                          exclude_id: str | None = None) -> str | None:
    """The id of ANOTHER record whose HOT-SIDE TERRITORY overlaps
    `local_dir` — the reverse-direction half of the
    single-ownership guarantee (themed review round 3, Bugs MEDIUM
    trigger 1): a record whose local_dir IS (or nests) another
    record's derived make-hot artifact would pass its OWN gate
    (it is excluded from its own scans) and then rmtree the
    other record's artifact on delete while that record still
    claims hot=True. Territory = hot_local_dir_for(their
    local_dir): the derived artifact for under-$MODEL_ROOT values,
    the value itself for already-under-$HOT_MODEL_ROOT values.
    Cache-mode records (no local_dir) have no user territory and
    are skipped, as are non-string values (same convention as
    the sibling scans)."""
    # Security LOW-2 (themed review, round 4): NUL-string values
    # raise ValueError in realpath — the family's documented
    # poison-class convention (skip, never crash), same as the
    # non-string skip below.
    if not isinstance(local_dir, str) or "\x00" in local_dir:
        return None
    rp = os.path.realpath(local_dir)
    for other in st.models(strip_files=True).values():
        if exclude_id is not None and other.get("id") == exclude_id:
            continue
        ld = other.get("local_dir")
        # Store-side NUL values: same poison class (Security LOW-2,
        # round 4) — a hand-edited dict upserted past the load-heal;
        # realpath would raise ValueError on them.
        if not ld or not isinstance(ld, str) or "\x00" in ld:
            continue
        terr = hot_local_dir_for(ld)
        if terr is None:
            continue
        treal = os.path.realpath(terr)
        if (treal == rp
                or treal.startswith(rp + os.sep)
                or rp.startswith(treal + os.sep)):
            return other["id"]
    return None


def check_hot_artifact_destination(st, record: dict) -> str | None:
    """C1 (themed review): THE destination-side gate for the make-hot
    ARTIFACT derived from a record's persisted local_dir —
    $HOT_MODEL_ROOT/<local_dir's path relative to $MODEL_ROOT> (via
    hot_local_dir_for, the same derivation the
    source's seed/removal sites use). Run at EVERY mutation entry
    point (job_make_hot / job_download's R6-B1 hot-resync sub-step /
    job_delete / the synchronous unhot route / the set-local-dir
    clear-while-hot branch — A1, round 6) immediately before the
    source call that would merge into (make_hot) or rmtree (unhot /
    delete) that destination.

    Why here (Arch F-2, themed review round 4 — the gate moved here
    from workflows.py): local_dir.py is the policy home — every
    dependency of this gate is local to this module or config
    (hot_local_dir_for, find_local_dir_overlap,
    find_artifact_overlap, reserved_infra_collision,
    config.is_reserved_model_path), so the gate lives next to the
    predicates it composes. The move keeps two recorded invariants
    honest: the sources layer still has ZERO store() call sites
    (state.py's store() docstring: 'sources/ now has zero store()
    call sites' — the reason the cross-record scans need the
    caller-passed store, not a source-layer lookup), and
    workflows.py's 'never on the request path' module contract no
    longer has a synchronous exception (the unhot route calls this
    gate on the request path). The underlying rationale is
    unchanged: the artifact is DERIVED from a value persisted in
    state.json, so no route-time check has ever seen the derived
    path — the job-layer re-check of state-derived values is the
    established precedent (R8-ArchM2: route-time checks are bypassed
    by a hand-edited state.json, and config.reserved_model_paths()
    moved for exactly that reason). So the source layer carries a
    CONFIG-only backstop at its mutation site
    (_seed_hot_local_dir's copy), and _remove_hot_local_dir_artifact
    — relocated into this module next to this gate (A1-cause,
    themed review round 6) — carries the same pure-config backstop
    at its rmtree site: the pure-config-knowable reserved case (a),
    no store access.

    Returns a human-readable refusal reason when the destination is
    unsafe, else None:
      (a) the merge/rmtree would touch reserved hf-ui infrastructure —
          the artifact IS or lies INSIDE a reserved path
          (config.is_reserved_model_path), or a reserved path lies
          UNDER the artifact (find_reserved_infra_in — rmtree would
          destroy it; default layout: local_dir=$MODEL_ROOT/huggingface
          is legal but its artifact $HOT_MODEL_ROOT/huggingface is the
          PARENT of the default HF_HOME_HOT); both directions are one
          shared predicate now (reserved_infra_collision — Arch M1,
          round 3);
      (b) ARM Y — ANOTHER record's local_dir OVERLAPS the artifact
          (find_local_dir_overlap's containment-aware scan, BOTH
          directions — equals, under, containing — skipping this
          record's own id): an artifact UNDER another record's
          local_dir gets merged into that record's dir by make_hot's
          copytree(dirs_exist_ok=True), and an artifact CONTAINING
          another record's local_dir gets rmtree'd by that record's
          delete while it still claims its files — violating the
          single-ownership guarantee the entry-point owner scan
          exists to enforce (the round-2 equality-only scan is the
          equality special case of this one);
      (c) ARM Z — this record's local_dir overlaps ANOTHER record's
          DERIVED hot artifact (find_artifact_overlap's
          reverse-direction scan, skipping this record's own id) —
          the reverse arm catches the
          newcomer-whose-local_dir-is-the-incumbent's-artifact
          configuration, which the equality-only owner scan (an
          entry-side-only check) never ran here at all: left
          unchecked, the newcomer would pass its own gate and
          rmtree the incumbent's artifact on delete while the
          incumbent still claims hot=True;
      (d) ARM W — ANOTHER record's local_dir overlaps THIS record's
          OWN local_dir (F-1, themed review round 4 — the SOURCE-
          side mirror of ARM Y: find_local_dir_overlap pointed at
          this record's local_dir instead of its derived artifact):
          same-root nesting (e.g. $MODEL_ROOT/a vs $MODEL_ROOT/a/b)
          makes deleting either record rmtree the other's user
          files. Catches hand-edited state.json and pre-existing
          nested pairs the round-4 containment-aware entry scan
          never saw.
    None when the record has no local_dir (cache-mode records have no
    artifact) or when the derivation itself refuses (a poisoned
    outside-root value — hot_local_dir_for returns None, and the
    source-level policy gates handle that class). A non-string
    local_dir (hand-edited state.json bypassing state.py's load-heal)
    is treated as unset too (Security-LOW-1, themed review round 2) —
    there is no derivable artifact for a value that is not a path."""
    local_dir_val = record.get("local_dir")
    if not local_dir_val or not isinstance(local_dir_val, str):
        # Security-LOW-1 (themed review, round 2): non-string local_dir
        # (hand-edited state.json bypassing the load-heal) has no
        # derivable artifact — treat as unset, like the sibling
        # scans do for non-str values.
        return None
    artifact = hot_local_dir_for(local_dir_val)
    if not artifact:
        return None
    # Arch M1 (themed review round 3): ONE shared predicate for
    # both reserved directions (was is_reserved_model_path +
    # find_reserved_infra_in spelled out here).
    collision = reserved_infra_collision(artifact)
    if collision is not None:
        if config.is_reserved_model_path(artifact):
            # ARM X (Security M2): the artifact IS reserved
            # infrastructure...
            return (f"hot artifact {artifact} is inside a reserved "
                    "hf-ui infrastructure path")
        # ARM X' (F1, round 2): rmtree(artifact) would destroy
        # reserved infrastructure...
        return (f"hot artifact {artifact} would destroy the "
                f"reserved infrastructure path {collision}")
    # ARM Y (themed review round 3, Security M-1): the
    # containment-aware, BOTH-directions cross-record scan — the
    # round-2 equality-only scan missed artifact-under-local_dir
    # (make-hot would merge the artifact's files INTO the other
    # record's dir) and artifact-containing-local_dir (the
    # artifact's rmtree would destroy the other record's files).
    owner = find_local_dir_overlap(st, artifact,
                                  exclude_id=record.get("id"))
    if owner is not None:
        return (f"hot artifact {artifact} overlaps the local_dir "
                f"of record {owner}")
    # ARM Z (themed review round 3, Bugs MEDIUM trigger 1): the
    # REVERSE direction — this record's local_dir overlapping
    # another record's derived artifact (the equality-only owner
    # scan is entry-side only and never ran here at all).
    invader = find_artifact_overlap(st, local_dir_val,
                                   exclude_id=record.get("id"))
    if invader is not None:
        # L2 (themed review, round 5): the refusal now names the
        # recovery step — pre-round-5 the overlap pair froze against
        # every mutation op with no hint of the unlock. F2 (themed
        # review, round 7): "unhot that record" was unresolvable —
        # territory derivation is flag-independent, so unhotting
        # left the overlap in place; only reassigning/clearing the
        # invader's local_dir removes its territory from the scan.
        return (f"local_dir {local_dir_val} overlaps the hot copy "
                f"of record {invader}; to resolve, reassign or clear "
                f"that record's local_dir")
    # ARM W (F-1, themed review round 4): the SOURCE-side mirror
    # of ARM Y — another record's local_dir overlapping THIS
    # record's own local_dir (same-root nesting, e.g.
    # $MODEL_ROOT/a vs $MODEL_ROOT/a/b). Deleting THIS record
    # would rmtree the nested record's user files (or, mutating
    # the inner one, destroy files the outer record re-
    # materializes on update). The round-4 containment-aware
    # entry scan (item 1a) stops NEW configurations at creation;
    # this arm catches hand-edited state.json and
    # pre-existing nested pairs at every mutation entry point.
    # find_local_dir_overlap is the SAME containment-aware
    # both-directions scan ARM Y uses, just pointed at this
    # record's local_dir instead of its derived artifact.
    source_owner = find_local_dir_overlap(st, local_dir_val,
                                         exclude_id=record.get("id"))
    if source_owner is not None:
        # L2 (themed review, round 5): the refusal now names the
        # recovery step — pre-round-5 the overlap pair froze against
        # every mutation op with no hint of the unlock.
        return (f"local_dir {local_dir_val} overlaps the local_dir "
                f"of record {source_owner}; to resolve, reassign or "
                f"clear that record's local_dir")
    return None


def _remove_hot_local_dir_artifact(repo_label: str, local_dir: str, *,
                                   strict: bool) -> None:
    """Remove the make-hot ARTIFACT derived from a persisted local_dir
    (the plain model dir under $HOT_MODEL_ROOT) — shared by unhot(),
    start_delete(), and the set-local-dir clear-while-hot branch
    (A1, themed review round 6).

    Steps, in order: policy-gate the persisted local_dir
    (local_dir.check_persisted_local_dir — the L-3/H1 job-time
    re-validation, now applied to the unhot site too: without it a
    poisoned state.json local_dir could rmtree a reserved hf-ui
    infrastructure path under $HOT_MODEL_ROOT); DESTINATION-side gate
    the derived artifact (C1, themed review — see below: LIVE defense
    against a hand-edited state.json whose artifact is a reserved
    path's ancestor); otherwise rmtree the artifact if it exists (log
    as the call sites used to). The pre-round-5 SELF-DELETE arm
    (derived artifact realpath == local_dir realpath, i.e. MODEL_ROOT
    == HOT_MODEL_ROOT so the record's own dir is its own 'hot copy')
    was deleted in round 5 as provably dead: hot_local_dir_copy
    returns None whenever local_dir is under the hot root — exactly
    the equality case — so the artifact-is-None guard below always
    fired first.

    strict=True (start_delete): a policy refusal RAISES RuntimeError
    with start_delete's pre-existing exact refusal wording.
    strict=False (unhot, a synchronous request-path op): a policy
    refusal LOGS A WARNING and SKIPS the artifact removal — unhot
    still proceeds to settle record["hot"]=False.

    Defense-in-depth status of each arm (re-adjudicated for C1,
    themed review — Architecture M2 + Ponytail SIMPLIFY-2):
      - source-gate refusal + strict raise: BACKSTOP — unreachable
        today through start_delete (its pre-gate raises the
        identical wording first) and unhot uses strict=False;
        becomes live if that ordering regresses.
      - the C1 destination-side reserved checks: LIVE defense —
        reachable via a hand-edited state.json whose local_dir
        passes the entry policy but whose DERIVED artifact is a
        reserved path's ancestor (e.g. $MODEL_ROOT/huggingface).
        The job/route-layer check_hot_artifact_destination gates the
        same case on every production path (plus the cross-record
        owner scan this store-free site cannot run); this backstop
        needs no store access and protects future entry points.

    (BUGS-F3 (themed review, round 2, deferred): the derived artifact
    path is app-claimed by construction — unhot/delete rmtree whatever
    sits at it even when the record was never made hot (a failed
    make-hot legitimately leaves partial artifacts at hot=False, which
    is exactly why "skip when not hot" is NOT the fix); user data
    placed at $HOT_MODEL_ROOT/<relpath> by other tooling would be
    removed.)

    A1-cause (themed review, round 6): relocated from
    sources/huggingface.py into the policy layer next to the gate it
    protects — a route importing a private helper from a concrete
    source module is how A1's missing-gate scope decision went
    unforced."""
    # Security-LOW-2 (themed review, round 3): a non-string
    # local_dir (hand-edited state.json that slipped past the
    # load-heal) has no derivable artifact — treat as unset rather
    # than feeding it to realpath() (the sibling consumers — the
    # mutation gate, the owner scan, hot_size — all guard; this
    # site was the last unguarded one). (Security LOW-2, themed
    # review round 4: round 3 added the non-string guard; this
    # completes the documented poison class — a NUL string would
    # raise ValueError in the realpath below).
    if not isinstance(local_dir, str) or "\x00" in local_dir:
        return
    verdict = check_persisted_local_dir(local_dir)
    if not verdict.ok:
        # BACKSTOP (Architecture M2 / Ponytail SIMPLIFY-2, themed
        # review): unreachable today through start_delete (its
        # pre-gate raises the identical wording first) and never
        # through unhot (strict=False -> warn + skip below); becomes
        # live if that ordering regresses.
        msg = (f"refusing to delete {local_dir}: "
               + ("not under MODEL_ROOT or HOT_MODEL_ROOT"
                  if verdict.kind == "containment"
                  else ("not a usable path (invalid bytes in "
                         "persisted value)"
                        if verdict.kind == "invalid"
                        else "reserved hf-ui infrastructure path")))
        if strict:
            raise RuntimeError(msg)
        log.warning("%s: %s - skipping hot local_dir artifact removal "
                    "(unhot)", repo_label, msg)
        return
    artifact = hot_local_dir_copy(local_dir)
    if artifact is None:
        # Nothing derived = nothing to remove. This guard also covers
        # the self-delete case (derived artifact == local_dir,
        # MODEL_ROOT == HOT_MODEL_ROOT): hot_local_dir_copy returns
        # None whenever local_dir is under the hot root — exactly the
        # equality case — so the deleted round-5 self-delete arm
        # (refuse-with-warning) was provably dead; the protection now
        # lives in this guard by construction.
        return
    # C1 (themed review): destination-side gate (backstop at this
    # site's reachability — the job/route-layer
    # check_hot_artifact_destination runs first on every production
    # path; this pure-config check needs no store access and protects
    # future entry points). rmtree'ing an artifact that IS (or would
    # DESTROY) a reserved infrastructure path would take down
    # hf-ui's own hot-side dirs — e.g. local_dir=
    # $MODEL_ROOT/huggingface derives artifact
    # $HOT_MODEL_ROOT/huggingface, the PARENT of the default
    # HF_HOME_HOT. LIVE defense for the hand-edited-state.json case
    # (the local_dir passes containment; only the DERIVED destination
    # is reserved-adjacent).
    collision = reserved_infra_collision(artifact)
    if collision is not None:
        if config.is_reserved_model_path(artifact):
            msg = (f"refusing to delete {artifact}: reserved hf-ui "
                   "infrastructure path")
        else:
            msg = (f"refusing to delete {artifact}: it would destroy "
                   "the reserved infrastructure path "
                   f"{collision}")
        if strict:
            raise RuntimeError(msg)
        log.warning("%s: %s - skipping hot local_dir artifact removal "
                    "(unhot)", repo_label, msg)
        return
    if os.path.isdir(artifact):
        log.info("%s: removing hot local_dir copy %s", repo_label, artifact)
        shutil.rmtree(artifact)
