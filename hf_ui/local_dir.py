"""The local_dir validation policy — ONE policy owner (H1).

H1 (themed project-wide review): the security-critical local_dir
validation was hand-assembled at SIX sites (add_model.add_one,
server.set_local_dir, discovery._import_hf_local_dir, and the three
job-time re-checks in sources/huggingface.py — start_download /
_seed_hot_from_local_dir / start_delete), and had drifted in scope
(existence checks present at some sites only; the single-owner scan
duplicated with different wording). The six sites are now thin
renderers of this module: the CHECKS are one function (check_local_dir
+ find_local_dir_owner), and the refusal TEXT stays at the sites
because entry points speak HTTP-user language (400/409 refusals) and
job-time sites speak operational language (RuntimeError before
touching the filesystem) — the verdict carries the KIND of refusal,
each site renders its own wording for it.

TWO policies, one module — because the two input classes have two
different contracts (pre-H1, each was hand-assembled at its sites):

check_local_dir — ENTRY-POINT policy (client-supplied values):
  normalize (strip; "" and whitespace-only = omitted)
  -> anchor relative input under $MODEL_ROOT (the documented client
     contract: a bare "gguf/my-model" means "under the models root")
  -> strict containment (sources.base.is_safe_model_path: STRICTLY
     inside $MODEL_ROOT or $HOT_MODEL_ROOT — never a managed root
     itself, so start_delete() can never rmtree the root)
  -> reserved-path refusal (config.is_reserved_model_path: hf-ui's
     own state/civitai/cache sub-paths are not model dirs — L-NEW-2)
  -> optional existence (os.path.isdir)
  -> optional non-empty (scandir, OSError treated as empty).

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
import os
from dataclasses import dataclass

from . import config


@dataclass(frozen=True, slots=True)
class LocalDirVerdict:
    """Result of the local_dir policy check.

    path: the path as checked — normalized (relative input resolved
          against $MODEL_ROOT) for check_local_dir; raw as-stored for
          check_persisted_local_dir; None when the input was empty/None
          (or whitespace-only, for check_local_dir).
    ok:   True when path passes containment + reserved-path (plus any
          requested existence/non-empty) checks.
    kind: None when ok; otherwise "containment" | "reserved" | "missing"
          | "empty" — WHICH policy step refused (sites render their own
          message wording per kind).
    """
    path: str | None
    ok: bool
    kind: str | None


def check_local_dir(raw: str | None, *, require_existing: bool = False,
                    require_nonempty: bool = False) -> LocalDirVerdict:
    """THE entry-point local_dir policy in one place (H1, themed
    project-wide review): normalize (strip; relative -> under
    $MODEL_ROOT) -> strict containment (sources.base.is_safe_model_path)
    -> reserved-path refusal (config.is_reserved_model_path) ->
    optional existence (os.path.isdir) -> optional non-empty (scandir,
    OSError treated as empty).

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
                              require_existing: bool = False) -> LocalDirVerdict:
    """THE job-time local_dir policy: re-validate a value PERSISTED in
    state.json BEFORE the job touches the filesystem (start_download /
    _seed_hot_from_local_dir / start_delete — the L-3 re-validation that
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

    `require_existing` = the _seed_hot site's os.path.isdir gate (the
    copy source must exist). Sites render their own RuntimeError
    wording per kind, exactly as the pre-H1 sites did."""
    # Deferred import (import cycle): see check_local_dir's note —
    # hf_ui/sources/__init__.py eagerly imports .huggingface, which
    # imports THIS module.
    from .sources.base import is_safe_model_path
    if not raw:
        # The old sites' `if local_dir:` guard: None or "" = no value
        # = nothing to validate (the sites' own guard already skips
        # these; this keeps the function total).
        return LocalDirVerdict(None, True, None)
    if not is_safe_model_path(raw):
        # Checked AS-IS (CWD-resolved by the predicate's realpath) —
        # a relative or traversal value in a persisted record resolves
        # wherever the process CWD says it does, and fails containment
        # unless that happens to land inside a managed root.
        return LocalDirVerdict(raw, False, "containment")
    if config.is_reserved_model_path(raw):
        return LocalDirVerdict(raw, False, "reserved")
    if require_existing and not os.path.isdir(raw):
        return LocalDirVerdict(raw, False, "missing")
    return LocalDirVerdict(raw, True, None)


def find_local_dir_owner(st, path: str, *,
                         exclude_id: str | None = None) -> str | None:
    """Single-owner scan: the id of ANOTHER record already claiming this
    (realpath-equal) local_dir, or None. Two records sharing a local_dir
    would make either record's delete/update rmtree/re-download the
    other's files, so assignment is refused at entry points.

    `st` is a state_mod.StateStore (this leaf module deliberately keeps
    NO store dependency — the caller passes its store/view).
    `exclude_id` skips the record being updated (the set-local-dir
    route's own record, which legitimately keeps claiming the dir);
    None = no skip (the destination-dir import, whose candidate record
    is not in the store yet)."""
    rp = os.path.realpath(path)
    for other in st.models(strip_files=True).values():
        if exclude_id is not None and other.get("id") == exclude_id:
            continue
        ld = other.get("local_dir")
        if ld and os.path.realpath(ld) == rp:
            return other["id"]
    return None
