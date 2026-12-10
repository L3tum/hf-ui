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

The policy (check_local_dir):
  normalize (strip; relative -> under $MODEL_ROOT)
  -> strict containment (sources.base.is_safe_model_path: STRICTLY
     inside $MODEL_ROOT or $HOT_MODEL_ROOT — never a managed root
     itself, so start_delete() can never rmtree the root)
  -> reserved-path refusal (config.is_reserved_model_path: hf-ui's
     own state/civitai/cache sub-paths are not model dirs — L-NEW-2)
  -> optional existence (os.path.isdir)
  -> optional non-empty (scandir, OSError treated as empty).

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

    path: the NORMALIZED absolute path (relative inputs resolved against
          $MODEL_ROOT); None when the raw input was empty/None.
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
    """THE local_dir validation policy in one place (H1, themed
    project-wide review): normalize (strip; relative -> under
    $MODEL_ROOT) -> strict containment (sources.base.is_safe_model_path)
    -> reserved-path refusal (config.is_reserved_model_path) ->
    optional existence (os.path.isdir) -> optional non-empty (scandir,
    OSError treated as empty).

    Sites keep their own message wording: entry points render this as
    HTTP refusals (the add route / set-local-dir route / destination-dir
    import), job-time sites raise RuntimeError from it (start_download /
    _seed_hot_from_local_dir / start_delete re-validate a possibly
    poisoned state.json record before touching the filesystem)."""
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
