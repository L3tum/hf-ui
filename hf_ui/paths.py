"""Path-containment policy primitives — LEAF module (Arch #5).

Arch #5 (themed project-wide review, Medium): strict containment used
to live in hf_ui/sources/base.py, i.e. in the PLUGIN layer. That
ordering was backwards: the providers (huggingface /
civitai.<domain>) are swappable, the containment rule outlives every
provider — it is core policy. And because
hf_ui/sources/__init__.py eagerly instantiates the registry (which
imports .huggingface, which imports hf_ui.local_dir for its job-time
re-checks), hf_ui.local_dir — the owner of the local_dir policy —
could not import the primitive at module level and instead carried
FUNCTION-LEVEL import workarounds at its two containment sites
(their pre-Arch-#5 comments: "a module-level `from .sources.base
import is_safe_model_path` would trigger [the cycle]").

This module is a LEAF on purpose: stdlib + .config only. It imports
NOTHING from .sources/* or .local_dir, so the policy layer, the
plugin layer, and every site in between can import it at module
level without closing a cycle. The pins:
  - tests/unit/test_import_all.py — the import graph stays acyclic
    (cold-imports in a fresh interpreter + an AST ban on
    function-level imports in the cycle's modules);
  - tests/unit/test_paths_leaf.py — the moved primitive's decisions
    are IDENTICAL to the pre-Arch-#5 original over a hostile corpus,
    and hf_ui.sources.base's re-export is the SAME function object
    (one definition, not two names).
"""
import os

from . import config


def is_strictly_inside(path: str, base_dirs: tuple[str, ...]) -> bool:
    """True when `path` (resolved) is STRICTLY inside one of
    `base_dirs` — never a base itself. Shared by is_safe_model_path()
    (this module) and civitai._is_safe_civitai_dir() (Ponytail S2:
    the two containment loops were byte-identical; Arch #5 moved the
    loop here so the civitai variant keeps using it without the
    function-level import that the local_dir <-> sources cycle
    workaround required)."""
    rp = os.path.realpath(path)
    return any(rp.startswith(os.path.realpath(base) + os.sep)
               for base in base_dirs)


def is_safe_model_path(path: str) -> bool:
    """True when `path` (resolved) is STRICTLY inside MODEL_ROOT or
    HOT_MODEL_ROOT — never the root itself. Used to validate client-supplied
    paths before they reach snapshot_download(local_dir=...) or rmtree.

    Strict containment is deliberate: accepting the root itself would let
    start_delete() run rmtree($MODEL_ROOT), wiping every model + state.json.
    """
    return is_strictly_inside(path, (config.MODEL_ROOT, config.HOT_MODEL_ROOT))
