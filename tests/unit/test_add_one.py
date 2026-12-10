"""H4: the add-operation core lives in hf_ui/add_model.py (leaf module).

Pins the extraction contract:
1. importing hf_ui.add_model must not pull in the app assembly
   (hf_ui.server) — the leaf must stay import-safe without the
   FastAPI routes/middleware/lifespan.
2. The refusal paths that need no runner/remote answer the same
   ``(None, AddRefusal)`` pairs the old inline route answered.
"""
import os
import subprocess
import sys

from hf_ui import add_model, config

# tests/unit/test_add_one.py -> tests/unit -> tests -> repo root
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))


def test_add_model_leaf_import_does_not_pull_in_app_assembly():
    """H4: hf_ui.add_model is a leaf — importing it must NOT import
    hf_ui.server (the app assembly). Run in a SUBPROCESS so the test
    process's own imports (conftest imports hf_ui.server) cannot mask
    a cycle; hf_ui.config reads env at import time with defaults for
    every var, so no env is needed for the leaf import."""
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; import hf_ui.add_model; "
         "assert 'hf_ui.server' not in sys.modules, sys.modules.keys()"],
        capture_output=True, text=True, timeout=60, cwd=_REPO_ROOT)
    assert proc.returncode == 0, \
        f"leaf import must not pull in the app assembly:\n{proc.stderr}"


def test_unknown_source_refuses_400():
    """R11-PonytailD4-API: an unregistered source id falls into the
    generic unknown-source 400 (single rejection path) — no runner,
    no remote, no state touched."""
    rec, refusal = add_model.add_one(source="not-a-source", name="x",
                                     local_dir=None, include=None,
                                     revision=None, note=None,
                                     runner=object())
    assert rec is None
    assert refusal.status_code == 400
    assert "unknown source" in refusal.reason


def test_empty_name_refuses_400():
    rec, refusal = add_model.add_one(source="huggingface", name="   ",
                                     local_dir=None, include=None,
                                     revision=None, note=None,
                                     runner=object())
    assert rec is None
    assert refusal.status_code == 400
    assert refusal.reason == "name is required"


def test_local_dir_with_civitai_source_refuses_400():
    """R11-BugsL3: local_dir + a non-Hugging-Face source was once
    silently ignored; the core refuses with 400 instead (fully
    offline path — before any remote lookup)."""
    rec, refusal = add_model.add_one(source="civitai.com", name="some-model",
                                     local_dir="gguf/dest", include=None,
                                     revision=None, note=None,
                                     runner=object())
    assert rec is None
    assert refusal.status_code == 400
    assert refusal.reason == \
        "local_dir is only supported for Hugging Face models"


def test_local_dir_outside_managed_roots_refuses_400():
    """H1: a client-supplied destination outside the managed roots
    (MODEL_ROOT / HOT_MODEL_ROOT) is a containment refusal — the
    remote repo controls file names + content, so only managed roots
    are allowed."""
    rec, refusal = add_model.add_one(source="huggingface", name="org/x",
                                     local_dir="/etc/passwd", include=None,
                                     revision=None, note=None,
                                     runner=object())
    assert rec is None
    assert refusal.status_code == 400
    assert "local_dir must resolve to a path under" in refusal.reason


def test_local_dir_in_reserved_civitai_dir_refuses_400():
    """L-NEW-2: a model's local_dir must never resolve into hf-ui's
    own infrastructure sub-paths ($MODEL_ROOT/civitai here) — a
    malicious repo's file names could otherwise scatter files into
    them."""
    rec, refusal = add_model.add_one(source="huggingface", name="org/x",
                                     local_dir=os.path.join(
                                         config.MODEL_ROOT, "civitai"),
                                     include=None, revision=None,
                                     note=None, runner=object())
    assert rec is None
    assert refusal.status_code == 400
    assert refusal.reason == \
        "local_dir must not be under hf-ui's own state/civitai/cache sub-paths"
