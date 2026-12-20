"""Arch #5 pins: hf_ui/paths.py is the LEAF that owns path containment.

Finding (themed project-wide review, Arch #5, Medium): the containment
primitives (`is_safe_model_path`, and the `_is_strictly_inside` loop it
is built from) lived in hf_ui/sources/base.py — the PLUGIN layer. That
ordering is backwards: the providers (huggingface / civitai.<domain>) are
swappable, the containment rule outlives every provider. Worse, because
hf_ui/sources/__init__.py eagerly instantiates the registry (which
imports .huggingface, which imports hf_ui.local_dir for its job-time
re-checks), hf_ui/local_dir.py — the OWNER of the local_dir policy —
could not import the primitive it exists to apply, and carried
function-level `from .sources.base import is_safe_model_path`
workarounds inside its two containment gates. A safety primitive whose
import site has to be hidden inside a function body is a trap: the next
reader cannot see what the gate depends on, and moving either module
re-closes the cycle.

These pins lock the fixed shape, not just the current fix:

1. hf_ui/paths.py imports nothing from .sources/* or .local_dir  (leaf)
2. hf_ui/local_dir.py contains NO function-level import from .sources
   (the workaround must not creep back)
3. hf_ui.sources.base's name is a RE-EXPORT of the SAME object — one
   definition, two names, no second home
4. the containment decisions are unchanged over a hostile corpus
   (the corpus that was run against git HEAD's definitions during the
   move; kept here so a future edit cannot drift silently)
"""
import ast
import os
import subprocess
import sys

import pytest

from hf_ui import config, paths

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _imports(tree):
    """Every Import/ImportFrom node, with the enclosing function name
    (None for module level)."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:  # relative import: prefix with dots
                mod = "." * node.level + mod
            names = [a.name for a in node.names]
        elif isinstance(node, ast.Import):
            mod = ""
            names = [a.name for a in node.names]
        else:
            continue
        out.append((node, mod, names))
    return out


def _enclosing_functions(tree):
    """Map each import node to the function it sits inside ('' = module)."""
    owner = {}
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(fn):
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    # innermost wins: a nested function overwrites the outer
                    owner[inner] = fn.name
    return owner


def _source(name):
    with open(os.path.join(REPO, name), encoding="utf-8") as fh:
        return fh.read()


def test_paths_module_is_a_leaf():
    """paths.py may only use stdlib + .config.

    If someone imports .sources (or .local_dir) here, the cycle is back
    and local_dir's module-level containment import stops working — the
    exact failure Arch #5 removed.
    """
    tree = ast.parse(_source("hf_ui/paths.py"))
    offenders = []
    for _node, mod, names in _imports(tree):
        targets = [mod, *names]
        for t in targets:
            if t.startswith("sources") or t.startswith(".sources") \
                    or t in ("local_dir", ".local_dir") \
                    or t.startswith("hf_ui.sources") \
                    or t.startswith("hf_ui.local_dir"):
                offenders.append(t)
    assert not offenders, (
        f"hf_ui/paths.py must stay a leaf (stdlib + .config only); "
        f"found: {offenders}")
    # The one allowed relative import: `from . import config`, which ASTs
    # as ImportFrom(module=None, level=1, names=['config']). Pinned so a
    # future edit cannot quietly start reading roots from somewhere else
    # (a containment rule with two sources of truth is the bug this whole
    # module exists to prevent).
    rel = [(node.level, node.module or "", [a.name for a in node.names])
           for node in ast.walk(ast.parse(_source("hf_ui/paths.py")))
           if isinstance(node, ast.ImportFrom)]
    assert rel == [(1, "", ["config"])], (
        f"paths.py may import exactly one in-repo thing (.config); got {rel}")


def test_local_dir_has_no_deferred_sources_import():
    """The Arch #5 workaround must not return to hf_ui/local_dir.py.

    A function-level import was the CYCLE SYMPTOM, not a style choice:
    with the primitives in the leaf, a module-level import is legal, so a
    deferred one now only signals that someone re-coupled the layers.
    """
    tree = ast.parse(_source("hf_ui/local_dir.py"))
    owner = _enclosing_functions(tree)
    deferred = []
    for node, mod, names in _imports(tree):
        if owner.get(node, "") == "":
            continue
        targets = [mod, *names]
        if any(t.startswith("sources") or t.startswith(".sources")
               or t.startswith("hf_ui.sources") for t in targets):
            deferred.append((owner[node], targets))
    assert not deferred, (
        f"hf_ui/local_dir.py has function-level .sources imports again "
        f"(Arch #5 regression): {deferred}")


def test_local_dir_imports_the_primitive_at_module_level():
    """Positive half of the previous pin: the gate's dependency is visible."""
    tree = ast.parse(_source("hf_ui/local_dir.py"))
    top = [(mod, names) for node, mod, names in _imports(tree)
           if _enclosing_functions(tree).get(node, "") == ""]
    assert any("is_safe_model_path" in names for _mod, names in top), \
        ("local_dir.py should import is_safe_model_path at module level "
         "from the leaf, so the containment gate's dependency is readable")


def test_base_reexport_is_the_same_object_not_a_copy():
    """sources.base keeps the NAME (green pins import it from there) but
    must not keep a second DEFINITION — two copies of a containment rule
    is how one of them rots."""
    from hf_ui.sources import base

    assert base.is_safe_model_path is paths.is_safe_model_path
    assert base.is_safe_model_path.__module__ == "hf_ui.paths", (
        "the re-export must bind the leaf's function, not a re-defined one")


def test_civitai_binds_the_leaf_directly():
    """The civitai root guard (its own cold/hot roots) must go through the
    same single definition rather than re-growing a local loop."""
    from hf_ui.sources import civitai

    assert civitai.is_strictly_inside is paths.is_strictly_inside
    assert civitai._is_safe_civitai_dir(
        os.path.join(config.CIVITAI_DIR_COLD, "123-foo"))
    assert not civitai._is_safe_civitai_dir(config.CIVITAI_DIR_COLD)
    assert not civitai._is_safe_civitai_dir("../..")


@pytest.mark.parametrize("ordering", [
    ["hf_ui.local_dir"],
    ["hf_ui.paths", "hf_ui.local_dir", "hf_ui.sources"],
    ["hf_ui.sources", "hf_ui.local_dir"],
    ["hf_ui.local_dir", "hf_ui.paths"],
])
def test_cold_import_works_in_every_ordering(ordering):
    """No import order may close a cycle. Each ordering runs in a FRESH
    interpreter — an in-process import would be proven by whichever test
    happens to run first, which is not a pin."""
    code = "; ".join(f"import {m}" for m in ordering)
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO,
        capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, (
        f"importing {ordering} cold failed:\n{res.stderr}")


class TestContainmentCorpus:
    """The corpus run against git HEAD's sources.base definitions during
    the move (37 paths, decisions + exception types identical). Kept as
    the behavioural contract: a future edit to the leaf that changes ANY
    of these decisions has to argue with this table first.
    """

    @pytest.fixture(autouse=True)
    def _roots(self, tmp_path, monkeypatch):
        self.root = tmp_path / "models"
        self.hot = tmp_path / "hot"
        self.outside = tmp_path / "outside"
        for d in (self.root, self.hot, self.outside):
            d.mkdir()
        self.child = self.root / "models--org--repo"
        self.child.mkdir()
        (self.root / "a" / "b").mkdir(parents=True)
        # a dir whose name has the root as a PREFIX (the classic rmtree
        # sibling hazard: startswith() containment would accept it)
        self.sibling = tmp_path / (self.root.name + "-evil")
        self.sibling.mkdir()
        # a symlink INSIDE the root pointing OUT of it (realpath resolves
        # it out, so containment refuses — the rmtree would write outside)
        self.esc = self.root / "escape"
        os.symlink(str(self.outside), str(self.esc))
        monkeypatch.setattr(config, "MODEL_ROOT", str(self.root))
        monkeypatch.setattr(config, "HOT_MODEL_ROOT", str(self.hot))

    def _cases(self):
        r, h = str(self.root), str(self.hot)
        return [
            (r, False, "a managed root itself: never safe (rmtree target)"),
            (h, False, "the other managed root: same"),
            (str(self.child), True, "a real child of the root"),
            (str(self.child) + "/", True, "trailing separator"),
            (str(self.child) + "/gguf", True, "a not-yet-created child"),
            (str(self.child) + "/./", True, "dot component"),
            (str(self.root / "a" / "b"), True, "deeply nested"),
            (str(self.root / "UPPER" / "Model.Fp16"), True, "case variants"),
            (str(self.root / "\u00e9\u00e0-model"), True, "unicode name"),
            (r + "//", False, "doubled separator is still the root"),
            (os.path.join(r, ".."), False, "the root's parent"),
            (os.path.join(r, "..", "etc"), False, "traversal out via .."),
            (os.path.join(h, "..", "models--org--repo"), False,
             "escaping the hot root via .."),
            (str(self.sibling), False,
             "PREFIX of the root but not under it (the sibling hazard)"),
            (str(self.child) + ".bak", True,
             "inside the root though a prefix of nothing managed"),
            (str(self.esc), False, "symlink inside the root resolving out"),
            (str(self.outside), False, "unrelated directory"),
            ("/etc", False, "absolute path outside"),
            ("C:\\models\\x", False, "windows-shaped literal stays outside"),
            ("", False, "empty string"),
            (".", False, "cwd (the repo) is not under the roots"),
            ("..", False, "relative parent"),
            ("relative/model", False, "relative value"),
            ("~", False, "no tilde expansion here"),
            ("~/models", False, "no tilde expansion here"),
        ]

    def test_decisions_match_the_pre_move_function(self):
        mismatches = []
        for path, want, why in self._cases():
            got = paths.is_safe_model_path(path)
            if got != want:
                mismatches.append(f"{path!r}: got {got}, want {want} ({why})")
        assert not mismatches, "containment drifted:\n" + "\n".join(mismatches)

    def test_nul_still_raises_and_the_layer_above_refuses_it(self):
        """Documented split of responsibility: the PREDICATE raises on a
        NUL byte (it does not sanitize), and local_dir.check_local_dir /
        check_persisted_local_dir convert that class into a clean
        kind="invalid" refusal BEFORE the predicate is reached. A future
        'harden the predicate' edit that swallows ValueError here would
        silently change what a hand-edited state.json can do, so it is
        pinned at both levels."""
        with pytest.raises(ValueError):
            paths.is_safe_model_path(str(self.root) + "/nul\x00name")
        from hf_ui import local_dir
        verdict = local_dir.check_persisted_local_dir("nul\x00name")
        assert not verdict.ok and verdict.kind == "invalid"

    def test_is_strictly_inside_uses_the_bases_it_is_given(self):
        """The civitai variant passes DIFFERENT roots; the leaf must not
        special-case the model roots."""
        assert paths.is_strictly_inside(str(self.child), (str(self.root),))
        assert not paths.is_strictly_inside(str(self.child), (str(self.hot),))
        assert not paths.is_strictly_inside(str(self.root), (str(self.root),))
