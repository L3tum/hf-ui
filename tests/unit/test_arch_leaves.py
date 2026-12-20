"""Structural pins for the architecture the themed project-wide review
asked for (Arch #5/#6/#2, Ponytail S2).

These are NOT behaviour tests — every moved behaviour has its own
behavioural pin elsewhere (test_paths_leaf.py, test_ttlcache.py,
test_dest_dir_api.py, test_local_dir_policy.py). What lives here is the
shape that made those moves worth doing, because a shape fix silently
un-fixes itself the moment someone appends the next 150 lines:

  * the policy leaves stay leaves (nothing below imports upward);
  * no module reaches into another by underscore-prefixed name;
  * a route handler stays a renderer, not an operation body.
"""
import ast
import pathlib
import re

import hf_ui

ROOT = pathlib.Path(hf_ui.__file__).parent
SERVER_SRC = (ROOT / "server.py").read_text(encoding="utf-8")

# ponytail: 110 is today's ceiling + headroom, not an aspiration. The
# largest handler is sse_events (streaming plumbing: headers, queue
# subscribe, heartbeat, finally-unsubscribe); the operation bodies the
# review flagged were 190-207 lines (set_local_dir before Arch #2, the
# add route before Arch Major-2). A budget set where the defect was
# would have been a tautology; one tighter than today's real max would
# be a lie. Raising it is a legitimate choice — do it in this file,
# with a reason, and the diff shows the drift.
ROUTE_HANDLER_LINE_BUDGET = 110


def _route_handlers(src: str):
    """(name, lines) for every @app.<verb> decorated function."""
    out = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            fn = dec.func if isinstance(dec, ast.Call) else dec
            name = getattr(fn, "attr", None) or getattr(fn, "id", "")
            if name in ("get", "post", "put", "delete", "api_route",
                        "middleware", "exception_handler"):
                out.append((node.name, node.end_lineno - node.lineno + 1))
                break
    return out


def test_no_route_handler_grows_into_an_operation_body():
    """Arch Major-2 / Ponytail S2 (themed review): a route body that
    holds 190 lines of policy is why add_model.py and set_local_dir.py
    exist. The budget is checked AST-side (docstring included, so the
    rationale can't be used to smuggle length past a line count of the
    code alone)."""
    over = [(n, ln) for n, ln in _route_handlers(SERVER_SRC)
            if ln > ROUTE_HANDLER_LINE_BUDGET]
    assert not over, (
        f"route handlers over {ROUTE_HANDLER_LINE_BUDGET} lines: {over} — "
        "move the operation core into a module (add_model.add_one / "
        "set_local_dir.set_local_dir_one are the patterns) and keep the "
        "route rendering HTTP + audit")


def test_set_local_dir_route_is_a_renderer_of_its_core():
    """The specific regression this review cares about: the route keeps
    only lookup + rendering. A refactor that inlines the gates back would
    re-introduce the HTTP-shaped-policy-in-a-route defect AND the need to
    reach into local_dir by private name."""
    handlers = dict(_route_handlers(SERVER_SRC))
    assert handlers.get("set_local_dir", 999) < 60, handlers
    assert "set_local_dir_one(" in SERVER_SRC
    assert "from .set_local_dir import set_local_dir_one" in SERVER_SRC


def test_no_module_imports_another_s_underscore_names():
    """Ponytail S2 (themed review): hf_ui.server imported the
    underscore-prefixed `_remove_hot_local_dir_artifact` out of
    hf_ui.local_dir, sources/huggingface.py and auth.py did the same
    (`_scrub`) — an underscore import is a module saying "I know your
    internals". All three were the SAME primitive the owning module
    wanted to share, so the honest fix was the rename (the
    `_remove_...` one was already tracked in tests/README.md as
    'Arch M2 / Lint M1'), not a second implementation.

    AST-side, so a paren-wrapped member list is caught the same way as a
    one-liner (a line-regex misses `from .sizes import _x`)."""
    offenders = []
    for mod in sorted(ROOT.rglob("*.py")):
        for node in ast.walk(ast.parse(mod.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom):
                continue
            if not (node.level or (node.module or "").startswith("hf_ui")):
                continue
            for alias in node.names:
                if alias.name.startswith("_"):
                    offenders.append(
                        f"{mod.name}:{node.lineno} from "
                        f"{node.module or '.'} import {alias.name}")
    assert not offenders, (
        f"underscore-prefixed cross-module imports: {offenders} — make the "
        "primitive public in its owning module (or inline it there); do "
        "not duplicate it and do not reach in by private name")


def _local_import_targets(path: pathlib.Path) -> set[str]:
    """Top-level sibling modules `path` imports, by AST (a regex here
    would have to match four spellings and gets the escaping wrong):
    `from .jobs import x`, `from . import jobs`, `from hf_ui.jobs import x`
    and `from hf_ui import jobs` all yield "jobs"."""
    targets: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "hf_ui" and len(parts) > 1:
                    targets.add(parts[1])
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.module:              # from .jobs import x
                targets.add(node.module.split(".")[0])
            if node.module == "hf_ui":                  # from hf_ui import x
                targets.update(a.name for a in node.names)
            if node.level and not node.module:          # from . import x
                targets.update(a.name for a in node.names)
    return targets


def test_the_policy_leaves_do_not_import_upward():
    """Arch #5's leaf claim, generalized: the modules the review pushed
    to the bottom of the graph must not gain an edge back upward — one
    cycle and the "safe to import from jobs, sources and routes alike"
    promise is dead. (The behavioural half of the same promise:
    test_paths_leaf.py.)"""
    forbidden = {"server", "add_model", "set_local_dir", "discovery",
                 "workflows", "jobs", "reconcile", "update_checks",
                 "sources"}
    for leaf in ("paths.py", "local_dir.py", "ttlcache.py", "util.py",
                 "records.py", "audit.py", "config.py"):
        gained = _local_import_targets(ROOT / leaf) & forbidden
        assert not gained, f"{leaf} gained an upward edge to {gained}"


def test_local_dir_module_stays_policy_only():
    """H1's separation (documented in local_dir.py's own docstring): the
    CHECKS live there, the WORDING lives at the sites. If a status code
    or a user-facing sentence creeps in, a job-time site can no longer
    render the same verdict in operational language."""
    src = (ROOT / "local_dir.py").read_text(encoding="utf-8")
    code = "\n".join(line for line in src.splitlines()
                     if not line.strip().startswith("#"))
    assert not re.search(r"status_code\s*=\s*4\d\d", code), \
        "an HTTP status code in the policy module: render it at the site"
    assert "HTTPException" not in code and "JSONResponse" not in code
