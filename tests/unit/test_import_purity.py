"""Arch #8 (themed review, Medium): import purity + lifespan startup logging.

The defect: hf_ui/server.py used to run ``logging.basicConfig(...)`` and
``logbuf.install()`` AT MODULE IMPORT — so merely importing the app
object (uvicorn/gunicorn workers, a test, ``python -c
"import hf_ui.server"``, any tool that introspects the app) reconfigured
the HOST process's ROOT LOGGER and hijacked stdout/stderr. Both now run
at app lifespan startup (hf_ui/server.py ``_configure_logging()``,
called from ``_lifespan``; idempotent), and the module import leaves
host process state as it found it.

WHY A FRESH SUBPROCESS: an in-process assertion here is proven by
whichever test imported hf_ui.server FIRST (and, once ANY lifespan has
booted in the session, the process-wide logging state is already
mutated — a dirty import would "pass" too). Only a fresh interpreter
measures the import itself.

The companion contract (the startup WARNINGS now belong to lifespan
startup, not import) is pinned in tests/api/test_oidc_auth.py
``TestStartupWarning``; the runner-slot states (b)/(c) that Arch #8
added alongside are pinned in tests/api/test_error_envelope.py.
"""
import logging
import os
import subprocess
import sys

from fastapi.testclient import TestClient

from hf_ui import logbuf, server

_REPO_ROOT = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))

# Runs in a fresh interpreter: snapshots the exact objects a pure import
# must leave alone, imports the subject, re-snapshots, and self-reports.
_IMPORT_PROBE = """
import logging
import sys

from hf_ui import logbuf as _lb

root = logging.getLogger()
hf = logging.getLogger("hf_ui")


def snap():
    return {
        "root_handlers": list(root.handlers),
        "root_filters": [list(h.filters) for h in root.handlers],
        "root_level": root.level,
        "stdout": sys.stdout,
        "stderr": sys.stderr,
        "rings": [h for h in hf.handlers
                  if isinstance(h, _lb.RingBufferHandler)],
    }


before = snap()
import hf_ui.server  # noqa: F401  <- the measured import
after = snap()

problems = []
if len(before["root_handlers"]) != len(after["root_handlers"]):
    problems.append("root handler LIST changed size")
for i, (a, b) in enumerate(zip(before["root_handlers"],
                               after["root_handlers"])):
    if a is not b:
        problems.append(f"root handler {i} replaced")
    elif before["root_filters"][i] != after["root_filters"][i]:
        problems.append(f"root handler {i} filters mutated")
if before["root_level"] != after["root_level"]:
    problems.append("root logger level changed")
if before["stdout"] is not after["stdout"]:
    problems.append("sys.stdout object replaced")
if before["stderr"] is not after["stderr"]:
    problems.append("sys.stderr object replaced")
if before["rings"] != after["rings"]:
    problems.append("RingBufferHandler attached to the hf_ui logger")
print("IMPORT-PURE" if not problems else "IMPURE: " + "; ".join(problems))
"""

# Fresh interpreter + ONE real lifespan boot (the same _lifespan uvicorn
# drives): the root logger must end up configured exactly as the old
# import-time basicConfig left it — one plain StreamHandler on the root
# logger, INFO level, and the startup warning rendered WITH the
# basicConfig format (a bare lastResort print would lack the level/name
# prefix, so the prefix is the proof the root logger was configured).
_BOOT_PROBE = """
import logging
from fastapi.testclient import TestClient

import hf_ui.server as s

root = logging.getLogger()
with TestClient(s.app):
    plain = [h for h in root.handlers if type(h) is logging.StreamHandler]
    print("ROOT|%d|%d" % (len(plain), root.level))
"""


def _run(probe: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", probe],
                          cwd=_REPO_ROOT, capture_output=True,
                          text=True, timeout=60)


def test_importing_the_app_leaves_the_host_process_untouched():
    """Arch #8: `import hf_ui.server` in a fresh subprocess must not
    touch the root logger's handler LIST (same objects, same order),
    must not add filters to a pre-existing root handler, must not move
    the root level, must not replace the sys.stdout / sys.stderr
    objects, and must not attach the ring-buffer handler. Contract
    move pinned in the same breath: the no-auth startup warning must
    NOT print on a bare import anymore (it is a LIFESPAN-startup
    warning — TestStartupWarning boots the lifespan to see it)."""
    proc = _run(_IMPORT_PROBE)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "IMPORT-PURE", proc.stdout
    # The silence half of the same contract: importing is not running.
    assert proc.stderr.strip() == "", \
        f"a bare import printed:\n{proc.stderr}"
    assert "WITHOUT authentication" not in proc.stderr


def test_lifespan_startup_configures_root_logging_once():
    """Arch #8: the basicConfig that moved out of import still runs at
    startup — a fresh process that boots the lifespan once gets
    exactly ONE plain root StreamHandler + INFO level, and the startup
    warning lands in the root handler with the configured format (so
    the CLI and Docker/uvicorn startup logs are unchanged)."""
    proc = _run(_BOOT_PROBE)
    assert proc.returncode == 0, proc.stderr
    assert "ROOT|1|20" in proc.stdout, proc.stdout
    assert "WITHOUT authentication" in proc.stderr
    assert "WARNING hf_ui.server:" in proc.stderr, \
        "the warning must render through the lifespan's basicConfig " \
        "format, not logging.lastResort's bare print"


def test_second_startup_does_not_double_attach_anything():
    """Arch #8 idempotence, in-process: two lifespan cycles in one
    process must not double-add anything — at most one
    _LogInjectionFilter per handler, exactly one RingBufferHandler on
    the "hf_ui" logger — and the ring buffer must still be what
    /api/logs serves (logbuf.snapshot is that route's data source)."""
    root = logging.getLogger()
    hf_logger = logging.getLogger("hf_ui")

    with TestClient(server.app):
        pass
    with TestClient(server.app):
        # Handler-level filter attachment survived startup (re-pins the
        # tests/api/test_round7_pins.py attachment contract in a
        # lifespan-ordered way: it can only hold AFTER startup now).
        assert any(isinstance(f, server._LogInjectionFilter)
                   for h in root.handlers for f in h.filters), \
            "startup must attach _LogInjectionFilter to root handlers"
        for h in root.handlers + hf_logger.handlers:
            n = sum(isinstance(f, server._LogInjectionFilter)
                    for f in h.filters)
            assert n <= 1, \
                f"second startup double-added filters on {h!r}: {n}"
        rings = [h for h in hf_logger.handlers
                 if isinstance(h, logbuf.RingBufferHandler)]
        assert len(rings) == 1, \
            f"ring handler must be attached exactly once: {rings}"

        logbuf.clear()
        logging.getLogger("hf_ui.import_purity").info("after-two-boots")
        entries, _last = logbuf.snapshot(0)
        assert any(e["msg"] == "after-two-boots" for e in entries), \
            "the ring buffer installed at startup must still capture"
