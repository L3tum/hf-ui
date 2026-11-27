"""Leaf helpers shared across modules.

This module deliberately has NO internal imports so it can be imported
from anywhere (stats, sources/...) without circular-import risk — this is
why the formerly byte-identical `_dir_size` copies and the cross-module
private reach-ins (`stats._dir_size`, `stats._iso`) live here now
(Linting M1 + Ponytail D1/N5).
"""
import os
from datetime import datetime


def dir_size(path: str) -> int:
    """Sum of regular-file sizes under `path` (0 when missing/unreadable)."""
    total = 0
    if not path or not os.path.isdir(path):
        return 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            p = os.path.join(root, f)
            try:
                if os.path.isfile(p):
                    total += os.path.getsize(p)
            except OSError:
                pass
    return total


def iso_value(v) -> str | None:
    """datetime -> ISO string; None passes through; anything else str()."""
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.isoformat()
    return str(v)
