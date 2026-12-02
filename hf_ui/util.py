"""Leaf helpers shared across modules.

This module deliberately has NO internal imports so it can be imported
from anywhere (stats, sources/...) without circular-import risk — this is
why the formerly byte-identical `_dir_size` copies and the cross-module
private reach-ins (`stats._dir_size`, `stats._iso`) live here now
(Linting M1 + Ponytail D1/N5).
"""
import os
import re
from datetime import datetime, timezone

# S2: canonical "is this a 40-char lowercase git sha" validator. Pre-fix
# it was defined twice (stats.py + sources/huggingface.py) as
# byte-identical `_SHA_RE` copies — one definition here so the two
# consumers can't drift.
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def now_iso() -> str:
    """UTC now, second-granularity ISO string.

    R6-Arch-1: moved here from state.py — util is the leaf module
    (no internal imports), so sources can stamp timestamps without
    importing the persistence module."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sizekb_to_bytes(file_meta: dict) -> int:
    """S3: Civitai API reports file sizes in KB (float); convert to
    bytes exactly the way every consumer must (*1024, then round to an
    int). Single definition so the update check
    (CivitaiSource.check_for_updates in sources/civitai.py) and the
    import settlement (server.import_discovered) can't drift.
    Missing/zero sizeKB -> 0."""
    return round((file_meta.get("sizeKB") or 0) * 1024)


def dir_size(path: str) -> int:
    """Sum of regular-file sizes under `path` (0 when missing/unreadable).

    Perf L-3: one syscall per file via os.scandir/entry.stat() plus
    (st_dev, st_ino) dedup so hardlinked files count once — the same
    treatment `stats.hf_repo_size` got in Perf F2."""
    total = 0
    if not path or not os.path.isdir(path):
        return 0
    seen = set()
    stack = [path]
    while stack:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                    continue
                if not entry.is_file(follow_symlinks=True):
                    continue
                st = entry.stat()   # follows symlinks (model blob links)
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:
                continue
            seen.add(key)
            total += st.st_size
    return total


def iso_value(v) -> str | None:
    """S2 (round 7): datetime -> ISO string; None passes through.
    Callers pass huggingface_hub datetimes only (repo_info's created_at
    / last_modified) — the old `str(v)` catch-all branch was unreachable
    dead code."""
    if v is None:
        return None
    return v.isoformat()


def scrub_secrets(s: str, secrets) -> str:
    """Replace every truthy secret in `secrets` with "[REDACTED]".

    Arch M3 / Ponytail N3: single owner of the replace loop — `server.
    _scrub` (paths + both keys) and `civitai._redact` (Civitai key) used to
    each carry their own copy with different coverage (drift-prone).
    Kept in util.py because it has no config dependency (callers pass the
    secrets, so this module stays import-safe everywhere)."""
    s = str(s or "")
    for secret in secrets:
        if secret:
            s = s.replace(secret, "[REDACTED]")
    return s
