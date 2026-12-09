"""GGUF folder normalization (parity with the old download script's
`link_gguf_subfolders`).

Every directory directly under ``$MODEL_ROOT/gguf`` gets stable-name
symlinks so llama.cpp-style consumers can point at fixed paths:

- ``model.gguf``  -> the main quantized model (``*Q*_*.gguf`` /
  ``*NVFP4.gguf`` / ``*UD-Q*.gguf``); a folder holding ONLY an
  embedding GGUF gets ``model.gguf`` -> that file (the script linked
  embeddings over the main-model link name, which would have replaced
  a matched main model — fixed here: embeddings are a FALLBACK).
- ``mmproj.gguf`` -> the multimodal projector (``*mmproj-*.gguf`` /
  ``*MMProj-*.gguf``).
- ``draft.gguf``  -> an external drafter / MTP asset, if the repo ships
  one (``MTP/*.gguf`` / ``MTP/**/*.gguf`` / ``*MTP*.gguf``).

Script semantics preserved:
- candidates are regular files only (symlinks are never selected,
  matching the script's ``! -type l``);
- matches are case-insensitive (``find -iname``);
- a pattern containing ``/`` matches the file's path RELATIVE to the
  model dir (``-ipath``), so ``MTP/*.gguf`` only matches a direct
  ``MTP/`` child — deeper nesting needs the ``MTP/**/*.gguf`` pattern;
- the first match in sorted order wins (``sort | head -n1``);
- link targets are RELATIVE (``realpath --relative-to``), so a moved
  or re-mounted model root keeps working.

Deliberate deviation (safer than the script): a destination name that
already exists as a REAL file/directory is skipped, never clobbered
(``ln -sfn`` would have replaced it). An existing symlink pointing at
the same relative target is left untouched (idempotent re-runs report
"unchanged" instead of rewriting).
"""
import contextlib
import fnmatch
import logging
import os
import re

from . import config

log = logging.getLogger("hf_ui.gguf")

# Per-link pattern tables (primary set, then fallback set — the
# fallback is only consulted when NO primary pattern matched).
LINK_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("model.gguf",
     ("*Q*_*.gguf", "*NVFP4.gguf", "*UD-Q*.gguf"),
     ("*Embedding*.gguf",)),
    ("mmproj.gguf",
     ("*mmproj-*.gguf", "*MMProj-*.gguf"),
     ()),
    ("draft.gguf",
     ("MTP/*.gguf", "MTP/**/*.gguf", "*MTP*.gguf"),
     ()),
)


def gguf_root() -> str:
    """The GGUF model root: ``$MODEL_ROOT/gguf`` (the layout the download
    script created)."""
    return os.path.join(config.MODEL_ROOT, "gguf")


def _compile_pattern(pattern: str) -> re.Pattern[str] | None:
    """Compile one glob pattern against RELATIVE paths.

    A pattern containing '/' matches the path relative to the model dir;
    within it a single '*' stays inside one path segment ("MTP/*.gguf"
    matches only a DIRECT MTP child) while a '**' segment crosses
    segments ("MTP/**/*.gguf" matches any depth under MTP/). A bare
    pattern (no '/') matches the basename at any depth (find -iname).
    Case-insensitive throughout (the script's find -i* flags).
    """
    pat = pattern.lower()
    if "/" not in pat:
        return None   # bare pattern -> matched with fnmatch on the basename
    regex = ""
    segments = pat.split("/")
    for i, seg in enumerate(segments):
        if seg == "**":
            regex += ".*"
        else:
            regex += re.escape(seg).replace(r"\*", "[^/]*")
        if i < len(segments) - 1:
            regex += "/"
    return re.compile("^" + regex + "$", re.DOTALL)


def _find_first_match(dir_path: str, patterns: tuple[str, ...]) -> str | None:
    """Relative path of the first (sorted) regular non-symlink file under
    `dir_path` matching any pattern, or None.

    A pattern containing '/' matches against the path relative to
    `dir_path` (anchored, like the script's -ipath); a bare pattern
    matches against the basename at ANY depth (like -iname). Both are
    case-insensitive; see _compile_pattern for the '*' vs '**'
    segment semantics."""
    try:
        entries: list[tuple[str, str]] = []
        for root, dirs, files in os.walk(dir_path):
            dirs.sort()
            for f in sorted(files):
                p = os.path.join(root, f)
                if os.path.islink(p):
                    continue   # script semantics: never link to a symlink
                rel = os.path.relpath(p, dir_path)
                entries.append((rel, os.path.basename(rel)))
        entries.sort()
    except OSError:
        return None
    for pattern in patterns:
        rx = _compile_pattern(pattern)
        for rel, base in entries:
            if rx is not None:
                if rx.match(rel.lower()):
                    return rel
            elif fnmatch.fnmatchcase(base.lower(), pattern.lower()):
                return rel
    return None


def _place_link(dir_path: str, link_name: str, rel_target: str) -> str:
    """Create/replace `dir_path/link_name` -> `rel_target`.

    Returns the action taken:
    - "unchanged": a symlink already pointing at the same target;
    - "skipped":  the destination exists as a REAL file/dir (never
                  clobbered — deliberate deviation from ln -sfn);
    - "linked":   created or retargeted.
    Raises OSError only on real failures of the current attempt."""
    link_path = os.path.join(dir_path, link_name)
    if os.path.islink(link_path):
        if os.readlink(link_path) == rel_target:
            return "unchanged"
    elif os.path.lexists(link_path):
        return "skipped"   # real file/dir at the link name — keep it
    # Atomic-ish replace: symlink to a temp name, then os.replace over
    # the (possibly existing) link name.
    tmp = link_path + ".lnk-tmp"
    with contextlib.suppress(OSError):
        os.unlink(tmp)
    os.symlink(rel_target, tmp)
    os.replace(tmp, link_path)
    return "linked"


def normalize_gguf_folders(root: str | None = None) -> dict:
    """Normalize every direct subdirectory of the GGUF root (script
    parity). Returns a summary dict:

        {"root": <root>,
         "linked": n, "unchanged": n, "skipped": n, "missing": n,
         "dirs": [{"dir": <name>, "links": [{"name", "target", "action"}]}]}

    Synchronous by design (documented exception, same class as the
    unhot route): a local one-level walk plus pattern matching — no
    remote calls, no job queue needed. Safe to re-run any time
    (idempotent: existing correct links are reported "unchanged")."""
    root = root or gguf_root()
    summary = {"root": root, "linked": 0, "unchanged": 0,
               "skipped": 0, "missing": 0, "dirs": []}
    if not os.path.isdir(root):
        log.info("gguf normalize: root missing, nothing to do: %s", root)
        return summary
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d) or os.path.islink(d):
            continue
        entry = {"dir": name, "links": []}
        for link_name, primary, fallback in LINK_SPECS:
            rel = _find_first_match(d, primary)
            used_fallback = False
            if rel is None and fallback:
                rel = _find_first_match(d, fallback)
                used_fallback = True
            if rel is None:
                entry["links"].append(
                    {"name": link_name, "target": None, "action": "missing"})
                summary["missing"] += 1
                continue
            if used_fallback:
                log.info("%s: %s via fallback pattern (no primary match)",
                         name, link_name)
            try:
                action = _place_link(d, link_name, rel)
            except OSError as e:
                log.warning("%s: %s link failed: %s", name, link_name, e)
                entry["links"].append(
                    {"name": link_name, "target": rel, "action": "skipped"})
                summary["skipped"] += 1
                continue
            entry["links"].append(
                {"name": link_name, "target": rel, "action": action})
            summary[action] += 1
            if action == "linked":
                log.info("%s: %s -> %s", name, link_name, rel)
        summary["dirs"].append(entry)
    return summary
