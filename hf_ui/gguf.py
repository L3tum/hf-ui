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
# fallback is only consulted when NO primary pattern matched). Module
# constants, compiled once at import into _COMPILED_SPECS (Perf
# MEDIUM-2, themed project-wide review).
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


# Constructs the module's path-glob dialect treats as LITERAL but
# fnmatch (and therefore glob.translate) treats as magic.
_LITERAL_IN_PATH_GLOB = re.compile(r"[?\[]")


def _translate_faithful(pat: str) -> bool:
    """True when glob.translate reproduces this module's path-glob
    dialect exactly for `pat` (lowercased, known to contain '/').

    It does not, for three constructs — each of which therefore keeps
    the hand-rolled translation (_legacy_regex):
    - '?' or '[': magic for translate, literal here;
    - a '**' segment that is NOT the last one: translate's means "zero
      or more directories" (it would match a direct MTP child), this
      module's means "one or more". A LAST '**' is '.*' in both, so it
      stays with translate;
    - a segment that is exactly '*': translate needs at least one
      character there, this module allows the empty segment (so '*/x'
      matches '/x')."""
    if _LITERAL_IN_PATH_GLOB.search(pat):
        return False
    segments = pat.split("/")
    return not any(seg == "**" for seg in segments[:-1]) and "*" not in segments


def _legacy_regex(pat: str) -> str:
    """The hand-rolled translation, kept for the constructs
    _translate_faithful rejects: only '*' is magic (a '**' segment ->
    '.*'), every other character is escaped literally.

    Returns a '^...$' pattern string — the '$' anchor is why a candidate
    name ending in a newline matches one extra time versus
    glob.translate's '\\Z' (the one accepted divergence, pinned in
    tests/unit/test_gguf_normalize.py::KNOWN_DIVERGENCES)."""
    regex = ""
    segments = pat.split("/")
    for i, seg in enumerate(segments):
        if seg == "**":
            regex += ".*"
        else:
            regex += re.escape(seg).replace(r"\*", "[^/]*")
        if i < len(segments) - 1:
            regex += "/"
    return "^" + regex + "$"


def _faithful_regex(pat: str) -> str:
    """Translate a faithful-set pattern to a regex string.

    Byte-identical to CPython's glob.translate(pat, recursive=True,
    include_hidden=True, seps="/") — the branch Lint N1 switched this
    module to — but available on Python 3.12 too, where glob.translate
    does not exist (it is new in 3.13; the Docker base image and one CI
    leg run 3.12). The segment assembly below mirrors CPython's
    translate() verbatim (PSF license) with its include_hidden=True
    constants inlined; the per-segment fnmatch._translate call reduces,
    for the faithful set (no '?' / '['), to escaping literals and
    mapping each '*' run to '[^/]*'. Equivalence is pinned on 3.13+ by
    tests/unit/test_glob_translate_compat.py.
    """
    results: list[str] = []
    parts = pat.split("/")
    last = len(parts) - 1
    for idx, part in enumerate(parts):
        if part == "*":
            # one_segment / one_last_segment ('[^/]+' + sep); the
            # faithful gate excludes bare '*' segments, kept for parity.
            results.append("[^/]+/" if idx < last else "[^/]+")
        elif part == "**":
            if idx < last:
                if parts[idx + 1] != "**":
                    results.append("(?:.+/)?")  # any_segments
            else:
                results.append(".*")            # any_last_segments
        else:
            if part:
                piece = re.escape(part).replace(r"\*", "[^/]*")
                # fnmatch merges consecutive '*' into one wildcard.
                while "[^/]*[^/]*" in piece:
                    piece = piece.replace("[^/]*[^/]*", "[^/]*")
                results.append(piece)
            # Separator belongs to the literal branch only: the wildcard
            # pieces above already end with their separator (this is
            # where CPython's translate() appends any_sep — misreading
            # that indentation produced 'a//b' here once).
            if idx < last:
                results.append("/")
    return fr"(?s:{''.join(results)})\Z"


def _compile_pattern(pattern: str) -> re.Pattern[str] | None:
    """Compile one glob pattern against RELATIVE paths.

    A pattern containing '/' matches the path relative to the model dir;
    within it a single '*' stays inside one path segment ("MTP/*.gguf"
    matches only a DIRECT MTP child) while a '**' segment crosses
    segments ("MTP/**/*.gguf" matches any depth under MTP/). A bare
    pattern (no '/') matches the basename at any depth (find -iname).
    Case-insensitive throughout (the script's find -i* flags): the
    pattern is lowered here and the candidate path is lowered by
    _match_candidates before matching.

    The regex comes from _faithful_regex for every pattern
    _translate_faithful accepts, _legacy_regex for the rest — so the
    swap changed no match decision (table-driven equivalence pin:
    tests/unit/test_gguf_normalize.py).
    """
    pat = pattern.lower()
    if "/" not in pat:
        return None   # bare pattern -> matched with fnmatch on the basename
    src = _faithful_regex(pat) if _translate_faithful(pat) else _legacy_regex(pat)
    return re.compile(src, re.DOTALL)


# One compiled entry per pattern: (compiled-regex-or-None, raw pattern).
# A None regex marks a BARE pattern (no '/'), matched with fnmatch on
# the basename — exactly as _compile_pattern documents.
_CompiledPatterns = tuple[tuple[re.Pattern[str] | None, str], ...]


def _compile_patterns(patterns: tuple[str, ...]) -> _CompiledPatterns:
    """Precompile a whole pattern set in one pass.

    The LINK_SPECS tables are module constants, so compiling them on
    every match call — the old per-call _compile_pattern() recost
    inside _find_first_match — was pure waste (Perf MEDIUM-2, themed
    project-wide review)."""
    return tuple((_compile_pattern(p), p) for p in patterns)


# Compiled ONCE at import time, parallel to LINK_SPECS:
# (link_name, compiled primary set, compiled fallback set).
_COMPILED_SPECS: tuple[tuple[str, _CompiledPatterns, _CompiledPatterns], ...] = tuple(
    (name, _compile_patterns(primary), _compile_patterns(fallback))
    for name, primary, fallback in LINK_SPECS
)


def _collect_candidates(dir_path: str) -> list[tuple[str, str]] | None:
    """The ONE walk of `dir_path` (Perf MEDIUM-2, themed project-wide
    review): the sorted [(rel, basename), ...] list of every regular
    non-symlink file under it — exactly the candidate list the old
    code rebuilt inside _find_first_match once PER pattern-set
    consultation (up to six full recursive walks per model dir).

    Returns None when the walk raises OSError mid-enumeration — no
    candidates at all, so every link spec for that dir reports
    "missing", the same observable result as the old per-call
    `except OSError: return None`."""
    entries: list[tuple[str, str]] = []
    try:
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
    return entries


def _match_candidates(entries: list[tuple[str, str]],
                      patterns: _CompiledPatterns) -> str | None:
    """Relative path of the first (sorted) candidate matching any
    pattern, or None.

    Pattern-OUTER / entry-inner loop order, EXACTLY the old
    _find_first_match nested loops: the first entry matching
    patterns[0] wins over any entry matching patterns[1]. Each
    pattern is (regex-or-None, raw-pattern): a None regex is a bare
    pattern matched with fnmatch on the basename."""
    for rx, pattern in patterns:
        for rel, base in entries:
            if rx is not None:
                if rx.match(rel.lower()):
                    return rel
            elif fnmatch.fnmatchcase(base.lower(), pattern.lower()):
                return rel
    return None


def _find_first_match(dir_path: str, patterns: tuple[str, ...]) -> str | None:
    """Relative path of the first (sorted) regular non-symlink file under
    `dir_path` matching any pattern, or None.

    Thin wrapper over the single-walk candidate list
    (_collect_candidates + _match_candidates) — kept because
    tests/unit/test_gguf_normalize.py imports and calls it directly.
    A pattern containing '/' matches against the path relative to
    `dir_path` (anchored, like the script's -ipath); a bare pattern
    matches against the basename at ANY depth (like -iname). Both are
    case-insensitive; see _compile_pattern for the '*' vs '**'
    segment semantics."""
    entries = _collect_candidates(dir_path)
    if entries is None:
        return None
    return _match_candidates(entries, _compile_patterns(patterns))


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
    unhot route): ONE recursive walk per model dir (the candidate
    list) plus in-memory matching against the precompiled
    _COMPILED_SPECS — Perf MEDIUM-2 (themed project-wide review)
    removed the old per-pattern-set re-walks and per-call regex
    recompilation — no remote calls, no job queue needed. Safe to
    re-run any time (idempotent: existing correct links are reported
    "unchanged")."""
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
        # Perf MEDIUM-2 (themed project-wide review): the candidate
        # list is collected ONCE per model dir (a single os.walk), then
        # every link spec is matched against it in memory — the
        # primary pattern set, and the fallback set only if primary
        # matched nothing.
        candidates = _collect_candidates(d)
        for link_name, primary_rx, fallback_rx in _COMPILED_SPECS:
            used_fallback = False
            if candidates is None:
                rel = None   # walk failed -> every spec for this dir is "missing"
            else:
                rel = _match_candidates(candidates, primary_rx)
                if rel is None and fallback_rx:
                    rel = _match_candidates(candidates, fallback_rx)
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
