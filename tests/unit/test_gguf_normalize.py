"""Round-14 review: GGUF folder normalization (script parity for the old
download script's link_gguf_subfolders).

Pins the shared semantics: case-insensitive matching, sorted-first
determinism, symlink candidates excluded, relative targets, subdir
patterns anchored at the model dir, embedding-as-fallback (the script
overwrote a matched main-model link with the embedding link — fixed),
real files at a destination never clobbered, idempotent re-runs. Plus
the Perf MEDIUM-2 (themed project-wide review) performance pin:
exactly ONE os.walk per model dir during a normalize run.
"""
import fnmatch
import logging
import os
import re
from itertools import product

import pytest

from hf_ui import config, gguf
from hf_ui.gguf import LINK_SPECS, _find_first_match, normalize_gguf_folders


@pytest.fixture()
def gguf_root(tmp_path, monkeypatch):
    """Point $MODEL_ROOT at a temp root and return its gguf dir."""
    root = tmp_path / "models"
    (root / "gguf").mkdir(parents=True)
    monkeypatch.setattr(config, "MODEL_ROOT", str(root))
    return root / "gguf"


def _link_spec(name):
    """The (link_name, primary_patterns, fallback_patterns) entry for
    `name`; KeyError if the link table no longer defines it (a rename
    must break these pins, not silently test nothing)."""
    return next(s for s in LINK_SPECS if s[0] == name)


def test_main_model_and_config_files(gguf_root):
    """The headline case: a folder with one main quant + config files gets
    model.gguf; no mmproj / draft assets -> those report missing."""
    d = gguf_root / "Qwen-27B"
    d.mkdir()
    (d / "Qwen3.8-27B-Q8_0.gguf").write_bytes(b"x")
    (d / "config.json").write_text("{}")

    out = normalize_gguf_folders()

    assert out["linked"] == 1 and out["missing"] == 2
    links = {ln["name"]: ln for ln in out["dirs"][0]["links"]}
    assert links["model.gguf"]["action"] == "linked"
    assert links["model.gguf"]["target"] == "Qwen3.8-27B-Q8_0.gguf"
    assert os.readlink(d / "model.gguf") == "Qwen3.8-27B-Q8_0.gguf", \
        "the link target must be RELATIVE (movable/re-mountable root)"
    assert links["mmproj.gguf"]["action"] == "missing"
    assert links["draft.gguf"]["action"] == "missing"


def test_case_insensitive_matching(gguf_root):
    """find -iname semantics: '*Q*_*.gguf' matches 'QWEN-Q8_0.GGUF'."""
    d = gguf_root / "Model"
    d.mkdir()
    (d / "QWEN-Q8_0.GGUF").write_bytes(b"x")
    rel = _find_first_match(str(d), _link_spec("model.gguf")[1])
    assert rel == "QWEN-Q8_0.GGUF"


def test_sorted_first_match_wins(gguf_root):
    """sort | head -n1 semantics: the sorted-first match is selected, not
    the walk order."""
    d = gguf_root / "Model"
    d.mkdir()
    (d / "B-Q8_0.gguf").write_bytes(b"b")
    (d / "A-Q4_K.gguf").write_bytes(b"a")
    rel = _find_first_match(str(d), _link_spec("model.gguf")[1])
    assert rel == "A-Q4_K.gguf"


def test_symlink_candidates_are_excluded(gguf_root):
    """! -type l semantics: a symlink is never selected as the target
    (linking to a link would be fragile)."""
    d = gguf_root / "Model"
    d.mkdir()
    real = gguf_root / "elsewhere.gguf"
    real.write_bytes(b"x")
    os.symlink(os.path.relpath(real, d), d / "A-Q8_0.gguf")
    (d / "B-Q8_0.gguf").write_bytes(b"b")
    rel = _find_first_match(str(d), _link_spec("model.gguf")[1])
    assert rel == "B-Q8_0.gguf"


def test_subdir_pattern_anchored_at_model_dir(gguf_root):
    """'MTP/*.gguf' matches a DIRECT MTP child only (the script's
    -ipath anchoring); deeper nesting needs 'MTP/**/*.gguf' or the
    bare '*MTP*.gguf' fallback."""
    d = gguf_root / "Model"
    (d / "MTP").mkdir(parents=True)
    (d / "MTP" / "mtp-q8.gguf").write_bytes(b"x")
    patterns = _link_spec("draft.gguf")[1]
    assert _find_first_match(str(d), patterns) == "MTP/mtp-q8.gguf"
    # Deeper: NOT matched by 'MTP/*.gguf', matched by 'MTP/**/*.gguf'.
    d2 = gguf_root / "Model2"
    (d2 / "MTP" / "sub").mkdir(parents=True)
    (d2 / "MTP" / "sub" / "mtp.gguf").write_bytes(b"x")
    assert _find_first_match(str(d2), patterns[:1]) is None
    assert _find_first_match(str(d2), patterns) == "MTP/sub/mtp.gguf"


def test_embedding_is_fallback_not_overwriter(gguf_root, caplog):
    """The script BUG this fixes: it linked embeddings to 'model.gguf'
    UNCONDITIONALLY, replacing a matched main-model link. Embeddings are
    now a FALLBACK — only consulted when no primary pattern matched.
    The EmbedOnly fixture must match ONLY the fallback pattern (no
    underscore, so '*Q*_*.gguf' cannot match) — a name matching a
    primary pattern too would let this pin pass without the fallback
    branch ever running."""
    d = gguf_root / "Both"
    d.mkdir()
    (d / "Qwen-Q8_0.gguf").write_bytes(b"m")
    (d / "Qwen3-Embedding-Q8_0.gguf").write_bytes(b"e")
    out = normalize_gguf_folders()
    links = {ln["name"]: ln for ln in out["dirs"][0]["links"]}
    assert links["model.gguf"]["target"] == "Qwen-Q8_0.gguf", \
        "the main quant must win over the embedding file"

    # Embedding-only folder still gets a usable model.gguf.
    d2 = gguf_root / "EmbedOnly"
    d2.mkdir()
    (d2 / "Qwen3-Embedding-0.6B.gguf").write_bytes(b"e")
    with caplog.at_level(logging.INFO, logger="hf_ui.gguf"):
        out2 = normalize_gguf_folders()
    entry = next(e for e in out2["dirs"] if e["dir"] == "EmbedOnly")
    links2 = {ln["name"]: ln for ln in entry["links"]}
    assert links2["model.gguf"]["action"] == "linked"
    assert links2["model.gguf"]["target"].endswith("Embedding-0.6B.gguf")
    # Themed review (Tests P1): the fixture previously matched the
    # primary pattern too, so this pin passed without the fallback
    # branch ever running — the fallback log line proves it ran.
    assert "EmbedOnly: model.gguf via fallback pattern" in caplog.text


def test_real_file_at_destination_is_never_clobbered(gguf_root):
    """Deliberate deviation from ln -sfn: a REAL file named model.gguf is
    kept (skipped), not replaced by a symlink."""
    d = gguf_root / "Model"
    d.mkdir()
    (d / "Qwen-Q8_0.gguf").write_bytes(b"x")
    (d / "model.gguf").write_bytes(b"REAL")
    out = normalize_gguf_folders()
    links = {ln["name"]: ln for ln in out["dirs"][0]["links"]}
    assert links["model.gguf"]["action"] == "skipped"
    assert (d / "model.gguf").read_bytes() == b"REAL"


def test_idempotent_rerun_and_retargerting(gguf_root):
    """Re-runs report unchanged links instead of rewriting them; a changed
    file set retargets the link."""
    d = gguf_root / "Model"
    d.mkdir()
    (d / "A-Q8_0.gguf").write_bytes(b"a")
    first = normalize_gguf_folders()
    assert first["linked"] == 1
    second = normalize_gguf_folders()
    assert second["linked"] == 0 and second["unchanged"] == 1

    # New best-match file appears -> the link is retargeted.
    (d / "0-Z-Q8_K_XL.gguf").write_bytes(b"z")
    third = normalize_gguf_folders()
    assert third["linked"] == 1
    assert os.readlink(d / "model.gguf") == "0-Z-Q8_K_XL.gguf"


def test_missing_root_and_non_dir_entries(gguf_root):
    """A missing root is a clean empty summary; files and symlinks at the
    top level are ignored."""
    import shutil
    shutil.rmtree(gguf_root)
    out = normalize_gguf_folders()
    assert out["dirs"] == [] and out["linked"] == 0

    (gguf_root.parent / "gguf").mkdir()
    (gguf_root / "not-a-dir.gguf").write_bytes(b"x")
    os.symlink(".", gguf_root / "linkdir")
    out2 = normalize_gguf_folders()
    assert out2["dirs"] == []


def test_single_walk_per_model_dir(gguf_root, monkeypatch, caplog):
    """Perf MEDIUM-2 (themed project-wide review): normalize_gguf_folders
    must os.walk each model dir EXACTLY ONCE — the candidate list is
    collected once per dir and every link spec (primary + fallback
    set) is matched against it in memory. The old code walked the whole
    tree once per pattern-set consultation (up to six walks per dir).
    The EmbedOnly dir forces the primary-miss arm: model.gguf's
    primary set misses and the fallback set is consulted WITHOUT a
    second walk."""
    import hf_ui.gguf as gguf_mod
    real_walk = os.walk
    walked: list[str] = []

    def counting_walk(top, *args, **kwargs):
        """os.walk passthrough that records each walked dir, so the
        walk-count assertion below measures this run only."""
        walked.append(top)
        return real_walk(top, *args, **kwargs)

    monkeypatch.setattr(gguf_mod.os, "walk", counting_walk)

    d1 = gguf_root / "QuantModel"
    d1.mkdir()
    (d1 / "Qwen-Q8_0.gguf").write_bytes(b"x")
    # No primary-pattern markers (no Q..._ underscore pattern, no
    # mmproj, no MTP): only the model.gguf FALLBACK set can match.
    d2 = gguf_root / "EmbedOnly"
    d2.mkdir()
    (d2 / "Qwen3-Embedding-0.6B.gguf").write_bytes(b"e")

    with caplog.at_level(logging.INFO, logger="hf_ui.gguf"):
        out = normalize_gguf_folders()
    # Both model.gguf links land (one via primary, one via fallback);
    # mmproj + draft are missing in both dirs.
    assert out["linked"] == 2 and out["missing"] == 4
    entry2 = next(e for e in out["dirs"] if e["dir"] == "EmbedOnly")
    assert entry2["links"][0]["action"] == "linked"
    # The fallback log line proves the fallback SET was actually
    # consulted (not merely present) — so its no-extra-walk claim is
    # exercised, not vacuous.
    assert "EmbedOnly: model.gguf via fallback pattern" in caplog.text

    # Exactly ONE walk per model dir — the fallback consultation adds
    # no second walk (the old code took 7 walks over this root).
    assert sorted(walked) == sorted([str(d1), str(d2)])


# ---------------------------------------------------------------------------
# Lint N1 (round-14 lint review): the path-pattern arm of the matcher is
# built with glob.translate() (public since 3.13) instead of the retired
# hand-rolled glob->regex builder. The table below is the equivalence
# proof, so the swap could be written FIRST: every (pattern, name) pair
# is judged by the RETIRED translation (_legacy_decision, kept verbatim
# here as the oracle) and by the live code path (_live_decision), and the
# verdicts must agree — except for the pairs enumerated in
# KNOWN_DIVERGENCES, which are pinned with their exact (old, new) verdict
# so a future change to either arm fails here instead of silently
# changing which GGUF file model.gguf/mmproj.gguf/draft.gguf point at.
#
# Pattern coverage (53): every LINK_SPECS pattern; bare patterns (no '/',
# so the basename arm applies) and path patterns (anchored, matched
# against the path relative to the model dir); '*', '?', '[...]',
# unterminated '[', '**' as final segment / non-final segment / repeated
# segment, '**' inside a segment ('a**b', 'MTP/**x'); leading '/'; empty
# pattern; dot-prefixed segments; case variants ('*.GGUF', 'A/B/C');
# regex-active literals that must stay literal ('+', '{', '\\', ']').
# Name coverage (63): basenames, nested paths, empty segments ('//',
# leading '/'), trailing '/', dot-files, '?'/ '[' in names, names ending
# in '\n' (the anchor case) and the empty name.

MATCH_PATTERNS = (
    # --- bare patterns (no '/'): basename arm, fnmatch, case-insensitive -
    "*", "?", "", "*.gguf", "*.GGUF", "x.gguf", "**", ".hidden.gguf",
    "*Q*_*.gguf", "*NVFP4.gguf", "*UD-Q*.gguf", "*Embedding*.gguf",
    "*mmproj-*.gguf", "*MMProj-*.gguf", "*MTP*.gguf",
    "a?b.gguf", "[a-b]x.gguf", "*[0-9].gguf", "[]a]x", "weird[.gguf",
    "UPPER.Q8_0.GGUF",
    # --- path patterns (contain '/'): anchored arm -
    "MTP/*.gguf", "MTP/**/*.gguf", "MTP/**/x", "MTP/**/**/x", "**/**/x",
    "MTP/**x", "a**b/x", "a/**", "**/**", "**/*.gguf", "**/x", "*/x",
    "*/*.gguf", "MTP/*", "*.*", "/abs/*.gguf", "dots/.hidden",
    ".hid/*.gguf", "sub/dir/f.gguf", "MTP/sub/mtp.gguf", "A/B/C",
    "a?b/x.gguf", "a/b?c/x", "?/x", "a[/]b/x", "[/]x", "weird[/x",
    "MTP/[m]*.gguf", "a+x/y", "{a,b}/*.gguf", "x*/y*",
)

MATCH_NAMES = (
    "", "x.gguf", "X.GGUF", "0.gguf", "a-Q8_0.gguf", "QWEN-Q8_0.GGUF",
    "Qwen3-Embedding-0.6B.gguf", "mmproj-F16.gguf", "MMProj-Q8.gguf",
    ".hidden.gguf", "a?b.gguf", "axb.gguf", "[ab].gguf", "a.gguf",
    "b.gguf", "weird[.gguf", "x.gguf\n", "a\\b", "x/", "/", "//", "a/",
    "/x", "a//b", "sub/x.gguf", "sub/deep/dir/f.gguf",
    "sub/dir/f.gguf\n", "dots/.hidden", "dots/x", "abs/x.gguf",
    "/abs/x.gguf", "UPPER/Q8.GGUF", "upper/q8.gguf", "a+x/y", "a+b/x",
    "{a,b}/z.gguf", "A/B/C", "a?b/x", "axb/x", "[ab]/x", "a/x", "a/b",
    "MTP", "MTP/x", "MTP/x/", "MTP//x", "MTP/a//x", "MTP/x\n",
    "MTP/mtp-q8.gguf", "MTP/mtp-q8.gguf\n", "MTP/mtp.gguf", "MTP/x.gguf",
    "MTP/.hidden.gguf", "MTP/[m]tp.gguf", "MTP/amtpp.gguf", "MTP/sub/x",
    "MTP/a/x", "MTP/sub/deep/x", "mtp/x.gguf", "MTPx/x", "y/y.gguf",
)

# The one thing glob.translate() cannot reproduce: it anchors with \Z,
# the retired builder anchored with '$' (which also matches immediately
# before a trailing newline). This is an anchor difference in the NAME,
# not a construct in the PATTERN, so no hand-rolled arm can absorb it.
# Accepted: candidates come from os.walk over $MODEL_ROOT/gguf and the
# app never creates a name ending in a newline.
KNOWN_DIVERGENCES = {
    ("MTP/*.gguf", "MTP/mtp-q8.gguf\n"): (True, False),
    ("sub/dir/f.gguf", "sub/dir/f.gguf\n"): (True, False),
    ("MTP/**x", "MTP/x\n"): (True, False),
}


def _legacy_decision(pattern: str, rel: str) -> bool:
    """Match verdict under the RETIRED matcher (pre-Lint-N1 gguf.py),
    kept verbatim as the equivalence oracle: a bare pattern is fnmatch'd
    against the lowercased basename; a '/'-pattern is translated by the
    hand-rolled builder (only '*' is magic, a '**' segment becomes
    '.*') and matched against the lowercased relative path."""
    pat = pattern.lower()
    if "/" not in pat:
        return fnmatch.fnmatchcase(os.path.basename(rel).lower(), pat)
    regex = ""
    segments = pat.split("/")
    for i, seg in enumerate(segments):
        if seg == "**":
            regex += ".*"
        else:
            regex += re.escape(seg).replace(r"\*", "[^/]*")
        if i < len(segments) - 1:
            regex += "/"
    return re.compile("^" + regex + "$", re.DOTALL).match(rel.lower()) \
        is not None


def _live_decision(pattern: str, rel: str) -> bool:
    """Match verdict under the CURRENT matcher, through the real code
    path (_compile_pattern + _match_candidates over a one-candidate
    list) — so the table pins shipping behaviour rather than a copy of
    it, and it keeps pinning the dispatch too (bare/None-regex arm vs
    the compiled path arm)."""
    rx = gguf._compile_pattern(pattern)
    entries = [(rel, os.path.basename(rel))]
    return gguf._match_candidates(entries, ((rx, pattern),)) == rel


def test_matcher_corpus_is_big_enough():
    """The equivalence pins are only worth something with real coverage:
    >=25 patterns (the review's floor) including every pattern LINK_SPECS
    actually ships, and no stale entry in KNOWN_DIVERGENCES."""
    assert len(MATCH_PATTERNS) >= 25
    assert len(set(MATCH_PATTERNS)) == len(MATCH_PATTERNS)
    for spec in LINK_SPECS:
        for group in spec[1:]:
            assert set(group) <= set(MATCH_PATTERNS), \
                f"LINK_SPECS pattern missing from the table: {group}"
    all_pairs = set(product(MATCH_PATTERNS, MATCH_NAMES))
    stale = set(KNOWN_DIVERGENCES) - all_pairs
    assert not stale, f"pinned divergence outside the corpus: {stale}"


@pytest.mark.parametrize("pattern", MATCH_PATTERNS)
def test_glob_matcher_matches_the_retired_translator(pattern):
    """Table-driven equivalence (Lint N1): for `pattern`, the live
    matcher and the retired hand-rolled translator return the SAME
    verdict for every name in the corpus, except where a
    KNOWN_DIVERGENCES pin documents the difference."""
    disagree = []
    for name in MATCH_NAMES:
        old = _legacy_decision(pattern, name)
        new = _live_decision(pattern, name)
        want = KNOWN_DIVERGENCES.get((pattern, name))
        if want is not None:
            # Pinned pairs carry their two verdicts, which differ, so
            # this also proves each pin is a LIVE divergence (a pair
            # that stops diverging fails here instead of hiding a
            # future regression).
            assert (old, new) == want, \
                f"{pattern!r} vs {name!r}: pinned {want}, got {(old, new)}"
        elif old != new:
            disagree.append((name, old, new))
    assert not disagree, \
        f"{pattern!r} changed verdicts: {disagree}"


def test_bare_patterns_match_basenames_at_any_depth():
    """The bare/path split survives the swap (the review's CRITICAL
    note): a bare pattern matches the BASENAME at any depth, so it finds
    a draft asset anywhere in the model dir, while a path pattern stays
    anchored there and its single '*' never reaches across a segment."""
    for name in ("x.gguf", "sub/x.gguf", "a/b/c/x.gguf"):
        assert _live_decision("x.gguf", name), name
    assert _live_decision("*MTP*.gguf", "deep/er/MTP-Q8.gguf")
    assert not _live_decision("MTP/*.gguf", "MTP/sub/x.gguf")
    assert _live_decision("MTP/**/*.gguf", "MTP/sub/x.gguf")
    assert not _live_decision("MTP/**/*.gguf", "MTP/x.gguf"), \
        "a '**' segment keeps this app's 'one or more dirs' meaning"
