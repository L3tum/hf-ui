"""Equivalence pin: hf_ui.gguf._faithful_regex == glob.translate (3.13+).

gguf.py must not call glob.translate directly: it is new in Python 3.13,
while the Docker base image (python:3.12-slim-bookworm) and the CI
`test` leg run 3.12 — a direct call crashed the container at import
(CI run 51ef9cc: AttributeError: module 'glob' has no attribute
'translate'). _faithful_regex vendors translate's segment assembly for
the include_hidden=True / seps="/" branch instead.

On 3.13+ the stdlib is available as the oracle, so this pin asserts
BYTE-IDENTICAL regex strings over every LINK_SPECS pattern that goes
through the faithful path plus a mini-grammar of the dialect (literal
segments, inline '*' runs, '*' and '**' segments — every construct the
mirror handles; '?' / '[' stay with _legacy_regex, which never called
translate). On 3.12 the oracle is absent (skip), but _faithful_regex is
still exercised there at gguf import time and by the whole gguf suite.
"""
import glob
import sys

import pytest

from hf_ui.gguf import LINK_SPECS, _faithful_regex, _translate_faithful

needs_oracle = pytest.mark.skipif(
    sys.version_info < (3, 13),
    reason="glob.translate (the oracle) is new in Python 3.13",
)


def _corpus() -> list[str]:
    pats: list[str] = []
    for _name, primary, fallback in LINK_SPECS:
        for group in (primary, fallback):
            for p in group:
                p = p.lower()
                if "/" in p and _translate_faithful(p) and p not in pats:
                    pats.append(p)
    segs = ["a", "a-b.c", "*.gguf", "x*y", "a**b", "*", "**"]
    for depth in (1, 2, 3):
        def build(n: int, prefix: str) -> None:
            if n == 0:
                if prefix not in pats:
                    pats.append(prefix)
                return
            for s in segs:
                build(n - 1, f"{prefix}/{s}" if prefix else s)
        build(depth, "")
    return pats


CORPUS = _corpus()


@needs_oracle
@pytest.mark.parametrize("pattern", CORPUS)
def test_faithful_regex_matches_glob_translate(pattern: str) -> None:
    assert _faithful_regex(pattern) == glob.translate(
        pattern, recursive=True, include_hidden=True, seps="/"
    )


def test_corpus_covers_every_construct() -> None:
    """Guard against the corpus silently shrinking to nothing (the pin
    would vacuously pass on 3.12 where it is skipped anyway)."""
    assert len(CORPUS) >= 200
    assert any("**" in p for p in CORPUS)
    assert any(p.count("/") >= 2 for p in CORPUS)
