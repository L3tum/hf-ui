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
import logging
import os

import pytest

from hf_ui import config
from hf_ui.gguf import LINK_SPECS, _find_first_match, normalize_gguf_folders


@pytest.fixture()
def gguf_root(tmp_path, monkeypatch):
    """Point $MODEL_ROOT at a temp root and return its gguf dir."""
    root = tmp_path / "models"
    (root / "gguf").mkdir(parents=True)
    monkeypatch.setattr(config, "MODEL_ROOT", str(root))
    return root / "gguf"


def _link_spec(name):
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
