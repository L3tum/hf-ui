"""The local_dir policy function itself (H1, themed project-wide
review).

Pins check_local_dir's normalize -> containment -> reserved ->
existence -> non-empty pipeline and find_local_dir_owner's
single-owner scan DIRECTLY (offline — no app import needed beyond the
hf_ui modules). The API-level suites pin the same policy RENDERED as
HTTP (the add route / set-local-dir route / destination-dir import);
this file pins the policy owner so a future site re-assembly cannot
drift from it silently.
"""
import os

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.local_dir import (
    LocalDirVerdict,
    check_local_dir,
    find_local_dir_owner,
)

# ------------------------------------------------------------ normalize

def test_blank_and_none_inputs_are_no_path_ok():
    # No path = nothing to validate (the add-route idiom: an
    # omitted/blank local_dir means cache-mode, not a refusal).
    for raw in ("", "   ", None):
        v = check_local_dir(raw)
        assert v == LocalDirVerdict(None, True, None)
        assert v.path is None and v.ok is True and v.kind is None


def test_relative_input_resolves_under_model_root():
    v = check_local_dir("gguf/foo")
    assert v.path == os.path.join(config.MODEL_ROOT, "gguf", "foo")
    assert v.ok is True and v.kind is None


def test_whitespace_is_stripped():
    target = os.path.join(config.MODEL_ROOT, "pad")
    v = check_local_dir("   " + target + "   ")
    assert v.path == target
    assert v.ok is True and v.kind is None


# ---------------------------------------------------------- containment

def test_containment_refuses_outside_paths():
    v = check_local_dir("/etc/passwd")
    assert not v.ok and v.kind == "containment"
    assert v.path == "/etc/passwd"


def test_containment_refuses_the_roots_themselves():
    # Strict containment: a managed root itself is never a model dir
    # (accepting it would let start_delete() rmtree the whole root).
    for root in (config.MODEL_ROOT, config.HOT_MODEL_ROOT):
        v = check_local_dir(root)
        assert not v.ok and v.kind == "containment", root


def test_path_inside_model_root_is_ok():
    d = os.path.join(config.MODEL_ROOT, "real-subdir")
    os.makedirs(d, exist_ok=True)
    v = check_local_dir(d)
    assert v.ok is True and v.kind is None and v.path == d


# ------------------------------------------------------------- reserved

def test_reserved_subpath_refused():
    # config.is_reserved_model_path(): $MODEL_ROOT/civitai is one of
    # hf-ui's own infrastructure sub-paths (L-NEW-2) — refused even
    # though it passes containment.
    p = os.path.join(config.MODEL_ROOT, "civitai")
    assert config.is_reserved_model_path(p)
    v = check_local_dir(p)
    assert not v.ok and v.kind == "reserved"


# --------------------------------------------------- existence / empty

def test_require_existing_missing_dir():
    v = check_local_dir(os.path.join(config.MODEL_ROOT, "does-not-exist"),
                        require_existing=True)
    assert not v.ok and v.kind == "missing"


def test_require_existing_present_dir():
    d = os.path.join(config.MODEL_ROOT, "exists")
    os.makedirs(d, exist_ok=True)
    v = check_local_dir(d, require_existing=True)
    assert v.ok is True and v.kind is None


def test_require_nonempty_empty_dir():
    d = os.path.join(config.MODEL_ROOT, "empty-dir")
    os.makedirs(d, exist_ok=True)
    v = check_local_dir(d, require_nonempty=True)
    assert not v.ok and v.kind == "empty"


def test_require_nonempty_dir_with_one_file():
    d = os.path.join(config.MODEL_ROOT, "nonempty-dir")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)
    v = check_local_dir(d, require_nonempty=True)
    assert v.ok is True and v.kind is None


def test_existence_is_checked_before_emptiness():
    # The destination-dir import's exact combination (both flags): a
    # non-existent dir is "missing" (not "empty"), pinning the
    # existence-first order.
    v = check_local_dir(os.path.join(config.MODEL_ROOT, "absent"),
                        require_existing=True, require_nonempty=True)
    assert not v.ok and v.kind == "missing"


# ------------------------------------------------ find_local_dir_owner

def test_find_local_dir_owner(temp_store):
    st = temp_store
    d = os.path.join(config.MODEL_ROOT, "shared-dest")
    os.makedirs(d, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--a", source="huggingface", name="org/a",
        repo_id="org/a", status="done", local_dir=d))
    # A record WITHOUT local_dir must be skipped by the scan.
    st.upsert(state_mod.new_record(
        id="org--noldir", source="huggingface", name="org/noldir",
        repo_id="org/noldir", status="done"))
    assert find_local_dir_owner(st, d) == "org--a"
    # exclude_id pointing at the claiming record -> no OTHER owner.
    assert find_local_dir_owner(st, d, exclude_id="org--a") is None
    # A dir nobody claims -> None.
    other = os.path.join(config.MODEL_ROOT, "unclaimed")
    os.makedirs(other, exist_ok=True)
    assert find_local_dir_owner(st, other) is None


def test_find_local_dir_owner_matches_realpath_equality(temp_store):
    """The scan matches on realpath, so a symlink spelling of the same
    dir is the same claim (entry points store the normalized spelling;
    a hand-edited state.json might not)."""
    st = temp_store
    d = os.path.join(config.MODEL_ROOT, "dest")
    os.makedirs(d, exist_ok=True)
    link = os.path.join(config.MODEL_ROOT, "dest-link")
    os.symlink(d, link)
    st.upsert(state_mod.new_record(
        id="org--a", source="huggingface", name="org/a",
        repo_id="org/a", status="done", local_dir=d))
    assert find_local_dir_owner(st, link) == "org--a"
    assert find_local_dir_owner(st, d) == "org--a"
