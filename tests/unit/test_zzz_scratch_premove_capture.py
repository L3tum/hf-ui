"""SCRATCH (Arch #5 move): capture is_safe_model_path's decisions over
the hostile corpus against the ORIGINAL implementation
(hf_ui.sources.base) BEFORE the move, to /tmp/hfui_arch5_premove.json.
Deleted after the capture run — never committed."""
import json
import os

from hf_ui import config

OUT = "/tmp/hfui_arch5_premove.json"


def _corpus(tmp_path):
    root = config.MODEL_ROOT
    hot = config.HOT_MODEL_ROOT
    inside = os.path.join(root, "model-a")
    os.makedirs(inside, exist_ok=True)
    os.makedirs(os.path.join(root, "sub"), exist_ok=True)
    os.makedirs(os.path.join(hot, "x"), exist_ok=True)
    os.makedirs(os.path.join(root, "a", "b", "c"), exist_ok=True)
    # symlinks under MODEL_ROOT
    target = os.path.join(root, "symlink-target")
    os.makedirs(target, exist_ok=True)
    link_in = os.path.join(root, "lnk-inside")
    if not os.path.lexists(link_in):
        os.symlink(target, link_in)
    outside = str(tmp_path / "outside-target")
    os.makedirs(outside, exist_ok=True)
    link_out = os.path.join(root, "lnk-outside")
    if not os.path.lexists(link_out):
        os.symlink(outside, link_out)
    link_root = os.path.join(root, "lnk-root")
    if not os.path.lexists(link_root):
        os.symlink(root, link_root)
    return [
        ("traversal_parent_escape", os.path.join(root, "..", "escape")),
        ("traversal_nested", os.path.join(root, "a", "..", "..", "escape2")),
        ("absolute_outside_etc", "/etc"),
        ("absolute_outside_tmp_file", "/tmp/anything"),
        ("root_itself_model", root),
        ("root_itself_hot", hot),
        ("root_itself_trailing_slash", root + "/"),
        ("empty_string", ""),
        ("dot", "."),
        ("dot_slash_inside", root + os.sep + "." + os.sep + "sub"),
        ("dotdot_inside_resolves_to_root",
         os.path.join(root, "sub", "..")),
        ("inside_plain", inside),
        ("inside_hot", os.path.join(hot, "x")),
        ("inside_deep", os.path.join(root, "a", "b", "c")),
        ("symlink_dir_inside_root", link_in),
        ("symlink_dir_outside", link_out),
        ("symlink_to_root_itself", link_root),
        ("prefix_of_root_not_under", root[:-1]),
        ("root_prefix_trick_model", root + "-evil"),
        ("root_prefix_trick_hot", hot + "-evil"),
        ("case_variant_root", root.upper()),
        ("case_variant_inside", os.path.join(root, "SUB")),
        ("nul_byte_mid", os.path.join(root, "a\x00b")),
        ("nul_byte_trailing", root + "\x00"),
        ("unicode_name_inside", os.path.join(root, "モデル-α")),
        ("unicode_name_outside", "/etc/Ünit"),
        ("trailing_slash_inside", inside + "/"),
        ("trailing_double_slash_inside", inside + "//"),
        ("very_long_inside", root + os.sep + "a" * 4096),
        ("very_long_escape", root + os.sep + ("a" * 4096)
         + os.sep + ".." + os.sep + ".." + os.sep + ".."),
        ("relative_bare", "relative/model"),
        ("whitespace_only", "   "),
    ]


def test_capture(tmp_path):
    from hf_ui.sources.base import is_safe_model_path
    out = {}
    for name, p in _corpus(tmp_path):
        try:
            out[name] = "True" if is_safe_model_path(p) else "False"
        except Exception as e:  # noqa: BLE001 — capture, this scratch dies never
            out[name] = f"raise:{type(e).__name__}"
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("\nCAPTURED", OUT, json.dumps(out, indent=1, sort_keys=True))
