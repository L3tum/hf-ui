"""All paths and settings, from env vars with container defaults.

Arch Minor 4: no HF_HOME env mutation here anymore — the cache location
is pinned per call via cache_dir= (see HuggingFaceSource.start_download
for the cold root, make_hot for the hot root), so import order no
longer matters.
"""
import os


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


MODEL_ROOT = _env("MODEL_ROOT", "/models")
HOT_MODEL_ROOT = _env("HOT_MODEL_ROOT", "/hot_models")

# Cold HF home: HF_HOME_COLD wins; otherwise honor an existing HF_HOME
# (the old compose file sets HF_HOME=/models/huggingface/.cache); otherwise
# the default under MODEL_ROOT.
HF_HOME_COLD = _env(
    "HF_HOME_COLD",
    _env("HF_HOME", os.path.join(MODEL_ROOT, "huggingface", ".cache")),
)
HF_HOME_HOT = _env("HF_HOME_HOT", os.path.join(HOT_MODEL_ROOT, "huggingface", ".cache"))

HF_TOKEN = _env("HF_TOKEN", "")
CIVITAI_API_KEY = _env("CIVITAI_API_KEY", "")

# Optional HTTP Basic auth for the whole app. When both are unset the app
# runs unauthenticated (LAN tool) and logs a warning at startup.
HF_UI_USERNAME = _env("HF_UI_USERNAME", "")
HF_UI_PASSWORD = _env("HF_UI_PASSWORD", "")

STATE_FILE = _env("STATE_FILE", os.path.join(MODEL_ROOT, ".hf-ui", "state.json"))

CIVITAI_DIR_COLD = os.path.join(MODEL_ROOT, "civitai")
CIVITAI_DIR_HOT = os.path.join(HOT_MODEL_ROOT, "civitai")

# Arch Medium-3 (round-13 review): the ONE concurrency budget for
# synchronous remote-call paths — check_one's semaphore (server.py),
# the add/import remote-lookup semaphore (server.py), and the check-all
# nested pool (workflows.py) all use this width. Deliberately NOT an env
# var: the width is a documented accepted-risk decision
# (docs/SECURITY.md "Synchronous update-check cap"), not a knob.
MAX_CONCURRENT_REMOTE_CALLS = 4

# Arch Minor 4: the cache location is pinned per call via cache_dir=
# (HuggingFaceSource.start_download -> cold root, make_hot -> hot root);
# there is deliberately no process-wide HF_HOME env mutation here.


def reserved_model_paths() -> list[str]:
    """hf-ui's own infrastructure sub-paths under the managed roots.

    L-NEW-2: a model's `local_dir` must never resolve into these — a
    malicious repo's file names could otherwise scatter files into the
    state dir / civitai root (latent write primitive). The hot-side
    equivalents are reserved too, because snapshot_download would
    scatter repo-controlled names into $HOT_MODEL_ROOT/civitai and
    $HF_HOME_HOT, and make_hot's copytree(dirs_exist_ok=True) would
    merge them (review High #4).

    R8-ArchM2: moved from server.py (public) so the JOB layer can
    re-check the same paths (start_download / start_delete) — the
    route-time check alone is bypassed by a hand-edited state.json."""
    return [CIVITAI_DIR_COLD,             # $MODEL_ROOT/civitai
            os.path.dirname(STATE_FILE),  # $MODEL_ROOT/.hf-ui
            HF_HOME_COLD,                 # cold HF cache
            CIVITAI_DIR_HOT,             # $HOT_MODEL_ROOT/civitai
            HF_HOME_HOT]                 # hot HF cache


def is_reserved_model_path(path: str) -> bool:
    """L-NEW-2 / R8-ArchM2: True when `path` (resolved) equals one of
    reserved_model_paths() or is nested inside it (prefix-with-os.sep,
    so e.g. $MODEL_ROOT/civitaix is NOT a match)."""
    rp = os.path.realpath(path)
    for root in reserved_model_paths():
        rbase = os.path.realpath(root)
        if rp == rbase or rp.startswith(rbase + os.sep):
            return True
    return False
