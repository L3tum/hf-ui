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

# Arch Minor 4: the cache location is pinned per call via cache_dir=
# (HuggingFaceSource.start_download -> cold root, make_hot -> hot root);
# there is deliberately no process-wide HF_HOME env mutation here.
