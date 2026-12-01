"""hf-ui: manage model downloads from Hugging Face and Civitai."""

# Arch Minor 4: deliberately docstring-only (no imports). The old
# `from . import config` existed solely to set HF_HOME before
# huggingface_hub was imported anywhere; the cache location is now
# pinned per call via cache_dir=, so nothing has to run at import time.
