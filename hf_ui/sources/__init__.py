"""Source registry: source id -> ModelSource instance."""
from .base import CIVITAI_BASES, ModelSource
from .civitai import CivitaiSource
from .huggingface import HuggingFaceSource

# R11-PonytailD4: source ids are registered here only when implemented;
# an unregistered id gets the add route's generic "unknown source" 400.
SOURCES = {
    "huggingface": HuggingFaceSource(),
    "civitai.com": CivitaiSource(CIVITAI_BASES["civitai.com"]),
    "civitai.red": CivitaiSource(CIVITAI_BASES["civitai.red"]),
}


def get_source(source_id: str) -> ModelSource:
    src = SOURCES.get(source_id)
    if src is None:
        raise ValueError(f"unknown source: {source_id}")
    return src
