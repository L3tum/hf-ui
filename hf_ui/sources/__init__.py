"""Source registry: source id -> ModelSource instance."""
from .base import CIVITAI_BASES, ModelSource
from .civitai import CivitaiSource
from .huggingface import HuggingFaceSource

# R11-PonytailD4: source ids are registered here only when implemented;
# an unregistered id gets the add route's generic "unknown source" 400.
SOURCES = {
    "huggingface": HuggingFaceSource(),
    # N8 (round-12 pass re-review): derive the Civitai entries from
    # CIVITAI_BASES — the base-host registry is the single source of
    # truth for "which Civitai hosts exist"; pre-N8 both lists had to
    # be updated together when a host was added.
    **{host: CivitaiSource(url) for host, url in CIVITAI_BASES.items()},
}


def get_source(source_id: str) -> ModelSource:
    """Registry lookup by source id (e.g. 'huggingface', 'civitai.com').

    Raises ValueError for an unknown id — the job-layer wrappers turn
    that into status='error' with a readable message (the
    unknown-source settle class, R12-BugsL2)."""
    src = SOURCES.get(source_id)
    if src is None:
        raise ValueError(f"unknown source: {source_id}")
    return src
