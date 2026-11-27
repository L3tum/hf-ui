"""Source registry: source id -> ModelSource instance."""
from .base import CIVITAI_BASES, ModelSource
from .civitai import CivitaiSource
from .huggingface import HuggingFaceSource
from .torrent import TorrentSource

SOURCES = {
    "huggingface": HuggingFaceSource(),
    "civitai.com": CivitaiSource(CIVITAI_BASES["civitai.com"], "civitai.com"),
    "civitai.red": CivitaiSource(CIVITAI_BASES["civitai.red"], "civitai.red"),
    "torrent": TorrentSource(),
}


def get_source(source_id: str) -> ModelSource:
    src = SOURCES.get(source_id)
    if src is None:
        raise ValueError(f"unknown source: {source_id}")
    return src
