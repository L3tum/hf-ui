"""Source registry: source id -> ModelSource instance."""
from .base import CIVITAI_BASES, ModelSource
from .civitai import CivitaiSource
from .huggingface import HuggingFaceSource

# R6-D2: intentionally no "torrent" entry — the add route 400s for
# source="torrent" (planned) before any registry lookup, so the entry was
# unreachable. The planned approach now lives in the README's Torrent
# feature bullet (the former sources/torrent.py was deleted in round 7 —
# Ponytail D2), keeping the slot documented but unregistered.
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
