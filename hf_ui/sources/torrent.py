"""PLANNED: torrent source. Not implemented yet.

Planned approach
----------------
- Run an aria2c daemon (or libtorrent) inside the container and drive it via
  the JSON-RPC HTTP interface (aria2.addUri / aria2.addTorrent /
  aria2.tellStatus / aria2.remove).
- UI input: a .torrent file URL (or the base64 of the .torrent body).
- Piece-hash verification is done by aria2/libtorrent itself; on completion
  the files are recorded in the same state record shape used by the other
  sources (files[] with name/size_bytes), so make-hot / delete /
  check-update slots work unchanged.
- Files land in $MODEL_ROOT/torrents/<slug>/; make-hot copies them to
  $HOT_MODEL_ROOT/torrents/<slug>/.
"""
from .base import ModelSource


# D1 (Ponytail): the per-method `_NotImplemented()` shims are gone — the
# ModelSource base class already raises NotImplementedError from every
# method, so a planned-but-unimplemented source just doesn't override.
class TorrentSource(ModelSource):
    pass   # planned; every method raises NotImplementedError from the base
