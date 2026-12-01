"""PLANNED: torrent source. Not implemented yet.

Planned approach
----------------
- Run an aria2c daemon (or libtorrent) inside the container and drive it via
  the JSON-RPC HTTP interface (aria2.addUri / aria2.addTorrent /
  aria2.tellStatus / aria2.remove).
- UI input: a .torrent file URL (or the base64 of the .torrent body).
- Piece-hash verification is done by aria2/libtorrent itself; on
  completion the files are recorded in the same state record shape used
  by the other sources (files[] with name/size_bytes), so make-hot /
  delete fit the existing protocol. check_for_updates is a protocol slot
  (Arch Major 1/3) whose base default is a no-op — a future torrent
  implementation must override it (the old "update-check works
  unchanged" claim is false: torrent records have no remote to poll).
- Files land in $MODEL_ROOT/torrents/<slug>/; make-hot copies them to
  $HOT_MODEL_ROOT/torrents/<slug>/.
"""
from .base import ModelSource


# D1 (Ponytail): the per-method `_NotImplemented()` shims are gone — the
# ModelSource base class raises NotImplementedError from the job methods,
# so a planned-but-unimplemented source just doesn't override them
# (check_for_updates is the one base slot with a no-op default).
class TorrentSource(ModelSource):
    pass   # planned; job methods raise NotImplementedError from the base
