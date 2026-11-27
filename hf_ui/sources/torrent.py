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


class _NotImplemented:
    def __call__(self, *args, **kwargs):
        raise NotImplementedError("torrent support is planned, not yet implemented")


class TorrentSource(ModelSource):
    name = "torrent"
    planned = True

    resolve = _NotImplemented()
    start_download = _NotImplemented()
    start_update = _NotImplemented()
    make_hot = _NotImplemented()
    unhot = _NotImplemented()
    start_delete = _NotImplemented()
    record_size = _NotImplemented()
