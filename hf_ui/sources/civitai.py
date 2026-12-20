"""Civitai source, parameterized by base host (civitai.com / civitai.red).

The two hosts expose the identical API v1 with the same model IDs; only the
downloadUrl host differs.
"""
import contextlib
import glob
import hashlib
import json
import logging
import os
import re
import shutil
from collections.abc import Callable
from urllib.parse import urlparse

import requests

from .. import config
from ..paths import is_strictly_inside
from ..records import ModelRecord, record_id_for
from ..util import dir_size, now_iso, part_leftovers, scrub_error, scrub_secrets, sizekb_to_bytes
from .base import (
    CIVITAI_BASES,
    REMOTE_LOOKUP_SEM,
    CandidatesError,
    DiscoverMeasure,
    ImportRefusal,
    ImportServices,
    MalformedUpstreamError,
    ModelSource,
    RemoteLookupError,
    slugify,
)

log = logging.getLogger("hf_ui.civitai")

# M8: one process-wide Civitai HTTP session (connection reuse, HP/F6).
# Public name because it is intentionally shared across modules — the
# update check (CivitaiSource.check_for_updates) runs ON this session
# instead of a second private session for the same API.
session = requests.Session()

# Named timeouts (Lint: magic numbers). The stream read timeout must
# cover a slow network serving a multi-GB file.
_API_TIMEOUT_S = 30
_STREAM_READ_TIMEOUT_S = 1800

# Named constant (Lint: magic numbers). Civitai-specific size-drift
# tolerance for the update check (moved here from stats.py, Arch Major
# 1, value unchanged): sizeKB is a coarse float field, so drift within
# 10 KB is API rounding, not a new version.
SIZE_DRIFT_TOLERANCE_BYTES = 10 * 1024

_URL_RE = re.compile(r"https?://(?:www\.)?civitai\.(?:com|red)/models/(\d+)")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def model_dirname(record: dict) -> str:
    """On-disk dir name of a Civitai record under the cold/hot civitai
    roots: record["civitai_dir"] when present, else the
    {civitai_model_id}-{slugify(name)} fallback that
    CivitaiSource._cold_dir()/_hot_dir() resolve to.

    R12-BugsL4 (round-12 review, Bugs LOW-4): sizes.hot_size() must
    resolve the on-disk dir the SAME way the download path does —
    pre-R12 it read only record["civitai_dir"], so a record missing
    that field (hand-edited state.json) reported a
    permanently-measured-0 hot size even though start_download() wrote
    its bytes to the fallback dir."""
    return (record.get("civitai_dir") or
            f"{record.get('civitai_model_id')}-"
            f"{slugify(record.get('name', ''))}")


def select_version_files(files: list[dict]) -> list[dict]:
    """The file set this tool downloads for a Civitai version — and, by
    design, the SAME set the update check compares against (F1: pre-F1
    the two sides disagreed, so primary + non-primary-Model-file
    versions flagged 'new version' forever). Primary files win; fall
    back to type=="Model" when no file is flagged primary."""
    files = list(files or [])
    primary = [f for f in files if f.get("primary")]
    return primary or [f for f in files if f.get("type") == "Model"]


def version_files_as_records(version: dict) -> list[dict]:
    """R6-S1: the `files` record list for a Civitai version payload —
    [{"name", "api_name", "size_bytes", "sha256"}] — shared by the import
    route (server.import_discovered) and check_for_updates' settle-on-
    first-check (was duplicated verbatim in both). name == api_name
    (the raw API name); the download side sanitizes + dedupes at write
    time. Size/sha come from the API (the same baseline download uses)
    so the first update check compares equal values and does not flag a
    false positive from API sizeKB rounding. Uses select_version_files
    (the shared file-set definition) + util.sizekb_to_bytes (S3)."""
    return [
        {"name": f.get("name"),
         "api_name": f.get("name"),
         "size_bytes": sizekb_to_bytes(f),
         "sha256": (f.get("hashes") or {}).get("SHA256") or None}
        for f in select_version_files(version.get("files", []))
    ]


def version_meta_stamps(model: dict, version: dict) -> dict:
    """R6-S1: the version-meta stamp trio — civitai_version_id +
    remote_version_updated_at + publish_date — shared by
    check_for_updates' settle-on-first-check, start_download and
    server.import_discovered (was triplicated).

    Ponytail S2 (round-12 pass re-review): module level now — it takes
    no `self` and nothing about it is CivitaiSource-specific; this is
    where its sibling helpers (model_dirname, select_version_files,
    version_files_as_records) already live, so the three call sites can
    share it without an instance."""
    return {
        "civitai_version_id": version["id"],
        "remote_version_updated_at": version.get("updatedAt"),
        "publish_date": model.get("createdAt") or version.get("publishedAt"),
    }


def _stream_to(url: str, dest: str, expected_sha256: str | None = None,
               identity: str | None = None) -> None:
    """Stream GET url -> dest (written to dest.part first, then os.replace).

    HP-1: on any failure the RuntimeError carries a redacted message and
    breaks the exception chain (`from None`) so the original requests
    exception — which embeds the full URL including token=... — never
    reaches tracebacks, docker logs, or state.json.

    F3: on ANY failure — including non-HTTP ones (the canonical case is
    OSError/ENOSPC when the disk fills mid-write) — the exception is
    the same redacted RuntimeError. (The `.part` temp file is now
    deliberately KEPT on failure so a retry can resume — see Resume
    below; startup reconciliation still removes stale `.part` files at
    boot, so nothing survives a restart.)

    Resume (multi-GB friendly): when `identity` — a caller-provided
    token for the logical file, e.g. "civitai:<model>:<version>:<file>" —
    is given, a small sidecar `<dest>.part.meta` records {identity,
    sha256}. If a `.part` from a previous attempt exists and its meta
    matches, the download continues with `Range: bytes=<n>-` and
    appends to the existing bytes: `206 Partial Content` confirms the
    server honored the range; `200` (range ignored) restarts from
    byte 0; `416` (nothing left to fetch — a previous attempt wrote
    everything but crashed before the rename) is verified against
    `expected_sha256` when possible and otherwise restarted. The URL
    is deliberately NOT stored in the sidecar (it may carry the API
    token).

    L-NEW-4 (defense-in-depth): when `expected_sha256` (the API's
    SHA256) is given, a running SHA-256 is maintained while writing
    (the resume path hashes the existing prefix first). R6-B3:
    verify-BEFORE-replace — the hasher already holds the complete hash
    when the write loop ends, so checking first costs zero I/O; a
    mismatch deletes the untrustworthy tmp file + `.part.meta`
    sidecar and raises RuntimeError WITHOUT touching `dest`, so a
    pre-existing known-good copy survives (the pre-R6-B3 order
    os.replace'd first and THEN detected the mismatch, leaving corrupt
    bytes at `dest`).

    Security L-1/M-1: the downloadUrl is remote-controlled, so we refuse
    http:// (MITM downgrade). Security M-1 goes further: EVERY hop in
    the redirect chain plus the final URL must be https:// before a
    single byte is read (pre-M-1 only the initial URL was checked and
    the hops were merely LOGGED). A full CDN host allowlist is
    intentionally not done (civitai.red CDNs vary).
    """
    if not url.startswith("https://"):
        # M-1: this raise happens BEFORE any redacting wrapper, and the
        # URL can carry ?token=<CIVITAI_API_KEY> — redact explicitly or
        # the key leaks into tracebacks/docker logs.
        raise RuntimeError(_redact(f"refusing non-HTTPS download URL: {url[:80]}"))
    tmp = dest + ".part"
    meta_path = tmp + ".meta"

    def _meta_matches() -> bool:
        try:
            with open(meta_path) as f:
                m = json.load(f)
        except (OSError, ValueError):
            return False
        return (m.get("identity") == identity
                and m.get("sha256") == expected_sha256)

    resume_from = 0
    headers = None
    if identity and os.path.exists(tmp) and _meta_matches():
        resume_from = os.path.getsize(tmp)
        if resume_from > 0:
            headers = {"Range": f"bytes={resume_from}-"}
    if identity:
        # (Re)written on every attempt so a crash mid-attempt still
        # leaves valid meta for the next one.
        with open(meta_path, "w") as f:
            json.dump({"identity": identity,
                       "sha256": expected_sha256}, f)

    def _fail(e: Exception) -> None:
        # Keep tmp + meta so a retry can Range-resume. (The F3-era
        # "unlink on failure" is superseded by Resume; startup
        # reconciliation still cleans stale .part at boot.)
        raise RuntimeError(_redact(f"download failed: {e}")) from None

    attempt_headers = headers
    try:
        while True:
            with session.get(url, stream=True, headers=attempt_headers,
                              allow_redirects=True,
                              timeout=(_API_TIMEOUT_S,
                                      _STREAM_READ_TIMEOUT_S)) as r:
                if attempt_headers and r.status_code == 416:
                    # .part already holds every byte (previous attempt
                    # finished the write but crashed before rename).
                    # F4: the Civitai API's SHA256 field is UPPERCASE —
                    # compare case-insensitively (same style as the
                    # sha-mismatch check below), or an already-complete
                    # .part never matched and was re-downloaded.
                    if (expected_sha256
                            and _sha256_file(tmp).lower()
                            == str(expected_sha256).lower()):
                        os.replace(tmp, dest)
                        with contextlib.suppress(OSError):
                            os.unlink(meta_path)
                        return
                    log.warning("Range unsatisfiable at offset %d; "
                                "restarting from byte 0", resume_from)
                    resume_from = 0
                    attempt_headers = None
                    continue
                if attempt_headers and r.status_code == 200:
                    # Server ignored the Range header -> restart.
                    log.info("download server ignored Range; restarting "
                             "from byte 0")
                    resume_from = 0
                    attempt_headers = None
                    continue
                r.raise_for_status()
                # Security M-1: verify EVERY hop in the redirect chain plus the
                # final URL is https:// before reading a single byte — a
                # compromised Civitai API response (or a redirecting CDN) could
                # otherwise stream the model from any scheme/host. The pre-M-1
                # check only refused a non-https initial URL and only LOGGED the
                # hops. (Loop var is `target`, not `dest`: `dest` is this
                # function's file-path parameter and would be shadowed, which
                # would break the os.replace(tmp, dest) below.)
                for target in [h.url for h in r.history] + [r.url]:
                    if not target.startswith("https://"):
                        # M-1 (follow-on): the chain includes the augmented
                        # URL with ?token=<key> — redact like every other
                        # refusal message on this path.
                        raise RuntimeError(_redact(
                            f"refusing non-HTTPS redirect destination: "
                            f"{target[:80]}"))
                for hop in r.history:
                    # Security H-1: hop.url is the redirect SOURCE, i.e. the
                    # download URL we augmented with ?token=<key> — redact it
                    # exactly like exception strings.
                    log.info("download redirected %s -> %s",
                             hop.status_code, _redact(hop.url))
                mode = ("ab" if (resume_from and r.status_code == 206)
                        else "wb")
                # Review High #5 / L-NEW-4: maintain a running SHA-256 while
                # writing so verification costs zero extra I/O. On resume the
                # hash must also cover the prefix bytes a previous attempt
                # already wrote.
                hasher = hashlib.sha256()
                if mode == "ab":
                    with open(tmp, "rb") as pf:
                        for chunk in iter(lambda: pf.read(1024 * 1024), b""):
                            hasher.update(chunk)
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
                        hasher.update(chunk)
                break
    except requests.RequestException as e:
        _fail(e)
    except Exception as e:   # F3: non-HTTP failure (OSError/ENOSPC, ...)
        _fail(e)
    # R6-B3: verify BEFORE the rename — a mismatch must not destroy a
    # known-good `dest` copy (the pre-R6-B3 order os.replace'd first,
    # so `dest` ended up holding the corrupt bytes).
    if expected_sha256:
        actual = hasher.hexdigest()
        if actual.lower() != str(expected_sha256).lower():
            # The .part bytes are untrustworthy — Range-resume from a
            # corrupt prefix is meaningless, so delete tmp + sidecar.
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            with contextlib.suppress(OSError):
                os.unlink(meta_path)
            raise RuntimeError(
                f"sha256 mismatch for {os.path.basename(dest)}: "
                f"expected {expected_sha256[:12]}..., got {actual[:12]}...")
    os.replace(tmp, dest)
    with contextlib.suppress(OSError):
        os.unlink(meta_path)


def _redact(s: str) -> str:
    """Remove the Civitai API key from any string (HP-1: requests exceptions
    embed the full download URL including token=...).

    Arch M3 / Ponytail N3: the replace loop is delegated to
    util.scrub_secrets (single owner of the scrub loop)."""
    return scrub_secrets(s, (config.CIVITAI_API_KEY,))


# Round-14 review: cap the sanitized name well under the 255-byte
# filesystem limit — the download writes <name>.part and keeps a
# <name>.part.meta sidecar (10 extra bytes), and the dedupe pass can
# append "-NN" (3 more). Pre-cap, a remote file name longer than the
# FS limit failed the download mid-stream with ENAMETOOLONG (a
# scrubbed status=error that a retry can never get past).
_MAX_FILENAME_BYTES = 200


def _sanitize_filename(name: str) -> str | None:
    """Remote-supplied Civitai file name -> on-disk file name.

    Returns None for degenerate names (empty after sanitization, "." or
    "..") which would place the stream outside the model directory
    (Security L-2); callers fall back to `file-{i}`. Names longer than
    the filesystem's 255-byte limit are truncated to
    _MAX_FILENAME_BYTES (UTF-8 bytes, so multi-byte names stay legal
    on-disk names) — see the _MAX_FILENAME_BYTES comment above.
    """
    s = re.sub(r"[^\w.\-]+", "_", (name or "").strip())
    s = s.lstrip(".")  # no leading dots ("..x" -> "x")
    if len(s) > _MAX_FILENAME_BYTES:      # cheap char-level pre-cut
        s = s[:_MAX_FILENAME_BYTES]
    while s and len(s.encode("utf-8")) > _MAX_FILENAME_BYTES:
        s = s[:-1]                        # byte-exact trim (unicode)
    if s in ("", ".", ".."):
        return None
    return s


def _is_safe_civitai_dir(path: str) -> bool:
    """True when `path` (resolved) is strictly inside the civitai cold or hot
    root (never the root itself). Guards rmtree/copytree against
    client-influenced `civitai_dir` values (e.g. "../..", ".").

    Arch #5 (themed review): the predicate moved to hf_ui/paths.py, the
    containment LEAF module, so this is a plain module-level import now —
    paths.py imports nothing from .sources/* or .local_dir, so there is
    no cycle to defer around."""
    return is_strictly_inside(
        path, (config.CIVITAI_DIR_COLD, config.CIVITAI_DIR_HOT))


def _prune_stale_files(dest_dir: str, expected_names: set[str]) -> None:
    """F5: after a successful (re-)download, delete regular files left
    over from an OLDER version whose file names changed — otherwise they
    inflate record size_bytes and ride into the next make_hot copytree.
    An entry whose FULL name is expected is kept verbatim (R10-H2: a
    remote file legitimately named e.g. `weights.bin.part` used to have
    its suffix stripped to `weights.bin`, fail the expected check, and
    be unlinked immediately after its own download — silent byte loss).
    A `.part`/`.part.meta` entry is otherwise judged by its base name
    (suffixes stripped); anything whose base name IS expected is kept
    defensively (should not exist after a successful download).

    Note (Ponytail S3, round-13 review): the NARROW .part-leftover
    judgment (full-name match against the recorded set) is shared in
    util.part_leftovers() — used by make_hot's usable-filter +
    copytree-ignore and reconcile's startup sweep. This pass is
    intentionally BROADER (it also removes stale non-part files from
    an older version, and keeps a .part whose BASE name is expected —
    pinned by test_round10_pins.test_prune_keeps_part_of_expected_base),
    so it does not delegate to the predicate."""
    try:
        entries = list(os.listdir(dest_dir))
    except OSError:
        return
    for entry in entries:
        # R10-H2: a FULL-name expected entry (e.g. a remote file
        # legitimately named `weights.bin.part`) survives verbatim —
        # suffix stripping used to unlink it right after its own
        # successful download.
        if entry in expected_names:
            continue
        base = entry
        for suffix in (".part.meta", ".part"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
        path = os.path.join(dest_dir, entry)
        if base not in expected_names and os.path.isfile(path):
            with contextlib.suppress(OSError):
                os.unlink(path)


class CivitaiSource(ModelSource):
    def __init__(self, base_host: str) -> None:
        self.base_host = base_host.rstrip("/")

    # -- API helpers -------------------------------------------------------

    def _api_get(self, path: str, params: dict | None = None) -> dict:
        """GET `path` on the Civitai API; returns parsed JSON (dict).

        Arch Minor 3 / Tests M5: transport/HTTP failures surface as
        RemoteLookupError, and an unusable payload (non-JSON body, or
        valid JSON that is not an object) as MalformedUpstreamError —
        both taxonomy (b) UPSTREAM, which the add route answers 502
        (Arch #7 completion; they used to be a misleading 400).
        No redaction needed on the wrapped message: Civitai API URLs
        carry no secrets (the key travels in the Authorization header).
        """
        headers = {}
        if config.CIVITAI_API_KEY:
            headers["Authorization"] = f"Bearer {config.CIVITAI_API_KEY}"
        # Arch M6 / Lint Major 2: the named constant, not a bare literal.
        try:
            r = session.get(self.base_host + path, params=params or {},
                            headers=headers, timeout=_API_TIMEOUT_S)
            r.raise_for_status()
        except requests.RequestException as e:
            raise RemoteLookupError(str(e)) from e
        try:
            data = r.json()
        except ValueError as e:
            # Arch #7 completion: a body that is not JSON at all (a
            # captive portal, an HTML 500 page behind a 200) is the
            # same (b) class as a wrong-shaped payload — it used to
            # escape as requests' JSONDecodeError (a ValueError) and
            # reach the client as a 400 about their model name.
            raise MalformedUpstreamError(
                "malformed upstream response: body is not JSON") from e
        if not isinstance(data, dict):
            # Review Bugs LOW-4: a valid-JSON-but-not-an-object response used
            # to blow up later as AttributeError (500 on the add route).
            # Still never a crash: MalformedUpstreamError IS a ValueError,
            # so the job path's readable status="error" is unchanged, while
            # the add route can now tell (b) upstream from (a) client.
            raise MalformedUpstreamError(
                "malformed upstream response: expected a JSON object")
        return data

    def fetch_model(self, model_id: int) -> dict:
        # R8-S2: was `_fetch_model` — the public name is now the single
        # set (the 2-line delegation shells below were deleted).
        return self._api_get(f"/api/v1/models/{model_id}")

    def _search(self, query: str) -> dict:
        data = self._api_get("/api/v1/models", params={"query": query, "limit": 5})
        # Themed review (Bugs LOW-3): upstream `items` elements are not
        # guaranteed to be objects — a non-dict element used to raise
        # TypeError/AttributeError -> 500 on the add route. Non-object
        # entries are dropped; a list of PURE garbage is the
        # malformed-upstream class (MalformedUpstreamError, still a
        # ValueError, so the unit pins below hold), and Arch #7
        # completion gives that class its honest 502 at the route —
        # unlike the "no Civitai model found" refusal right below it,
        # which IS the client's (a)-class 400.
        raw_items = data.get("items") or []
        items = [m for m in raw_items if isinstance(m, dict)]
        if not items:
            if raw_items:
                raise MalformedUpstreamError(
                    "malformed upstream response: items list contains "
                    "non-object entries")
            raise ValueError(f"no Civitai model found for '{query}'")
        if len(items) == 1:
            return items[0]
        top = items[0]
        if (top.get("name") or "").lower() == query.lower():
            return top
        candidates = [
            {"id": m["id"], "name": m.get("name"), "type": m.get("type"),
             "versions": len(m.get("modelVersions", []))}
            for m in items[:5]
        ]
        raise CandidatesError(candidates)

    # -- resolution ----------------------------------------------------------

    def resolve(self, name: str) -> dict:
        name = (name or "").strip()
        m = _URL_RE.match(name)
        if m or name.isdigit():
            model_id = int(m.group(1)) if m else int(name)
            model = self.fetch_model(model_id)
        else:
            model = self._search(name)
        # Arch #7 completion (themed review): this key access was THE
        # site the review named ("F6: KeyError = malformed upstream
        # response ... -> clean 400"). Named explicitly instead of
        # letting a bare KeyError ride a catch-all: an upstream model
        # object without `id` is Civitai's broken payload (class (b),
        # 502), and a client searching a valid name did nothing wrong.
        if not isinstance(model.get("id"), int):
            raise MalformedUpstreamError(
                "malformed upstream response: model object has no integer "
                "'id'")
        return {
            "name": model.get("name"),
            "civitai_model_id": model["id"],
            "civitai_dir": f"{model['id']}-{slugify(model.get('name', ''))}",
        }

    # -- download -------------------------------------------------------------

    def latest_version(self, model: dict) -> dict:
        """R8-S2: was `_latest_version` — see fetch_model."""
        versions = model.get("modelVersions") or []
        if not versions:
            raise RuntimeError(f"Civitai model {model.get('id')} has no versions")
        # Bugs HIGH-1: Civitai's `index` field is NOT chronological
        # (live-verified against real API data, model 4201: the max-index
        # version is "V1.2" created 2023-01-15 while the actual newest
        # release is "V5.1 Hyper (VAE)" created 2024-05-12). Newest
        # createdAt wins — timestamps are uniform ISO-8601 UTC "...Z"
        # strings, so lexicographic max is correct. Fall back to max
        # index (legacy payloads without createdAt), then list order
        # (the API lists newest first).
        with_date = [v for v in versions if v.get("createdAt")]
        if with_date:
            return max(with_date, key=lambda v: v["createdAt"])
        with_index = [v for v in versions if isinstance(v.get("index"), int)]
        if with_index:
            return max(with_index, key=lambda v: v["index"])
        return versions[0]  # API lists latest first

    def _cold_dir(self, record: dict) -> str:
        # R12-BugsL4: the module-level model_dirname() — the SAME name
        # resolution sizes.hot_size() uses, so the two sides cannot
        # drift. (Ponytail D1, round-12 pass re-review: the one-line
        # _model_dirname() method that delegated here is gone — call
        # the module function directly.)
        return os.path.join(config.CIVITAI_DIR_COLD, model_dirname(record))

    def _hot_dir(self, record: dict) -> str:
        return os.path.join(config.CIVITAI_DIR_HOT, model_dirname(record))

    def _assert_safe(self, path: str) -> str:
        """Containment guard before any destructive or copying operation."""
        if not _is_safe_civitai_dir(path):
            raise RuntimeError(f"unsafe civitai path refused: {path}")
        return path

    # -- update check (Bugs HIGH-2) -----------------------------------------

    def check_for_updates(self, record: ModelRecord) -> None:
        """Bugs HIGH-2: real Civitai new-release detection.

        The dead predecessor (stats._check_civitai) re-fetched ONLY the
        recorded civitai_version_id and diffed its file set — a newly
        published version is a NEW version id, so it could NEVER be
        detected. This fetches the model with ONE bounded call (the
        payload already carries modelVersions), picks the latest via
        latest_version() (Bugs HIGH-1), then:

        - no civitai_model_id        -> update_available=None (no network)
        - fetch fails                -> update_available=None, no stamp
        - no recorded version id yet -> settle on this first check: adopt
                                        the latest version as baseline
                                        (version id + files + stamps) and
                                        report update_available=False
        - latest id != recorded id   -> update_available=True (files stay)
        - same id                    -> diff file set / SHA256 / size
                                        (SIZE_DRIFT_TOLERANCE_BYTES) /
                                        version updatedAt; any change -> True

        Mutates `record` in place and NEVER raises; stamps
        last_update_check on every successful API outcome. MEDIUM-2
        (round 7): the entire post-guard body — fetch through the final
        version diff — now runs under the single `except Exception`, so
        a malformed remote payload or a corrupted local record (e.g.
        `files` as a dict) settles on update_available=None instead of
        leaking a raw 500 out of the check-updates route.
        """
        model_id = record.get("civitai_model_id")
        if not model_id:
            record["update_available"] = None
            return
        try:
            model = self.fetch_model(model_id)
            latest = self.latest_version(model)
            latest_id = latest["id"]
            # Every successful API outcome stamps the throttle window (a
            # failed check must not silence it). MEDIUM-2 (round 7): the
            # stamp moved INSIDE the try after the fetch phase — a
            # failed API call still raises before the stamp, but a
            # local-compare failure after a successful fetch now settles
            # on None WITH the stamp (previously it escaped as a raw
            # 500 outside the try).
            record["last_update_check"] = now_iso()   # R6-Arch-1: util clock
            recorded = record.get("civitai_version_id")
            if not recorded:
                # Settle on first check: an unresolved record (e.g. an
                # import whose metadata fetch failed) adopts the latest
                # version as its baseline — the "settles on the first
                # update check" promise imports make is now actually
                # true.
                # R6-S1: shared stamp trio + files-record builder (was
                # triplicated / duplicated vs start_download + the import
                # route).
                record.update(version_meta_stamps(model, latest))
                record["files"] = version_files_as_records(latest)
                record["update_available"] = False
                return
            if latest_id != recorded:
                # NEW RELEASE: a new version id is the normal "new
                # release" case — the recorded bytes are still valid,
                # so leave files alone and just flag the badge.
                record["update_available"] = True
                return
            record["update_available"] = self._version_changed(record, latest)
        except Exception as e:  # The check path never raises (contract:
            # check_one runs on the request path and job_check_all
            # isolates per record) — HEAD's _check_civitai caught broad
            # Exception; a malformed payload (e.g. a version dict
            # missing "id") must read as "unknown", not a 500.
            # MEDIUM-2 (round 7): the settle/diff tail now runs under
            # this same handler, so a corrupted local record (e.g.
            # `files` as a dict) also settles on None, never 500.
            log.warning("civitai model %s: update check failed: %s",
                        model_id, e)
            record["update_available"] = None
            return

    def _version_changed(self, record: dict, version: dict) -> bool:
        """True when the remote `version` payload differs from what the
        record downloaded (primary-file set / SHA256 / size / updatedAt).

        Moved from stats._check_civitai (Bugs HIGH-2): the model fetch
        already includes modelVersions, so the diff runs against the
        latest version payload without a second API call.
        """
        changed = False
        # Files are recorded with api_name = raw API file name (download
        # time) plus name = sanitized on-disk name. Match on the raw name
        # so a sanitized recorded name doesn't cause a permanent false
        # positive.
        recorded = {
            (f.get("api_name") or f.get("name")): f for f in record.get("files", [])
        }
        # F1: iterate exactly the file set the downloader fetches
        # (select_version_files = single source of truth).
        for f in select_version_files(version.get("files", [])):
            rec = recorded.get(f.get("name"))
            if rec is None:
                changed = True
                continue
            sha = (f.get("hashes") or {}).get("SHA256")
            rec_sha = rec.get("sha256")
            if sha and rec_sha and sha.lower() != rec_sha.lower():
                changed = True
            # size-drift tolerance; sizeKB -> bytes via util (S3: shared).
            size_api = sizekb_to_bytes(f)
            rec_size = rec.get("size_bytes") or 0
            if (size_api and rec_size
                    and abs(size_api - rec_size) > SIZE_DRIFT_TOLERANCE_BYTES):
                changed = True
        if (record.get("remote_version_updated_at")
                and version.get("updatedAt")
                and version["updatedAt"] != record["remote_version_updated_at"]):
            changed = True
        return changed

    def start_download(self, record: ModelRecord,
                       on_progress: Callable[[str], None] | None = None) -> None:
        model_id = record["civitai_model_id"]
        model = self.fetch_model(model_id)
        version = self.latest_version(model)
        version_id = version["id"]
        # F1: select_version_files is the shared file-set definition.
        # (Ponytail S1, round-12 pass re-review: the one-line
        # _version_files() method delegating here is gone — the update
        # check and the download side both call the module function
        # directly.)
        files = select_version_files(version.get("files", []))
        if not files:
            raise RuntimeError(
                f"Civitai model {model_id} version {version_id}: "
                f"no downloadable files")
        # Security L-2: the client-influenced civitai_dir must stay inside
        # the cold root before anything is created or written (the same
        # containment guard make_hot/start_delete apply).
        dest_dir = self._assert_safe(self._cold_dir(record))
        os.makedirs(dest_dir, exist_ok=True)
        log.info("%s: downloading %d file(s) of version %s", model.get("name") or model_id,
                 len(files), version_id)
        recorded_files = []
        used_names: set[str] = set()
        for i, f in enumerate(files):
            # Degenerate remote names (".", "..", empty) would place the
            # stream outside the model dir; fall back to file-{i}.
            fname = _sanitize_filename(f.get("name")) or f"file-{i}"
            # Remote names sanitize to the same target ("a b" / "a_b" ->
            # "a_b"): dedupe instead of silently overwriting (Arch m7).
            base, n = fname, 2
            while fname in used_names:
                fname = f"{base}-{n}"
                n += 1
            used_names.add(fname)
            dest = os.path.join(dest_dir, fname)
            # Security M-2: the API-provided downloadUrl is remote-
            # controlled (a compromised/malicious API could point it at
            # any host, and the Civitai key is appended to it later as
            # ?token=...). Allowlist the host against the CIVITAI_BASES
            # hosts (civitai.com / *.civitai.com / civitai.red /
            # *.civitai.red); anything else falls back to the
            # first-party download URL. The raw URL is safe to log — the
            # token is not appended yet. _stream_to's non-https refusal
            # stays as defense-in-depth.
            default_url = f"{self.base_host}/api/download/models/{version_id}"
            candidate = f.get("downloadUrl") or default_url
            host = (urlparse(candidate).hostname or "").lower()
            allowed_hosts = {base.lower() for base in CIVITAI_BASES}
            if (host not in allowed_hosts
                    and not any(host.endswith("." + base)
                                for base in allowed_hosts)):
                log.warning("download host %r not in allowlist; "
                            "falling back to %s", host, default_url)
                candidate = default_url
            # R6-Sec-L1: the host allowlist above does not cover the PORT —
            # https://civitai.com:8443/... passes the hostname check and the
            # CIVITAI_API_KEY gets appended to that URL below. Explicit
            # port != 443 -> same first-party fallback as host rejection
            # (None = default port, 443 = explicit default: both allowed).
            port = urlparse(candidate).port
            if port not in (None, 443):
                log.warning("download port %d not allowed; "
                            "falling back to %s", port, default_url)
                candidate = default_url
            url = candidate
            if config.CIVITAI_API_KEY:
                url += (("&" if "?" in url else "?") +
                        f"token={config.CIVITAI_API_KEY}")
            # Arch M3 (round-12 review, queued pass): progress goes to
            # the JOB layer's on_progress sink (see the base-class
            # contract) — the source layer no longer reaches into the
            # global state singleton, and the write is keyed on the
            # job's canonical store key instead of record["id"]
            # (Bugs LOW-3).
            if on_progress:
                on_progress(f"downloading {fname} "
                            f"({i + 1}/{len(files)})...")
            log.info("%s: fetching %s -> %s", model_id, fname, dest)
            _sha = (f.get("hashes") or {}).get("SHA256") or None
            # L-NEW-4: verify the recorded SHA-256 against the bytes that
            # actually landed (defense-in-depth; raises -> status=error).
            # identity = logical-file token for Range-resume across
            # retries (a changed version id -> new identity -> fresh
            # download, which is what we want when the version moved).
            _stream_to(url, dest, expected_sha256=_sha,
                       identity=f"civitai:{model_id}:{version_id}:{fname}")
            recorded_files.append({
                "name": fname,
                "api_name": f.get("name") or fname,
                "size_bytes": os.path.getsize(dest),
                "sha256": _sha,
            })
        # F5: file names may have changed between versions — prune
        # old-version leftovers from the cold dir before the record is
        # rewritten (size_bytes inflation + make_hot junk otherwise).
        _prune_stale_files(dest_dir, {f["name"] for f in recorded_files})
        record["files"] = recorded_files
        # R6-S1: shared stamp trio (was triplicated vs check_for_updates
        # + server.import_discovered).
        record.update(version_meta_stamps(model, version))
        record["status"] = "done"
        record["downloaded_at"] = now_iso()   # R6-Arch-1: util clock
        record["message"] = ""
        log.info("%s: download done (version %s)", model_id, version_id)

    # -- make hot / delete ------------------------------------------------------

    def make_hot(self, record: ModelRecord,
                 on_progress: Callable[[str], None] | None = None) -> None:
        cold = self._assert_safe(self._cold_dir(record))
        hot = self._assert_safe(self._hot_dir(record))
        if not os.path.isdir(cold):
            raise RuntimeError(f"cold civitai dir missing or empty: {cold}")
        # R8-F2: judge emptiness on the SAME filtered view the copy uses —
        # *.part / *.part.meta leftovers from a failed download used to
        # count the dir as non-empty, then the ignore-filter copied nothing
        # and the job settled status=done + hot=True on an EMPTY hot dir.
        # R11-BugsL2: recorded = the record's completed file names
        # (files[].name is the on-disk name start_download writes); an
        # entry is usable when it is a recorded completed file (a remote
        # file legitimately named *.part survives verbatim — R10-H2
        # semantics) OR it is not a temp-file suffix at all.
        recorded = {f.get("name") for f in (record.get("files") or [])}
        # Ponytail S3 (round-13 review): the .part leftover-vs-recorded
        # judgment lives in util.part_leftovers — one shared predicate
        # (the usable set is its complement over the dir listing).
        entries = os.listdir(cold)
        leftovers = set(part_leftovers(entries, recorded))
        usable = [e for e in entries if e not in leftovers]
        if not usable:
            raise RuntimeError(
                f"cold civitai dir has no completed files "
                f"(only *.part leftovers from a failed download): {cold}")
        os.makedirs(os.path.dirname(hot), exist_ok=True)
        if on_progress:
            on_progress("copying cold dir to hot root...")

        def _ignore_unrecorded_part_junk(_dir: str, names: list[str]) -> list[str]:
            # R11-BugsL2: copytree ignore callable (ignore(dir, names)
            # -> list) — skip exactly the util.part_leftovers(names,
            # recorded) set (ignore_patterns("*.part") used to exclude
            # a recorded file legitimately named e.g.
            # weights.bin.part from the hot copy unconditionally).
            return part_leftovers(names, recorded)

        # F8: failed downloads leave *.part / *.part.meta junk in the
        # cold dir and nothing ever cleans the hot side — keep it out of
        # the hot copy (R11-BugsL2: except when it is a recorded
        # completed file legitimately named that way).
        shutil.copytree(cold, hot, dirs_exist_ok=True,
                        ignore=_ignore_unrecorded_part_junk)
        # R8-F1: copytree overwrites but never DELETES hot-only files —
        # after a version rename (v1.bin -> v2.bin) the stale-version file
        # would keep serving out of the hot dir while the record says
        # up-to-date (README promise + R6-B1 intent). Prune hot against
        # the cold file set, the same way start_download prunes cold.
        _prune_stale_files(hot, set(usable))
        record["hot"] = True
        record["status"] = "done"
        record["message"] = ""

    def unhot(self, record: ModelRecord) -> None:
        hot = self._assert_safe(self._hot_dir(record))
        if os.path.isdir(hot):
            shutil.rmtree(hot)
        record["hot"] = False
        record["hot_size_bytes"] = 0

    def start_delete(self, record: ModelRecord) -> None:
        for candidate in (self._cold_dir(record), self._hot_dir(record)):
            # Lint m4 (themed review): this used to overwrite the loop
            # variable itself (`path = self._assert_safe(path)`), so the
            # value handed to rmtree was not the value the loop iterated
            # on. Same behaviour, honest data flow: the guard's verdict
            # gets its own name, and rmtree provably gets the CHECKED one.
            path = self._assert_safe(candidate)
            if os.path.isdir(path):
                log.info("%s: removing civitai dir %s",
                         record.get("civitai_model_id") or "?", path)
                shutil.rmtree(path)
        record["hot"] = False

    # -- size --------------------------------------------------------------------

    def record_size(self, record: ModelRecord) -> int:
        # Contract: record_size() = cold/managed bytes only. The hot copy
        # size is reported separately via hot_size() / hot_size_bytes.
        return dir_size(self._cold_dir(record))

    def hot_size(self, record: ModelRecord) -> int | None:
        """Hot-side size: contents of the model's hot civitai dir.

        Round-13 (Arch Medium-1): moved here from the stats layer's
        `if src in CIVITAI_BASES` branch — the dispatch (sizes.hot_size)
        has no provider-specific branches anymore. R12-BugsL4 (round-12
        review, Bugs LOW-4): resolve the on-disk dir the SAME way the
        download path does — civitai_dir when present, else the
        {civitai_model_id}-{slugify(name)} fallback (model_dirname).
        Pre-R12 a record missing record["civitai_dir"] (hand-edited
        state.json) reported a permanent *measured* zero even though
        start_download() had written its bytes to the fallback dir."""
        return dir_size(os.path.join(config.CIVITAI_DIR_HOT,
                                     model_dirname(record)))

    # ------------------------------------------------------------------
    # Discovery contract (Arch #3, themed review, Medium): the Civitai
    # dir layout under $MODEL_ROOT/civitai answered behind the ABC —
    # discovery.py used to import version_files_as_records /
    # version_meta_stamps directly and reconcile.py imported
    # model_dirname, welding both modules to this class. A third
    # provider now implements ModelSource alone; the two shipping
    # Civitai hosts share one root, so only the first-registered host
    # (civitai.com) scans it — the Arch M9 host-default note below.
    # ------------------------------------------------------------------

    def discover_roots(self) -> tuple[str, str] | None:
        return (config.CIVITAI_DIR_COLD, config.CIVITAI_DIR_HOT)

    def owns_dir_entry(self, name: str) -> bool:
        # Civitai model dirs carry no reserved prefix — EVERY directory
        # under the root is a candidate. The numeric-id regex below is
        # optional by design: a hand-created non-numeric dir imports
        # with civitai_model_id=None (R8-T3c).
        return True

    def is_tracked_dir(self, name: str, tracked: dict) -> bool:
        return name in tracked.get("civitai_dirs", ())

    def discover_row(self, name: str, *, cold_root: str, hot: bool,
                     measure: DiscoverMeasure) -> dict:
        m = re.match(r"^(\d+)-(.*)$", name)
        return {
            # Arch M9: host identity is not recoverable from disk, so
            # discovered civitai dirs default to civitai.com — the
            # import route only accepts "civitai.com"/"civitai.red",
            # and the old bare "civitai" value was not a usable source
            # id (which is why the UI hardcoded "civitai.com"). A
            # civitai.red-origin dir imported this way is
            # checked/downloaded through civitai.com — documented
            # limitation; the UI pass switches index.html to send
            # d.source verbatim, making the server the single owner
            # of the default. (Arch #3 nuance: discover_untracked
            # dedupes the shared root to the FIRST registered host, so
            # this literal matches the instance that actually scans.)
            "source": "civitai.com",
            "cache_dir": name,
            "model_dir": name,
            "model_id": int(m.group(1)) if m else None,
            "size_bytes": measure.dir_size(os.path.join(cold_root, name)),
            # Round-13 Perf F-2: the flag rides in the cached tuple.
            "hot": hot,
        }

    def import_discovered(self, *, source: str, repo_id: str | None,
                          model_dir: str | None,
                          services: ImportServices,
                          ) -> tuple[dict | None, str | None,
                                     ImportRefusal | None]:
        """Adopt an existing model dir (was inline in
        server.import_discovered, then a Civitai branch of
        discovery.import_one — Arch #3 moved it here, with its F4
        best-effort metadata fetch: the record settles AT IMPORT TIME
        (civitai_version_id + files recorded now) so the first update
        check is a true comparison instead of a permanent false "new
        version" badge (Bugs HIGH-2 baseline adoption)."""
        model_dir = (model_dir or "").strip()
        # C1: model_dir is caller-supplied and later feeds into rmtree
        # paths, so it must be a single existing directory name directly
        # under the cold civitai root — no slashes, no "."/"..", must
        # exist.
        bad = (not model_dir or "/" in model_dir
               or model_dir in (".", "..")
               or not os.path.isdir(os.path.join(config.CIVITAI_DIR_COLD, model_dir)))
        if bad:
            return None, None, ImportRefusal(
                "model_dir must be an existing directory directly "
                "under $MODEL_ROOT/civitai", 400)
        d = os.path.realpath(os.path.join(config.CIVITAI_DIR_COLD, model_dir))
        if not d.startswith(os.path.realpath(config.CIVITAI_DIR_COLD) + os.sep):
            return None, None, ImportRefusal(
                "model_dir escapes the civitai root", 400)
        m = re.match(r"^(\d+)-(.*)$", model_dir)
        model_id = int(m.group(1)) if m else None
        # Review Bugs LOW-5: slugify the suffix so the record-id matches
        # what the add route derives for the same remote model — an
        # unslugged suffix would track one model twice under two record
        # ids.
        slug = slugify(m.group(2) if m else model_dir)
        mid = record_id_for(source, civitai_model_id=model_id, slug=slug)
        if services.get_record(mid):
            return None, None, ImportRefusal(
                f"model already tracked: {mid}", 409)
        fields = {"id": mid, "source": source, "name": slug,
                  "civitai_model_id": model_id, "civitai_dir": model_dir,
                  "status": "done", "message": "imported (pre-existing model)"}
        # F4: settle the record — record the remote version + files so
        # update checks work and no permanent false "new version"
        # badge. Best-effort: an import must not fail on a network
        # blip, so a fetch failure keeps the (unresolved) record and
        # the first successful update check settles it instead.
        if model_id is not None:
            # R6-P4 (Security M-3): the metadata fetch is a synchronous
            # remote call — same non-blocking acquire + 429-class answer
            # as the add-route resolve. The record upsert happens in
            # discovery AFTER this call returns, so a budget-exhausted
            # answer has no side effects.
            if not REMOTE_LOOKUP_SEM.acquire(blocking=False):
                return None, None, ImportRefusal(
                    "too many concurrent imports in flight; "
                    "retry shortly", 429)
            try:
                # R8-S2: fetch_model()/latest_version() are the single
                # public set (the old delegation shells were deleted) —
                # SELF here, so instance-level patches (the green
                # import-pipeline pins) keep steering the fetch.
                model = self.fetch_model(model_id)
                version = self.latest_version(model)
                # R6-S1: shared stamp trio + files-record builder.
                fields.update(version_meta_stamps(model, version))
                fields["files"] = version_files_as_records(version)
            except Exception as e:
                # NOTE (Arch #3): this warning now logs under
                # "hf_ui.civitai", not "hf_ui.discovery" (the emit site
                # moved with the branch; only an ABSENCE pin exists —
                # tests/api/test_followup_pins.py).
                log.warning("%s: remote metadata fetch failed at import "
                            "(%s); record settles on the first update check",
                            model_dir, scrub_error(e))
            finally:
                # R6-P4: release only what was acquired.
                REMOTE_LOOKUP_SEM.release()
        return fields, f"Civitai model dir: {model_dir}", None

    def sweep_stale_temp_files(self, records: dict[str, ModelRecord]) -> None:
        """Remove *.part files (and their .part.meta resume sidecars) left
        by an interrupted Civitai download (reconcile-side hook, Arch #3:
        the body of reconcile._clean_stale_part_files, which still owns
        the startup call; `records` is the caller's st.models() view so
        this source never touches the state singleton, Arch M3).

        Civitai downloads stream to <dest>.part then os.replace(); at
        startup no job is running, so any .part file is from a dead
        process. Keeping the partial file across a restart would let a
        stale byte-prefix from a DIFFERENT server lifetime poison a
        resumed download, so we clean both at boot (resume only works
        within one server lifetime).

        R11-BugsL2: mirrors the R10-H2 rule from _prune_stale_files — a
        remote file LEGITIMATELY named *.part (e.g. weights.bin.part,
        which _sanitize_filename allows) is a COMPLETED file recorded in
        some record's files[]; the startup sweep must not unlink it. The
        recorded-file-name set is keyed by the SAME on-disk dir the
        download path resolves to — model_dirname(): the record's
        civitai_dir when present, else the
        {civitai_model_id}-{slugify(name)} fallback (F-A (themed
        project-wide review): keying ONLY on civitai_dir left records
        lacking that field — legacy or hand-edited state.json — out of
        the index entirely, so their completed file legitimately named
        *.part in the fallback dir was unlinked at every boot,
        silently). A .part file whose basename appears in its own dir's
        recorded set is skipped entirely (no unlink of the file AND no
        unlink of P + '.meta' — sidecars belong to temp files only; a
        completed file named x.part has no resume sidecar). A genuine
        temp file (X.part whose FINAL file would be X) is never in the
        recorded set, so it and its sidecar are still deleted as before
        (weights.bin.part is recorded, but weights.bin.part.part — the
        temp file of a download of a file NAMED weights.bin.part — is
        not, and is swept).

        Arch #3 idempotence note: both registered Civitai hosts declare
        this sweep and share one root, so the pass runs twice per boot —
        the second sweep sees only the RECORDED *.part files (its own
        skip-set) and unlinks/logs nothing extra.
        """
        if not os.path.isdir(config.CIVITAI_DIR_COLD):
            return
        # R11-BugsL2 / F-A (themed project-wide review): per-on-disk-dir
        # set of recorded (completed) file names — keyed by
        # model_dirname() (civitai_dir when present, else the
        # {civitai_model_id}-{slugify(name)} fallback the download path
        # resolves to), from every record that CAN have a Civitai
        # on-disk dir (civitai_dir or civitai_model_id — a plain HF
        # record must not pollute the index with a bogus "None-<slug>"
        # key) and a files list (a hand-edited state.json can hold
        # anything else — skip it).
        recorded_by_dir: dict[str, set[str]] = {}
        for rec in records.values():
            if not (rec.get("civitai_dir") or rec.get("civitai_model_id")):
                continue
            files = rec.get("files")
            if isinstance(files, list):
                recorded_by_dir.setdefault(model_dirname(rec), set()).update(
                    f.get("name") for f in files if isinstance(f, dict))
        for part in glob.glob(os.path.join(config.CIVITAI_DIR_COLD, "*", "*.part")):
            # The glob is <COLD>/<civitai-dir>/<name>.part — the civitai
            # dir is the parent dir's basename.
            civ_dir = os.path.basename(os.path.dirname(part))
            # R11-BugsL2 (judgment now shared via util.part_leftovers —
            # Ponytail S3): a recorded completed file legitimately named
            # *.part is NOT a leftover — skip it entirely (do NOT unlink
            # P and do NOT unlink P + '.meta': a completed file has no
            # sidecar of its own).
            if not part_leftovers([os.path.basename(part)],
                                  recorded_by_dir.get(civ_dir, set())):
                continue
            for p in (part, part + ".meta"):
                with contextlib.suppress(OSError):
                    os.unlink(p)
                    log.info("removed stale partial download: %s", p)
