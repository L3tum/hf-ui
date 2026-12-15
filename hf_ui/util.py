"""Leaf helpers shared across modules.

Single internal dependency: the leaf config module (R8-LintM6:
`scrub_error` reads the managed-root constants) — config.py imports
nothing internal, so this stays import-safe from anywhere (update_checks,
sources/...) without circular-import risk. This is why the formerly
byte-identical `_dir_size` copies and the cross-module private
reach-ins (`stats._dir_size`, `stats._iso`) live here now (Linting M1
+ Ponytail D1/N5). Leaf-import safety stays true with `public_origin`
too: its `Request` annotation is imported under TYPE_CHECKING only
(the function duck-types `request.headers`/`request.url` at runtime),
so the runtime dependencies remain os/re/datetime/logging + the leaf
config module.
"""
import logging
import os
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from . import config

if TYPE_CHECKING:
    from starlette.requests import Request

log = logging.getLogger("hf_ui.util")

# S2: canonical "is this a 40-char lowercase git sha" validator. Pre-fix
# it was defined twice (stats.py + sources/huggingface.py) as
# byte-identical `_SHA_RE` copies — one definition here so the two
# consumers can't drift.
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def now_iso() -> str:
    """UTC now, second-granularity ISO string.

    R6-Arch-1: moved here from state.py — util is the leaf module
    (no internal imports), so sources can stamp timestamps without
    importing the persistence module."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sizekb_to_bytes(file_meta: dict) -> int:
    """S3: Civitai API reports file sizes in KB (float); convert to
    bytes exactly the way every consumer must (*1024, then round to an
    int). Single definition so the update check
    (CivitaiSource.check_for_updates in sources/civitai.py) and the
    import settlement (server.import_discovered) can't drift.
    Missing/zero sizeKB -> 0."""
    return round((file_meta.get("sizeKB") or 0) * 1024)


def dir_size(path: str) -> int:
    """Sum of regular-file sizes under `path` (0 when missing/unreadable).

    Perf L-3: one syscall per file via os.scandir/entry.stat() plus
    (st_dev, st_ino) dedup so hardlinked files count once — the same
    treatment `stats.hf_repo_size` got in Perf F2."""
    total = 0
    if not path or not os.path.isdir(path):
        return 0
    seen = set()
    stack = [path]
    while stack:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                    continue
                if not entry.is_file(follow_symlinks=True):
                    continue
                st = entry.stat()   # follows symlinks (model blob links)
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:
                continue
            seen.add(key)
            total += st.st_size
    return total


# The Civitai download temp-file suffixes (stream to <dest>.part, then
# os.replace(); <dest>.part.meta is the resume sidecar).
PART_SUFFIXES = (".part", ".part.meta")


def part_leftovers(names: list[str], recorded: set[str]) -> list[str]:
    """Ponytail S3 (round-13 review): the `.part` leftover-vs-recorded
    rule in ONE place — which of `names` are Civitai download-temp
    leftovers rather than recorded completed files.

    A name is a leftover iff it carries a temp-file suffix (`.part` /
    `.part.meta`) AND its FULL name is not in `recorded` (the set of
    completed file names — files[].name as written to disk).
    R10-H2/R11-BugsL2: a remote file LEGITIMATELY named e.g.
    weights.bin.part is a COMPLETED file once recorded, and survives
    verbatim — its download's own temp file (weights.bin.part.part)
    is not recorded and IS swept. Callers keep their surrounding
    contract: make_hot's usable-filter + copytree-ignore
    (sources/civitai.py) use it directly, and reconcile's startup
    sweep deletes leftovers plus each one's `.part.meta` sidecar.
    (CivitaiSource._prune_stale_files is intentionally BROADER — it
    also sweeps stale non-part files from an older version, with a
    pinned base-name defensive keep; see test_round10_pins.)"""
    return [n for n in names
            if n.endswith(PART_SUFFIXES) and n not in recorded]


def env_int(name: str, default: int) -> tuple[int | None, str | None]:
    """Ponytail S1: shared read-parse core for int-valued env vars —
    `__main__._port_default` (HF_UI_PORT) and
    `update_checks._check_interval_seconds` (HF_UI_CHECK_INTERVAL) were
    byte-identical copies of it. Returns (value, raw_or_None):
    (default, None) when unset/set-but-empty, (int(raw), None) when
    parseable, (None, raw) when malformed — raw is returned ONLY in the
    malformed case so each caller warns on its OWN channel (stderr in
    __main__, log.warning in update_checks). The os.environ read stays at CALL
    TIME (update_checks.py Ponytail N2): tests monkeypatch the env, not a
    config constant."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default, None
    try:
        return int(raw), None
    except ValueError:
        return None, raw


def valid_git_ref_name(value: str) -> bool:
    """Git-ref-shape allowlist (practical subset of git's
    check-ref-format): [A-Za-z0-9._/-]+, no "..", not absolute,
    <= 255 chars. Security-LOW-3 (themed review round 4): a
    traversal-shaped revision would point huggingface_hub's
    offline refs/<revision> file read outside refs/ — this is
    the single shared predicate the entry point (add_model) and
    the job-time sites (sources/huggingface's download +
    local_dir-mode + cache-mode (_verify_hot_cache) verification
    passes — the last added in round 6, A2/B2c) both validate with,
    so the shape policy has ONE owner.
    Security LOW-1 (themed review, round 7): non-string values
    (hand-edited state.json past the load-heal) are refused,
    never crashed — the predicate is total."""
    if not isinstance(value, str):
        return False
    return (bool(value)
            and len(value) <= 255
            and ".." not in value
            and not value.startswith("/")
            and bool(re.fullmatch(r"[A-Za-z0-9._/-]+", value)))


def iso_value(v: datetime | None) -> str | None:
    """S2 (round 7): datetime -> ISO string; None passes through.
    Callers pass huggingface_hub datetimes only (repo_info's created_at
    / last_modified) — the old `str(v)` catch-all branch was unreachable
    dead code."""
    if v is None:
        return None
    return v.isoformat()


def scrub_secrets(s: str, secret_values: tuple[str, ...]) -> str:
    """Replace every truthy secret in `secret_values` with "[REDACTED]".

    Arch M3 / Ponytail N3: single owner of the replace loop —
    `util.scrub_error` (paths + both keys) and `civitai._redact` (Civitai
    key) used to each carry their own copy with different coverage
    (drift-prone).
    Kept in util.py because it has no config dependency (callers pass the
    secrets, so this module stays import-safe everywhere)."""
    s = str(s or "")
    for secret in secret_values:
        if secret:
            s = s.replace(secret, "[REDACTED]")
    return s


def public_origin(request: "Request") -> tuple[str, str, int | None]:
    """The request's PUBLIC origin as `(scheme, host, port)` — the
    single owner (themed review, Arch M1 / Bugs LOW-1) of the
    X-Forwarded-Proto/Host derivation that `oidc._public_origin`
    (the login redirect_uri), `oidc._cookie_secure` (the session
    cookie's Secure flag) and `server._csrf_origin_middleware` (the
    origin guard's expected side) used to each reimplement — and
    that had ALREADY DRIFTED (the oidc copies took the rightmost
    comma entry of a multi-value X-Forwarded-Proto chain while the
    CSRF middleware read the WHOLE string, so an "http, https"
    chain normalized to different default ports and 403ed
    legitimate UI traffic; and an out-of-range X-Forwarded-Host
    port made urlsplit().port raise ValueError outside any guard ->
    a 500 on the auth-exempt login route, violating oidc.py's
    never-a-500-class-crash contract).

    Semantics:
    - scheme: the RIGHTMOST (proxy-closest) comma entry of
      X-Forwarded-Proto, lowercased; falls back to request.url.scheme
      when the header is absent/blank.
    - host + port: the rightmost comma entry of X-Forwarded-Host,
      parsed via urlsplit("//" + entry); falls back to
      request.url.hostname / request.url.port when the header is
      absent/blank.
    - A malformed forwarded PORT (out-of-range "evil.com:99999" or
      non-numeric ":abc") makes urlsplit().port raise ValueError —
      the forwarded header is UNTRUSTED input, so it is IGNORED with
      a warning and host+port fall back to the direct request origin
      instead of crashing (login keeps working; worst case the
      derived redirect_uri differs from the IdP's registered URI and
      the IdP rejects it on the normal OIDC error path). The scheme
      still comes from X-Forwarded-Proto (an independent header).

    `request` is duck-typed (only request.headers.get() and
    request.url.{scheme,hostname,port} are read), so callers pass a
    Starlette Request without this leaf importing starlette at
    runtime."""
    scheme = ((request.headers.get("x-forwarded-proto") or "")
              .rsplit(",", 1)[-1].strip().lower()) \
        or request.url.scheme
    xfh = (request.headers.get("x-forwarded-host") or "").strip()
    if xfh:
        entry = xfh.rsplit(",", 1)[-1].strip()
        try:
            p = urlsplit("//" + entry)
            port = p.port
        except ValueError:
            # Malformed forwarded port (untrusted header): ignore the
            # whole X-Forwarded-Host value and degrade to the direct
            # request origin rather than crashing (see docstring).
            log.warning("ignoring malformed X-Forwarded-Host port: %r",
                        xfh)
            host = (request.url.hostname or "").lower()
            port = request.url.port
        else:
            host = (p.hostname or "").lower()
    else:
        host = (request.url.hostname or "").lower()
        port = request.url.port
    return scheme, host, port


# Truncation cap for HTTP 400 response error strings (named so the
# magic [:300] slice has a single owner — Linting N2; ERR_MESSAGE_MAX
# and BUSY/MUTATING_STATUSES moved with their consumers — Arch Major 2/4).
ERR_RESPONSE_MAX = 300  # HTTP 400 response `error` fields


def scrub_error(msg: object) -> str:
    """Replace absolute container paths with $VAR names, then delegate the
    secret replacement to scrub_secrets (Arch M3 / Ponytail N3: the
    secret replace loop now lives in util — one owner). Error text sent to
    callers / state.json must not leak the filesystem layout or the
    Civitai API key / HF token (HP-1 / L-NEW-5: requests exceptions embed
    full download URLs including token=...).

    R8-LintM6: moved here from workflows, where the scrubbing function
    was underscore-private yet imported across the package by server.py;
    public + leaf keeps the scrubbing contract in one place (behavior
    unchanged: same path-substitution order, same scrub_secrets
    delegation)."""
    msg = str(msg or "")
    for var, path in (("$MODEL_ROOT", config.MODEL_ROOT),
                     ("$HOT_MODEL_ROOT", config.HOT_MODEL_ROOT),
                     ("$HF_HOME_COLD", config.HF_HOME_COLD),
                     ("$HF_HOME_HOT", config.HF_HOME_HOT),
                     ("$CIVITAI_DIR_COLD", config.CIVITAI_DIR_COLD),
                     ("$CIVITAI_DIR_HOT", config.CIVITAI_DIR_HOT)):
        if path:
            msg = msg.replace(path, var)
    return scrub_secrets(msg, (config.CIVITAI_API_KEY, config.HF_TOKEN))
