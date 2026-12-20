"""Update-check logic: per-record check dispatch + interval throttle.

Round-13 split (Arch H-3): moved out of stats.py — the re-export
façade that kept this module's public names importable from the old
location was deleted once every import site moved here.
"""
import copy
import logging

from . import audit, state
from .records import ModelRecord
from .sources import SOURCES
from .util import env_int

log = logging.getLogger("hf_ui.update_checks")

# R6-lint: named owner for the 6 h default used by _check_interval_seconds'
# empty + malformed fallbacks (was two bare `6 * 3600` literals).
_DEFAULT_CHECK_INTERVAL_SECONDS = 6 * 3600


def _check_interval_seconds() -> int:
    """F7: a set-but-empty `HF_UI_CHECK_INTERVAL` (classic compose footgun:
    `HF_UI_CHECK_INTERVAL:` in an env block) used to crash the app at
    import time (`int('')` -> ValueError); malformed values log and fall
    back to the default instead. F-C (themed project-wide review): a
    parsed value <= 0 would otherwise silently disable the throttle
    (`now - ts < CHECK_INTERVAL_SECONDS` is never true -> every record
    due on EVERY check-all run -> unbounded remote-call fan-out), so it
    is treated as malformed the same way: warn + default.

    Ponytail N2: the os.environ read is deliberate and call-time (not a
    config.py constant) so tests can monkeypatch the env — every other
    setting is import-time config.
    Ponytail S1: the read-parse core is util.env_int (shared with
    __main__._port_default).
    """
    value, raw = env_int("HF_UI_CHECK_INTERVAL",
                         _DEFAULT_CHECK_INTERVAL_SECONDS)
    if raw is not None:
        log.warning("HF_UI_CHECK_INTERVAL=%r is not an integer; "
                    "using the default (6 h)", raw)
        return _DEFAULT_CHECK_INTERVAL_SECONDS
    if value <= 0:
        # F-C (themed project-wide review): <= 0 would make the
        # CHECK_INTERVAL_SECONDS throttle pass on every check-all.
        log.warning("HF_UI_CHECK_INTERVAL=%r must be positive; "
                    "using the default (6 h)", value)
        return _DEFAULT_CHECK_INTERVAL_SECONDS
    return value


CHECK_INTERVAL_SECONDS = _check_interval_seconds()
# All other tunables are env vars (Arch m15) — check throttle now too.


def check_record(record: ModelRecord, store_key: str | None = None,
                 actor: str = "anonymous") -> ModelRecord:
    """Run the update check for one record, persist the result, return it.

    R8-F3: persist ONLY the fields the check actually changed. The
    previous field list persisted files/civitai_version_id from the
    REQUEST-TIME snapshot even when the check never touched them — a
    check in flight during an update then settled LAST and restored the
    pre-update files/civitai_version_id over the update job's settle
    (record/disk mismatch + a false "new version" badge). Settle-on-
    first-check still rides along correctly: when the check WRITES
    civitai_version_id/files/publish_date, those are changed fields and
    are persisted.

    Round-13 (Arch Medium-2): persists the changed fields under the
    CANONICAL STORE KEY (state.json's `models` dict key) — the same
    keying discipline as the job layer (R12-ArchM3 / Bugs LOW-3). For
    every record that exists the two are equal (upsert() keys by
    record["id"], and the load-time heal adopts the store key over a
    drifted id field — R12-BugsL3); `store_key` defaults to
    record["id"] for call sites that have no independent key (tests,
    legacy paths), while the routes/job paths pass the key they already
    hold (the URL's `mid` / the models dict key).
    """
    src = SOURCES.get(record.get("source"))
    if src is None:
        return record
    # R8-F3: persist only what the check changed (pre/post diff). The
    # pre-snapshot is a DEEP copy (Arch M1): a shallow dict(record)
    # would alias record["files"] between before/after, so a source
    # that mutates the files list in place (the natural shape of the
    # planned torrent source) would diff as "unchanged" and its change
    # would be silently never persisted — the same aliasing trap
    # job_download pays this deepcopy cost for (R6-Arch-3).
    pre = copy.deepcopy(record)
    src.check_for_updates(record)
    changed = {k: record[k] for k in record if record.get(k) != pre.get(k)}
    if not changed:
        return record
    st = state.store()
    key = store_key if store_key is not None else record["id"]
    updated = st.update(key, **changed) or record
    # state-change audit event: `changed` maps field -> NEW value;
    # `pre` (the pre-check snapshot) is the before side. A check that
    # changed nothing (the `return record` above) emits no event.
    model = {"id": key}
    if pre.get("name"):
        model["name"] = pre["name"]
    audit.record("state-change", "fields.changed", actor=actor, model=model,
                 changes={k: (pre.get(k), v) for k, v in changed.items()})
    return updated
