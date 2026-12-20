"""The set-local-dir command core — the operation POST
/api/models/{mid}/local-dir performs, moved out of hf_ui/server.py
(Arch Major-2 / Ponytail S2, themed project-wide review: a ~190-line
synchronous operation body inside a route handler is the same defect
Arch Major-2 fixed for the add route, and this one additionally reached
into hf_ui/local_dir.py by underscore-prefixed name).

Why a new module rather than growing hf_ui/local_dir.py: local_dir.py is
documented as POLICY ONLY ("the CHECKS are one function; the refusal TEXT
stays at the sites because entry points speak HTTP-user language and
job-time sites speak operational language"). This file IS one of those
sites — it owns the command's HTTP language (status codes + user-facing
wording), its state settle, and the artifact removal that clearing a hot
record owes. hf_ui/add_model.py is the sibling that owns the add
command's core; the shape is deliberately the same.

What stays in the route (hf_ui/server.py), and only this: the 404 lookup,
the actor, the audit lines (refused / ok), and rendering the returned
refusal into a response. That is HTTP + audit attribution, not policy.

Contract (mirrors discovery.import_one / add_model.add_one): plain values
in — the PRE-UPDATE record dict plus the raw request value, no framework
Request objects — and it NEVER raises for an expected precondition. It
returns ``(value, None)`` on success, where value is
``{"local_dir": <settled path or None>, "clear_hot": bool}`` (clear_hot
tells the route that the settle also wrote hot=False + hot_size_bytes=0,
which the state-change audit line must report — finding 6a), or
``(None, SetLocalDirRefusal)`` where ``refusal.status_code`` rides with
the reason at the source (Arch Medium-4: renaming a message can never
change a status code).
"""
from dataclasses import dataclass

from . import discovery
from . import state as state_mod
from .local_dir import (
    check_hot_artifact_destination,
    check_local_dir,
    find_artifact_overlap,
    find_local_dir_overlap,
    remove_hot_local_dir_artifact,
)
from .records import BUSY_STATUSES
from .util import ERR_RESPONSE_MAX, scrub_error


@dataclass
class SetLocalDirRefusal:
    """A refusal of the set-local-dir command. ``status_code`` is the
    route's HTTP status (400 shape/policy refusals, 409 ownership /
    busy / hot-derivation conflicts); the reason is the user-facing
    wording, rendered into the single {"error": ...} envelope (Arch M5)
    by the route."""
    reason: str
    status_code: int


def set_local_dir_one(record: dict, new_local_dir: str | None,
                      *, mid: str | None = None
                      ) -> tuple[dict | None, SetLocalDirRefusal | None]:
    """Assign (or clear) a destination dir on a tracked HF record — the
    command behind the UI's assign/clear dropdown (imported models get a
    dropdown of untracked model dirs under $MODEL_ROOT).

    ``record`` is the PRE-UPDATE record dict (the route's
    ``_record_or_404`` result — the caller resolved the 404); ``mid`` is
    only needed for the exclude-id of the cross-record scans and falls
    back to ``record["id"]``. ``new_local_dir`` is the raw request value
    (None/""/whitespace all mean "clear").

    Semantics of an assignment — the SAME field the add route sets, so
    the whole existing behavior graph applies: updates re-run
    snapshot_download(local_dir=...) INTO it (incremental), make-hot
    copies the PLAIN model dir to $HOT_MODEL_ROOT/<relpath> (the
    "hot artifact") and mirrors ONLY refs/ + trees/ from the cold
    repo dir into the hot HF home's repo dir (nothing lands under the
    hot home's snapshots/), and DELETE rmtree()s it. That last one is
    why the validation is strict:
    - containment ($MODEL_ROOT/$HOT_MODEL_ROOT) + reserved-path refusal
      (the add route's rules verbatim — a hostile local_dir would
      otherwise become a delete-rmtree primitive);
    - the dir must exist;
    - single ownership — another record already claiming an
      OVERLAPPING dir is a 409 (F-1, themed review round 4:
      containment-aware — two records with nested local_dirs would
      make either one's delete/update destroy the other's files);
    - a HOT record's local_dir cannot be reassigned while hot (409 —
      Bugs F3, round 4: the hot artifact is derived from the current
      local_dir; unhot first, then reassign).

    Clearing (None) is the inverse and allowed for HF records — and
    since round 5 (Bugs MEDIUM-1) clearing a HOT record also removes the
    hot artifact derived from its current local_dir (warn-and-skip on
    policy refusal, like unhot's artifact step; self-serving records
    whose local_dir is already under $HOT_MODEL_ROOT have nothing
    derived and are unaffected). Since round 6 (A1) a clear while hot is
    refused with 409 when the artifact destination fails the same
    cross-record gate the unhot route runs (e.g. another record's
    local_dir nested inside the artifact would be destroyed by the
    rmtree).

    Synchronous by design (same class as the unhot route): a validated
    field write, plus that artifact removal when clearing while hot.
    """
    mid = mid or record["id"]

    def refuse(status: int, why: str) -> tuple[None, SetLocalDirRefusal]:
        return None, SetLocalDirRefusal(reason=why, status_code=status)

    if record.get("source") != "huggingface":
        # R11-BugsL3 idiom: local_dir is HF-only — a Civitai record with
        # a local_dir would track a model whose files are never there.
        return refuse(400, "local_dir is only supported for "
                           "Hugging Face models")
    if record.get("status") in BUSY_STATUSES:
        return refuse(409, "model is busy; retry when the current "
                           "operation finishes")

    val = (new_local_dir or "").strip() or None
    if val is not None:
        # Bugs F3 (themed review, round 4): reassigning local_dir on
        # a HOT record orphans the hot artifact derived from the OLD
        # local_dir (nothing removes it; a future record claiming
        # that path merges the stale-generation files into its
        # artifact). Refuse the SET while hot — unhot first (it
        # removes the old artifact through the policy gate), then
        # reassign. Clearing (None) REMOVES the derived artifact
        # first when the record is hot (Bugs MEDIUM-1, themed review
        # round 5 — the pre-round-5 claim that clearing "removes
        # nothing" was false: unhot() and start_delete() key
        # artifact removal on record["local_dir"], so a cleared value
        # left the artifact at $HOT_MODEL_ROOT/<relpath> to survive
        # both, and a later record claiming that relpath merged the
        # stale-generation files into its serving dir), warn-and-skip
        # on policy refusal like unhot.
        if record.get("hot"):
            return refuse(409, "unhot the record before "
                               "changing local_dir (the hot "
                               "artifact is derived from the "
                               "current local_dir)")
        # H1 (themed project-wide review): the policy check is ONE
        # function (check_local_dir: normalize + containment +
        # reserved + existence); this command renders the verdict as
        # HTTP-user wording. The relative-path idiom (a bare relative
        # path means 'under $MODEL_ROOT') lives inside the check.
        verdict = check_local_dir(val, require_existing=True)
        val = verdict.path
        if not verdict.ok:
            if verdict.kind == "containment":
                return refuse(400, "local_dir must resolve to a path "
                                   "under $MODEL_ROOT or "
                                   "$HOT_MODEL_ROOT")
            if verdict.kind == "invalid":
                # Security LOW-1 (themed review, round 4): NUL bytes
                # in the client value — "not a valid path", not the
                # "must resolve under ..." wording.
                return refuse(400, "local_dir is not a valid path")
            if verdict.kind == "reserved":
                return refuse(400, "local_dir must not be under hf-ui's "
                                   "own state/civitai/cache sub-paths")
            if verdict.kind == "reserved_ancestor":
                # Arch Minor 6 (themed review, round 3): the
                # contains-direction arm (distinct from the
                # under-direction "reserved" arm above).
                return refuse(400, "local_dir must not contain "
                                   "hf-ui's own state/civitai/cache "
                                   "sub-paths")
            return refuse(400, "local_dir must be an existing "
                               "directory")
        # F-1 (themed review, round 4): the entry scan is
        # containment-aware (find_local_dir_overlap) — two records
        # with NESTED local_dirs would be mutually destructive on
        # delete/update, so assignment is refused, not just
        # equality (the pre-round-4 scan was
        # find_local_dir_owner; equality is the special case).
        owner = find_local_dir_overlap(state_mod.store(), val,
                                       exclude_id=mid)
        if owner is not None:
            return refuse(409, f"local_dir overlaps the local_dir "
                               f"of record {owner}")
        # H2 (themed review, round 5): the entry scan was
        # local_dir->local_dir only — a candidate claiming ANOTHER
        # record's derived hot artifact passed entry and merged into
        # the incumbent's serving dir at download time.
        art_owner = find_artifact_overlap(state_mod.store(), val,
                                          exclude_id=mid)
        if art_owner is not None:
            return refuse(409, f"local_dir overlaps the hot artifact "
                               f"of record {art_owner}")
    else:
        # H1 (themed review, round 5): clearing local_dir while HOT
        # REMOVES the derived artifact first (Bugs MEDIUM-1 — the
        # pre-round-5 clear-orphaned-artifact bug: unhot() and
        # start_delete() key artifact removal on
        # record.get("local_dir"), so once cleared it was None and
        # the artifact at $HOT_MODEL_ROOT/<relpath> survived both,
        # and a later record claiming that relpath merged the
        # stale-generation files into its serving dir). strict=False
        # = warn-and-skip on policy refusal — the same semantics as
        # unhot's artifact step. The full cross-record gate
        # (check_hot_artifact_destination) runs here now (A1, round
        # 6), matching the unhot route — pre-round-6 only the
        # helper's config-only backstop ran at this level. The
        # helper itself still handles derivation-None, poison
        # values, and the reserved-collision refusal internally;
        # self-serving records (local_dir under $HOT_MODEL_ROOT)
        # are natural no-ops.
        if record.get("hot") and record.get("local_dir"):
            # A1 (themed review, round 6): the clear-while-hot branch is a
            # mutation entry point for the derived artifact — run the SAME
            # cross-record gate the unhot route runs BEFORE the rmtree
            # (pre-round-6 only the helper's config-only backstop ran here,
            # so ARM Y — another record's local_dir nested inside the
            # artifact — was unchecked: clear would silently destroy that
            # record's files).
            reason = check_hot_artifact_destination(state_mod.store(),
                                                    record)
            if reason is not None:
                return refuse(409, "clear refused: "
                                   f"{scrub_error(reason)[:ERR_RESPONSE_MAX]}")
            remove_hot_local_dir_artifact(
                record.get("repo_id") or record.get("name") or mid,
                record["local_dir"], strict=False)

    # Themed review (finding 6a): report whether the settle below ALSO
    # writes hot=False + hot_size_bytes=0 (the clear-while-hot path), so
    # the route's audit event `changes` includes those fields — the
    # pre-fix event reported local_dir only and omitted the hot-side
    # changes this command writes.
    clear_hot = bool(record.get("hot") and record.get("local_dir"))
    if clear_hot:
        # F1 (themed review, round 7), guarded (themed review, round 8):
        # clearing local_dir while hot removed the record's ONLY serving
        # bytes at the hot root (the artifact rmtree above) — but that
        # premise holds ONLY for local_dir-bearing records. For
        # cache-mode records (no local_dir) this command never touches
        # the record's serving bytes (they live under $HF_HOME_HOT), so
        # the hot fields must be left alone — the pre-guard settle was
        # the round-8 F1 regression (badge lied about serving state,
        # hot_size_bytes=0 suppressed re-walk, and /update's
        # hot-resync skip made the untouched hot copy stale forever).
        state_mod.store().update(mid, local_dir=val, hot=False,
                                 hot_size_bytes=0)
    else:
        # Round-8 regression fix: cache-mode / cold records keep their
        # hot state on a local_dir clear — pre-round-7 behavior for
        # these records (the old route updated only local_dir).
        state_mod.store().update(mid, local_dir=val)
    # The dir just became (or stopped being) tracked — refresh the
    # discovery panel + the assign dropdowns immediately instead of up
    # to one listing TTL later (settle_imported's idiom).
    discovery.invalidate_discover_listing()
    return {"local_dir": val, "clear_hot": clear_hot}, None
