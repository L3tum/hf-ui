"""Declarative record-field schema — the ONE source of truth for the
state-file boundary (Arch #4, themed review, High).

WHY THIS EXISTS
---------------
`state.json` IS the library record (this app has no database) and the
README documents it as hand-editable, so every value crossing the file
boundary is untrusted, and every value the app writes has to be believed
forever.  Neither edge had a rule: `records.ModelRecord` is a
`total=False` TypedDict (every field optional as far as the type checker
is concerned), `StateStore.update(**fields)` wrote arbitrary keys
verbatim, and `StateStore._load()` had accumulated a stack of bespoke
heal passes — each an ad-hoc `if` for one shape of bad data.  Net
effect: a bad hand-edit, or an internal bug that writes a wrong-typed
field, was only ever discovered by whichever code touched it next.

This module replaces that stack with a declarative table (`FIELDS`):
for every persisted field it names the type(s), nullability, whether the
app always writes it (`required`), the fresh-record default, the value a
load-time heal writes instead (`heal_value`), and the value-level rules
(enum membership, NUL-free path strings, list element types).
`StateStore._load()` and the two public write seams (`upsert`, `update`)
read the SAME table, so the read edge and the write edge cannot drift.

WHY A NEW MODULE INSTEAD OF records.py
--------------------------------------
records.py is a deliberate zero-dependency leaf (it imports only
`typing`) imported by ~a dozen modules: server, workflows, discovery,
add_model, update_checks, reconcile, both sources, …  The rules below
need logging + validation machinery, and they need
`records.KNOWN_STATUSES`, so putting them in records.py would both drag
that machinery into every import in the app and make records.py import
itself.  The dependency therefore runs one way:

    records.py (static shape + status vocabulary)
        ^ schema.py (the boundary rules — this module)
            ^ state.py (the only caller: _load / upsert / update)

`ModelRecord` stays as the STATIC mirror mypy reads (a TypedDict cannot
be synthesised from a runtime table in a way mypy understands); the
runtime authority for the field set is `FIELDS`, and the drift tripwire
`tests/unit/test_followup_pins.py::test_record_schema_owners_agree`
fails if the TypedDict, `FIELDS` and `state.new_record()` ever disagree.

POLICY: UNKNOWN KEYS ON LOAD — KEEP (verbatim) + WARN ONCE
---------------------------------------------------------
A key the schema does not know is kept in the record, written back
unchanged, and reported once per load.  Reasons:
  * `state.json` is the operator's file.  Foreign keys are exactly what
    hand-editing produces (a private `#owner` tag, a note, a field from
    a tool of theirs).  Dropping one at load would destroy data the app
    never wrote, on a boot the operator did not ask for.
  * Downgrade safety: the `version != 1` warning in `_load()` already
    admits that a NEWER build may add fields.  A load that dropped
    unknown keys would silently delete the newer build's data on
    rollback, which is strictly worse than carrying it.
  * Keeping is safe: nothing in the app reads a key it does not name,
    so a foreign key is inert metadata.  (Arch #4's real hazard —
    wrong-TYPED known fields reaching real consumers — is handled by
    the per-field rules, not by key deletion.)
Consequence: an unknown key alone never marks a file as healed, so it
never rewrites an otherwise-clean file.  The WRITE path deliberately
differs — see `enforce_save`.

POLICY: THE SAVE PATH — RAISE ON AN UNKNOWN KEY, DROP A WRONG-TYPED ONE
-----------------------------------------------------------------------
`enforce_save()` runs on the two public write seams and refuses to
persist what it cannot vouch for.  The two failure classes get
deliberately different answers:

  * UNKNOWN KEY -> raise `SchemaViolation` (a KeyError subclass), BEFORE
    anything is mutated.  No external input can invent a new key name —
    key names come from app code (`new_record(**fields)`,
    `update(**fields)`), so an unknown key is always a programmer error
    (a typo'd field name is the classic case), and the loud answer is
    the correct one: a silently dropped field means a feature that
    quietly stops working and is discovered by the next reader of the
    record — the exact failure mode this finding is about.  The raise
    happens before the mutation, so a rejected write leaves the store
    and the file untouched; job-layer call sites settle as an ordinary
    job error and route call sites 500 with the field named.
    Accepted cost: a route that ever passed a stray key would 500.
    Every mutation route is covered by the API suite, so this fires in
    development/CI, not in the field.
  * WRONG-TYPED VALUE -> log at ERROR and drop THAT ONE KEY, applying
    and persisting the rest.  Values, unlike key names, DO arrive from
    the network: `sources/civitai.py` and `sources/huggingface.py`
    stamp record fields straight from API payloads
    (`civitai_model_id`, `publish_date`, `remote_sha`, …).  A remote
    shape change is therefore not reliably a programmer error, and
    raising for it would 500 add/import/check on an upstream change and
    — worse — throw away the OTHER, valid fields of the same write.
    Dropping one unverifiable field costs at most one derived badge or
    size until the next successful write, keeps the UI mutation
    working, and keeps the unverifiable value OUT of the one file that
    must stay trustworthy.  The load rules heal the same class for
    hand-edits, so the value never reaches a consumer either way.
    ERROR (not WARNING) is deliberate: the drop must be as loud as a
    traceback in `docker logs`.

Both halves keep the two data-safety invariants of the whole module: a
record is never dropped because one field is bad, and one bad record
never costs the operator the other records.
"""
import copy
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .records import KNOWN_STATUSES
from .util import now_iso

log = logging.getLogger("hf_ui.schema")

# The state envelope: {"version": int, "models": {id: record}}.
CURRENT_VERSION = 1
ENVELOPE_KEYS = frozenset({"version", "models"})

# A record as it exists in memory / on disk (the TypedDict is the
# static mirror; this alias is what the runtime rules see).
Record = dict[str, Any]

# --- heal strategies (what a LOAD-time rule writes) --------------------
HEAL_DEFAULT = "default"        # write the field's default/heal_value
HEAL_ADOPT_KEY = "adopt_key"    # `id`: adopt the store's dict key
HEAL_STATUS_ERROR = "status"    # `status`: "error" + an explanation


class SchemaViolation(KeyError):
    """A write the schema refuses to persist (Arch #4 save policy).

    Subclasses KeyError so the historical failure mode of an id-less
    `upsert()` (KeyError out of `record["id"]`) stays a KeyError for
    any caller that catches it — only the message gets better."""


# Sentinel: "no explicit heal_value, use the field's default".
_IMPLICIT = object()


@dataclass(frozen=True)
class Field:
    """One persisted field's rule set.

    `default` may be a value or a no-arg factory (`list`, `now_iso`);
    factories are called per record so no two records share a mutable
    default.  `heal_value` overrides the value a LOAD heal writes, for
    the fields where the fresh-record default is the wrong answer
    (`added_at`: inventing a timestamp for the operator's null would
    silently re-sort the UI list; "" renders as the same "—" and says
    "unknown").

    `required` marks what the app itself always writes — every record it
    creates goes through `new_record()` -> `record_defaults()`, which
    supplies all of them. It is a DOCUMENTATION + test flag, not a load
    rule: `_load` invents no keys for any field, required ones included
    (`sanitize_loaded_record` says why), and the flag's only consumer is
    the drift tripwire `tests/unit/test_followup_pins.py`, which fails if
    `new_record()` ever stops supplying a required field. It exists so
    the schema states which absences are normal (optional, or a
    hand-written record) and which mean the file was not written by this
    app.
    """

    name: str
    types: tuple[type, ...]
    nullable: bool = True
    default: Any = None
    required: bool = False
    enum: frozenset[str] | None = None
    no_nul: bool = False
    elem: tuple[type, ...] | None = None
    heal_value: Any = _IMPLICIT
    heal: str = HEAL_DEFAULT

    # -- rule evaluation ------------------------------------------------
    def type_names(self) -> str:
        return " or ".join(t.__name__ for t in self.types) if self.types else "any"

    def reject(self, value: Any) -> str | None:
        """None when `value` satisfies the rule, else the reason — a
        fragment of the log/raise message, never bare 'invalid'."""
        if value is None:
            return None if self.nullable else "must not be null"
        # bool is a subclass of int: an int field must not accept True.
        if isinstance(value, bool) and bool not in self.types:
            return f"expected {self.type_names()}, got bool"
        if self.types and not isinstance(value, self.types):
            return f"expected {self.type_names()}, got {type(value).__name__}"
        if self.enum is not None and value not in self.enum:
            return f"must be one of {sorted(self.enum)}"
        if self.no_nul and isinstance(value, str) and "\x00" in value:
            return "contains a NUL byte"
        return None

    def elem_ok(self, value: Any) -> bool:
        """True when one list element satisfies `elem` (whole-list type
        errors are `reject()`'s job)."""
        if self.elem is None:
            return True
        # Same bool-is-a-subclass-of-int trap `reject()` guards: an
        # `elem` that admits int must not admit True. No field declares
        # an int element TODAY, so this line is exercised by a direct
        # rule test, not through the store (pin:
        # test_the_bool_element_guard_is_not_dead_code) — do not delete
        # it as unreachable.
        if isinstance(value, bool) and bool not in self.elem:
            return False
        return isinstance(value, self.elem)

    def bad_elements(self, value: Any) -> list[Any]:
        """Elements of a list field that violate `elem` ([] when the
        value is fine)."""
        if not isinstance(value, list):
            return []
        return [v for v in value if not self.elem_ok(v)]

    def heal_target(self) -> Any:
        """The value a load-time heal writes for this field."""
        chosen = self.default if self.heal_value is _IMPLICIT else self.heal_value
        return chosen() if callable(chosen) else copy.copy(chosen)

    def fresh(self) -> Any:
        return self.default() if callable(self.default) else copy.copy(self.default)


def _str_field(name: str, **kw: Any) -> Field:
    return Field(name, (str,), **kw)


def _int_field(name: str, **kw: Any) -> Field:
    return Field(name, (int,), **kw)


# ---------------------------------------------------------------------------
# THE table: one entry per persisted field, in ModelRecord's declaration
# order.  `busy` is deliberately absent — server._enrich adds it to the
# API response copy only and it is never persisted, so it is not an
# allowed key on either edge (tripwire: test_record_schema_owners_agree).
# ---------------------------------------------------------------------------
FIELDS: tuple[Field, ...] = (
    # Bugs LOW-1 / LOW-3: `id` must equal the store's dict key.  A record
    # whose id is absent/empty reached `st.update(record["id"], ...)` as
    # an unhandled KeyError (permanent 500 on check-updates); one whose
    # id merely DIFFERED from its key wrote through to another record.
    # Both are healed by adopting the key (upsert keys by record["id"],
    # so the key is the canonical value).
    _str_field("id", nullable=False, required=True, heal=HEAL_ADOPT_KEY),
    # `source` selects the source class.  NOT enum'd on purpose: the
    # registry lives in sources/ (one import away from a cycle) and an
    # unknown source already has a designed answer — get_source()
    # returns None, the check no-ops, and job_download settles
    # status="error" (F10).  Healing the string away would hide it.
    _str_field("source", required=True),
    _str_field("name"),
    _str_field("repo_id"),
    _int_field("civitai_model_id"),
    _int_field("civitai_version_id"),
    # Path-shaped strings: a NUL byte is well-formed JSON but kills
    # every os.path/realpath consumer (ValueError -> 500 on every 5 s
    # poll, plus stuck unhot/delete — Bugs LOW, themed review round 3).
    _str_field("civitai_dir", no_nul=True),
    _str_field("local_dir", no_nul=True),
    Field("include", (list,), elem=(str,)),
    _str_field("revision"),
    # NOTE_MAX_LENGTH (records.py) is a TRANSPORT cap enforced by the
    # request schemas; the persisted field deliberately has no length
    # rule — a state file is not the place to truncate an operator's
    # note, and a load-time truncation would be silent data loss.
    _str_field("note"),
    Field("files", (list,), nullable=False, default=list, required=True,
          elem=(dict,)),
    # `hot` gates DESTRUCTIVE work (B1: the hot artifact dir is
    # app-claimed, so delete/unhot rmtree it).  A wrong-typed value
    # therefore heals to the falsy default rather than to bool(value):
    # coercing the operator's "hot": "false" to True would authorize a
    # recursive delete they explicitly denied.
    Field("hot", (bool,), nullable=False, default=False, required=True),
    # Bugs MEDIUM-1 (round 7): the crash-loop guard.  An unhashable or
    # unknown status made `rec.get("status") in BUSY_STATUSES` raise
    # TypeError during startup reconciliation -> uvicorn never bound ->
    # `restart: unless-stopped` infinite crash-loop.  "error" — not the
    # fresh-record "pending" — because "pending" is a BUSY status: it
    # would freeze the record behind the 409 guards forever and start a
    # job for a model whose real state is unknown.
    _str_field("status", nullable=False, enum=KNOWN_STATUSES,
               default="pending", required=True, heal=HEAL_STATUS_ERROR),
    _str_field("message", nullable=False, default="", required=True),
    _str_field("added_at", nullable=False, default=now_iso, required=True,
               heal_value=""),
    _str_field("downloaded_at"),
    # None = "not yet measured" (triggers a live walk); 0 = measured
    # zero (Perf F10).  Hence nullable, and no heal to 0.
    _int_field("size_bytes"),
    _int_field("hot_size_bytes"),
    _str_field("publish_date"),
    _str_field("remote_last_modified"),
    _str_field("remote_sha"),
    _str_field("remote_version_updated_at"),
    _str_field("last_update_check"),
    Field("update_available", (bool,)),
    _str_field("error"),
    # Which job settled the current error; NOT enum'd — its only
    # consumer tests `!= "make_hot"` (server.py), for which None and an
    # unknown string behave the same, so a heal would buy nothing.
    _str_field("error_op"),
)

BY_NAME: dict[str, Field] = {f.name: f for f in FIELDS}
PERSISTED_KEYS: frozenset[str] = frozenset(BY_NAME)

# The two rules that must run even when their field is ABSENT, because
# the absence is itself the defect they guard. Every other absent field
# stays absent (`sanitize_loaded_record` spells out why).
_ABSENCE_IS_BUG = {HEAL_ADOPT_KEY, HEAL_STATUS_ERROR}


# ---------------------------------------------------------------------------
# LOAD edge (untrusted: hand-edited / older / damaged files)
# ---------------------------------------------------------------------------
def _heal_adopt_key(rec: Record, store_key: str, bad: Any) -> None:
    """`id` absent/empty/drifted -> the store's dict key (canonical)."""
    rec["id"] = store_key


def _heal_status_error(rec: Record, store_key: str, bad: Any) -> None:
    """`status` absent/malformed/unknown -> "error" + a one-line
    explanation.  Always overwrites `error`: a stale pre-existing error
    string would otherwise describe a DIFFERENT failure."""
    rec["status"] = "error"
    rec["error"] = (f"malformed status {bad!r} in state file; "
                    f"set to 'error' at load time")




def record_defaults() -> Record:
    """A fresh record with every schema field at its default —
    `state.new_record()`'s body (one owner of the default dict)."""
    return {f.name: f.fresh() for f in FIELDS}


def unknown_keys_of(models: dict[str, Any]) -> set[str]:
    """Keys present in loaded records that the schema does not name."""
    return {k for rec in models.values() if isinstance(rec, dict)
            for k in rec if k not in BY_NAME}


def warn_unknown_keys(models: dict[str, Any], path: str) -> None:
    """LOAD policy, once per file: foreign keys are KEPT verbatim.

    See the module docstring's POLICY note: dropping them would destroy
    operator data (and a newer build's fields on rollback), and nothing
    reads a key it does not name — so they are inert, cheap to keep, and
    worth one warning line so a typo'd field is at least visible."""
    unknown = unknown_keys_of(models)
    if unknown:
        log.warning(
            "state: %s carries unknown record key(s) %s; kept verbatim "
            "(hf_ui/schema.py FIELDS names the persisted fields)",
            path, ", ".join(repr(k) for k in sorted(unknown)))


def sanitize_loaded_record(rec: Record, store_key: str, path: str) -> bool:
    """HEAL one record read from disk, in place, and report whether
    anything changed (the caller persists once if any record did).

    ONE pass over `FIELDS` replaces the old stack of bespoke passes
    (Bugs MEDIUM-1 status, Bugs LOW-1/LOW-3 id, Bugs-replay M1-M3 +
    Bugs LOW round-3 local_dir).  Guarantees, whatever the rules find:
      * the record is NEVER dropped — a bad field heals to its default;
      * an absent OPTIONAL key stays absent (`_load` has never invented
        keys, so a clean-but-minimal hand-edited file keeps its shape and
        is not rewritten); only `id`/`status`, whose absence IS a defect,
        are healed in;
      * an unknown key is left alone (see warn_unknown_keys).
    """
    changed = False
    for f in FIELDS:
        special = f.heal in _ABSENCE_IS_BUG
        if f.name not in rec and not special:
            # ABSENT means ABSENT — deliberately NOT filled from the
            # default. Two reasons, both behavioural:
            #   * `_load` has never filled absent fields (records keep
            #     exactly the keys the file had) and every consumer
            #     reads optionals with `.get()` (`server._enrich`,
            #     `_snapshot`, the routes), so inventing keys here would
            #     be an observable change on a file that is fine — and
            #     worse for `added_at`, whose default is `now_iso()`: a
            #     hand-added record would be stamped with today and
            #     re-sorted in the operator's library list. Arch #4 is
            #     about wrong VALUES reaching consumers, not about
            #     absent optionals.
            #   * Completeness where it matters is the WRITE side's job:
            #     every app-created record goes through `new_record()`
            #     (which fills every default from this same table), so
            #     the store's own records are complete. A key only a
            #     hand-edit omitted stays omitted.
            # The two `special` rules are exempt because an absent
            # `id`/`status` IS the defect they guard (Bugs LOW-1, Bugs
            # MEDIUM-1), not an optional the operator chose to skip.
            continue
        # For the two special rules, an ABSENT field is exactly the
        # defect they guard (Bugs LOW-1's missing `id`, Bugs MEDIUM-1's
        # missing `status`), so it is evaluated as the None it reads as.
        value = rec.get(f.name)
        reason = f.reject(value)
        if reason is None and f.heal == HEAL_ADOPT_KEY and value != store_key:
            # Bugs LOW-3: a record's `id` must equal its key in `models`.
            # That is a CROSS-FIELD rule the Field's own rule cannot see
            # — a perfectly well-formed str id can still be the wrong id
            # (a hand-edited `"id": "WRONG--id"`, or a copy-pasted
            # record) — so the store key is compared here, the only
            # place the key exists. Left unchecked, the two identities
            # diverge: `_save`/SSE/jobs key off the dict, `record["id"]`
            # rides in the payload, and a UI action then mutates the
            # record it is not pointing at.
            reason = f"id {value!r} differs from its store key"
        if reason is not None:
            if f.heal == HEAL_STATUS_ERROR:
                log.warning("state: models[%r] has malformed status %r in "
                            "%s; set to 'error'", store_key, value, path)
                _heal_status_error(rec, store_key, value)
            elif f.heal == HEAL_ADOPT_KEY:
                log.warning("state: models[%r] has id %r != store key %r "
                            "in %s; adopting the store key",
                            store_key, value, store_key, path)
                _heal_adopt_key(rec, store_key, value)
            else:
                # Sec L3 (round 5) wording, now generated from the rule:
                # the message names the field, the bad value and WHY it
                # is bad ("expected str, got int" / "contains a NUL
                # byte"), which is what the hand-written per-pass
                # messages used to spell out one class at a time.
                log.warning("state: models[%r] has %s %r in %s (%s); "
                            "cleared (treated as unset)",
                            store_key, f.name, value, path, reason)
                rec[f.name] = f.heal_target()
            changed = True
            continue
        bad_elems = f.bad_elements(value)
        if bad_elems and isinstance(value, list):
            # The isinstance() is for the type checker (value is
            # `Any | None` here); at runtime `bad_elements` only answers
            # non-empty for an actual list.
            # Keep the operator's usable elements, drop the unusable
            # ones (Arch #4 data-safety: bad data costs as little as
            # possible — here, one element, never the record).
            log.warning("state: models[%r] has %d non-%s element(s) in %s "
                        "in %s; dropped from the list", store_key,
                        len(bad_elems),
                        " or ".join(t.__name__ for t in f.elem or ()),
                        f.name, path)
            rec[f.name] = [v for v in value if f.elem_ok(v)]
            changed = True
    return changed


# ---------------------------------------------------------------------------
# SAVE edge (internal code writing the library record)
# ---------------------------------------------------------------------------
def enforce_save(fields: Mapping[str, Any], *, op: str,
                 store_key: str | None = None) -> Record:
    """Gate one write from app code; return the fields to apply.

    Called by `StateStore.upsert` (a whole record) and
    `StateStore.update` (a field delta) — see the module docstring's
    POLICY note for WHY an unknown key raises and a wrong-typed value is
    dropped.  Raises before returning anything, so a rejected call
    mutates nothing.

    `store_key` (the `models` dict key) lets the `id` rule refuse
    `update(mid, id=other)`: re-parenting a record through a field write
    is Bugs LOW-3's cross-record contamination written on purpose.
    """
    out: Record = {}
    for key, value in fields.items():
        f = BY_NAME.get(key)
        if f is None:
            raise SchemaViolation(
                f"{op}: {key!r} is not a persisted record field "
                f"(hf_ui/schema.py FIELDS names the {len(FIELDS)} "
                "allowed keys; server._enrich's `busy` is UI-only and "
                "is not persisted)")
        reason = f.reject(value)
        if reason is not None:
            log.error("state: REFUSING to persist %s=%r (%s) on %s; key "
                      "dropped, the rest of the write applies "
                      "(Arch #4 save policy)",
                      key, value, reason, store_key or op)
            continue
        if f.bad_elements(value):
            log.error("state: REFUSING to persist %s=%r (a %s element is "
                      "not a %s) on %s; key dropped (Arch #4 save policy)",
                      key, value, f.name,
                      " or ".join(t.__name__ for t in f.elem or ()),
                      store_key or op)
            continue
        if key == "id" and store_key is not None and value != store_key:
            raise SchemaViolation(
                f"{op}: refusing to write id={value!r} onto store key "
                f"{store_key!r} — the two are the same identity (Bugs "
                f"LOW-3); update the record under its own key instead")
        out[key] = value
    if op == "upsert":
        rid = out.get("id")
        if not isinstance(rid, str) or not rid:
            raise SchemaViolation(
                f"upsert: a record needs a non-empty string id (got "
                f"{rid!r}) — state.json keys records by id")
    return out
