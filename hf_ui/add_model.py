"""The add (POST /api/models) operation core: AddRefusal + add_one().

H4 (server cleanup): extracted from server.py so the app-assembly
module keeps only routes/middleware/lifespan — mirroring why the
parallel import core already lives in discovery.import_one(). Same
idiom: plain-value parameters, never raises for an expected
precondition, and the runner passed explicitly (the leaf module holds
no process-global mutable state — the server hands over its
lifespan-scoped runner slot, exactly like
discovery.import_one(st, ...) receives its StateStore).
"""
import logging
import traceback
from dataclasses import dataclass

from . import discovery
from . import state as state_mod
from .jobs import JobRunner
from .local_dir import check_local_dir, find_artifact_overlap, find_local_dir_overlap
from .records import record_id_for
from .sources import CIVITAI_BASES, get_source
from .sources.base import (
    REMOTE_LOOKUP_SEM,
    CandidatesError,
    RemoteLookupError,
    slugify,
)
from .util import ERR_RESPONSE_MAX, scrub_error, valid_git_ref_name
from .workflows import job_download

log = logging.getLogger("hf_ui.add_model")


@dataclass(frozen=True, slots=True)
class AddRefusal:
    """An expected add precondition failure: the human-readable
    reason (byte-identical to the old inline-route error text) + the
    HTTP status code the route maps it to.

    Arch Major-2 (themed project-wide review): the same idiom as
    discovery.ImportRefusal — the code rides with the reason AT THE
    SOURCE, so renaming a message can never change a status code
    (Arch Medium-4 rationale).

    Two fields beyond ImportRefusal's (reason, status_code): they
    carry the add route's two NON-ENVELOPE response shapes, which
    the old inline route returned verbatim and the thin route renders
    byte-identically to today's:

    - ``candidates``: the 409 ambiguous-search body
      ``{"candidates": [...]}`` (the Civitai name search matched
      several models) — NOT the ``{"error": ...}`` envelope, so it
      rides as its own field; ``reason`` is never rendered in that
      branch.
    - ``id``: present ONLY on the 503 shutdown refusal — that body
      is ``{"id": mid, "error": ...}`` (the settled record's id,
      which the client needs to inspect it), again a non-envelope
      shape."""

    reason: str
    status_code: int
    candidates: list | None = None   # the 409 ambiguous-search shape
    id: str | None = None            # ONLY on the 503 shutdown refusal


def add_one(*, source: str, name: str | None, local_dir: str | None,
            include: str | None, revision: str | None,
            note: str | None,
            runner: JobRunner,
            actor: str = "anonymous") -> tuple[dict | None, AddRefusal | None]:
    """Add (track + queue the download of) ONE model — the operation
    core POST /api/models delegates to (Arch Major-2, themed
    project-wide review).

    Same idiom as discovery.import_one(): plain-value parameters (no
    framework Request objects), never raises for an expected
    precondition; returns ``(record, None)`` on success — the
    upserted record dict, ALSO in the concurrent-add case where
    runner.submit() refused because a sibling add already holds the
    job key (that in-flight job runs the download) — or
    ``(None, refusal)`` where refusal is an ``AddRefusal``:
    ``refusal.status_code`` rides with the reason AT THE SOURCE
    (Arch Medium-4 rationale: renaming a message can never change a
    status code) and ``refusal.candidates`` / ``refusal.id`` carry
    the add route's two non-envelope bodies (see AddRefusal).

    ``include`` is the raw comma-separated pattern string the request
    carried (parsed here exactly like the old inline route did);
    ``name`` / ``local_dir`` / ``revision`` / ``note`` are the raw
    request values (None allowed), normalized here exactly like the
    old route did.
    """
    # R11-PonytailD4-API: the torrent special-case ('planned, not yet
    # implemented') is gone — source="torrent" is not a registered
    # source id, so it falls into the generic unknown-source 400 below
    # like any other unregistered id (single rejection path).
    # Ponytail S3 (round-12 pass re-review): unified with the other
    # call sites — get_source() is the ONE source-lookup path (its
    # ValueError carries the same "unknown source: ..." message the old
    # membership check hand-built, now scrubbed like every other error
    # response).
    try:
        src = get_source(source)
    except ValueError as e:
        return None, AddRefusal(
            reason=scrub_error(str(e))[:ERR_RESPONSE_MAX], status_code=400)

    # Old inline-route semantics (`include = None; if req.include:
    # include = [...] or None`) in one expression: a falsy raw value
    # (None or "") parses to [] -> None, so include="" behaves exactly
    # like omitting the field.
    include = [p.strip() for p in (include or "").split(",") if p.strip()] or None

    # H1: the client-supplied destination is policy-checked below
    # (local_dir.check_local_dir): huggingface_hub applies no sandboxing
    # to local_dir, and the remote repo controls file names + content, so
    # only paths inside the managed roots are allowed.
    local_dir = (local_dir or "").strip() or None
    # R11-BugsL3: a local_dir sent with a non-Hugging-Face source was
    # silently ignored (CivitaiSource.start_download never reads
    # local_dir) — the record would track a model whose files land in
    # $CIVITAI_DIR_COLD, not where the client pointed. Refuse with 400
    # instead of ignoring (before any remote lookup, so this path is
    # fully offline).
    if local_dir is not None and source != "huggingface":
        return None, AddRefusal(
            reason="local_dir is only supported for Hugging Face models",
            status_code=400)
    # R12-BugsL1 (Bugs LOW-1): include patterns reach ONLY
    # HuggingFaceSource.start_download's allow_patterns —
    # CivitaiSource.start_download never reads them, so the record used
    # to CLAIM a filter was in effect when nothing was filtered (the
    # same silent-ignore class R11-BugsL3 fixed for local_dir). Refuse
    # with 400 instead of ignoring (before any remote lookup, so this
    # path is fully offline, like the local_dir refusal above).
    if include is not None and source != "huggingface":
        return None, AddRefusal(
            reason="include is only supported for Hugging Face models",
            status_code=400)
    # Round-14 review: same silent-ignore refusal class as local_dir /
    # include — Civitai has no revision concept, so refuse before any
    # remote lookup (fully offline path).
    revision = (revision or "").strip() or None
    if revision is not None and source != "huggingface":
        return None, AddRefusal(
            reason="revision is only supported for Hugging Face models",
            status_code=400)
    # Security-LOW-3 (themed review, round 3): revision reaches
    # huggingface_hub's offline branch-resolution file read
    # (refs/<revision> inside the repo dir) — a traversal-shaped
    # value would point that read outside refs/ (the content is a
    # boolean oracle only, but the entry should not hand traversal
    # to the library). Git-ref-shape allowlist (practical subset of
    # git's check-ref-format): [A-Za-z0-9._/-]+, no "..", not
    # absolute, <= 255 chars. Security LOW-3 (themed review,
    # round 4): the predicate now has ONE owner
    # (util.valid_git_ref_name), shared with the job-time
    # re-validation sites in sources/huggingface.py.
    if revision is not None and not valid_git_ref_name(revision):
        return None, AddRefusal(
            reason="revision is not a valid git ref name",
            status_code=400)
    # H1 (themed project-wide review): the policy is ONE function now —
    # check_local_dir normalizes (strip; relative -> under $MODEL_ROOT,
    # the UI-request relative idiom) and applies strict containment +
    # the L-NEW-2 reserved-path refusal. This route renders the
    # verdict's kind as the add-route's HTTP wording. Called AFTER the
    # source-specific refusals above — behaviorally identical, since
    # those depend only on `local_dir is not None`.
    verdict = check_local_dir(local_dir)
    local_dir = verdict.path
    if not verdict.ok:
        # Arch Minor 6 (themed review, round 3): kind='reserved'
        # (IS under reserved infrastructure) and
        # kind='reserved_ancestor' (CONTAINS reserved infrastructure)
        # get distinct, direction-honest wording (pre-round-3 the
        # else-arm rendered the misleading "must not be under ..."
        # for both).
        if verdict.kind == "containment":
            reason = ("local_dir must resolve to a path under "
                      "$MODEL_ROOT or $HOT_MODEL_ROOT")
        elif verdict.kind == "invalid":
            # Security LOW-1 (themed review, round 4): NUL bytes in
            # the client value — "not a valid path", not the
            # "must resolve under ..." wording.
            reason = "local_dir is not a valid path"
        elif verdict.kind == "reserved":
            reason = ("local_dir must not be under hf-ui's own "
                      "state/civitai/cache sub-paths")
        else:  # "reserved_ancestor" (Arch Minor 6, round 3)
            reason = ("local_dir must not contain hf-ui's own "
                      "state/civitai/cache sub-paths")
        return None, AddRefusal(reason=reason, status_code=400)

    name = (name or "").strip()
    if not name:
        return None, AddRefusal(reason="name is required", status_code=400)

    # R6-P4 (Security M-3): resolve() is the route's only remote call
    # for Civitai (up-to-30 s synchronous _search/fetch_model).
    # Non-blocking acquire — refuse with 429 instead of pinning another
    # anyio worker. The HF path does no remote call -> no sem.
    # R8-ArchM1: derive from the CIVITAI_BASES registry (the single
    # source of truth in sources/base.py) — a third Civitai host added
    # there must not silently lose the R6-P4 bounding here.
    remote_lookup = source in CIVITAI_BASES
    if remote_lookup and not REMOTE_LOOKUP_SEM.acquire(blocking=False):
        return None, AddRefusal(
            reason="too many concurrent adds in flight; retry shortly",
            status_code=429)
    try:
        meta = src.resolve(name)
    except CandidatesError as e:
        # The 409 ambiguous-search body is {"candidates": [...]} — the
        # NON-ENVELOPE shape AddRefusal.candidates carries (reason is
        # never rendered in this branch).
        return None, AddRefusal(reason="", status_code=409,
                                candidates=e.candidates)
    except RemoteLookupError as e:
        # Arch Minor 3 + Arch #7 completion (themed review): sources
        # surface remote failures as RemoteLookupError (one exception
        # type, library-agnostic), and MalformedUpstreamError — its
        # subclass — covers an unusable payload (non-JSON body, non-JSON
        # object, missing `id`). Both are taxonomy class (b) UPSTREAM:
        # the client did nothing wrong and a retry can succeed, so this
        # answers 502, NOT the 400 it used to. A Civitai outage wearing a
        # 400 told the operator their model name was bad and taught
        # clients not to retry an outage; the table above the static dir
        # (hf_ui/server.py) is the contract, tests/api/
        # test_error_taxonomy.py pins it, and the body stays the single
        # {"error"} envelope with the message scrubbed + truncated.
        log.warning("resolve failed (remote): %s", e)
        return None, AddRefusal(
            reason=scrub_error(f"remote lookup failed: {e}")[:ERR_RESPONSE_MAX],
            status_code=502)
    except (KeyError, IndexError, TypeError) as e:
        # F6 (kept) + Arch #7 completion: these three are what reading an
        # unexpected upstream PAYLOAD raises — Civitai returning an
        # object without `id`, an `items` element that is not an object,
        # a list where an object was expected. The payload is theirs,
        # so this is class (b) -> 502, never a 400 that blames the
        # client's search string and never the 500 it was before the F6
        # catch. The named guards in sources/civitai.py resolve() /
        # _search() cover the known shapes with a readable reason; this
        # arm catches the surprise, and the warning below carries the
        # traceback so a genuine bug in OUR parsing stays findable
        # (class (c) would be a 500 — see the reconciliation note; no
        # reachable KeyError in src.resolve() reads our own dict).
        log.warning("resolve raised a payload-shape error: %s",
                    scrub_error(traceback.format_exc()))
        return None, AddRefusal(
            reason=scrub_error(
                f"malformed upstream response: {e}")[:ERR_RESPONSE_MAX],
            status_code=502)
    except RuntimeError as e:
        # Class (b): a source adapter raises RuntimeError for UPSTREAM
        # STATE a client cannot fix (e.g. "Civitai model N has no
        # versions"); our own validation raises ValueError, so a
        # RuntimeError reaching here is never the client's fault. Kept
        # separate from ValueError so the (a) arm below stays exactly as
        # strict as it looks.
        log.warning("resolve failed (upstream state): %s", e)
        return None, AddRefusal(
            reason=scrub_error(str(e))[:ERR_RESPONSE_MAX], status_code=502)
    except ValueError as e:
        # Class (a) CLIENT — and after the split above this arm really
        # does mean "you can fix this by changing your request": the
        # HF repo-id shape ("expected '<org>/<repo>'") and Civitai's
        # "no Civitai model found for 'X'". MalformedUpstreamError is
        # ALSO a ValueError, but the RemoteLookupError arm above is
        # listed first, so the more specific class wins (that ordering
        # is pinned in tests/api/test_error_taxonomy.py).
        return None, AddRefusal(
            reason=scrub_error(str(e))[:ERR_RESPONSE_MAX], status_code=400)
    finally:
        # R6-P4: release only what was acquired (the HF path skips).
        if remote_lookup:
            REMOTE_LOOKUP_SEM.release()

    st = state_mod.store()
    if source == "huggingface":
        mid = record_id_for(source, repo_id=meta["repo_id"])
    else:
        mid = record_id_for(source,
                            civitai_model_id=meta["civitai_model_id"],
                            slug=slugify(meta.get("name") or ""))
    if st.get(mid):
        return None, AddRefusal(
            reason=f"model already tracked: {mid}", status_code=409)

    # R6-B5 record-id dedup scan (moved to discovery.find_civitai_twin —
    # R12-ArchM2): a remote rename (same civitai_model_id, new
    # name/slug) would slip past st.get(mid) and download the same
    # model twice under a second id. "Same source" means ANY Civitai
    # host (R11-BugsI1). The scan reads no `files`, so the strip_files
    # view list_models uses suffices (R12-D1).
    cid = meta.get("civitai_model_id")
    if cid is not None and discovery.find_civitai_twin(
            st.models(strip_files=True), cid):
        return None, AddRefusal(
            reason=f"model already tracked (civitai model id {cid})",
            status_code=409)

    # Bugs MEDIUM (themed review, round 3): the add route was the
    # ONE entry point that never ran the single-owner scan — two
    # records added with the SAME local_dir would each let the
    # other's delete rmtree its files (the set-local-dir route and
    # the destination-dir import both run the scan; this route
    # created records neither ever saw). F-1 (themed review,
    # round 4): the entry scan is now containment-aware
    # (find_local_dir_overlap) — two records with NESTED local_dirs
    # would be mutually destructive on delete/update, so creation
    # is refused (the equality case is the special case of the
    # overlap).
    if local_dir is not None:
        owner = find_local_dir_overlap(st, local_dir)
        if owner is not None:
            return None, AddRefusal(
                reason=f"destination dir overlaps the local_dir of "
                       f"record {owner}",
                status_code=409)
        # H2 (themed review, round 5): the entry scan was
        # local_dir->local_dir only — a candidate claiming ANOTHER
        # record's derived hot artifact passed entry and merged into
        # the incumbent's serving dir at download time.
        art_owner = find_artifact_overlap(st, local_dir)
        if art_owner is not None:
            return None, AddRefusal(
                reason=f"destination dir overlaps the hot artifact of "
                       f"record {art_owner}",
                status_code=409)

    rec = state_mod.new_record(
        id=mid,
        source=source,
        local_dir=local_dir,
        include=include,
        revision=revision,
        note=note,
        **meta,
    )
    st.upsert(rec)
    # `actor` (the requester's audit identity, from the route) rides
    # through submit() into job_download's job-lifecycle + state-change
    # audit events.
    if not runner.submit(mid, job_download, mid, actor=actor):
        # F3: submit() returns False for TWO reasons — runner closed
        # (terminal) vs a job with the same key already in flight (two
        # concurrent adds of the same NEW model both passed the
        # st.get(mid) 409 check before either upserted). Same disambiguation
        # as _queue_model_job: the same-key case is 202 — the concurrent
        # request's job will run the download.
        # Arch M5 (status note): the two refusal statuses differ on
        # purpose — add-route refusal is TERMINAL (the record was just
        # created and the job can never run, so the user must re-add:
        # 503), while queue-route refusal is TRANSIENT (the record exists
        # and the same operation can simply be retried once the runner
        # is healthy: 202 + queued:false).
        if mid in runner.running_keys():
            log.info("%s: download already in flight (concurrent add)", mid)
            return rec, None
        # Arch m6: if the runner refused (shutting down), settle the record
        # now instead of leaving it "pending" until the next boot's
        # reconciliation marks it error.
        state_mod.store().update(
            mid, status="error",
            message="server is shutting down; re-add the model",
            error="job queue closed")
        return None, AddRefusal(reason="server is shutting down; re-add the model",
                               status_code=503, id=mid)
    log.info("queued download: %s (%s)", mid, source)
    return rec, None
