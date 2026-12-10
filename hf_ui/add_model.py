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
import os
from dataclasses import dataclass

from . import config, discovery
from . import state as state_mod
from .jobs import JobRunner
from .records import record_id_for
from .sources import CIVITAI_BASES, get_source
from .sources.base import (
    REMOTE_LOOKUP_SEM,
    CandidatesError,
    RemoteLookupError,
    is_safe_model_path,
    slugify,
)
from .util import ERR_RESPONSE_MAX, scrub_error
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
            runner: JobRunner) -> tuple[dict | None, AddRefusal | None]:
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

    # H1: containment check on the client-supplied destination. huggingface_hub
    # applies no sandboxing to local_dir, and the remote repo controls file
    # names + content, so only paths inside the managed roots are allowed.
    local_dir = (local_dir or "").strip() or None
    # A RELATIVE local_dir is resolved against $MODEL_ROOT instead of
    # erroring out (UI request): the process CWD is an arbitrary
    # container path, so a bare "gguf/my-model" was previously refused
    # by the containment check (realpath(CWD-relative) is under neither
    # root). The natural reading of a relative destination is "under the
    # models root" — normalize here, at the single entry point, so the
    # record stores an absolute path and every downstream consumer
    # (snapshot_download local_dir=, start_delete's rmtree guard) sees
    # the same resolved location.
    if local_dir is not None and not os.path.isabs(local_dir):
        local_dir = os.path.join(config.MODEL_ROOT, local_dir)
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
    if local_dir and not is_safe_model_path(local_dir):
        return None, AddRefusal(
            reason="local_dir must resolve to a path under "
                   "$MODEL_ROOT or $HOT_MODEL_ROOT", status_code=400)
    if local_dir and config.is_reserved_model_path(local_dir):
        # L-NEW-2: reserved infrastructure sub-paths are not model dirs.
        return None, AddRefusal(
            reason="local_dir must not be under hf-ui's own "
                   "state/civitai/cache sub-paths", status_code=400)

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
        # Arch Minor 3: sources surface remote lookup failures as
        # RemoteLookupError (one exception type, library-agnostic).
        log.warning("resolve failed (remote): %s", e)
        return None, AddRefusal(
            reason=scrub_error(f"remote lookup failed: {e}")[:ERR_RESPONSE_MAX],
            status_code=400)
    except (ValueError, RuntimeError, KeyError) as e:
        # F6: KeyError = malformed upstream response (e.g. Civitai JSON
        # missing `id`) -> clean 400, not a 500.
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
    if not runner.submit(mid, job_download, mid):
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
