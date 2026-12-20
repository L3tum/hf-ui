"""Tests #7: three documented "refused, not crashed" policies.

Each test below quotes the line that DOCUMENTS the promise, then pins that
the operation refuses with the documented outcome and the process keeps
serving (no exception escapes, no 500 envelope, the library unchanged).

The three are the documented-but-unpinned members of the refuse/don't-crash
family. For the record, the family members that ALREADY have pins:

  - non-loopback bind refusal -> tests/unit/test_round5_pins.py (exit 2,
    uvicorn.run never reached)
  - oversized / chunked request body -> tests/api/test_api_paths.py +
    tests/api/test_round5_pins.py (413 / 411 envelopes)
  - hand-edited / corrupt state.json -> tests/unit/test_state_schema.py
    (corrupt-backup + heal) and tests/unit/test_hf_source.py (poisoned
    persisted local_dir refused before every rmtree)
  - audit-write failure -> tests/unit/test_audit.py
    ::test_record_never_raises_when_log_path_is_unusable + the snapshot
    OSError backstop pin in the same file
  - malformed IdP-served input (docs/SECURITY.md:371-380, "NEVER a
    500-class crash") -> tests/unit/test_oidc.py (the
    test_jwk_*/test_jwks_*/test_id_token_* normalizer battery)

What is NOT pinned anywhere is the UNREADABLE / UNWALKABLE DIRECTORY class,
at the three sites that each document their own degradation. All three
branches were also measured uncovered (`coverage run -m pytest`, see the
module notes in each test).

Tests #7 follow-up (the fix round): two of its findings are now FIXED
and pinned here — the `.locks`-enumeration xfail flipped to a real pin
(start_delete's lock sweep degrades per-directory; the delete never
fails for that non-critical cleanup), and the read-path sibling
(discovery.discover_listing degrades an unreadable cold hub root to the
empty listing; GET /api/models answers 200 with an empty discovered
section instead of 500ing).

Fault injection, not `chmod`: every pin below raises the OSError from the
library call the product itself makes, scoped to the one path under test.
A real `chmod(0)` dir would be readable when the suite runs as root (uid
0 bypasses the DAC check), and the pin would then silently exercise a
different branch; scoping the fault keeps the branch identical for every
runner. The idiom is the repo's own (tests/unit/test_check_record_fields.py
::test_... monkeypatches `os.scandir`; tests/unit/test_gguf_normalize.py
::test_single_walk_per_model_dir wraps `os.walk`).
"""
import errno
import logging
import os

from hf_ui import config, discovery, gguf, local_dir, workflows
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import (
    HuggingFaceSource,
    hf_repo_dir_on_disk,
    hf_repo_dirs_on_disk,
)


def _fault_on_path(monkeypatch, func_name, paths, exc=PermissionError):
    """Make `os.<func_name>` raise `exc` for exactly `paths`, delegate for
    everything else.

    Deterministic stand-in for an unreadable/unwalkable directory: the
    OSError lands on the same call, at the same moment, on every platform
    and for every uid. Delegating elsewhere keeps pytest's own teardown
    (shutil.rmtree, tmp_path cleanup) and the rest of the request path
    working.
    """
    real = getattr(os, func_name)
    wanted = {os.path.realpath(str(p)) for p in (
        paths if isinstance(paths, (list, tuple, set)) else [paths])}
    armed = [True]

    def wrapper(path, *args, **kwargs):
        if armed[0] and os.path.realpath(str(path)) in wanted:
            raise exc(errno.EACCES, "Permission denied", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, func_name, wrapper)
    return armed  # armed[0] = False stands the fault down mid-test


def _assert_no_error_log(caplog):
    """A crashed path logs a traceback at ERROR (log.exception in the job
    and route layers); a refusal does not."""
    errors = [r.getMessage() for r in caplog.records
              if r.levelno >= logging.ERROR]
    assert errors == [], f"a refused operation must not log a traceback: {errors}"


# ------------------------------------------------------------------------
# Policy 1 — an unlistable directory is REFUSED AS EMPTY, never raised.
# ------------------------------------------------------------------------

def test_unlistable_dir_is_refused_as_empty_not_raised(monkeypatch):
    """Decision note (Tests #7, policy 1): a destination dir the entry
    policy cannot list is refused with kind="empty" instead of letting the
    OSError reach the caller.

    The documentation, hf_ui/local_dir.py:181-182 (verbatim):

        "The empty-check idiom the import branch always used: an
         unlistable dir is treated as EMPTY (refused, not crashed)."

    and the same contract in check_local_dir's docstring
    (hf_ui/local_dir.py:113-114, verbatim):

        "optional existence (os.path.isdir) -> optional non-empty
         (scandir, OSError treated as empty)."

    The existing pins cover the three ordinary shapes of that check
    (tests/unit/test_local_dir_policy.py::test_require_nonempty_empty_dir /
    ..._dir_with_one_file / missing); the OSError arm — the one this rule
    exists for — had never run.
    """
    d = os.path.join(config.MODEL_ROOT, "gguf", "unreadable")
    os.makedirs(os.path.join(d, "sub"))
    with open(os.path.join(d, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 8)
    _fault_on_path(monkeypatch, "scandir", d)

    verdict = local_dir.check_local_dir(d, require_existing=True,
                                        require_nonempty=True)

    assert verdict.ok is False, "an unlistable dir must be refused"
    assert verdict.kind == "empty", \
        "the documented refusal is 'empty' (OSError treated as empty), " \
        f"got {verdict.kind!r}"
    assert verdict.path == d, "the refusal still reports the normalized path"
    # The sibling shapes are unchanged: a readable dir still passes, so the
    # rule is scoped to the unreadable one.
    readable = os.path.join(config.MODEL_ROOT, "gguf", "readable")
    os.makedirs(readable)
    with open(os.path.join(readable, "m.gguf"), "wb") as f:
        f.write(b"y")
    assert local_dir.check_local_dir(readable, require_existing=True,
                                     require_nonempty=True).ok is True


def test_unreadable_destination_dir_import_is_400_and_state_unchanged(
        client, monkeypatch, caplog):
    """Decision note (Tests #7, policy 1 at the entry point): the refusal
    above renders as the documented 400 — discovery.import_one's own
    wording (hf_ui/discovery.py, import_one's destination-dir branch
    docstring, verbatim):

        "An empty dir is refused: 'import' means 'track these files', and
         a seeded make-hot/update would find nothing."

    with the OSError-as-empty reading from hf_ui/local_dir.py:182. Before
    this pin NEITHER the 400 wording ("destination dir is empty") nor the
    unreadable case existed in the suite, so a `return []` -> ok=True
    slip in that arm would have imported an empty record (or raised and
    500'd) with every test still green.
    """
    d = os.path.join(config.MODEL_ROOT, "gguf", "unreadable-import")
    os.makedirs(d)
    with open(os.path.join(d, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 8)
    _fault_on_path(monkeypatch, "scandir", d)

    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "org/unreadable",
                          "local_dir": d})

    assert r.status_code == 400, f"refusal must be a 400 envelope: {r.text}"
    assert "is empty" in r.json()["error"], r.json()
    # State unchanged: nothing tracked, and the dir's own bytes intact.
    assert state_mod.store().get("org--unreadable") is None
    assert os.path.isfile(os.path.join(d, "weights.safetensors"))
    # The process keeps serving.
    ok = client.get("/api/models")
    assert ok.status_code == 200
    assert ok.json()["models"] == []
    _assert_no_error_log(caplog)


# ------------------------------------------------------------------------
# Policy 2 — an unwalkable GGUF dir reports "missing", the route answers.
# ------------------------------------------------------------------------

def _gguf_tree(broken_name="broken-dir", good_name="Good-27B"):
    """$MODEL_ROOT/gguf with one linkable dir and one unwalkable dir."""
    root = os.path.join(config.MODEL_ROOT, "gguf")
    good = os.path.join(root, good_name)
    os.makedirs(good)
    with open(os.path.join(good, "Good-Q8_0.gguf"), "wb") as f:
        f.write(b"x")
    broken = os.path.join(root, broken_name)
    os.makedirs(os.path.join(broken, "nested"))
    with open(os.path.join(broken, "nested", "Other-Q4.gguf"), "wb") as f:
        f.write(b"y")
    return root, good, broken


def test_unwalkable_dir_reports_missing_instead_of_raising(monkeypatch):
    """Decision note (Tests #7, policy 2): a GGUF dir whose recursive walk
    raises OSError mid-enumeration yields NO candidates, so every link spec
    for that dir reports "missing" — the documented degradation,
    hf_ui/gguf.py, _collect_candidates' docstring (verbatim):

        "Returns None when the walk raises OSError mid-enumeration — no
         candidates at all, so every link spec for that dir reports
         \"missing\", the same observable result as the old per-call
         `except OSError: return None`."

    The suite exercised the None-means-missing consumer
    (tests/unit/test_gguf_normalize.py::test_missing_root_and_non_dir_entries)
    but never made the walk itself raise, so the producer arm was uncovered:
    replacing `except OSError: return None` with a bare re-raise (or with
    `return []`, which would make an unreadable dir indistinguishable from
    an empty one at the log line but identical in the summary) passed.
    """
    _root, _good, broken = _gguf_tree()
    _fault_on_path(monkeypatch, "walk", broken)

    assert gguf._collect_candidates(broken) is None, \
        "an unwalkable dir must report NO candidates (None), not []"
    summary = gguf.normalize_gguf_folders()

    by_dir = {d["dir"]: d for d in summary["dirs"]}
    assert by_dir["broken-dir"]["links"], \
        "the unwalkable dir still appears in the summary"
    assert {lnk["action"] for lnk in by_dir["broken-dir"]["links"]} == {"missing"}, \
        "every link spec for an unwalkable dir is 'missing'"
    assert all(lnk["target"] is None for lnk in by_dir["broken-dir"]["links"])
    # The readable dir is unaffected — the failure is scoped to its dir.
    assert by_dir["Good-27B"]["links"][0]["action"] == "linked"
    # 5 = the unwalkable dir's three specs + the good dir's two absent
    # optional assets (mmproj / draft); the counters stay additive.
    assert summary["missing"] == 5
    assert summary["linked"] == 1 and summary["skipped"] == 0


def test_unwalkable_gguf_dir_normalizes_as_200_not_500(client, monkeypatch,
                                                       caplog):
    """Decision note (Tests #7, policy 2 at the entry point): the refusal
    is served, not crashed. The route documents the summary contract
    (README.md's route table, verbatim):

        "POST /api/normalize-gguf | create the model.gguf / mmproj.gguf /
         draft.gguf symlinks in every dir under $MODEL_ROOT/gguf; returns
         the per-dir summary ({linked, unchanged, skipped, missing,
         dirs[]})"

    and the POST /api/normalize-gguf route records the run as an ordinary
    "ok"
    api-call event. An escaping walk OSError would have been a 500 (and,
    per the same docstring, an UNRECORDED command).
    """
    _root, good, broken = _gguf_tree()
    _fault_on_path(monkeypatch, "walk", broken)

    r = client.post("/api/normalize-gguf")

    assert r.status_code == 200, f"an unwalkable dir must not 500: {r.text}"
    body = r.json()
    by_dir = {d["dir"]: d for d in body["dirs"]}
    assert {lnk["action"] for lnk in by_dir["broken-dir"]["links"]} == {"missing"}
    assert by_dir["Good-27B"]["links"][0]["action"] == "linked"
    assert os.readlink(os.path.join(good, "model.gguf")) == "Good-Q8_0.gguf"
    # Nothing was created inside the dir that could not be read.
    assert not os.path.lexists(os.path.join(broken, "model.gguf"))
    # The process keeps serving, with the library unchanged.
    ok = client.get("/api/models")
    assert ok.status_code == 200
    assert ok.json()["models"] == []
    _assert_no_error_log(caplog)


# ------------------------------------------------------------------------
# Policy 3 — an unwalkable cache hub dir yields "no repos", not a crash.
# ------------------------------------------------------------------------

def test_unwalkable_hub_dir_lists_no_repo_dirs(monkeypatch):
    """Decision note (Tests #7, policy 3): the delete path's cache
    enumeration degrades to "nothing on disk" when the hub dir cannot be
    listed — hf_ui/sources/huggingface.py:121-123 (verbatim):

        "R10-H1: ALL `models--*` dirs under `<home>/hub` whose name equals
         repo_dir_name(repo_id) case-INSENSITIVELY (sorted, deterministic).
         [] when the hub dir is missing or os.listdir raises OSError."

    The missing-hub half of that sentence is pinned
    (tests/unit/test_round10_pins.py::test_hf_repo_dirs_on_disk_all_variants_sorted);
    the `os.listdir raises OSError` half had never run, so the guard could
    regress into a propagating OSError and both the delete and every
    size/discovery consumer of these helpers would crash on one bad dir.
    """
    home = config.HF_HOME_COLD
    hub = os.path.join(home, "hub")
    os.makedirs(os.path.join(hub, "models--org--x", "snapshots"))
    _fault_on_path(monkeypatch, "listdir", hub)

    assert hf_repo_dirs_on_disk(home, "org/x") == []
    assert hf_repo_dir_on_disk(home, "org/x") is None, \
        "the single-dir accessor is the same guard (first match of [])"


def test_unwalkable_hub_dir_does_not_fail_the_delete(client, monkeypatch,
                                                     caplog):
    """Decision note (Tests #7, policy 3 through the real cleanup): with the
    hub dir unwalkable, start_delete() still completes — the cache-dir sweep
    sees nothing (the documented [] above) and the lock-dir sweep still
    removes what it can, after which the request path answers normally
    instead of 500/erroring the job.

    This is the sibling of policy 3's sentence in
    hf_ui/sources/huggingface.py:1219-1223 ("Non-critical — a failure here
    must not fail the delete"), and it is what the delete path owes a user
    with one damaged directory: the library stays servable and the record
    settles, rather than the whole app raising on a poll.
    """
    home_hot, home_cold = config.HF_HOME_HOT, config.HF_HOME_COLD
    target = "models--org--x"
    for home in (home_hot, home_cold):
        hub = os.path.join(home, "hub")
        os.makedirs(os.path.join(hub, target, "snapshots"))
        locks = os.path.join(hub, ".locks", target)
        os.makedirs(locks)
        with open(os.path.join(locks, "a.safetensors.lock"), "wb") as f:
            f.write(b"stale lock\n")
    # Only the hub DIRECTORIES are unwalkable; .locks stays readable.
    armed = _fault_on_path(monkeypatch, "listdir",
                           [os.path.join(home_hot, "hub"),
                            os.path.join(home_cold, "hub")])

    rec = state_mod.new_record(id="org--x", source="huggingface",
                               name="org/x", repo_id="org/x", status="done",
                               hot=True)
    HuggingFaceSource().start_delete(rec)          # must not raise

    assert rec["hot"] is False, "the delete still settles the record"
    for home in (home_hot, home_cold):
        hub = os.path.join(home, "hub")
        # The cache dir could not be FOUND (that is the [] contract), so it
        # is not removed; the lock sidecar it could find WAS removed.
        assert os.path.isdir(os.path.join(hub, target)), \
            "an unlistable cache dir is invisible to the sweep, not " \
            "destroyed by guesswork"
        assert not os.path.lexists(os.path.join(hub, ".locks", target)), \
            "the lock sweep still ran"
    # The app still answers, and the library is intact and servable. The
    # injected fault is stood down first: GET /api/models has its OWN
    # unreadable-hub-dir behaviour (discovery.discover_listing degrades
    # to the empty listing for an unreadable cold root) — a separate
    # promise, documented and pinned by its own test below.
    armed[0] = False
    ok = client.get("/api/models")
    assert ok.status_code == 200
    _assert_no_error_log(caplog)


def test_unreadable_cold_hub_root_degrades_to_empty_listing(client,
                                                            monkeypatch,
                                                            caplog):
    """Decision note (Tests #7 fix, the READ path): an UNREADABLE
    $HF_HOME_COLD/hub — as opposed to a missing one — must degrade to the
    same empty listing, not 500 the poll.

    Pre-fix, discovery.discover_listing() guarded its root with
    os.path.isdir but then listed it UNGUARDED, while its delete-side
    sibling enumerator hf_repo_dirs_on_disk has guarded its own listdir
    since R10-H1 ("[] when the hub dir is missing or os.listdir raises
    OSError", sources/huggingface.py:121-123). One unreadable hub dir
    therefore made GET /api/models answer 500 — the app's hottest read
    broken on one damaged directory — and it is why
    test_unwalkable_hub_dir_does_not_fail_the_delete above had to stand
    its fault down before touching the API.
    """
    hub = os.path.join(config.HF_HOME_COLD, "hub")
    os.makedirs(os.path.join(hub, "models--org--x", "snapshots"))
    _fault_on_path(monkeypatch, "listdir", hub)

    # Library level: the unreadable root answers like the missing one.
    assert discovery.discover_listing(
        hub, os.path.join(config.HF_HOME_HOT, "hub")) == []

    # Entry point, with the fault STILL ARMED — and the degraded []
    # above is invalidated first, so the route re-lists (with the fault)
    # rather than riding the call above's cache.
    discovery.invalidate_discover_listing()
    r = client.get("/api/models")
    assert r.status_code == 200, \
        f"an unreadable cold hub root must not 500: {r.text}"
    assert r.json()["models"] == []
    assert r.json()["discovered"] == [], \
        "the discovered section is empty when its root cannot be listed"
    _assert_no_error_log(caplog)


def test_unreadable_locks_root_must_not_fail_the_delete(client, monkeypatch,
                                                        caplog):
    """Real pin — this is the xfail that pinned the gap; fixed this round.

    The finding, verbatim from the retired xfail reason: "'Non-critical —
    a failure here must not fail the delete' … is not held for the .locks
    enumeration itself: os.listdir(locks_root) is unguarded, while its
    sibling hf_repo_dirs_on_disk does guard its own listdir". The
    consequence was the worst of both halves: local_dir and the cache
    dirs were already rmtree'd when the enumeration raised — the job
    settled status="error", the record stayed hot, nothing more got
    deleted, and every retry failed identically, all for the cleanup the
    comment itself calls non-critical.

    The fix degrades each home's lock sweep per-directory: an unreadable
    .locks makes THAT home's sweep a no-op while the other home still
    runs. Asserted through the real job path: the delete proceeds (both
    cache dirs go; the readable hot home still sweeps EXACTLY — the
    sibling rule test_rmtree_sibling_locks.py pins: target gone, prefix
    sibling untouched), state is cleaned (the record is REMOVED —
    pre-fix it survived status="error" with hot=True), the unreadable
    root is not destroyed by guesswork, and the app keeps serving (no
    500, no error log).
    """
    home_hot, home_cold = config.HF_HOME_HOT, config.HF_HOME_COLD
    target = "models--org--x"
    # A DIFFERENT repo id whose dir name merely starts with the target's
    # — the prefix-sibling shape of tests/unit/test_rmtree_sibling_locks.
    sibling = target + "2"

    def lock_dir(root: str, name: str) -> str:
        d = os.path.join(root, name)
        os.makedirs(d)
        with open(os.path.join(d, "a.safetensors.lock"), "wb") as f:
            f.write(b"stale lock\n")
        return d

    for home in (home_hot, home_cold):
        hub = os.path.join(home, "hub")
        os.makedirs(os.path.join(hub, target, "snapshots"))
        lock_dir(os.path.join(hub, ".locks"), target)
        lock_dir(os.path.join(hub, ".locks"), sibling)
    # Only the COLD .locks is unreadable; the hot sweep must still run.
    _fault_on_path(monkeypatch, "listdir",
                   os.path.join(home_cold, "hub", ".locks"))

    st = state_mod.store()
    st.upsert(state_mod.new_record(id="org--x", source="huggingface",
                                   name="org/x", repo_id="org/x",
                                   status="done", hot=True))
    workflows.job_delete("org--x")

    # State cleaned: the record is GONE. Pre-fix this assertion is the
    # 500-class aftermath: it survived with status="error", a "delete
    # failed: [Errno 13] … .locks" message, and hot=True.
    left = st.get("org--x")
    assert left is None, \
        "a non-critical cleanup failure must not keep the record alive " \
        f"(pre-fix: settled error, hot=True); it settled as {left}"

    for home in (home_hot, home_cold):
        hub = os.path.join(home, "hub")
        assert not os.path.lexists(os.path.join(hub, target)), \
            "the cache-dir sweep still ran — the delete proceeds"
        assert os.path.isdir(os.path.join(hub, ".locks")), \
            "the sweep removes entries, not the .locks root itself"
    # Hot home (readable): the sweep ran exactly — target gone, prefix
    # sibling intact: the never-take-a-sibling rule survives the fix.
    locks_hot = os.path.join(home_hot, "hub", ".locks")
    assert not os.path.lexists(os.path.join(locks_hot, target)), \
        "the readable home's lock sweep must still run after the " \
        "unreadable one degraded"
    assert os.path.isfile(os.path.join(locks_hot, sibling,
                                       "a.safetensors.lock")), \
        "exact-match rule: a prefix sibling is a DIFFERENT repo"
    # Cold home (unreadable): degraded to a no-op — nothing destroyed.
    locks_cold = os.path.join(home_cold, "hub", ".locks")
    assert os.path.isfile(os.path.join(locks_cold, target,
                                       "a.safetensors.lock")), \
        "an unreadable sweep is invisible, not destructive by guesswork"
    assert os.path.isfile(os.path.join(locks_cold, sibling,
                                       "a.safetensors.lock"))

    # No 500-class aftermath: the app keeps serving, fault still armed
    # (GET /api/models reads the hub root, not .locks).
    ok = client.get("/api/models")
    assert ok.status_code == 200, f"the app must keep serving: {ok.text}"
    assert ok.json()["models"] == []
    _assert_no_error_log(caplog)
