"""Tests #6: deleting a model's lock dir must never take a SIBLING with it.

The delete path (`HuggingFaceSource.start_delete`) sweeps two kinds of
per-repo directory for the record's repo id:

  1. the cache dirs `<home>/hub/models--org--repo` (hot home then cold
     home), resolved by `hf_repo_dirs_on_disk`, and
  2. the repo's lock-file sidecar under `<home>/hub/.locks`, matched in a
     loop whose only filter is an EXACT case-insensitive name comparison
     (sources/huggingface.py:1229-1234).

The documented rule that loop implements (sources/huggingface.py:1219-1223,
verbatim):

    "The repo's lock-file sidecar (hub/.locks/models--org--repo) is part
     of 'delete everything': hf leaves per-file .lock entries behind, and
     a same-repo re-import would share stale locks with the deleted
     generation. Non-critical — a failure here must not fail the delete."

and its scope is documented by the comment above the cache-dir loop
(sources/huggingface.py:1203-1205, verbatim):

    "R10-H1: remove EVERY case variant on both sides — the lowercased-only
     rmtree left orphaned bytes next to the removed record."

"EVERY case variant" is still ONE repo id: same-name-different-case entries
are the same repo; an entry that merely SHARES a name prefix is a DIFFERENT
repo and is out of scope. Before these pins nothing had ever put a second
entry next to the target lock dir, so the loop's sibling-skip `continue`
had never executed — a plausible "improvement" there
(`entry.lower().startswith(target)`) would have deleted a sibling repo's
locks (and at the cache-dir level, a sibling's whole model) with the suite
still green.

These pins run the REAL cleanup and assert the negative: target gone, every
sibling present with its bytes intact, including the adversarial shapes (a
sibling whose name is a strict prefix of the target's, one the target is a
prefix of, and a target that does not exist at all).
"""
import os

from hf_ui import config
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import (
    HuggingFaceSource,
    hf_repo_dirs_on_disk,
    repo_dir_name,
)

REPO_ID = "org/lockfam"
TARGET = repo_dir_name(REPO_ID)                     # models--org--lockfam
# A strict prefix of the target's dir name == a DIFFERENT repo id.
PREFIX_SIBLING = repo_dir_name("org/lockfa")
# The target's name is a prefix of this one == also a different repo id.
SUPERSTRING_SIBLING = repo_dir_name("org/lockfamily")
OTHER_REPO = repo_dir_name("zz/other")
# Same repo id, different case: the documented "EVERY case variant" class,
# i.e. this one IS in scope (it is the target, not a sibling).
CASE_VARIANT = "models--ORG--LockFam"
# A non-directory entry whose name starts with the target's name.
STRAY = TARGET + ".stray-note"

SIBLINGS = (PREFIX_SIBLING, SUPERSTRING_SIBLING, OTHER_REPO)


def _home_locks(home: str) -> str:
    return os.path.join(home, "hub", ".locks")


def _write_tree(root: str, name: str, payload: dict) -> str:
    """Create `root/name` holding `payload` (relative path -> bytes)."""
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    for rel, data in payload.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
    return d


def _lock_payload(tag: str) -> dict:
    """The per-file .lock entries hf leaves behind, plus a nested dir —
    the bytes a prefix-matching sweep would destroy."""
    return {
        f"{tag}-a.safetensors.lock": b"locked-by-nobody\n",
        f"{tag}-b.safetensors.lock": b"locked-by-nobody\n",
        os.path.join("sub", f"{tag}-nested.lock"): b"nested\n",
    }


def _build_lock_tree() -> dict:
    """Materialise the target, its case variant and every sibling lock dir
    in BOTH homes. Returns {dir name: payload} for everything created."""
    created = {TARGET: _lock_payload("target"),
               CASE_VARIANT: _lock_payload("variant")}
    for name in SIBLINGS:
        created[name] = _lock_payload(name)
    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        locks = _home_locks(home)
        for name, payload in created.items():
            _write_tree(locks, name, payload)
        with open(os.path.join(locks, STRAY), "wb") as f:
            f.write(b"not a lock dir\n")
    return created


def _read_tree(d: str) -> dict:
    """{relative path: bytes} for every file under `d`."""
    out: dict = {}
    for root, _dirs, files in os.walk(d):
        for fn in files:
            p = os.path.join(root, fn)
            with open(p, "rb") as f:
                out[os.path.relpath(p, d)] = f.read()
    return out


def _assert_intact(root: str, name: str, payload: dict) -> None:
    d = os.path.join(root, name)
    assert os.path.isdir(d), f"lock dir {name} vanished from {root}"
    assert _read_tree(d) == payload, f"lock dir {name} lost or gained bytes"


def _record(**over):
    rec = state_mod.new_record(id="org--lockfam", source="huggingface",
                               name=REPO_ID, repo_id=REPO_ID, status="done",
                               hot=True, hot_size_bytes=7)
    rec.update(over)
    return rec


def test_delete_removes_target_lock_dir_and_no_sibling():
    """The pin proper: after the real start_delete(), the target lock dir
    (plus its case variant, per the documented "EVERY case variant" scope)
    is gone from BOTH homes, while the prefix sibling, the superstring
    sibling, the unrelated repo's lock dir and a stray non-dir entry all
    survive with their bytes intact."""
    created = _build_lock_tree()
    # Sanity: the shapes really are prefix-related, so what is under test
    # is the name comparison and not an accidentally-disjoint layout.
    assert TARGET.startswith(PREFIX_SIBLING)
    assert SUPERSTRING_SIBLING.startswith(TARGET)

    HuggingFaceSource().start_delete(_record())

    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        locks = _home_locks(home)
        assert not os.path.lexists(os.path.join(locks, TARGET)), \
            "the target lock dir must be removed"
        assert not os.path.lexists(os.path.join(locks, CASE_VARIANT)), \
            "the documented 'EVERY case variant' scope covers the lock dir"
        assert os.path.isdir(locks), \
            "the sweep removes entries, not the .locks root itself"
        for name in SIBLINGS:
            _assert_intact(locks, name, created[name])
        assert os.path.isfile(os.path.join(locks, STRAY)), \
            "a non-directory sibling entry is not the target's business"


def test_delete_lock_sweep_is_exact_match_not_prefix():
    """The narrower, sharper form: with ONLY the prefix sibling and the
    superstring sibling on disk (no target at all), the sweep is a total
    no-op. Exact case-insensitive equality — not a startswith — is what
    keeps a sibling's locks alive."""
    payload = {name: _lock_payload(name) for name in SIBLINGS}
    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        for name in SIBLINGS:
            _write_tree(_home_locks(home), name, payload[name])

    HuggingFaceSource().start_delete(_record())

    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        locks = _home_locks(home)
        for name in SIBLINGS:
            _assert_intact(locks, name, payload[name])


def test_delete_of_a_repo_with_no_lock_dir_is_not_fatal():
    """Adversarial shape the sweep has to survive: the TARGET DOES NOT
    EXIST. The record's repo id has no lock dir and no cache dir in either
    home, so every entry in .locks is a mismatch — the delete must complete
    quietly and take nothing with it."""
    created = _build_lock_tree()
    ghost = "org/nobody"

    rec = _record(id="org--nobody", name=ghost, repo_id=ghost)
    HuggingFaceSource().start_delete(rec)          # must not raise

    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        locks = _home_locks(home)
        assert os.path.isdir(locks)
        for name, payload in created.items():
            _assert_intact(locks, name, payload)
        assert os.path.isfile(os.path.join(locks, STRAY))
    assert rec["hot"] is False, \
        "a lock-dir no-op still settles the record's hot flag"


def test_delete_without_any_locks_root_still_completes():
    """The documented "Non-critical — a failure here must not fail the
    delete" (sources/huggingface.py:1222-1223) in its plainest shape: there
    is no hub/.locks at all (a cache written by a tool that never takes
    lock files). The cache dirs still go and nothing raises."""
    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        _write_tree(os.path.join(home, "hub"), TARGET,
                    {"refs/main": b"deadbeef\n"})
        assert not os.path.exists(_home_locks(home))

    rec = _record()
    HuggingFaceSource().start_delete(rec)          # must not raise

    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        assert hf_repo_dirs_on_disk(home, REPO_ID) == []
    assert rec["hot"] is False


def test_delete_takes_the_model_subtree_not_its_prefix_siblings():
    """The same never-take-a-sibling rule at the OTHER rmtree sites the
    delete path reaches: the record's own `local_dir` under $MODEL_ROOT and
    the make-hot ARTIFACT derived from it under $HOT_MODEL_ROOT
    (local_dir.remove_hot_local_dir_artifact). Both are subtree-scoped
    rmtree calls, so a neighbour whose name STARTS WITH the removed dir's
    name — on either root — keeps its bytes."""
    local_dir = os.path.join(config.MODEL_ROOT, "org", "lockfam")
    artifact = os.path.join(config.HOT_MODEL_ROOT, "org", "lockfam")
    payload = {"weight.bin": b"the model's own bytes\n",
               os.path.join("sub", "part2.bin"): b"nested part\n"}
    neighbours = {
        os.path.join(config.MODEL_ROOT, "org", "lockfam-legacy"):
            {"weight.bin": b"a DIFFERENT model\n"},
        os.path.join(config.MODEL_ROOT, "org", "other"):
            {"weight.bin": b"unrelated model\n"},
        os.path.join(config.HOT_MODEL_ROOT, "org", "lockfam-legacy"):
            {"weight.bin": b"a different hot copy\n"},
        os.path.join(config.HOT_MODEL_ROOT, "org", "other"):
            {"weight.bin": b"unrelated hot copy\n"},
    }
    _write_tree(os.path.dirname(local_dir), os.path.basename(local_dir),
                payload)
    _write_tree(os.path.dirname(artifact), os.path.basename(artifact),
                payload)
    for path, own in neighbours.items():
        _write_tree(os.path.dirname(path), os.path.basename(path), own)

    rec = _record(local_dir=local_dir)
    HuggingFaceSource().start_delete(rec)

    assert not os.path.lexists(local_dir), "the record's local_dir must go"
    assert not os.path.lexists(artifact), \
        "the derived make-hot artifact must go with it"
    for path, own in neighbours.items():
        assert os.path.isdir(path), f"the delete removed the neighbour {path}"
        assert _read_tree(path) == own, \
            f"the delete took bytes from the neighbour {path}"
    # The parent dirs the delete walked through stay put — only the model
    # subtree itself is in scope.
    assert os.path.isdir(os.path.join(config.MODEL_ROOT, "org"))


def test_lock_target_matches_case_variants_but_not_near_names():
    """Tripwire for the comparison rule these pins lean on: the sweep's key
    is `repo_dir_name(repo_id).lower()`, so a case variant of the TARGET is
    the same repo (in scope) while a name that differs by more than case —
    however similar — is not. Guards the pins above against a future
    loosening of the match."""
    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        locks = _home_locks(home)
        _write_tree(locks, CASE_VARIANT, _lock_payload("variant"))
        _write_tree(locks, PREFIX_SIBLING, _lock_payload(PREFIX_SIBLING))

    HuggingFaceSource().start_delete(_record())

    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        locks = _home_locks(home)
        assert not os.path.lexists(os.path.join(locks, CASE_VARIANT)), \
            "the same repo id in a different case is the target"
        _assert_intact(locks, PREFIX_SIBLING, _lock_payload(PREFIX_SIBLING))


def test_lock_sweep_reaches_the_hot_and_the_cold_home():
    """The sweep runs for BOTH homes ("on both sides", the loop at
    sources/huggingface.py:1224), so a stale lock dir left in the cold
    cache by a past download cannot survive a delete that found the hot
    one — while each home's siblings still survive."""
    payload = _lock_payload("target")
    sibling_payload = _lock_payload(PREFIX_SIBLING)
    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        _write_tree(_home_locks(home), TARGET, payload)
        _write_tree(_home_locks(home), PREFIX_SIBLING, sibling_payload)

    HuggingFaceSource().start_delete(_record())

    for home in (config.HF_HOME_HOT, config.HF_HOME_COLD):
        locks = _home_locks(home)
        assert not os.path.lexists(os.path.join(locks, TARGET)), \
            f"the lock dir in {home} must be removed too"
        _assert_intact(locks, PREFIX_SIBLING, sibling_payload)
