"""Destination-dir features at the API level (UI request round).

1. POST /api/discovered/import with local_dir — the import panel's
   destination-dir rows (repo id typed by the user, dir from the
   discovery scan) settle an HF local_dir record.
2. POST /api/models/{id}/local-dir — the assign/clear dropdown:
   validation parity with the add route, single ownership, busy guard,
   and the discovery-cache invalidation that makes an assigned dir
   disappear from the import panel immediately.
"""
import os

from hf_ui import config, discovery
from hf_ui import state as state_mod


def _make_dest_dir(name, nbytes=16):
    d = os.path.join(config.MODEL_ROOT, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "weights.safetensors"), "wb") as f:
        f.write(b"x" * nbytes)
    return d


# ------------------------------------------------------------ import route

def test_import_route_local_dir_record_created(client, monkeypatch):
    d = _make_dest_dir("gguf/api-dest")
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: "ab" * 20)
    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "Org/Api-Dest",
                          "local_dir": d})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["local_dir"] == d
    assert body["remote_sha"] == "ab" * 20
    assert body["status"] == "done"
    # The dir is tracked now — it must leave the discovered panel.
    disc = client.get("/api/models").json()["discovered"]
    assert not any(x.get("dest_dir") == d for x in disc)


def test_import_route_local_dir_invalid_path_400(client):
    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "org/bad",
                          "local_dir": "/etc"})
    assert r.status_code == 400, r.text
    assert "must resolve to a path under" in r.json()["error"]


def test_import_route_nul_byte_local_dir_400(client):
    """Security LOW-1 (themed review, round 4 fix site; round-5 H4-e
    execution pin): the destination-dir import renders the SHARED
    verdict itself — a NUL-byte local_dir is refused at entry with
    400 'local_dir is not a valid path' BEFORE any record creation
    or download (the sibling entry-route pins cover the add route,
    tests/api/test_api_paths.py::
    test_add_model_nul_byte_local_dir_400, and the set-local-dir
    route, tests/api/test_dest_dir_api.py::
    test_assign_local_dir_nul_byte_400)."""
    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "org/nulimp",
                          "local_dir": "/models/x\x00y"})
    assert r.status_code == 400, \
        (f"a NUL-byte local_dir must be a 400 at the import route: "
         f"{r.status_code} {r.text[:200]}")
    assert "local_dir is not a valid path" in r.json()["error"]
    assert state_mod.store().get("org--nulimp") is None, \
        "a refused import must not create a record"


def test_import_route_overlaps_other_record_hot_artifact_409(client,
                                                             monkeypatch):
    """H2 (themed review, round 5): the destination-dir import's entry
    scan was local_dir->local_dir ONLY (find_local_dir_overlap) — a
    candidate claiming ANOTHER record's DERIVED hot artifact passed
    entry and merged into the incumbent's serving dir at download
    time. The reverse-direction arm (find_artifact_overlap) now
    refuses the import with the same 409 refusal class the add route
    and set-local-dir route render. (Unit-level twin: \
    tests/unit/test_dest_dirs.py::
    test_import_one_local_dir_overlaps_hot_artifact_409.)"""
    monkeypatch.setattr(discovery, "remote_head_commit",
                        lambda repo_id, revision=None: "ab" * 20)
    st = state_mod.store()
    # Incumbent: local_dir under $MODEL_ROOT -> derived artifact
    # $HOT_MODEL_ROOT/artbar.
    b_ld = os.path.join(config.MODEL_ROOT, "artbar")
    os.makedirs(b_ld, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--artowner", source="huggingface", name="org/artowner",
        repo_id="org/artowner", status="done", local_dir=b_ld))
    # Candidate claims the incumbent's DERIVED artifact path.
    a_ld = os.path.join(config.HOT_MODEL_ROOT, "artbar")
    os.makedirs(a_ld, exist_ok=True)
    with open(os.path.join(a_ld, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)

    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "org/artclaim",
                          "local_dir": a_ld})
    assert r.status_code == 409, r.text
    assert "destination dir overlaps the hot artifact of record " \
           "org--artowner" in r.json()["error"]
    assert st.get("org--artclaim") is None, \
        "a refused import must not create a record"


# ---------------------------------------------------------- assign endpoint

def test_assign_local_dir_set_and_clear(client):
    d = _make_dest_dir("gguf/assign-me")
    state_mod.store().upsert(
        state_mod.new_record(id="org--m", source="huggingface",
                             name="org/m", repo_id="org/m", status="done"))
    r = client.post("/api/models/org--m/local-dir", json={"local_dir": d})
    assert r.status_code == 200, r.text
    assert r.json() == {"id": "org--m", "local_dir": d}
    assert state_mod.store().get("org--m")["local_dir"] == d
    # cleared (dropdown's 'clear assignment')
    r = client.post("/api/models/org--m/local-dir", json={"local_dir": None})
    assert r.status_code == 200, r.text
    assert r.json()["local_dir"] is None
    assert state_mod.store().get("org--m")["local_dir"] is None


def test_assign_local_dir_hot_record_409_clear_allowed(client):
    """Bugs F3 (themed review, round 4): reassigning local_dir on a
    HOT record orphans the hot artifact derived from the OLD local_dir
    (nothing removes it; a future record claiming that path merges
    the stale-generation files into its artifact) — the SET is
    refused with 409 'unhot the record before changing local_dir'
    BEFORE any validation. Clearing (null) is the recovery path and
    stays allowed while hot — and since round 5 (Bugs MEDIUM-1) the
    clear REMOVES the derived hot artifact first (strict=False
    warn-and-skip on policy refusal; self-serving records whose
    local_dir is already under $HOT_MODEL_ROOT have nothing derived
    and are no-ops). This test's record has no on-disk artifact, so
    its assertions stay the pre-round-5 shape — the artifact-removal
    behavior is pinned by
    test_set_local_dir_clear_hot_removes_derived_artifact. (The
    pre-round-5 claim "it removes nothing" was false: unhot() and
    start_delete() key artifact removal on record["local_dir"], so a
    cleared value left the artifact to survive both.)
    F1 (themed review, round 7) — clearing local_dir while hot
    removes the record's only serving bytes at the hot root, so the
    persisted state now honestly reflects hot=False +
    hot_size_bytes=0 (pre-round-7 the record kept lying hot=True
    with a no-op make-hot repair button)."""
    _make_dest_dir("gguf/hot-reassign")
    rec = state_mod.new_record(id="org--hotld", source="huggingface",
                               name="org/hotld", repo_id="org/hotld",
                               status="done",
                               local_dir=os.path.join(config.MODEL_ROOT,
                                                      "gguf", "hot-old"))
    rec["hot"] = True
    state_mod.store().upsert(rec)

    # SET a NEW value while hot -> 409 ------------------------------
    r = client.post("/api/models/org--hotld/local-dir",
                    json={"local_dir": os.path.join(config.MODEL_ROOT,
                                                    "gguf", "hot-reassign")})
    assert r.status_code == 409, r.text
    err = r.json()["error"]
    assert "unhot the record before changing local_dir" in err, err
    assert "hot artifact is derived from the current local_dir" in err, \
        f"the guard must say WHY: {err!r}"
    # the record is untouched by the refused SET ---------------------
    rec = state_mod.store().get("org--hotld")
    assert rec["local_dir"] == os.path.join(config.MODEL_ROOT, "gguf",
                                            "hot-old")
    assert rec["hot"] is True

    # CLEAR while hot -> 200 (the recovery path) ---------------------
    r = client.post("/api/models/org--hotld/local-dir",
                    json={"local_dir": None})
    assert r.status_code == 200, r.text
    rec = state_mod.store().get("org--hotld")
    assert rec["local_dir"] is None
    # F1 (themed review, round 7): a successful clear-while-hot
    # now honestly settles hot=False + hot_size_bytes=0 —
    # pre-round-7 the record kept lying hot=True with a no-op
    # make-hot repair button.
    assert rec["hot"] is False, \
        "a successful clear-while-hot must settle hot=False " \
        "(F1, themed review, round 7)"
    assert rec["hot_size_bytes"] == 0, \
        "hot_size_bytes is zeroed with the unhot settle (F1)"


def test_set_local_dir_clear_hot_removes_derived_artifact(client):
    """H1 (themed review, round 5, Bugs MEDIUM-1): clearing local_dir
    (null) on a HOT record REMOVES the derived hot artifact
    ($HOT_MODEL_ROOT/<local_dir's relpath>) BEFORE the local_dir=None
    write persists — the pre-round-5 bug: unhot() and start_delete()
    key artifact removal on record["local_dir"], so once cleared it
    was None and the artifact at $HOT_MODEL_ROOT/<relpath> survived
    both (a later record claiming that relpath would merge the
    stale-generation files into its serving dir). strict=False =
    warn-and-skip on policy refusal; self-serving records (local_dir
    under $HOT_MODEL_ROOT) have nothing derived and are natural
    no-ops. F1 (themed review, round 7) — the successful clear
    also persists hot=False + hot_size_bytes=0: the artifact
    rmtree above removes the record's only serving bytes at the
    hot root, so persisting hot=True would have lied about
    serving state AND made the make-hot route's idempotency
    short-circuit an unrepairable no-op (pre-round-7 the record
    kept lying hot=True with a no-op make-hot repair button)."""
    ld = os.path.join(config.MODEL_ROOT, "gguf", "clear-hot")
    os.makedirs(ld, exist_ok=True)
    artifact = os.path.join(config.HOT_MODEL_ROOT, "gguf", "clear-hot")
    os.makedirs(artifact, exist_ok=True)
    with open(os.path.join(artifact, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)

    rec = state_mod.new_record(id="org--clearhot", source="huggingface",
                               name="org/clearhot", repo_id="org/clearhot",
                               status="done", local_dir=ld)
    rec["hot"] = True
    state_mod.store().upsert(rec)

    r = client.post("/api/models/org--clearhot/local-dir",
                    json={"local_dir": None})
    assert r.status_code == 200, r.text
    assert r.json() == {"id": "org--clearhot", "local_dir": None}
    stored = state_mod.store().get("org--clearhot")
    assert stored["local_dir"] is None
    # F1 (themed review, round 7): the clear removed the
    # record's only serving bytes at the hot root, so the
    # persisted state now honestly reflects hot=False.
    assert stored["hot"] is False, \
        "a successful clear-while-hot must settle hot=False " \
        "(F1, themed review, round 7)"
    assert stored["hot_size_bytes"] == 0, \
        "hot_size_bytes is zeroed with the unhot settle (F1)"
    assert not os.path.isdir(artifact), \
        "the clear while hot must REMOVE the derived artifact " \
        "(pre-round-5 it survived unhot + delete)"


def test_set_local_dir_clear_hot_cache_mode_keeps_hot_state(client):
    """F1 regression (round-8 themed review): the pre-guard
    unconditional settle demoted hot cache-mode records on
    local_dir=null (badge lied + R6-B1 hot-resync skip -> stale
    forever); the settle is now guarded on rec.get('hot') and
    rec.get('local_dir'). A cache-mode record (NO local_dir key —
    its serving bytes live under $HF_HOME_HOT, nowhere this route
    touches) posting {"local_dir": null} demotes NOTHING: hot
    stays True and hot_size_bytes is UNCHANGED (still 4096)."""
    rec = state_mod.new_record(id="org--cachehot", source="huggingface",
                               name="org/cachehot", repo_id="org/cachehot",
                               status="done")
    del rec["local_dir"]  # cache-mode: no local_dir key at all
    rec["hot"] = True
    rec["hot_size_bytes"] = 4096
    state_mod.store().upsert(rec)

    r = client.post("/api/models/org--cachehot/local-dir",
                    json={"local_dir": None})
    assert r.status_code == 200, r.text
    assert r.json() == {"id": "org--cachehot", "local_dir": None}
    stored = state_mod.store().get("org--cachehot")
    assert stored.get("local_dir") is None, \
        "the cache-mode record's local_dir stays unset (None/absent)"
    assert stored["hot"] is True, \
        "a null local_dir POST on a HOT cache-mode record must KEEP " \
        "hot=True (round-8 F1 regression: the pre-guard unconditional " \
        "settle demoted these records — badge lied + R6-B1 hot-resync " \
        "skip -> stale forever)"
    assert stored["hot_size_bytes"] == 4096, \
        "hot_size_bytes is UNCHANGED (the record's serving bytes at " \
        "the hot root were never touched by this route)"


def test_set_local_dir_clear_hot_gate_refusal_409(client):
    """A1 (Bugs F1 / Architecture F1, themed review, round 6): the
    clear-while-hot branch is a mutation entry point for the derived
    artifact — the SAME cross-record gate the unhot route runs
    (check_hot_artifact_destination) now runs BEFORE the artifact
    rmtree, and on gate refusal the clear returns 409 'clear
    refused' with the record UNTOUCHED (local_dir NOT cleared, hot
    stays True) and NOTHING removed. Configuration: record A has
    local_dir=$MODEL_ROOT/foo (derived artifact $HOT_MODEL_ROOT/foo),
    hot=True, the artifact on disk with a sentinel; record B claims
    local_dir=$HOT_MODEL_ROOT/foo/inner — NESTED INSIDE A's artifact
    territory — by direct store write (exactly the hand-edited
    state.json / legacy configuration the entry scans refuse for a
    NEW record; nothing passes entry to create this pair). ARM Y
    fires: the clear would rmtree $HOT_MODEL_ROOT/foo, destroying B's
    files. Empirical proof: unhot refuses 409 in the same
    configuration (asserted below — the unhot route has run this gate
    since C1, round 3); pre-round-6 the clear returned 200 and
    destroyed B's files (only the helper's config-only backstop ran
    at this level — ARM Y was unchecked here)."""
    st = state_mod.store()
    a_ld = os.path.join(config.MODEL_ROOT, "foo")
    os.makedirs(a_ld, exist_ok=True)
    artifact = os.path.join(config.HOT_MODEL_ROOT, "foo")
    os.makedirs(artifact, exist_ok=True)
    sentinel = os.path.join(artifact, "weights.safetensors")
    with open(sentinel, "wb") as f:
        f.write(b"x" * 16)
    rec_a = state_mod.new_record(
        id="org--a", source="huggingface", name="org/a",
        repo_id="org/a", status="done", local_dir=a_ld)
    rec_a["hot"] = True
    st.upsert(rec_a)
    # B's local_dir nested INSIDE A's artifact territory — the
    # hand-edited-state.json class the entry scans refuse at
    # creation (F-1 + H2), written here by direct store write.
    b_ld = os.path.join(config.HOT_MODEL_ROOT, "foo", "inner")
    os.makedirs(b_ld, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--b", source="huggingface", name="org/b",
        repo_id="org/b", status="done", local_dir=b_ld))

    r = client.post("/api/models/org--a/local-dir",
                    json={"local_dir": None})
    assert r.status_code == 409, r.text
    err = r.json()["error"]
    assert "clear refused" in err, err
    assert "org--b" in err, \
        f"the refusal must name B's record id: {err!r}"
    # A's record is untouched: local_dir NOT cleared, hot stays True.
    stored_a = st.get("org--a")
    assert stored_a["local_dir"] == a_ld, \
        "a refused clear must leave local_dir UNCLEARED"
    assert stored_a["hot"] is True, \
        "a refused clear must not unhot the record"
    # Nothing was rmtree'd: the sentinel SURVIVES.
    assert os.path.isfile(sentinel), \
        "the refused clear must rmtree NOTHING (sentinel survives)"

    # Empirical proof arm: unhot in the SAME configuration refuses
    # 409 too (the gate semantics the clear branch now mirrors
    # exactly — A1's scope decision was precisely that the two sites
    # had drifted apart).
    r2 = client.post("/api/models/org--a/unhot")
    assert r2.status_code == 409, r2.text
    err2 = r2.json()["error"]
    assert "unhot refused" in err2, err2
    assert "org--b" in err2, err2
    assert os.path.isfile(sentinel), \
        "the refused unhot must rmtree NOTHING (sentinel survives)"


def test_set_local_dir_clear_hot_self_serving_dir_survives(client):
    """H1 control (Bugs MEDIUM-1, themed review, round 5): a
    SELF-SERVING record (local_dir already under $HOT_MODEL_ROOT)
    has nothing derived — hot_local_dir_copy() returns None exactly
    in that case — so the clear-while-hot artifact removal is a
    natural no-op: 200, local_dir=None, and — F1 (themed review,
    round 7) — the persisted state now honestly reflects
    hot=False + hot_size_bytes=0 (the record no longer claims a
    serving copy at the hot root; pre-round-7 it kept hot=True
    through the successful clear), while the record's own serving
    dir (== its would-be 'artifact') SURVIVES on disk."""
    ld = os.path.join(config.HOT_MODEL_ROOT, "gguf", "selfserve")
    os.makedirs(ld, exist_ok=True)
    with open(os.path.join(ld, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)

    rec = state_mod.new_record(id="org--selfs", source="huggingface",
                               name="org/selfs", repo_id="org/selfs",
                               status="done", local_dir=ld)
    rec["hot"] = True
    state_mod.store().upsert(rec)

    r = client.post("/api/models/org--selfs/local-dir",
                    json={"local_dir": None})
    assert r.status_code == 200, r.text
    stored = state_mod.store().get("org--selfs")
    assert stored["local_dir"] is None
    # F1 (themed review, round 7): nothing was rmtree'd for this
    # record (no derived artifact), but the successful clear still
    # settles the persisted state to hot=False + hot_size_bytes=0.
    assert stored["hot"] is False, \
        "a successful clear-while-hot must settle hot=False " \
        "(F1, themed review, round 7)"
    assert stored["hot_size_bytes"] == 0, \
        "hot_size_bytes is zeroed with the unhot settle (F1)"
    assert os.path.isdir(ld), \
        "a self-serving record's own dir must SURVIVE the clear"


def test_assign_local_dir_relative_resolves(client):
    _make_dest_dir("gguf/rel-assign")
    state_mod.store().upsert(
        state_mod.new_record(id="org--rel", source="huggingface",
                             name="org/rel", repo_id="org/rel",
                             status="done"))
    r = client.post("/api/models/org--rel/local-dir",
                    json={"local_dir": "gguf/rel-assign"})
    assert r.status_code == 200, r.text
    assert r.json()["local_dir"] == os.path.join(config.MODEL_ROOT,
                                                 "gguf", "rel-assign")


def test_assign_local_dir_validation_400s(client):
    state_mod.store().upsert(
        state_mod.new_record(id="org--v", source="huggingface",
                             name="org/v", repo_id="org/v", status="done"))
    # containment
    r = client.post("/api/models/org--v/local-dir", json={"local_dir": "/etc"})
    assert r.status_code == 400 and "must resolve" in r.json()["error"]
    # reserved
    r = client.post("/api/models/org--v/local-dir",
                    json={"local_dir": config.CIVITAI_DIR_COLD})
    assert r.status_code == 400 and "sub-paths" in r.json()["error"]
    # must exist
    r = client.post("/api/models/org--v/local-dir",
                    json={"local_dir": os.path.join(config.MODEL_ROOT,
                                                    "nope-dir")})
    assert r.status_code == 400 and "existing directory" in r.json()["error"]
    # record untouched by all three refusals
    assert state_mod.store().get("org--v")["local_dir"] is None


def test_assign_local_dir_civitai_record_400(client):
    state_mod.store().upsert(
        state_mod.new_record(id="civ--x", source="civitai.com",
                             name="x", civitai_model_id=1, status="done"))
    r = client.post("/api/models/civ--x/local-dir",
                    json={"local_dir": config.MODEL_ROOT})
    assert r.status_code == 400
    assert "only supported for Hugging Face" in r.json()["error"]


def test_assign_local_dir_unknown_record_404(client):
    r = client.post("/api/models/org--ghost/local-dir",
                    json={"local_dir": None})
    assert r.status_code == 404


def test_assign_local_dir_busy_409(client):
    state_mod.store().upsert(
        state_mod.new_record(id="org--busy", source="huggingface",
                             name="org/busy", repo_id="org/busy",
                             status="downloading"))
    r = client.post("/api/models/org--busy/local-dir",
                    json={"local_dir": None})
    assert r.status_code == 409 and "busy" in r.json()["error"]


def test_assign_local_dir_second_owner_409(client):
    """F-1 (themed review, round 4): the set-local-dir route's scan is
    containment-aware (find_local_dir_overlap) — a SECOND record
    claiming an overlapping dir is a 409 naming the owner, rendered
    with the route's own wording 'local_dir overlaps the local_dir
    of record {owner}' (was 'local_dir already tracked by {owner}'
    when the pre-round-4 scan was equality-only)."""
    d = _make_dest_dir("gguf/owned")
    state_mod.store().upsert(
        state_mod.new_record(id="org--a", source="huggingface",
                             name="org/a", repo_id="org/a", status="done",
                             local_dir=d))
    state_mod.store().upsert(
        state_mod.new_record(id="org--b", source="huggingface",
                             name="org/b", repo_id="org/b", status="done"))
    r = client.post("/api/models/org--b/local-dir", json={"local_dir": d})
    assert r.status_code == 409
    assert "local_dir overlaps the local_dir of record org--a" in \
        r.json()["error"]


def test_assign_local_dir_refreshes_discovered_panel(client):
    """settle_imported's invalidation idiom: the assigned dir must leave
    the 'unmanaged on disk' panel (and the dropdown source) at once,
    not one listing TTL later."""
    d = _make_dest_dir("gguf/panel-dest")
    state_mod.store().upsert(
        state_mod.new_record(id="org--p", source="huggingface",
                             name="org/p", repo_id="org/p", status="done"))
    assert any(x.get("dest_dir") == d
               for x in client.get("/api/models").json()["discovered"])
    r = client.post("/api/models/org--p/local-dir", json={"local_dir": d})
    assert r.status_code == 200, r.text
    assert not any(x.get("dest_dir") == d
                   for x in client.get("/api/models").json()["discovered"])


def test_assign_local_dir_nested_409_both_directions(client):
    """F-1 (themed review, round 4): the set-local-dir route's scan is
    CONTAINMENT-AWARE (find_local_dir_overlap) — a candidate dir that
    is NESTED UNDER or CONTAINS another record's local_dir is a 409
    'local_dir overlaps the local_dir of record {owner}' (the
    pre-round-4 scan was equality-only and missed both directions —
    the equality-only find_local_dir_owner function was deleted in
    round 5 as dead code; test_assign_local_dir_second_owner_409
    pins equality)."""
    st = state_mod.store()

    # Direction 1: B claims a dir NESTED UNDER org--o's dir ---------
    outer = _make_dest_dir("gguf/nest-owned")
    sub = os.path.join(outer, "sub")
    os.makedirs(sub, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--o", source="huggingface", name="org/o",
        repo_id="org/o", status="done", local_dir=outer))
    st.upsert(state_mod.new_record(
        id="org--b", source="huggingface", name="org/b",
        repo_id="org/b", status="done"))
    r = client.post("/api/models/org--b/local-dir", json={"local_dir": sub})
    assert r.status_code == 409, r.text
    assert "local_dir overlaps the local_dir of record org--o" in \
        r.json()["error"]
    assert st.get("org--b")["local_dir"] is None

    # Direction 2: A claims a dir CONTAINING org--c2's dir ----------
    nest2 = _make_dest_dir("gguf/nest2")
    sub2 = os.path.join(nest2, "sub2")
    os.makedirs(sub2, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--c2", source="huggingface", name="org/c2",
        repo_id="org/c2", status="done", local_dir=sub2))
    st.upsert(state_mod.new_record(
        id="org--a2", source="huggingface", name="org/a2",
        repo_id="org/a2", status="done"))
    r2 = client.post("/api/models/org--a2/local-dir",
                     json={"local_dir": nest2})
    assert r2.status_code == 409, r2.text
    assert "local_dir overlaps the local_dir of record org--c2" in \
        r2.json()["error"]
    assert st.get("org--a2")["local_dir"] is None


def test_set_local_dir_overlaps_other_record_hot_artifact_409(client):
    """H2 (themed review, round 5): the set-local-dir route's entry
    scan was local_dir->local_dir ONLY (find_local_dir_overlap) — a
    candidate claiming ANOTHER record's DERIVED hot artifact passed
    the F-1 scan (its own containment check sees no local_dir
    collision) and would merge into the incumbent's serving dir at
    download time. The reverse-direction arm (find_artifact_overlap)
    now refuses the assignment with 409 'local_dir overlaps the hot
    artifact of record {owner}'."""
    st = state_mod.store()
    # Incumbent: local_dir under $MODEL_ROOT -> derived artifact
    # $HOT_MODEL_ROOT/artbar.
    b_ld = os.path.join(config.MODEL_ROOT, "artbar")
    os.makedirs(b_ld, exist_ok=True)
    st.upsert(state_mod.new_record(
        id="org--artowner", source="huggingface", name="org/artowner",
        repo_id="org/artowner", status="done", local_dir=b_ld))
    # Candidate claims the incumbent's DERIVED artifact path.
    a_ld = os.path.join(config.HOT_MODEL_ROOT, "artbar")
    os.makedirs(a_ld, exist_ok=True)
    with open(os.path.join(a_ld, "weights.safetensors"), "wb") as f:
        f.write(b"x" * 16)
    st.upsert(state_mod.new_record(
        id="org--artclaim", source="huggingface", name="org/artclaim",
        repo_id="org/artclaim", status="done"))

    r = client.post("/api/models/org--artclaim/local-dir",
                    json={"local_dir": a_ld})
    assert r.status_code == 409, r.text
    assert "local_dir overlaps the hot artifact of record " \
           "org--artowner" in r.json()["error"]
    assert st.get("org--artclaim")["local_dir"] is None, \
        "a refused assignment must leave the record untouched"


def test_assign_local_dir_nul_byte_400(client):
    """Security LOW-1 (themed review, round 4): a NUL byte in the
    client value -> 400 'local_dir is not a valid path' at the
    set-local-dir route too (was a 500 — the value reached realpath
    downstream of the policy check). The invalid verdict fires
    BEFORE the containment / reserved / overlap scans, so the
    record is untouched."""
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--nulassign", source="huggingface",
        name="org/nulassign", repo_id="org/nulassign", status="done"))
    r = client.post("/api/models/org--nulassign/local-dir",
                    json={"local_dir": "/models/x\x00y"})
    assert r.status_code == 400, \
        (f"a NUL-byte local_dir must be a 400 (was a 500): "
         f"{r.status_code} {r.text[:200]}")
    assert "local_dir is not a valid path" in r.json()["error"]
    assert st.get("org--nulassign")["local_dir"] is None, \
        "a refused assignment must leave the record untouched"


def test_set_local_dir_and_import_route_reserved_ancestor_400(client,
                                                              monkeypatch):
    """Tests M1/M2 (themed review, round 4): the reserved-ancestor
    entry refusal (a local_dir that CONTAINS hf-ui's own state/
    civitai/cache sub-path) is pinned at the API surface for ALL
    THREE entry routes — the add route's twin lives in
    tests/e2e/test_e2e_offline.py::
    test_local_dir_ancestor_of_custom_hf_home_cold_refused_at_entry
    (round-5 pin); the OTHER two entry routes (set-local-dir and
    destination-dir import) are pinned HERE with the same verdict
    arm: custom layout HF_HOME_COLD=$MODEL_ROOT/store/hf-cache +
    local_dir=$MODEL_ROOT/store -> set-local-dir 400 'must not
    contain ...' and destination-dir import 400 with the same
    refusal class (no record created)."""
    custom_cold = os.path.join(config.MODEL_ROOT, "store", "hf-cache")
    monkeypatch.setattr(config, "HF_HOME_COLD", custom_cold)
    os.makedirs(custom_cold, exist_ok=True)
    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--m1", source="huggingface", name="org/m1",
        repo_id="org/m1", status="done"))

    r = client.post("/api/models/org--m1/local-dir",
                    json={"local_dir": os.path.join(config.MODEL_ROOT,
                                                    "store")})
    assert r.status_code == 400, r.text
    assert "local_dir must not contain hf-ui's own " \
           "state/civitai/cache sub-paths" in r.json()["error"]
    assert st.get("org--m1")["local_dir"] is None, \
        "a refused assignment must leave the record untouched"

    # Destination-dir import twin -------------------------------
    r2 = client.post("/api/discovered/import",
                     json={"source": "huggingface", "repo_id": "org/m2",
                           "local_dir": os.path.join(config.MODEL_ROOT,
                                                     "store")})
    assert r2.status_code == 400, r2.text
    assert "local_dir must not contain hf-ui's own " \
           "state/civitai/cache sub-paths" in r2.json()["error"]
    assert st.get("org--m2") is None, \
        "a refused import must not create a record"
