"""Round-8 follow-up pins (R8-F4 case-variant import, R8-ArchM2
reserved-path job layer, R8-T3c non-numeric civitai import). Uses the
shared client fixture from tests/conftest.py.
"""
import logging
import os

from hf_ui import config
from hf_ui import state as state_mod

# ---------------------------------------------------------------------------
# R8-F4: mixed-case on-disk repo dir imports through the canonical id
# ---------------------------------------------------------------------------

def _make_hf_repo_dir_on_disk(dir_name: str, sha: str) -> None:
    """Lay down <HF_HOME_COLD>/hub/<dir_name> with refs/main + a snapshot
    file, the way a download outside hf-ui leaves it (original case in
    the dir name on a case-sensitive FS)."""
    repo_dir = os.path.join(config.HF_HOME_COLD, "hub", dir_name)
    refs_dir = os.path.join(repo_dir, "refs")
    os.makedirs(refs_dir)
    with open(os.path.join(refs_dir, "main"), "w") as f:
        f.write(sha + "\n")
    snap_dir = os.path.join(repo_dir, "snapshots", sha)
    os.makedirs(snap_dir)
    with open(os.path.join(snap_dir, "model.bin"), "wb") as f:
        f.write(b"weights")


def test_import_hf_case_variant_dir_tracks_canonical_id(client):
    """R8-F4: a repo downloaded outside hf-ui keeps the ORIGINAL case in
    the on-disk dir (models--Org--MixedCase) on a case-sensitive FS.
    Importing it under the lowercased id must still find that dir (the
    way _discover() lists it) and track the canonical (lowercased) id —
    with remote_sha read from the ACTUAL on-disk dir (the lowercased
    path does not exist there)."""
    sha = "a" * 40
    _make_hf_repo_dir_on_disk("models--Org--MixedCase", sha)

    r = client.post("/api/discovered/import",
                    json={"source": "huggingface", "repo_id": "org/mixedcase"})
    assert r.status_code == 200, r.text
    rec = r.json()
    assert rec["repo_id"] == "org/mixedcase", \
        "the tracked record must carry the canonical (lowercased) id"
    assert rec["remote_sha"] == sha, \
        "remote_sha must be read from the actual on-disk dir"

    # The ORIGINAL case derives the same canonical id -> already tracked.
    r2 = client.post("/api/discovered/import",
                     json={"source": "huggingface", "repo_id": "Org/MixedCase"})
    assert r2.status_code == 409, \
        f"the original case must hit the same record (409): {r2.text}"
    assert "org--mixedcase" in r2.json()["error"]


def test_import_hf_repo_not_on_disk_400(client):
    """R8-F4 negative: the case-variant lookup must not false-positive —
    a repo absent from the cold cache in EVERY case stays a 400 (Arch
    m10's fabrication guard is intact)."""
    r = client.post("/api/discovered/import",
                    json={"source": "huggingface",
                          "repo_id": "org/does-not-exist"})
    assert r.status_code == 400
    assert "not found in the local HF cache" in r.json()["error"]


# ---------------------------------------------------------------------------
# R8-ArchM2: reserved-path re-check at the JOB layer (poisoned state.json)
# ---------------------------------------------------------------------------

def test_start_download_rejects_reserved_local_dir(client):
    """R8-ArchM2: a poisoned state.json record with local_dir INSIDE
    $MODEL_ROOT (hf-ui's own civitai root) passes L-3's containment
    re-check but must be rejected at job time — BEFORE
    snapshot_download is invoked — otherwise repo-controlled names
    scatter into $MODEL_ROOT/civitai."""
    from hf_ui.sources.huggingface import HuggingFaceSource

    poisoned = os.path.join(config.MODEL_ROOT, "civitai")
    rec = state_mod.new_record(
        id="org--poisoned", source="huggingface", name="org/poisoned",
        repo_id="org/poisoned", status="ready", local_dir=poisoned)

    src = HuggingFaceSource()
    # No monkeypatching needed: the reserved-path check fires before
    # snapshot_download is ever called (the huggingface_hub import at
    # the top of start_download performs no download).
    try:
        src.start_download(rec)
        raise AssertionError("start_download must reject the reserved local_dir")
    except RuntimeError as e:
        assert "reserved" in str(e), f"unexpected message: {e}"


def test_start_delete_rejects_reserved_local_dir(client):
    """R8-ArchM2: the same poisoned record on the DELETE side must not
    rmtree hf-ui's own civitai root — a marker file inside survives the
    refused delete."""
    from hf_ui.sources.huggingface import HuggingFaceSource

    civitai_dir = os.path.join(config.MODEL_ROOT, "civitai")
    os.makedirs(civitai_dir, exist_ok=True)
    marker = os.path.join(civitai_dir, "marker.bin")
    with open(marker, "wb") as f:
        f.write(b"do not delete me")

    rec = state_mod.new_record(
        id="org--poisoned", source="huggingface", name="org/poisoned",
        repo_id="org/poisoned", status="ready", local_dir=civitai_dir)

    src = HuggingFaceSource()
    try:
        src.start_delete(rec)
        raise AssertionError("start_delete must reject the reserved local_dir")
    except RuntimeError as e:
        assert "reserved" in str(e), f"unexpected message: {e}"

    assert os.path.isfile(marker), \
        "the reserved dir (and its marker) must NOT have been rmtree'd"


# ---------------------------------------------------------------------------
# R8-T3c: non-numeric Civitai dir import takes no remote fetch
# ---------------------------------------------------------------------------

def test_import_civitai_non_numeric_dir_skips_remote_fetch(client, caplog):
    """R8-T3c: a discovered civitai dir without a numeric id prefix
    (hand-created, e.g. 'nonnumeric-slug') imports with
    civitai_model_id=None and must NOT enter the route's remote
    metadata-fetch branch (skipped when model_id is None) — previously
    uncovered branch. The call succeeds fully offline, settles
    status='done', and leaves no version stamps behind."""
    d = os.path.join(config.CIVITAI_DIR_COLD, "nonnumeric-slug")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w.bin"), "wb") as f:
        f.write(b"weights")

    with caplog.at_level(logging.WARNING, logger="hf_ui.server"):
        r = client.post("/api/discovered/import",
                        json={"source": "civitai.com",
                              "model_dir": "nonnumeric-slug"})
    assert r.status_code == 200, r.text
    rec = r.json()
    assert rec["id"] == "civitai-unknown-nonnumeric-slug"
    assert rec["status"] == "done"
    assert rec["civitai_model_id"] is None, \
        "a non-numeric dir has no remote id to record"
    # No fetch branch ran: no version stamps, and no fetch-failure
    # warning logged either (a fetch attempt that failed would log
    # 'remote metadata fetch failed at import').
    assert rec["civitai_version_id"] is None
    assert "remote metadata fetch failed" not in caplog.text


# ---------------------------------------------------------------------------
# R8-F4 (residual): size/head measurement of case-variant on-disk dirs
# ---------------------------------------------------------------------------

def test_record_size_measures_case_variant_dir():
    """R8-F4 (residual): for a case-variant on-disk dir the lowercased
    cache path does not exist — record_size() must measure the ACTUAL
    on-disk dir. Pre-fix, the import route persisted size_bytes=0
    (0 is the "measured" sentinel, so _enrich() would never re-walk
    it) even though the repo's files were fully on disk."""
    from hf_ui.sources.huggingface import HuggingFaceSource

    sha = "b" * 40
    _make_hf_repo_dir_on_disk("models--Org--SizeVar", sha)
    # _make_hf_repo_dir_on_disk writes a 7-byte snapshot file
    # ("weights") — that is the measured size.
    rec = {"source": "huggingface", "repo_id": "org/sizevar",
           "remote_sha": sha}
    assert HuggingFaceSource().record_size(rec) == 7


def test_hf_head_commit_resolves_case_variant_dir():
    """R8-F4 (residual): hf_head_commit() for the lowercased id of a
    case-variant on-disk repo must find refs/main in the ACTUAL dir
    (the fallback used by record_size/check_for_updates when
    remote_sha is unset)."""
    from hf_ui.sources.huggingface import hf_head_commit

    sha = "c" * 40
    _make_hf_repo_dir_on_disk("models--Org--HeadVar", sha)
    assert hf_head_commit("org/headvar") == sha
