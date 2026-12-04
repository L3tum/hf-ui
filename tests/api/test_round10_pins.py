"""Round-10 themed-review pins. Uses the shared client fixture from
tests/conftest.py.

- R10-H1: a case-variant on-disk HF repo dir must not stay listed as
  discovered next to its tracked (lowercase) twin.
- R10-S1: a malformed Origin port (out-of-range or non-numeric) yields
  the same 403 CSRF rejection, never a 500.
"""
import os

from hf_ui import config
from hf_ui import state as state_mod

# ---------------------------------------------------------------------------
# R10-H1: case-variant on-disk HF repo dir is not (re-)discovered
# ---------------------------------------------------------------------------

_SHA = "a" * 40  # a valid 40-char lowercase hex git sha


def test_case_variant_dir_not_listed_next_to_tracked_twin(client):
    """R10-H1: a case-variant on-disk dir (original-case download on a
    case-sensitive FS, the flow R8-F4's import now enables) would
    otherwise stay listed as discovered next to its tracked twin
    forever — re-import -> 409, and a "deleted" model resurrects on
    the next poll (ghost loop). _discover() lowercases the on-disk
    side before matching tracked record-ids / repo_ids (both lowercase
    by construction)."""
    hub = os.path.join(config.HF_HOME_COLD, "hub")
    entry = "models--Org--CaseRepo"
    refs = os.path.join(hub, entry, "refs")
    snap = os.path.join(hub, entry, "snapshots", _SHA)
    os.makedirs(refs)
    os.makedirs(snap)
    with open(os.path.join(refs, "main"), "w") as f:
        f.write(_SHA + "\n")
    with open(os.path.join(snap, "weights.bin"), "wb") as f:
        f.write(b"x" * 64)

    state_mod.store().upsert(state_mod.new_record(
        id="org--caserepo", source="huggingface", name="org/caserepo",
        repo_id="org/caserepo", status="done", remote_sha=_SHA))

    r = client.get("/api/models")
    assert r.status_code == 200, r.text
    for d in r.json()["discovered"]:
        assert d.get("cache_dir") != entry, \
            "the case-variant dir must not be listed next to its tracked twin"


# ---------------------------------------------------------------------------
# R10-S1: malformed Origin port -> the same 403, never a 500
# ---------------------------------------------------------------------------

def test_out_of_range_origin_port_rejected_403_never_500(client):
    """R10-S1: urlsplit().port raises ValueError for an out-of-range
    port (Origin: http://x:99999) — the guard must fail closed to the
    SAME 403 instead of letting the ValueError escape to the
    last-resort 500 handler (malformed-input -> clean 4xx, never 500)."""
    r = client.post("/api/models/anything/hot",
                    headers={"Origin": "http://x:99999"})
    assert r.status_code == 403, r.text
    assert r.json() == {"error": "cross-origin mutating request rejected"}


def test_non_numeric_origin_port_rejected_403_never_500(client):
    """R10-S1: a non-numeric port (Origin: http://x:abc) raises
    ValueError in urlsplit().port the same way -> same 403, never 500."""
    r = client.post("/api/models/anything/hot",
                    headers={"Origin": "http://x:abc"})
    assert r.status_code == 403, r.text
    assert r.json() == {"error": "cross-origin mutating request rejected"}


def test_same_origin_origin_not_over_rejected(client):
    """R10-S1 control: a valid same-origin Origin (TestClient host
    'testserver', implicit port 80 on both sides) must NOT be
    over-rejected by the guard — the route runs and answers 404
    'model not found' (the record does not exist)."""
    r = client.post("/api/models/anything/hot",
                    headers={"Origin": "http://testserver"})
    assert r.status_code != 403, r.text
    assert r.status_code == 404, r.text
    assert r.json()["error"] == "model not found"
