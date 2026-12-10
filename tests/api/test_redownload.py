"""POST /api/models/{id}/redownload — the 'verify' button (UI request:
re-call snapshot_download to confirm everything is downloaded).

Contract: 202 + {"queued": true} through the shared _queue_model_job
guard (409 busy / 202 queued:false with the runner's reason); HF-only
400 for Civitai records (the Civitai downloader re-STREAMS every file —
a verify click there would silently move gigabytes). The job is the
PLAIN download job (updating=False): no update check runs, the
update_available badge is left alone, and the record passes through
status='downloading' (not 'updating').
"""
import time

from hf_ui import server
from hf_ui import state as state_mod
from hf_ui.sources.huggingface import HuggingFaceSource


def _wait_terminal(st, mid, deadline_s=10.0):
    deadline = time.time() + deadline_s
    while time.time() < deadline:
        rec = st.get(mid)
        if rec and rec["status"] in ("done", "error"):
            return rec
        time.sleep(0.05)
    raise AssertionError(f"{mid}: job never settled (status "
                         f"{rec['status']!r})")


def test_redownload_queues_plain_download_job(client, monkeypatch):
    calls = []

    def fake_start_download(_self, record, on_progress=None):
        calls.append(record["repo_id"])
        record["status"] = "done"
        record["message"] = ""

    monkeypatch.setattr(HuggingFaceSource, "start_download",
                        fake_start_download)

    st = state_mod.store()
    st.upsert(state_mod.new_record(
        id="org--re", source="huggingface", name="org/re",
        repo_id="org/re", status="done", update_available=True))

    r = client.post("/api/models/org--re/redownload")
    assert r.status_code == 202, r.text
    assert r.json()["queued"] is True

    rec = _wait_terminal(st, "org--re")
    assert rec["status"] == "done"
    assert calls == ["org/re"], "the download must re-run exactly once"
    # A re-download is NOT an update: the badge must be untouched.
    assert rec["update_available"] is True, \
        "the plain download job must not clear the 'new version' badge"


def test_redownload_civitai_record_refused_400(client):
    state_mod.store().upsert(
        state_mod.new_record(id="civ--re", source="civitai.com",
                             name="re", civitai_model_id=7, status="done"))
    r = client.post("/api/models/civ--re/redownload")
    assert r.status_code == 400, r.text
    assert "re-stream" in r.json()["error"]


def test_redownload_busy_409(client):
    state_mod.store().upsert(
        state_mod.new_record(id="org--rebusy", source="huggingface",
                             name="org/rebusy", repo_id="org/rebusy",
                             status="downloading"))
    r = client.post("/api/models/org--rebusy/redownload")
    assert r.status_code == 409, r.text
    assert "busy" in r.json()["error"]


def test_redownload_unknown_record_404(client):
    r = client.post("/api/models/org--ghost/redownload")
    assert r.status_code == 404


def test_redownload_runner_shut_down_says_why(client, monkeypatch):
    """Same 202 {'queued': false, reason} envelope as the sibling
    routes when the runner refuses."""
    monkeypatch.setattr(server.runner, "_closed", True)
    state_mod.store().upsert(
        state_mod.new_record(id="org--redown", source="huggingface",
                             name="org/redown", repo_id="org/redown",
                             status="done"))
    r = client.post("/api/models/org--redown/redownload")
    assert r.status_code == 202, r.text
    assert r.json() == {"queued": False, "reason": "server is shutting down"}
