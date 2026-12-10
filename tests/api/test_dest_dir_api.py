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
    assert "already tracked by org--a" in r.json()["error"]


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
