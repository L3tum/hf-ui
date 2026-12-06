"""Round-14 review: POST /api/normalize-gguf (the script-parity GGUF
linker). API-level pin: the route returns the summary dict and the
links land on disk under $MODEL_ROOT/gguf (conftest wipes the roots
per test)."""
import os

from hf_ui import config


def test_normalize_gguf_endpoint_links_folders(client):
    gguf_root = os.path.join(config.MODEL_ROOT, "gguf")
    d = os.path.join(gguf_root, "Qwen-27B")
    os.makedirs(d)
    with open(os.path.join(d, "Qwen-Q8_0.gguf"), "wb") as f:
        f.write(b"x")

    r = client.post("/api/normalize-gguf")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["linked"] == 1
    assert body["dirs"][0]["dir"] == "Qwen-27B"
    assert os.readlink(os.path.join(d, "model.gguf")) == "Qwen-Q8_0.gguf"

    # Idempotent re-run.
    r2 = client.post("/api/normalize-gguf")
    assert r2.status_code == 200
    assert r2.json()["linked"] == 0
    assert r2.json()["unchanged"] == 1


def test_normalize_gguf_endpoint_without_gguf_dir(client):
    r = client.post("/api/normalize-gguf")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dirs"] == [] and body["linked"] == 0
