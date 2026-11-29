"""Shared fixtures: point hf_ui at throwaway roots before anything imports it."""
import os
import shutil
import tempfile

import pytest

_TMP = tempfile.mkdtemp(prefix="hf-ui-test-")


def _setup_env() -> None:
    os.environ["MODEL_ROOT"] = os.path.join(_TMP, "models")
    os.environ["HOT_MODEL_ROOT"] = os.path.join(_TMP, "hot_models")
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("CIVITAI_API_KEY", None)
    os.environ.pop("HF_UI_USERNAME", None)
    os.environ.pop("HF_UI_PASSWORD", None)
    for p in (os.environ["MODEL_ROOT"], os.environ["HOT_MODEL_ROOT"]):
        os.makedirs(p, exist_ok=True)


_setup_env()

from fastapi.testclient import TestClient  # noqa: E402

from hf_ui import config  # noqa: E402,F401  (imported AFTER env setup)
from hf_ui.server import app, runner  # noqa: E402


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _clean_state():
    """Start each test with an empty state file AND empty model roots.

    P2-2: previously the session-wide model roots persisted across
    tests, so a model directory created by one test could be visible to
    the next (discover(), size walks, cleanup assertions). Wiping both
    roots per test enforces the independence every test should have.
    """
    from hf_ui import state as state_mod

    store = state_mod.store()
    # L-2/L-5: resolve any pending coalesced write from a previous test
    # BEFORE the wipe — otherwise its timer could re-create the state
    # file we are about to remove, mid-next-test.
    store.flush()
    path = config.STATE_FILE
    if os.path.exists(path):
        os.remove(path)
    store.load()
    for root in (config.MODEL_ROOT, config.HOT_MODEL_ROOT):
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root, exist_ok=True)
    yield


@pytest.fixture(scope="session", autouse=True)
def _teardown():
    yield
    runner.shutdown()
    shutil.rmtree(_TMP, ignore_errors=True)
