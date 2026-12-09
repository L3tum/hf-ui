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
    # Themed review (hermeticity): hf_ui.config reads env at IMPORT time,
    # so a developer's ambient OIDC vars (exactly what someone testing an
    # OIDC deployment has exported) would configure OIDC for the whole
    # test process -> ~145 of 550 tests fail. Same pop idiom as the Basic
    # vars above keeps every test in open mode regardless of the host env.
    os.environ.pop("HF_UI_OIDC_ISSUER", None)
    os.environ.pop("HF_UI_OIDC_CLIENT_ID", None)
    os.environ.pop("HF_UI_OIDC_CLIENT_SECRET", None)
    os.environ.pop("HF_UI_OIDC_REDIRECT_URI", None)
    for p in (os.environ["MODEL_ROOT"], os.environ["HOT_MODEL_ROOT"]):
        os.makedirs(p, exist_ok=True)


_setup_env()

from fastapi.testclient import TestClient  # noqa: E402

from hf_ui import config  # noqa: E402 (imported AFTER env setup)
from hf_ui.server import app, runner  # noqa: E402


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """Start each test with an empty state file AND empty model roots.

    P2-2: previously the session-wide model roots persisted across
    tests, so a model directory created by one test could be visible to
    the next (discover(), size walks, cleanup assertions). Wiping both
    roots per test enforces the independence every test should have.

    Round-13 (Ponytail D1 + Test M2): the test-only StateStore.load()
    method is gone — the fixture installs a FRESH StateStore bound to
    the (just-deleted) state file via monkeypatch, which restores the
    original singleton at teardown."""
    from hf_ui import state as state_mod

    path = config.STATE_FILE
    if os.path.exists(path):
        os.remove(path)
    monkeypatch.setattr(state_mod, "_store", state_mod.StateStore(path))
    for root in (config.MODEL_ROOT, config.HOT_MODEL_ROOT):
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root, exist_ok=True)
    yield


@pytest.fixture(autouse=True)
def _clean_ttl_cache():
    """Tests M-7: stats._discover_cache is module-global; a stale entry from
    one test (e.g. an aged-down TTL entry) would leak into the next."""
    from hf_ui import stats

    with stats._discover_cache_lock:
        stats._discover_cache.clear()


@pytest.fixture(autouse=True)
def _clean_size_fail_cache():
    """Themed review (Tests P5): sizes._size_fail_warned is module-global;
    a parked id from one test would suppress the one-time warning in
    the next."""
    from hf_ui import sizes

    sizes._size_fail_warned.clear()


@pytest.fixture(scope="session", autouse=True)
def _teardown():
    yield
    runner.shutdown()
    shutil.rmtree(_TMP, ignore_errors=True)
