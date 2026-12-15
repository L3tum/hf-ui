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
    # Tests-#4 (themed review, round 2): the make-hot rework introduced
    # the app's first CALL-TIME read of HF_HUB_OFFLINE (the
    # _verify_hot_local_dir "did the check run?" heuristic reads
    # huggingface_hub.constants.HF_HUB_OFFLINE at call time) — a
    # developer's ambient offline env would otherwise silently change
    # what the "online" unit tests exercise.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    for p in (os.environ["MODEL_ROOT"], os.environ["HOT_MODEL_ROOT"]):
        os.makedirs(p, exist_ok=True)


_setup_env()

from fastapi.testclient import TestClient  # noqa: E402

# Arch Major-3 + Ponytail D1 (themed project-wide review): the runner
# is lifespan-scoped — read it at CALL time as server.runner (the
# import-time slot is None, so `from hf_ui.server import runner` would
# bind the slot, not a runner).
import hf_ui.server as server  # noqa: E402
from hf_ui import config  # noqa: E402 (imported AFTER env setup)
from hf_ui import state as state_mod  # noqa: E402 (imported AFTER env setup)
from hf_ui.server import app  # noqa: E402


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def temp_store(monkeypatch, tmp_path):
    """Point the global state singleton at a throwaway file.

    Tests P3 (themed project-wide review): consolidated from four
    byte-identical copies in tests/unit/test_check_record_fields.py,
    test_followup_pins.py, test_update_hot_resync.py, and
    test_job_success.py — the bodies matched exactly (throwaway state
    file path + StateStore(path) + yield state_mod.store(), no
    per-file extra setup, identical return), so the union of behaviors
    is the body itself. Deliberately kept DISTINCT from the autouse
    `_clean_state` fixture below: that one serves API/e2e tests (store
    bound to config.STATE_FILE + wiped model roots); `temp_store` is
    the lighter unit-test fixture whose tests never touch the API
    client.

    Round-13 (Test M2): monkeypatch.setattr replaces the manual
    try/finally reset — the original singleton is restored at fixture
    teardown even when an assertion fails mid-body (Tests P2-1).

    Test-hygiene round: the per-test directory is pytest's tmp_path
    (function-scoped, auto-cleaned) instead of a leaked, never-
    removed manual temp dir."""
    path = os.path.join(str(tmp_path), "s.json")
    monkeypatch.setattr(state_mod, "_store", state_mod.StateStore(path))
    yield state_mod.store()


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
    """Tests M-7: sizes.discover_cache is module-global; a stale entry from
    one test (e.g. an aged-down TTL entry) would leak into the next."""
    from hf_ui import sizes

    with sizes.discover_cache_lock:
        sizes.discover_cache.clear()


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
    # Arch Major-3 + Ponytail D1 (themed project-wide review): the
    # runner is lifespan-scoped — the slot keeps the LAST instance
    # after the final cycle's shutdown (already closed), so guard the
    # access; shutdown() is idempotent either way.
    if server.runner is not None:
        server.runner.shutdown()
    shutil.rmtree(_TMP, ignore_errors=True)
