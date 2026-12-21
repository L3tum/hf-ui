"""Shared fixtures: point hf_ui at throwaway roots before anything imports it."""
import ipaddress
import os
import shutil
import socket
import tempfile
import time

import pytest

_TMP = tempfile.mkdtemp(prefix="hf-ui-test-")
# realpath'd ONCE: the guard compares against this, and on platforms
# where the temp dir is reached through a symlink (macOS /var ->
# /private/var) only the resolved form matches a realpath'd candidate.
_TMP_REAL = os.path.realpath(_TMP)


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
    # Themed review Tests #1 (critical) + Tests #2: these four paths were
    # NOT pinned here while config.py reads them at IMPORT time too
    # (STATE_FILE, AUDIT_FILE derived from dirname(STATE_FILE),
    # HF_HOME_COLD, HF_HOME_HOT). Observed pre-fix consequence: an
    # operator who exports STATE_FILE=~/.hf-ui/state.json — exactly the
    # person who has a real OIDC deployment to test, i.e. the rationale
    # for the OIDC pops above — had the autouse `_clean_state` fixture
    # below os.remove() their REAL library record on every test run
    # (there is no database: state.json IS the record) plus ~500 test
    # events appended to their real audit.jsonl; the probe run deleted a
    # canary state file outright and wrote a ~500-line audit log (and
    # HONESTY NOTE on the finding's "green suite" wording: a hostile
    # STATE_FILE/AUDIT_FILE makes 100 tests fail, an ambient HF_HOME 11 —
    # the point stands, the deletion lands mid-run either way, so no
    # amount of red afterwards saves the file). And
    # because HF_HOME_COLD falls back to an ambient HF_HOME ("the old
    # compose file sets HF_HOME"), an exported HF_HOME moved the cold
    # cache out of _TMP and made 11 reserved-path/discovery tests fail
    # on a clean checkout.
    # Every value below REPLICATES config.py's own default derivation
    # from $MODEL_ROOT / $HOT_MODEL_ROOT, so with no hostile ambient env
    # each path is byte-identical to the pre-fix default and the
    # path-shape pins are untouched — the only behavioural delta is
    # under that hostile env. `_hermetic_paths` is the tripwire.
    _state_file = os.path.join(_TMP, "models", ".hf-ui", "state.json")
    os.environ["STATE_FILE"] = _state_file
    # Same derivation as config.py: the audit log sits NEXT TO
    # state.json, so derive it from the value above instead of naming
    # the directory twice.
    os.environ["AUDIT_FILE"] = os.path.join(os.path.dirname(_state_file),
                                            "audit.jsonl")
    # Popped, not merely overridden: config.py honors HF_HOME for the
    # cold root, and anything else in-process that reads HF_HOME (a
    # library, a helper) must not see the host's cache either.
    os.environ.pop("HF_HOME", None)
    os.environ["HF_HOME_COLD"] = os.path.join(
        _TMP, "models", "huggingface", ".cache")
    os.environ["HF_HOME_HOT"] = os.path.join(
        _TMP, "hot_models", "huggingface", ".cache")
    for p in (os.environ["MODEL_ROOT"], os.environ["HOT_MODEL_ROOT"]):
        os.makedirs(p, exist_ok=True)


_setup_env()

# ---------------------------------------------------------------------------
# Tests #4 (themed review): the project is OFFLINE BY DESIGN — until this
# guard, nothing ENFORCED it. A test that reached the network either
# silently passed (CI machines with egress) or hung until pytest.ini's
# --timeout=30 killed it with a useless traceback. The guard below makes
# real outbound use FAIL LOUDLY, at the socket boundary, with a message
# that names the finding and shows how to fake the call instead.
#
# WHAT IS BLOCKED (and why that covers everything a test can use):
#   * socket.socket.connect / connect_ex — every outbound TCP/UDP path
#     (socket.create_connection, urllib3, httpcore, requests) ends in
#     one of these; blocking them there also means no packet leaves
#     before a rejection.
#   * socket.getaddrinfo — DNS happens BEFORE connect in the stdlib
#     resolvers, and a DNS query to a dead resolver is exactly the
#     silent 30 s hang this guard exists to kill. Numeric/loopback
#     lookups still pass (they touch no network).
#
# WHAT STAYS OPEN (deliberate):
#   * the in-process FastAPI TestClient — httpx's ASGITransport never
#     builds a socket, so it is untouched by this guard;
#   * loopback binds/connects (127.0.0.0/8, ::1, AF_UNIX) and the
#     unspecified hosts (0.0.0.0/"::"/None, getaddrinfo-only) the test
#     harness itself may need for a local listen/accept pair;
#   * the OIDC suite's fakes — they replace the HTTP layer ABOVE the
#     socket layer and never resolve anything.
#
# ESCAPE HATCH — explicit per test, never global: request the
# `allow_network` fixture below (or monkeypatch socket.socket.connect
# back to `REAL_CONNECT`, which monkeypatch restores at teardown). No
# test in the suite uses either; test_no_network.py keeps that pinned.

class NetworkGuardError(AssertionError):
    """Raised by the Tests #4 socket guard. Subclasses AssertionError
    (not OSError) on purpose: a guard that raises OSError can be
    swallowed by the very `except OSError:` handler the app has around
    network calls, turning a violation back into a silent pass."""


_REAL_CONNECT = socket.socket.connect
_REAL_CONNECT_EX = socket.socket.connect_ex
_REAL_GETADDRINFO = socket.getaddrinfo

# Mutable so the `allow_network` fixture can flip it; a dict keeps that
# readable from the guard closures without a `global` in three places.
_GUARD = {"enabled": True}
# Violations are ALSO recorded, not only raised: if a test swallows the
# NetworkGuardError, the autouse tripwire below still fails it at
# teardown and names the offending test.
_NETWORK_VIOLATIONS: list = []


def _violation(detail):
    _NETWORK_VIOLATIONS.append(detail)
    raise NetworkGuardError(
        "Tests #4 socket guard: this suite is OFFLINE BY DESIGN, and a "
        f"test just attempted a REAL outbound network call: {detail}.\n"
        "Fake the call instead of making it:\n"
        "  * HF downloads: monkeypatch.setattr(huggingface_hub, "
        "'snapshot_download', fake)  (idiom: tests/api/test_api_paths.py)\n"
        "  * HTTP streams: the shared fakes in tests/fakes.py "
        "(FakeStreamResponse / OSErrorStream / EvilStream)\n"
        "  * anything else: monkeypatch the client boundary the app "
        "actually calls (requests.get, the source classes, httpx).\n"
        "If a test genuinely needs the real socket layer, request the "
        "`allow_network` fixture from tests/conftest.py — explicit per "
        "test, never global.")


def _host_for_guard(host):
    """Normalize an address host to str; bytes (idna form) decoded."""
    if isinstance(host, bytes):
        try:
            host = host.decode()
        except UnicodeDecodeError:
            return None
    return host if isinstance(host, str) else None


def _host_is_loopback(host):
    if host is None:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _host_is_bind_only(host):
    """The wildcard hosts are fine for a NAME LOOKUP that feeds a bind,
    but a CONNECT to 0.0.0.0 is a loopback back door on Linux — not
    allowed through the connect guard."""
    return host in (None, "", "0.0.0.0", "::")


def _connect_address_allowed(sock, address):
    try:
        family = sock.family
    except OSError:
        family = socket.AF_INET   # exotic/closed socket: assume the
                                  # tuple shape and vet it below
    if family == getattr(socket, "AF_UNIX", None) or not isinstance(
            address, tuple):
        # AF_UNIX (incl. socketpair machinery): not outbound internet
        return True
    host = _host_for_guard(address[0]) if address else None
    return _host_is_loopback(host)


def _guarded_connect(self, address, *args):
    if _GUARD["enabled"] and not _connect_address_allowed(self, address):
        _violation(f"connect() -> {address!r}")
    return _REAL_CONNECT(self, address, *args)


def _guarded_connect_ex(self, address, *args):
    if _GUARD["enabled"] and not _connect_address_allowed(self, address):
        _violation(f"connect_ex() -> {address!r}")
    return _REAL_CONNECT_EX(self, address, *args)


def _guarded_getaddrinfo(host, port, *args, **kwargs):
    host = _host_for_guard(host)
    if (_GUARD["enabled"] and not _host_is_bind_only(host)
            and not _host_is_loopback(host)):
        _violation(f"getaddrinfo({host!r}, {port!r}) — DNS is a network "
                   "call and the step before the connect")
    return _REAL_GETADDRINFO(host, port, *args, **kwargs)


def _install_socket_guard():
    """Install once (idempotent marker). Installed at conftest import —
    before collection, so even import-time reach-outs are caught."""
    if getattr(socket.socket.connect, "_hf_ui_tests4_guard", False):
        return
    _guarded_connect._hf_ui_tests4_guard = True
    _guarded_connect_ex._hf_ui_tests4_guard = True
    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex
    socket.getaddrinfo = _guarded_getaddrinfo


_install_socket_guard()
# ---------------------------------------------------------------------------
# End Tests #4 socket guard.
# ---------------------------------------------------------------------------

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
        runner = server.runner
        # Bind the REAL running_keys before the test body: some tests
        # monkeypatch the runner instance's running_keys/submit (e.g.
        # test_concurrent_add fakes a same-key-in-flight runner) and
        # monkeypatch restores only AFTER this fixture finalizes — the
        # bound original keeps the drain honest.
        real_keys = runner.running_keys
        yield c
    # Test-hygiene drain (CI flake fix, round-14): lifespan shutdown
    # deliberately ABANDONS in-flight jobs (the daemon-thread design for
    # fast `docker stop`) — fine for the server, not for the suite. A
    # leaked `job_download` still holds the PREVIOUS test's StateStore
    # instance on the session-shared root path, so it can keep writing
    # state.json (or crash with ENOENT on os.replace) while the NEXT
    # test's autouse _clean_state wipes those roots — last-writer-wins
    # silently reverts the fresh test's records, and the leaked crash
    # traceback lands in the innocent next test's log. Jobs in tests are
    # faked and settle in ms; wait (bounded) so every test ends with its
    # jobs done, roots wiped only after.
    deadline = time.time() + 10.0
    while real_keys() and time.time() < deadline:
        time.sleep(0.05)
    leftover = real_keys()
    if leftover:
        raise RuntimeError(
            "test left job(s) running past lifespan shutdown: "
            f"{leftover} — wait for the job's own observable (terminal "
            "status / hot flag) before the test body ends")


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


def _inside(root: str, path: str) -> bool:
    """True when `path` resolves (realpath) to `root` itself or to
    something under it. os.path.commonpath raises ValueError for two
    paths that cannot share a root (mixed absolute/relative, different
    drives on Windows) — that case IS an escape."""
    try:
        return os.path.commonpath([root, os.path.realpath(path)]) == root
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _hermetic_paths():
    """Themed review Tests #1 (critical) + Tests #2: refuse to run ANY
    test unless every state/cache path the suite touches lives inside
    this suite's own temp root.

    WHY a guard ON TOP of the _setup_env() pins: the pins are only as
    good as this file. Re-exporting STATE_FILE, re-introducing one of
    the pops, or letting a pin drift from config.py's derivation
    silently re-points config.STATE_FILE at a real library — and
    `_clean_state` below then os.remove()s it with a fully green suite.
    This app has no database: state.json IS the library record. The
    guard turns that data loss back into ~850 red tests, which is the
    entire point.

    Checked at SETUP, and `_clean_state` REQUESTS this fixture so the
    ordering is explicit rather than luck: a breach has to fail before
    anything is deleted, not after. Empty-string exports are covered
    too — config._env returns "" (not the default) for them, and
    StateStore.__save would then write into the CWD via
    `dirname(path) or "."`; realpath("") is the CWD, so it fails here.

    Cheap and single-source: nothing is re-derived here. Each value is
    read from hf_ui.config (the app's only path authority) plus state's
    ACTIVE store object; the only arithmetic is realpath + commonpath.
    """
    from hf_ui import state as state_mod

    # state.store() builds the singleton from config.STATE_FILE when no
    # store exists yet, so the not-yet-built case is exactly the
    # config.STATE_FILE entry below — no second source of truth.
    active = state_mod._store
    checked = {
        "config.STATE_FILE": config.STATE_FILE,
        "config.AUDIT_FILE": config.AUDIT_FILE,
        "config.MODEL_ROOT": config.MODEL_ROOT,
        "config.HOT_MODEL_ROOT": config.HOT_MODEL_ROOT,
        "config.HF_HOME_COLD": config.HF_HOME_COLD,
        "config.HF_HOME_HOT": config.HF_HOME_HOT,
        "state.store().path": (active.path if active is not None
                               else config.STATE_FILE),
    }
    escaped = [f"{name} -> {value}"
               for name, value in checked.items()
               if not _inside(_TMP_REAL, value)]
    if escaped:
        pytest.fail(
            "test suite is NOT hermetic: " + "; ".join(escaped)
            + f" escaped the suite temp root {_TMP_REAL}; a test run could "
              "read or destroy a real file. _setup_env() in this file "
              "pins STATE_FILE / AUDIT_FILE / HF_HOME_COLD / HF_HOME_HOT "
              "and pops HF_HOME (themed review Tests #1 + Tests #2).",
            pytrace=False)
    yield


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch, _hermetic_paths):
    """Start each test with an empty state file AND empty model roots.

    P2-2: previously the session-wide model roots persisted across
    tests, so a model directory created by one test could be visible to
    the next (discover(), size walks, cleanup assertions). Wiping both
    roots per test enforces the independence every test should have.

    Round-13 (Ponytail D1 + Test M2): the test-only StateStore.load()
    method is gone — the fixture installs a FRESH StateStore bound to
    the (just-deleted) state file via monkeypatch, which restores the
    original singleton at teardown.

    Tests #1 (themed review): requests `_hermetic_paths`, so the wipe
    below can never run first against an unpinned state file. The
    wiping itself is unchanged."""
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
    one test (e.g. an aged-down TTL entry) would leak into the next.

    TTL-cache consolidation cleanup: this fixture used to wrap the wipe
    in the sizes.discover_cache_lock alias, which existed ONLY for that
    wrapper. The alias is gone; the wipe now goes through the cache's
    public clear(), which takes the cache's own RLock internally
    (hf_ui/ttlcache.py) — the same full reset, equally atomic."""
    from hf_ui import sizes

    sizes.discover_cache.clear()


@pytest.fixture(autouse=True)
def _clean_size_fail_cache():
    """Themed review (Tests P5): sizes._size_fail_warned is module-global;
    a parked id from one test would suppress the one-time warning in
    the next."""
    from hf_ui import sizes

    sizes._size_fail_warned.clear()


@pytest.fixture(autouse=True)
def _network_guard_tripwire(request):
    """Tests #4: backstop for the socket guard above. A violation is a
    RAISED NetworkGuardError, but the app (and `try/except` in tests)
    catches broad exceptions around network calls — a swallowed
    violation must not ride out of the test green. Every blocked call
    was also RECORDED in _NETWORK_VIOLATIONS, so teardown fails the
    test that made it and names it."""
    _NETWORK_VIOLATIONS.clear()
    yield
    if _NETWORK_VIOLATIONS and _GUARD["enabled"]:
        pytest.fail(
            "Tests #4 socket guard: " + request.node.name
            + " attempted real network egress "
            + str(len(_NETWORK_VIOLATIONS))
            + " time(s) and SWALLOWED the guard error: "
            + "; ".join(_NETWORK_VIOLATIONS[:5])
            + ". This suite is offline by design — fake the call (see "
              "the guard comment in tests/conftest.py) or request the "
              "allow_network fixture if the socket layer itself is the "
              "subject under test.",
            pytrace=False)
    _NETWORK_VIOLATIONS.clear()


@pytest.fixture()
def allow_network():
    """Tests #4 escape hatch — explicit per test, never global.

    Lifts the socket guard for the duration of ONE test. Nothing in
    this repo's suite uses it (tests/unit/test_no_network.py pins
    that); it exists so a FUTURE socket-layer test can opt in without
    weakening the guard for anyone else. Importing/reaching the network
    in a test that does not request this fixture still fails loudly."""
    _GUARD["enabled"] = False
    _NETWORK_VIOLATIONS.clear()
    yield
    _GUARD["enabled"] = True
    _NETWORK_VIOLATIONS.clear()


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
