"""Tests #4 (themed review): the OFFLINE socket guard is real and bites.

The project claims "offline by design"; tests/conftest.py now ENFORCES
it (blocked socket.socket.connect/connect_ex + socket.getaddrinfo, a
record-on-violation list, and an autouse tripwire that fails even a
test that swallows the guard error). This file is the proof-of-teeth
pin, so a future refactor of conftest cannot quietly gut the guard:

  1. the guard is installed on the socket class/module at all;
  2. a PUBLIC-IP connect (the literal 1.1.1.1 case from the finding)
     and a hostname DNS lookup both raise NetworkGuardError BEFORE any
     packet/DNS query leaves — through `requests` too, not just raw
     sockets (the failure message names Tests #4 and the faking
     recipe, and the violation is recorded for the tripwire);
  3. what must STAY open stays open: loopback TCP (bind+connect),
     AF_UNIX, localhost getaddrinfo, and the in-process TestClient;
  4. the `allow_network` escape hatch actually lifts the guard and is
     per-test (nobody else requests it — pinned by source scan).

Every test here clears conftest._NETWORK_VIOLATIONS after provoking a
block, because these tests DELIBERATELY trip the guard; the tripwire
fixture would otherwise (correctly) fail them."""
import glob
import os
import socket

import pytest
import requests

from tests import conftest


def _clear():
    conftest._NETWORK_VIOLATIONS.clear()


def test_guard_is_installed_on_the_socket_layer():
    assert getattr(conftest._guarded_connect, "_hf_ui_tests4_guard",
                   False), "conftest must mark its guard"
    assert socket.socket.connect is conftest._guarded_connect, \
        "socket.socket.connect must BE the Tests #4 guard"
    assert socket.socket.connect_ex is conftest._guarded_connect_ex
    assert socket.getaddrinfo is conftest._guarded_getaddrinfo


def test_public_ip_tcp_connect_raises_the_named_guard_error():
    """The finding's literal probe: connect to 1.1.1.1 must fail LOUDLY
    (guard error naming the finding + the faking recipe), not hang."""
    with pytest.raises(conftest.NetworkGuardError) as excinfo:
        socket.create_connection(("1.1.1.1", 80), timeout=2)
    msg = str(excinfo.value)
    assert "Tests #4" in msg, "the failure must name the finding"
    assert "OFFLINE BY DESIGN" in msg
    assert "Fake the call" in msg, "must tell the dev how to fake it"
    assert "allow_network" in msg, "must point at the escape hatch"
    assert conftest._NETWORK_VIOLATIONS, \
        "the violation must ALSO be recorded (swallow-proof tripwire)"
    _clear()


def test_requests_through_the_real_stack_is_blocked():
    """requests.get('http://1.1.1.1') — the exact throwaway check from
    the finding — kept PERMANENT: numeric IP blocks at connect, a
    hostname blocks earlier at getaddrinfo. Neither sends a packet."""
    with pytest.raises(conftest.NetworkGuardError):
        requests.get("http://1.1.1.1/", timeout=2)
    assert any("1.1.1.1" in v for v in conftest._NETWORK_VIOLATIONS)
    _clear()

    with pytest.raises(conftest.NetworkGuardError):
        requests.get("http://example.com/", timeout=2)
    assert any("getaddrinfo" in v for v in conftest._NETWORK_VIOLATIONS), \
        "a hostname must die at the DNS guard, not the resolver"
    _clear()


def test_getaddrinfo_blocks_external_but_allows_harness_needs():
    with pytest.raises(conftest.NetworkGuardError):
        socket.getaddrinfo("huggingface.co", 443)
    _clear()
    # what the harness itself may need: loopback + wildcard/None lookups
    assert socket.getaddrinfo("127.0.0.1", 80)
    assert socket.getaddrinfo("localhost", 8080)
    assert socket.getaddrinfo(None, 0)          # bind-wildcard form
    assert not conftest._NETWORK_VIOLATIONS


def test_loopback_tcp_is_allowed(client):
    """127.0.0.0/8 stays open (harness-need clause of the guard) AND the
    in-process TestClient still answers — the ASGI transport must stay
    socket-free, so the guard never sees it."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    peer = socket.create_connection(("127.0.0.1", port), timeout=2)
    accepted, _addr = listener.accept()
    assert peer not in (None, accepted)
    peer.close()
    accepted.close()
    listener.close()

    assert client.get("/api/health").status_code == 200
    assert not conftest._NETWORK_VIOLATIONS


def test_af_unix_is_allowed(tmp_path):
    """AF_UNIX (how socketpair/portal machinery reaches a local peer)
    is not outbound internet — the guard must let it through."""
    path = os.path.join(str(tmp_path), "guard.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen(1)
    peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    peer.connect(path)
    accepted, _addr = listener.accept()
    assert accepted is not None
    peer.close()
    accepted.close()
    listener.close()
    assert not conftest._NETWORK_VIOLATIONS


def test_allow_network_fixture_lifts_the_guard_for_one_test(allow_network):
    """The escape hatch must be REAL (guard off -> the kernel answers)
    while still never sending traffic out: we connect to a just-closed
    LOOPBACK port, so the honest outcome is the kernel's own
    ConnectionRefusedError — proof the guard stepped aside without
    reaching the internet. And _GUARD is restored at teardown — pinned
    by the next test in file order."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=2)
    assert not conftest._NETWORK_VIOLATIONS, \
        "guard-off traffic must not be recorded as a violation"


def test_guard_is_back_on_after_the_escape_hatch():
    """Ordering pin for the test above: allow_network is per-test."""
    assert conftest._GUARD["enabled"] is True
    with pytest.raises(conftest.NetworkGuardError):
        socket.create_connection(("1.1.1.1", 80), timeout=2)
    _clear()


def test_no_test_in_the_suite_uses_the_escape_hatch():
    """`allow_network` is explicit-per-test BY CONTRACT; if some future
    test requests it, the pin fails and forces a conversation about
    whether that test should be faking instead. (The escape hatch's
    own user in this file is exempted by name — it is testing the
    hatch, not reaching the network.)"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    users = []
    for path in glob.glob(os.path.join(root, "**", "*.py"),
                          recursive=True):
        base = os.path.basename(path)
        if base in ("conftest.py", "test_no_network.py", "_helpers.py"):
            continue
        with open(path, encoding="utf-8") as fh:
            if "allow_network" in fh.read():
                users.append(os.path.relpath(path, root))
    assert users == [], \
        f"tests requesting allow_network (network egress!): {users}"
