"""Run hf-ui directly: `python -m hf_ui [--host HOST] [--port PORT]`.

Security H-1 posture: refuses to serve unauthenticated (open mode) on a
non-loopback bind unless HF_UI_ALLOW_OPEN_BIND=1 — open mode + a LAN
interface means no-auth model downloads on the network. The Docker
entrypoint is unaffected: it binds 0.0.0.0 INSIDE the container where
host-side port mapping is the exposure control.

R6-Sec-M1: "auth configured" means BOTH HF_UI_USERNAME and
HF_UI_PASSWORD are set — server.py's _auth_middleware engages Basic
auth only when both are set, so a half-configured env (one var only)
is still open mode and does NOT lift the open-bind refusal.
R6-Lint-2: HF_UI_PORT follows the same footgun handling as
HF_UI_CHECK_INTERVAL (stats.py F7): set-but-empty -> default 8080,
malformed -> stderr warning + 8080, no crash."""
import argparse
import os
import sys

import uvicorn

from .util import env_int

_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def bind_refusal_reason(host: str, auth_configured: bool,
                        allow_open: bool) -> str | None:
    """Security H-1: None when startup is allowed, otherwise a loud
    one-line reason. Allowed when the bind is loopback (exactly
    "127.0.0.1", "localhost", "::1"), auth is configured, or the open
    bind is explicitly accepted."""
    if host in _LOOPBACK_HOSTS or auth_configured or allow_open:
        return None
    return (f"Security H-1: refusing to bind {host}: hf-ui has no "
            "authentication configured (open mode) and the bind is not "
            "loopback — this would serve unauthenticated model downloads "
            "on the network")


def _port_default() -> int:
    """R6-Lint-2: a set-but-empty `HF_UI_PORT` (classic compose
    footgun: `HF_UI_PORT:` in an env block) used to crash the CLI
    before argparse even ran (`int('')` -> ValueError); malformed
    values warn to stderr and fall back to the default instead
    (mirrors stats.py F7 for HF_UI_CHECK_INTERVAL).
    Ponytail S1: the read-parse core is util.env_int (shared with
    stats._check_interval_seconds)."""
    value, raw = env_int("HF_UI_PORT", 8080)
    if raw is not None:
        print(f"R6-Lint-2: HF_UI_PORT={raw!r} is not an integer; "
              "using the default (8080)", file=sys.stderr)
        return 8080
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the hf-ui server (python -m hf_ui)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=_port_default(),
                        help="port (default HF_UI_PORT env or 8080)")
    args = parser.parse_args()

    # Security H-1: env read at call time so tests / wrappers can set
    # it after process start.
    # R6-Sec-M1: BOTH vars must be set — _auth_middleware engages
    # Basic auth only when both are set, so a half-configured env
    # (e.g. USERNAME only) is open mode and must not pass the
    # non-loopback bind refusal.
    auth_configured = bool(os.environ.get("HF_UI_USERNAME")
                           and os.environ.get("HF_UI_PASSWORD"))
    allow_open = os.environ.get("HF_UI_ALLOW_OPEN_BIND") == "1"
    reason = bind_refusal_reason(args.host, auth_configured, allow_open)
    if reason is not None:
        print(reason, file=sys.stderr)
        print("remediation: set HF_UI_USERNAME/HF_UI_PASSWORD, use "
              "--host 127.0.0.1, or set HF_UI_ALLOW_OPEN_BIND=1 "
              "explicitly", file=sys.stderr)
        sys.exit(2)
    uvicorn.run("hf_ui.server:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
