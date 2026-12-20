"""Run hf-ui directly: `python -m hf_ui [--host HOST] [--port PORT]`.

Security H-1 posture: refuses to serve unauthenticated (open mode) on a
non-loopback bind unless HF_UI_ALLOW_OPEN_BIND=1 — open mode + a LAN
interface means no-auth model downloads on the network. The Docker
entrypoint is unaffected: it binds 0.0.0.0 INSIDE the container where
host-side port mapping is the exposure control.

R6-Sec-M1 (updated for the OIDC wave): "auth configured" means EITHER
HTTP Basic auth (BOTH HF_UI_USERNAME and HF_UI_PASSWORD set —
server.py's auth gate engages Basic auth only when both are set, so a
half-configured env is still open mode) OR OIDC login
(config.oidc_configured() — all three HF_UI_OIDC_* vars set, the
same "all must be set" convention). The refusal applies only when
NEITHER mechanism is configured.
R6-Lint-2: HF_UI_PORT follows the same footgun handling as
HF_UI_CHECK_INTERVAL (stats.py F7): set-but-empty -> default 8080,
malformed -> stderr warning + 8080, no crash."""
import argparse
import os
import sys

import uvicorn

from . import config
from .util import env_int

_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def bind_refusal_reason(host: str, auth_configured: bool,
                        allow_open: bool) -> str | None:
    """Security H-1: None when startup is allowed, otherwise a loud
    one-line reason. `auth_configured` is True when EITHER mechanism
    is fully configured (Basic: both user+password vars; OIDC: all
    three HF_UI_OIDC_* vars). Allowed when the bind is loopback
    (exactly "127.0.0.1", "localhost", "::1"), auth is configured, or
    the open bind is explicitly accepted."""
    if host in _LOOPBACK_HOSTS or auth_configured or allow_open:
        return None
    return (f"refusing to bind {host}: hf-ui has no "
            "authentication configured (neither HTTP Basic auth "
            "HF_UI_USERNAME/HF_UI_PASSWORD nor OIDC login "
            "HF_UI_OIDC_ISSUER/HF_UI_OIDC_CLIENT_ID/HF_UI_OIDC_CLIENT_SECRET "
            "is set) and the bind is not loopback — this would serve "
            "unauthenticated model downloads on the network")


def _port_default() -> int:
    """R6-Lint-2: a set-but-empty `HF_UI_PORT` (classic compose
    footgun: `HF_UI_PORT:` in an env block) used to crash the CLI
    before argparse even ran (`int('')` -> ValueError); malformed
    values warn to stderr and fall back to the default instead
    (mirrors stats.py F7 for HF_UI_CHECK_INTERVAL).
    Ponytail S1: the read-parse core is util.env_int (shared with
    update_checks._check_interval_seconds)."""
    value, raw = env_int("HF_UI_PORT", 8080)
    if raw is not None:
        print(f"HF_UI_PORT={raw!r} is not an integer; "
              "using the default (8080)", file=sys.stderr)
        return 8080
    return value


def main() -> None:
    """`python -m hf_ui` entry point: parse --host/--port, refuse a
    non-loopback bind while no auth is configured (prints the reason +
    remediation and exits 2 — the refusal rule lives in
    bind_refusal_reason), then block serving hf_ui.server:app on the
    accepted bind via uvicorn."""
    parser = argparse.ArgumentParser(
        description="Run the hf-ui server (python -m hf_ui)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=_port_default(),
                        help="port (default HF_UI_PORT env or 8080)")
    args = parser.parse_args()

    # Maintainability M10 (themed review): the "is auth configured?"
    # question now comes from config.auth_configured() — the single
    # read semantic (config-module constants captured at import time,
    # the same values the server gate and the auth middleware see);
    # the CLI no longer reads the Basic vars from the process env.
    # R6-Sec-M1: Basic auth needs BOTH vars set (the auth gate engages
    # Basic only when both are set, so a half-configured env — e.g.
    # USERNAME only — is open mode and must not pass the non-loopback
    # bind refusal). OIDC login lifts the refusal equally: all three
    # HF_UI_OIDC_* vars set (config.oidc_configured() reads the
    # module constants captured at import, matching the real process
    # env the server sees).
    auth_configured = config.auth_configured()
    allow_open = os.environ.get("HF_UI_ALLOW_OPEN_BIND") == "1"
    reason = bind_refusal_reason(args.host, auth_configured, allow_open)
    if reason is not None:
        print(reason, file=sys.stderr)
        print("remediation: set HF_UI_USERNAME/HF_UI_PASSWORD (HTTP "
              "Basic auth) or HF_UI_OIDC_ISSUER/HF_UI_OIDC_CLIENT_ID/"
              "HF_UI_OIDC_CLIENT_SECRET (OIDC login), use "
              "--host 127.0.0.1, or set HF_UI_ALLOW_OPEN_BIND=1 "
              "explicitly", file=sys.stderr)
        sys.exit(2)
    # Ponytail D1 (themed review, round 4): the roots-conflict startup
    # warning used to be printed HERE too — deleted because the server
    # module owns that print through its single startup function
    # (hf_ui/server.py _startup_warnings, run at app lifespan startup —
    # Arch #8, themed review: moved off module import). main() calls
    # uvicorn.run("hf_ui.server:app"), which imports the module and
    # serves its lifespan, so the CLI path already emits the warning
    # once (pre-round-4 every CLI startup printed the warning twice).
    uvicorn.run("hf_ui.server:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
