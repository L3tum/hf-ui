"""All paths and settings, from env vars with container defaults.

Arch Minor 4: no HF_HOME env mutation here anymore — the cache location
is pinned per call via cache_dir= (see HuggingFaceSource.start_download
for the cold root, make_hot for the hot root), so import order no
longer matters.
"""
import os


def _env(name: str, default: str) -> str:
    """Read one setting from the process env exactly once, at import:
    the value verbatim (no trimming or validation — the callers below
    capture it into a module constant, so a container that changes its
    env later does not change a running process)."""
    return os.environ.get(name, default)


MODEL_ROOT = _env("MODEL_ROOT", "/models")
# High-2: MODEL_ROOT and HOT_MODEL_ROOT should NOT be equal or nested
# (either direction). The local_dir make-hot artifact is the local_dir's
# path relative to $MODEL_ROOT re-rooted under $HOT_MODEL_ROOT, so a
# nested pair makes the derivation ambiguous (a local_dir under the
# hot root derives no artifact even though it is also under the model
# root), and EQUAL roots make the record's own dir its own "hot copy"
# (the artifact derivation returns nothing there, so unhot/delete
# skip the removal and the delete semantics degenerate).
# roots_conflict() states the conflict;
# hf_ui.__main__ prints a startup WARNING (NOT fatal — serving a
# local_dir record directly from $HOT_MODEL_ROOT is an approved design;
# the warning documents the consequence).
HOT_MODEL_ROOT = _env("HOT_MODEL_ROOT", "/hot_models")

# Cold HF home: HF_HOME_COLD wins; otherwise honor an existing HF_HOME
# (the old compose file sets HF_HOME=/models/huggingface/.cache); otherwise
# the default under MODEL_ROOT.
HF_HOME_COLD = _env(
    "HF_HOME_COLD",
    _env("HF_HOME", os.path.join(MODEL_ROOT, "huggingface", ".cache")),
)
HF_HOME_HOT = _env("HF_HOME_HOT", os.path.join(HOT_MODEL_ROOT, "huggingface", ".cache"))

HF_TOKEN = _env("HF_TOKEN", "")
CIVITAI_API_KEY = _env("CIVITAI_API_KEY", "")

# Optional HTTP Basic auth for the whole app. When both are unset the app
# runs unauthenticated (LAN tool) and logs a warning at startup.
HF_UI_USERNAME = _env("HF_UI_USERNAME", "")
HF_UI_PASSWORD = _env("HF_UI_PASSWORD", "")

# Optional OIDC (OpenID Connect) login — the OAuth 2.0 authorization-code
# flow against any standard IdP (a Keycloak realm URL, Authentik,
# Authelia, ...). Every authenticated user is treated as admin (no
# role/claim checks). "All three must be set" mirrors the Basic-auth
# convention above: a half-configured env (e.g. issuer without
# client_secret) is OFF, not a broken-on mode — see oidc_configured().
HF_UI_OIDC_ISSUER = _env("HF_UI_OIDC_ISSUER", "")
HF_UI_OIDC_CLIENT_ID = _env("HF_UI_OIDC_CLIENT_ID", "")
HF_UI_OIDC_CLIENT_SECRET = _env("HF_UI_OIDC_CLIENT_SECRET", "")
# Optional override of the callback URL. Empty = derived at REQUEST TIME
# from the request's public origin + "/api/auth/callback" (the public
# origin honors X-Forwarded-Proto/-Host when present, the same idiom as
# the CSRF origin guard in server.py — a TLS-terminating proxy reports
# the public endpoint via those headers).
HF_UI_OIDC_REDIRECT_URI = _env("HF_UI_OIDC_REDIRECT_URI", "")


def oidc_configured() -> bool:
    """True only when ALL THREE of issuer/client_id/client_secret are
    set — the "all must be set" convention mirroring Basic auth
    (HF_UI_USERNAME + HF_UI_PASSWORD both set). Read at CALL TIME (the
    module constants) so tests can monkeypatch them and config changes
    take effect without re-import — same reason the auth middleware
    recomputes per request."""
    return bool(HF_UI_OIDC_ISSUER and HF_UI_OIDC_CLIENT_ID
                and HF_UI_OIDC_CLIENT_SECRET)


def auth_configured() -> bool:
    """Whether EITHER auth mechanism is fully configured — the single
    read point for "is auth on?" (themed review, Maintainability M10:
    the condition used to be duplicated across __main__ / server /
    oidc with two different read semantics).

    Read semantics: config-module constants (env captured at import
    time) — the same values the server gate and the auth middleware
    see. All-or-nothing per mechanism: Basic needs BOTH HF_UI_USERNAME
    and HF_UI_PASSWORD set; OIDC needs ALL THREE HF_UI_OIDC_* vars
    (oidc_configured()). A half-configured state of either kind counts
    as NOT configured. In production the import-time constants equal
    the process env; tests monkeypatch the constants (not the process
    env) to change the answer — the same pattern the OIDC pins in
    tests/unit/test_round5_pins.py already use."""
    return bool(HF_UI_USERNAME and HF_UI_PASSWORD) or oidc_configured()


STATE_FILE = _env("STATE_FILE", os.path.join(MODEL_ROOT, ".hf-ui", "state.json"))

# Persistent task/audit log (hf_ui.audit): append-only JSONL next to
# state.json — every user command + state transition gets one line
# (who / what / which record / before-after values / result).
AUDIT_FILE = _env("AUDIT_FILE", os.path.join(os.path.dirname(STATE_FILE),
                                             "audit.jsonl"))


def _env_int(name: str, default: int) -> int:
    """Int-valued env var captured at import time; a malformed value
    falls back to `default` (an audit-log knob must never crash the
    app at import).

    Deliberate duplicate of util.env_int's read-parse core — do NOT
    "obviously" deduplicate it into an import of util here: util
    imports config (util.scrub_error reads the managed-root
    constants), so config importing util would create an import cycle.
    The semantics also DIVERGE on purpose: this one falls back
    SILENTLY at import time (logging is not set up yet), while
    util.env_int returns (value, raw) so each caller warns on its OWN
    channel (stderr in __main__, log.warning in update_checks)."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# Cap for the audit log's CURRENT generation (bytes); beyond it
# audit.py rotates audit.jsonl -> audit.jsonl.1 (one generation kept
# on disk for manual inspection). A value <= 0 DISABLES rotation
# entirely (themed review, finding 4: the rotation condition is
# `AUDIT_MAX_BYTES > 0 and getsize > AUDIT_MAX_BYTES` — pre-fix a 0 or
# negative cap rotated on EVERY write, because any non-empty file
# exceeds 0, so the audit never persisted past one line).
AUDIT_MAX_BYTES = _env_int("HF_UI_AUDIT_MAX_BYTES", 5 * 1024 * 1024)

CIVITAI_DIR_COLD = os.path.join(MODEL_ROOT, "civitai")
CIVITAI_DIR_HOT = os.path.join(HOT_MODEL_ROOT, "civitai")

# Arch Medium-3 (round-13 review) + themed review (Arch M1): one shared
# WIDTH constant, THREE independent limiters — check_one's semaphore
# (_CHECK_SEM in server.py), the add/import remote-lookup semaphore
# (REMOTE_LOOKUP_SEM in sources/base.py, also acquired by
# discovery.import_one), and the check-all nested pool
# (workflows.job_check_all) are each built at this width (worst case
# ~3x width concurrent remote calls; each limiter enforces its own cap
# independently). Deliberately NOT an env var: the width is a
# documented accepted-risk decision
# (docs/SECURITY.md "Synchronous update-check cap"), not a knob.
MAX_CONCURRENT_REMOTE_CALLS = 4

# Arch Minor 4: the cache location is pinned per call via cache_dir=
# (HuggingFaceSource.start_download -> cold root, make_hot -> hot root);
# there is deliberately no process-wide HF_HOME env mutation here.


def reserved_model_paths() -> list[str]:
    """hf-ui's own infrastructure sub-paths under the managed roots.

    L-NEW-2: a model's `local_dir` must never resolve into these — a
    malicious repo's file names could otherwise scatter files into the
    state dir / civitai root (latent write primitive). The hot-side
    equivalents are reserved too, because snapshot_download would
    scatter repo-controlled names into $HOT_MODEL_ROOT/civitai and
    $HF_HOME_HOT, and make_hot's copytree(dirs_exist_ok=True) would
    merge them (review High #4).

    R8-ArchM2: moved from server.py (public) so the JOB layer can
    re-check the same paths (start_download / start_delete) — the
    route-time check alone is bypassed by a hand-edited state.json."""
    return [CIVITAI_DIR_COLD,             # $MODEL_ROOT/civitai
            os.path.dirname(STATE_FILE),  # $MODEL_ROOT/.hf-ui
            HF_HOME_COLD,                 # cold HF cache
            CIVITAI_DIR_HOT,             # $HOT_MODEL_ROOT/civitai
            HF_HOME_HOT]                 # hot HF cache


def is_reserved_model_path(path: str) -> bool:
    """L-NEW-2 / R8-ArchM2: True when `path` (resolved) equals one of
    reserved_model_paths() or is nested inside it (prefix-with-os.sep,
    so e.g. $MODEL_ROOT/civitaix is NOT a match)."""
    rp = os.path.realpath(path)
    for root in reserved_model_paths():
        rbase = os.path.realpath(root)
        if rp == rbase or rp.startswith(rbase + os.sep):
            return True
    return False


def roots_conflict() -> str | None:
    """High-2: None when MODEL_ROOT and HOT_MODEL_ROOT
    (realpath-resolved, read at CALL TIME so tests can monkeypatch the
    module constants) are distinct and non-nested; otherwise a one-line
    human reason — the roots are equal, or which one contains the
    other.

    Consumed by the module-level startup warning in hf_ui.server
    (Ponytail D1, themed review round 4: the single emission owner —
    both entry points emit it exactly once; the pre-round-4 duplicate
    print in hf_ui.__main__.main() was deleted) (see the comment at
    HOT_MODEL_ROOT above for what degenerates when the roots
    conflict)."""
    model_root = os.path.realpath(MODEL_ROOT)
    hot_root = os.path.realpath(HOT_MODEL_ROOT)
    if model_root == hot_root:
        return ("MODEL_ROOT and HOT_MODEL_ROOT are the same directory "
                f"({model_root})")
    if model_root.startswith(hot_root + os.sep):
        return (f"MODEL_ROOT ({model_root}) is nested under "
                f"HOT_MODEL_ROOT ({hot_root})")
    if hot_root.startswith(model_root + os.sep):
        return (f"HOT_MODEL_ROOT ({hot_root}) is nested under "
                f"MODEL_ROOT ({model_root})")
    return None
