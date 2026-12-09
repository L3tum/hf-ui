#!/bin/sh
# hf-ui container entrypoint: run the API server on 0.0.0.0:${HF_UI_PORT:-8080}.
#
# Runtime-configurable user (UI request): the image's default USER is the
# build-time `hfui` user, but `docker run --user <uid>:<gid>` overrides it
# with an ARBITRARY uid that has no passwd entry and (usually) no writable
# HOME. Nothing in hf-ui requires a named user — every cache/state path is
# pinned via env (MODEL_ROOT / HOT_MODEL_ROOT / HF_HOME_*) — but two
# process-level defaults still consult the environment:
#
#   - HOME: huggingface_hub's DEFAULT cache dir is ~/.cache/huggingface.
#     hf-ui never relies on it (cache_dir is pinned per call), but leave a
#     sane writable HOME anyway so anything else that expands ~ behaves.
#   - Python bytecode cache: a uid that cannot write into /app would
#     silently skip .pyc writes (works, but recompiles on every start).
#     Point PYTHONPYCACHEPREFIX at /tmp so the cache keeps working for
#     any runtime uid.
set -e

if [ -z "${HOME:-}" ] || [ ! -w "${HOME}" ]; then
    HOME=/tmp
    export HOME
fi
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/hf-ui-pyc}"
mkdir -p "${PYTHONPYCACHEPREFIX}" 2>/dev/null || true

exec uvicorn hf_ui.server:app --host 0.0.0.0 --port "${HF_UI_PORT:-8080}"
