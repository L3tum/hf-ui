# Pinned distro series (bookworm) instead of floating `python:3.15-slim`,
# which tracks the newest Debian release. R12-SecL5 (round-12 review,
# Security L-5, queued pass): digest-pinned for full reproducibility —
# the tag `python:3.15-slim-bookworm` still floats the 3.15.x patch
# level upstream, but THIS build always uses exactly the image below.
# To intentionally adopt a newer 3.15.x patch release, re-fetch the
# current multi-arch index digest and paste it here:
#   TOKEN=$(curl -s "https://auth.docker.io/token?service=registry.docker.io&scope=repository:library/python:pull" | jq -r .token)
#   curl -sI "https://registry-1.docker.io/v2/library/python/manifests/3.15-slim-bookworm" \
#     -H "Authorization: Bearer $TOKEN" \
#     -H "Accept: application/vnd.oci.image.index.v1+json" \
#     | grep -i docker-content-digest
# (2026-12: bumped 3.12.13 -> 3.15.3 line; digest re-fetched with the
# command above. 3.15 = the latest stable major, python.org.)
FROM python:3.15-slim-bookworm@sha256:d774b04182cb28e408cc2857045ca7de23fcd4e813e901ea7c7038c0f43c8017

# The server writes to /models and /hot_models (bind mounts) and /app.
# Run as an unprivileged user. TWO ways to control which uid/gid:
#
#   1. BUILD TIME (the default): bake a matching user into the image —
#      docker build --build-arg HFUI_UID=<uid> --build-arg HFUI_GID=<gid> ...
#      This is what runs when you start the container WITHOUT --user.
#
#   2. RUNTIME (UI request): docker run --user 10000:10000 overrides the
#      image's USER with any uid/gid of your choice — no rebuild needed.
#      /app is installed world-readable/executable and the entrypoint
#      sorts out HOME + the bytecode cache for arbitrary uids, so this
#      works out of the box. Your bind-mounted MODEL_ROOT / HOT_MODEL_ROOT
#      dirs must be writable by THAT uid (chown 10000:10000 or group-assign).
ARG HFUI_UID=1000
ARG HFUI_GID=1000
RUN set -eux; \
    groupadd -g ${HFUI_GID} hfui; \
    useradd -u ${HFUI_UID} -g hfui -m -s /usr/sbin/nologin hfui

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /app/requirements.txt

COPY hf_ui/ /app/hf_ui/
COPY entrypoint.sh /usr/local/bin/hf-ui-server
WORKDIR /app

# Runtime-configurable user support (docker run --user <uid>:<gid>):
# every file world-readable, dirs world-traversable, so an ARBITRARY
# runtime uid can run the app from /app without a rebuild. The app
# itself writes nowhere under /app (state lives on the bind mounts;
# bytecode goes to PYTHONPYCACHEPREFIX=/tmp via the entrypoint).
# Comments stay OUTSIDE the RUN continuation — mid-continuation comment
# lines are parser-fragile.
RUN set -eux; \
    chown -R ${HFUI_UID}:${HFUI_GID} /app; \
    chmod -R a+rX /app; \
    chmod 755 /usr/local/bin/hf-ui-server

USER hfui

EXPOSE 8080

# /api/health is deliberately exempt from Basic auth (Arch Minor 8), so
# this probe works without credentials. Without it, a credential-less
# probe would read a healthy-but-authenticated app as down.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('HF_UI_PORT', '8080') + '/api/health', timeout=4).status == 200 else 1)"

ENTRYPOINT ["/usr/local/bin/hf-ui-server"]
