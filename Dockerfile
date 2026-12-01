# Pinned distro series (bookworm) instead of floating `python:3.12-slim`,
# which tracks the newest Debian release. Still floats the 3.12.x patch
# level; a digest pin (python:3.12-slim-bookworm@sha256:...) is the
# further step for full reproducibility.
FROM python:3.12-slim-bookworm

# The server writes to /models and /hot_models (bind mounts) and /app.
# Run as an unprivileged user; match the host user's uid/gid at build time
# if your bind-mount dirs are owned by a non-1000 user:
#   docker build --build-arg HFUI_UID=<uid> --build-arg HFUI_GID=<gid> ...
ARG HFUI_UID=1000
ARG HFUI_GID=1000
RUN set -eux; \
    groupadd -g ${HFUI_GID} hfui; \
    useradd -u ${HFUI_UID} -g hfui -m -s /usr/sbin/nologin hfui

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /app/requirements.txt

COPY hf_ui/ /app/hf_ui/
WORKDIR /app

RUN chown -R ${HFUI_UID}:${HFUI_GID} /app

# Entrypoint script: run the server on 0.0.0.0:${HF_UI_PORT:-8080}.
RUN printf '#!/bin/sh\nset -e\nexec uvicorn hf_ui.server:app --host 0.0.0.0 --port "${HF_UI_PORT:-8080}"\n' > /usr/local/bin/hf-ui-server && chmod +x /usr/local/bin/hf-ui-server

USER hfui

EXPOSE 8080

# /api/health is deliberately exempt from Basic auth (Arch Minor 8), so
# this probe works without credentials. Without it, a credential-less
# probe would read a healthy-but-authenticated app as down.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('HF_UI_PORT', '8080') + '/api/health', timeout=4).status == 200 else 1)"

ENTRYPOINT ["/usr/local/bin/hf-ui-server"]
