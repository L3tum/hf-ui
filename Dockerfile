FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e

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
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY hf_ui/ /app/hf_ui/
WORKDIR /app

RUN chown -R ${HFUI_UID}:${HFUI_GID} /app

# Entrypoint script: run the server on 0.0.0.0:${HF_UI_PORT:-8080}.
RUN printf '#!/bin/sh\nset -e\nexec uvicorn hf_ui.server:app --host 0.0.0.0 --port "${HF_UI_PORT:-8080}"\n' > /usr/local/bin/hf-ui-server && chmod +x /usr/local/bin/hf-ui-server

USER hfui

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/hf-ui-server"]
