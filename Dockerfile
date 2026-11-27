FROM python:3.12-slim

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

# Keep huggingface-cli available so the existing
# `docker compose run hf-downloader download ...` workflow keeps working.
RUN printf '#!/bin/sh\nset -e\nexec uvicorn hf_ui.server:app --host 0.0.0.0 --port "${HF_UI_PORT:-8080}"\n' > /usr/local/bin/hf-ui-server && chmod +x /usr/local/bin/hf-ui-server

USER hfui

EXPOSE 8080
ENTRYPOINT ["huggingface-cli"]
CMD ["--help"]
