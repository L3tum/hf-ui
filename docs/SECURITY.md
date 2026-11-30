# Security notes

Threat model: a **LAN-only tool on a home server**. The following risks are
accepted by design; everything else was hardened.

## Accepted by design

- **Unauthenticated API + host port 8080 + no TLS (M-4).** With
  `HF_UI_USERNAME` / `HF_UI_PASSWORD` unset the app runs **open by
  default** — documented policy. Set both before exposing 8080 beyond the
  LAN. Basic-auth comparison is constant-time and the middleware covers
  every route except `/api/health` (auth-exempt on purpose: it exposes
  nothing sensitive, so credential-less probes — Dockerfile
  `HEALTHCHECK`, orchestrators — read a healthy app as up).
- **No rate limiting / unbounded job queue (L-5).** In open mode a hostile
  client can queue downloads until the disk fills. LAN-only use
  mitigates this; do not publish 8080 without auth.
- **Remote-controlled `downloadUrl` (L-1 + M-1, hardened).** Civitai
  file URLs come from the upstream API response. The downloader refuses
  non-HTTPS initial URLs AND verifies every redirect hop — including the
  final URL — stays on `https://` before reading a single byte, logging
  each hop. It does **not** enforce a CDN host allowlist (civitai.red's
  CDN hosts vary), so a compromised or spoofed API response can still
  point the download at any HTTPS host — but never at plain-HTTP or other
  scheme destinations (review Security M-1).
- **Single-process assumption (Arch m13).** `state.json` is written
  atomically (temp file + `os.replace`) but has no file lock. Run exactly
  one server instance per `STATE_FILE`.

## Hardened (previously vulnerable / broken)

- **Path traversal in `local_dir` / `model_dir` (C1/H1).** Strict
  realpath containment checks; the managed roots themselves are never
  accepted as a model path, so a delete can never `rmtree($MODEL_ROOT)`.
- **Stuck jobs (CRIT-2).** On startup, records left in a mutating status
  by a crash/restart are reconciled to `error`, and stale `.part` files
  (plus their `.part.meta` resume sidecars) are removed.
- **`CIVITAI_API_KEY` leakage (HP-1).** Errors are scrubbed
  (`_scrub`) before hitting state.json / responses, and the download
  path breaks the exception chain so the original URL (which embeds
  `token=...`) never reaches tracebacks or docker logs. Every
  redirect-hop URL the downloader logs passes the same redaction
  (review Security H-1). `HF_TOKEN` receives the same treatment, and the
  secret-replace loop is now single-owned in `hf_ui/util.py`
  (`scrub_secrets`).
- **Starlette HTTP request smuggling / auth bypass (HP-2).**
  `starlette <1.0.1` rebuilds `request.url` from an unvalidated `Host`
  header (CVE-2026-48710, CVSS 6.5, CISA KEV). We pin
  `starlette==1.10.0` explicitly so a future `fastapi` bump cannot
  silently downgrade the security posture.
- **Interactive API docs (L-NEW-1).** `/docs`, `/redoc` and
  `/openapi.json` are disabled: in open mode Swagger would be a
  click-playground for the destructive endpoints.
- **Clickjacking on the static UI (L-NEW-7).** `/` sends
  `X-Frame-Options: DENY` + a CSP whitelisting only `self` (plus inline
  script/style, which the UI uses).
- **Reserved `local_dir` sub-paths (L-NEW-2).** A client-supplied
  `local_dir` inside hf-ui's own infrastructure dirs (`$MODEL_ROOT/civitai`,
  the state dir, the cold HF cache — and the hot-side equivalents
  `$HOT_MODEL_ROOT/civitai` / `$HF_HOME_HOT`, review High #4) is rejected
  with 400 — otherwise a hostile repo's file names would be a write
  primitive there.
- **Civitai download integrity (L-NEW-4).** When the API reports a
  SHA256 for a file, the downloaded bytes are hashed after the atomic
  rename and a mismatch fails the download (defense-in-depth).
- **`HF_TOKEN` leakage (L-NEW-5).** The HF token gets the same `_scrub`
  treatment as `CIVITAI_API_KEY` (it can leak into HF Hub error
  messages/URLs the same way).
- **Request body size limit (L-NEW-6).** FastAPI has no built-in body
  limit; in open mode a client could pin an anyio worker by uploading a
  multi-GB body. Bodies over 1 MB are rejected with 413 before
  processing (all legitimate bodies are tiny JSON). The cap is enforced
  on the `Content-Length` header; a chunked request without one bypasses
  it (accepted at the documented LAN trust level — see the middleware
  docstring).

## Notes

- Civitai's own API key is only ever sent to `civitai.com` /
  `civitai.red` API endpoints (Authorization header) and, for gated
  downloads, appears in the `token=` query of the file URL — which is
  exactly why the redaction above matters.
- The UI is served from `hf_ui/static/`; no third-party JS, no CDN.
