# Security notes

Threat model: a **LAN-only tool on a home server**. The following risks are
accepted by design; everything else was hardened.

## Accepted by design

- **Unauthenticated API + host port 8080 + no TLS (M-4).** With
  `HF_UI_USERNAME` / `HF_UI_PASSWORD` unset the app runs **open by
  default** — documented policy. Set both before exposing 8080 beyond the
  LAN. Basic-auth comparison is constant-time and the middleware covers
  every route, including the static UI.
- **No rate limiting / unbounded job queue (L-5).** In open mode a hostile
  client can queue downloads until the disk fills. LAN-only use
  mitigates this; do not publish 8080 without auth.
- **Remote-controlled `downloadUrl` (L-1, partially hardened).** Civitai
  file URLs come from the upstream API response. The downloader refuses
  non-HTTPS URLs and logs every redirect hop, but does **not** enforce a
  CDN host allowlist (civitai.red's CDN hosts vary). A compromised or
  spoofed API response can therefore point the download at any HTTPS
  host.
- **Single-process assumption (Arch m13).** `state.json` is written
  atomically (temp file + `os.replace`) but has no file lock. Run exactly
  one server instance per `STATE_FILE`.

## Hardened (previously vulnerable / broken)

- **Path traversal in `local_dir` / `model_dir` (C1/H1).** Strict
  realpath containment checks; the managed roots themselves are never
  accepted as a model path, so a delete can never `rmtree($MODEL_ROOT)`.
- **Stuck jobs (CRIT-2).** On startup, records left in a mutating status
  by a crash/restart are reconciled to `error`, and stale `.part` files
  are removed.
- **`CIVITAI_API_KEY` leakage (HP-1).** Errors are scrubbed
  (`_scrub`) before hitting state.json / responses, and the download
  path breaks the exception chain so the original URL (which embeds
  `token=...`) never reaches tracebacks or docker logs.
- **Starlette HTTP request smuggling (HP-2).** `starlette <0.47.2` is
  vulnerable (GHSA-69ws-p67w-cgmm + two older advisories). We pin
  `starlette==1.10.0` explicitly so a future `fastapi` bump cannot
  silently downgrade the security posture.

## Notes

- Civitai's own API key is only ever sent to `civitai.com` /
  `civitai.red` API endpoints (Authorization header) and, for gated
  downloads, appears in the `token=` query of the file URL — which is
  exactly why the redaction above matters.
- The UI is served from `hf_ui/static/`; no third-party JS, no CDN.
