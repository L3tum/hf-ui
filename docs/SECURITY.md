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
- **Remote-controlled `downloadUrl` (L-1 + M-1 + M-2, hardened).**
  Civitai file URLs come from the upstream API response. The initial
  `downloadUrl` host is now allowlisted (Security M-2 — see Hardened),
  and the downloader refuses non-HTTPS initial URLs AND verifies every
  redirect hop — including the final URL — stays on `https://` before
  reading a single byte, logging each hop. The redirect HOPS do **not**
  enforce a CDN host allowlist (civitai.red's CDN hosts vary), so a
  response served from an allowlisted Civitai host could still redirect
  the download to any HTTPS host — but never at plain-HTTP or
  other-scheme destinations (review Security M-1).
- **Single-process assumption (Arch m13).** `state.json` is written
  atomically (temp file + `os.replace`) but has no file lock. Run exactly
  one server instance per `STATE_FILE`.
- **Repo-controlled file names materialized by `snapshot_download`
  (R8-SecF4).** `snapshot_download(local_dir=…)` writes the file paths
  served by the HF API as-is; `huggingface_hub` does not re-sanitize
  each path, so a hostile relative name (`sub/../../x`) would resolve
  outside `local_dir` if the platform ever allowed it — the last line
  of defense is HuggingFace rejecting `..` in file paths at upload
  time (an external trust boundary). Blast radius is confined to
  `$MODEL_ROOT` because `local_dir` is containment-checked into the
  managed root AND away from hf-ui's reserved infrastructure dirs
  (L-NEW-2 / R8-ArchM2), so such a name can no longer reach the state
  dir.
- **No automatic retry of failed or interrupted jobs (Arch L-7).** The
  app never re-runs a job on its own: a failed or interrupted download
  settles to `status='error'` — startup reconciliation settles
  interrupted jobs to `error` rather than re-running them (Stuck jobs /
  CRIT-2, under Hardened) — and the operator retries manually (DELETE /
  update / re-add).
- **Auth without TLS ships Basic credentials in cleartext (round-13
  Security doc line).** With `HF_UI_USERNAME` / `HF_UI_PASSWORD` set
  but no TLS in front of port 8080, the `Authorization: Basic
  base64(user:pass)` header travels unencrypted on the wire — setting
  credentials does NOT make WAN exposure meaningfully safe (any
  on-path observer recovers the password from the base64). The
  LAN-only threat model accepts this; beyond the LAN, terminate TLS
  at a reverse proxy before enabling auth as the only defense.
- **Synchronous `unhot` rmtree on the request path (round-13, Perf F-3
  — documented for consistency with the synchronous `check_one` remote
  call above).** `POST /api/models/{id}/unhot` deletes the hot copy
  inline instead of in a background job: the per-record busy-guard
  means parallel unhots of several records would otherwise pin
  multiple job workers, and a hot-copy delete is bounded by one
  directory's worth of `unlink` syscalls on a LAN-adjacent filesystem.
  A multi-TB hot copy on a slow network mount can hold the request
  thread for a while; the operator model is "unhot one model at a
  time".

## Hardened (previously vulnerable / broken)

- **Path traversal in `local_dir` / `model_dir` (C1/H1).** Strict
  realpath containment checks; the managed roots themselves are never
  accepted as a model path, so a delete can never `rmtree($MODEL_ROOT)`.
- **Stuck jobs (CRIT-2).** On startup, records left in a mutating status
  by a crash/restart are reconciled to `error`, and stale `.part` files
  (plus their `.part.meta` resume sidecars) are removed.
- **`CIVITAI_API_KEY` leakage (HP-1 + Security L-1).** Errors are
  scrubbed (`scrub_error()`) before hitting state.json / responses, and
  the download path breaks the exception chain so the original URL
  (which embeds `token=...`) never reaches tracebacks or docker logs.
  Every redirect-hop URL the downloader logs passes the same redaction
  (review Security H-1). Job-failure TRACEBACKS are now scrubbed with
  the same `scrub_error()` pass before they are written to the log
  (Security L-1 — previously only the persisted state.json fields were
  scrubbed, so the raw traceback could carry a requests URL with
  `token=...` into docker logs). `HF_TOKEN` receives the same treatment, and the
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
  primitive there — and re-checked at job time (`start_download` /
  `start_delete` reject reserved paths even for a poisoned state.json,
  R8-ArchM2).
- **Civitai download integrity (L-NEW-4).** When the API reports a
  SHA256 for a file, a running SHA-256 is maintained while streaming to
  the `.part` file (the resume path hashes the existing prefix first)
  and is verified BEFORE the atomic `os.replace` (R6-B3): a mismatch
  deletes the `.part` + `.part.meta` sidecar and fails the download
  WITHOUT touching `dest`, so a pre-existing known-good copy survives —
  strictly safer than the pre-R6-B3 verify-after-rename order, which
  left corrupt bytes at the final path (defense-in-depth).
- **`HF_TOKEN` leakage (L-NEW-5).** The HF token gets the same
  `scrub_error()` treatment as `CIVITAI_API_KEY` (it can leak into HF
  Hub error messages/URLs the same way).
- **Request body size limit (L-NEW-6 + Security M-1).** FastAPI has no
  built-in body limit; in open mode a client could pin an anyio worker
  by uploading a multi-GB body. Bodies over 1 MB are rejected with 413
  before processing (all legitimate bodies are tiny JSON). The cap is
  enforced on the `Content-Length` header, and chunked
  (`Transfer-Encoding`) bodies — which carry no `Content-Length` and
  used to BYPASS the cap, letting Starlette accumulate the ENTIRE body
  in memory before JSON parsing (unbounded growth -> OOM -> all
  in-flight downloads abandoned) — are now rejected with 411 at the
  middleware before any byte is read (Security M-1). The pre-fix
  "chunked requests bypass the cap" accepted risk is closed.
- **Civitai `downloadUrl` host allowlist (Security M-2).** The
  API-provided Civitai file URL is remote-controlled (a compromised or
  malicious API response could point it at any host, and the Civitai
  key is appended to it as `?token=...`). The downloader now
  host-allowlists it to `civitai.com` / `*.civitai.com` /
  `civitai.red` / `*.civitai.red`; anything off-list falls back to the
  first-party `{base}/api/download/models/{id}` endpoint, and the API
  key is appended only to allowlisted/default URLs. `_stream_to`'s
  HTTPS-only check stays as defense-in-depth.
  **Security L-3 (round-12 review):** enforcement direction, stated
  explicitly so a refactor does not assume stronger pre-validation —
  the host+port allowlist is checked on the URL *BEFORE* any request is
  made (the first request therefore targets an allowlisted host on
  port 443 only), while REDIRECT HOPS after the first request are
  scheme-checked (`https://` only, every hop + final URL) but NOT
  host-allowlisted (civitai.red's CDN hosts vary — accepted risk, see
  Known limitations). The guarantee is "the first request goes to an
  allowlisted Civitai host; bytes arrive over HTTPS" — not "every
  byte is served from an allowlisted host". (IDN / homograph / suffix
  tricks were checked against the allowlist in the round-12 review
  and do not pass: the match is exact-hostname or
  `*.base`-suffixed, case-folded, against the registry hosts.)
- **Middleware order (Security L-2).** Registration order is
  load-bearing: last-registered is outermost and runs first, so the
  auth middleware (registered after the body cap) runs BEFORE it — an
  unauthenticated oversized request gets 401, not 413.
- **Synchronous update-check cap (Security M-3, extended R6-P4).**
  `check_one` performs a synchronous ~30 s remote call on the request
  path; N parallel calls used to pin all ~40 anyio worker threads.
  In-flight checks are bounded by a semaphore
  (`_MAX_CONCURRENT_CHECKS = 4`, same width as the check-all nested
  pool); past the cap the route refuses with 429 instead of blocking.
  **Security M-1 (round-12 review):** the remote call itself is
  BOUNDED — `HuggingFaceSource.check_for_updates` passes `timeout=30`
  to `repo_info()` (huggingface_hub's default is NO timeout). Without
  that bound a wedged huggingface.co would hold the call in-flight
  forever, and the semaphore counts it in-flight the whole time: a few
  parallel hung checks would exhaust `_MAX_CONCURRENT_CHECKS`
  permanently (every later check-one 429s, forever). The ~30 s bound
  is what makes the "synchronous ~30 s remote call" accepted-risk model
  true. The same bound applies to the download job's `repo_info()`
  lookup (a hung call there pins one of the two job workers forever).
  The same non-blocking cap now also bounds the REMOTE portions of the
  add and import routes (R6-P4): the Civitai `resolve()` call on
  `POST /api/models` (up to 30 s `_search`/`fetch_model`) and the
  Civitai metadata fetch on `POST /api/discovered/import` are bounded
  by `_MAX_CONCURRENT_REMOTE_LOOKUPS = 4` (`_REMOTE_SEM`), refusing
  with 429 past the cap — otherwise an open-mode hostile LAN client
  opening >40 concurrent Civitai adds/imports could starve polling
  and every other route. The HF paths make no remote calls and stay
  unbounded.
- **Non-loopback bind refusal in open mode (Security H-1).** A direct
  run (`python -m hf_ui --host ...`) refuses a non-loopback bind
  (anything other than `127.0.0.1` / `localhost` / `::1`) with exit
  code 2 when `HF_UI_USERNAME` / `HF_UI_PASSWORD` are unset — open
  mode on a LAN interface would serve unauthenticated model downloads
  on the network — unless `HF_UI_ALLOW_OPEN_BIND=1` is set explicitly.
  The Docker entrypoint is unaffected: the container binds `0.0.0.0`
  internally, and host-side port mapping is the exposure control (see
  README).

- **Cross-origin mutation (CSRF) in open mode (R8-SecF1).** Body-less
  POSTs to the mutating routes (`/hot`, `/unhot`, `/update`,
  `check-one`, `check-all`) are CORS-"simple": a malicious web page
  can fire them from the victim's own browser WITHOUT any preflight
  (empirically demonstrated in the round-8 security re-review) — in
  open mode that is a cross-origin hot-copy-delete / disk-fill vector.
  A middleware now refuses any `POST`/`DELETE` under `/api/` whose
  `Origin` header does not match the request's own host:port
  (same-origin bundled-UI requests match by construction; curl and
  other API clients send no `Origin` at all and are unaffected). JSON
  body POSTs (add/import) and `DELETE` additionally require a
  preflight the server never answers (no `Access-Control-Allow-*`
  headers), so the guard is the decisive layer only for the body-less
  routes — but it covers them all. Auth mode was already immune
  (cross-origin JS cannot attach `Authorization: Basic`). Behind a
  TLS-terminating or port-translating reverse proxy the guard compares
  the `Origin` header's host:port against the request's `Host` header —
  the proxy rewrites one side, so every UI mutation fails with 403
  (round-10 review: Bugs #3 / Security I-1). The guard fails closed
  (refuses, does not allow), so there is no hole; the documented direct
  / host-port-mapped deployments are unaffected.

## Notes

- Civitai's own API key is only ever sent to `civitai.com` /
  `civitai.red` API endpoints (Authorization header) and, for gated
  downloads, appears in the `token=` query of the file URL — which is
  exactly why the redaction above matters.
- The UI is served from `hf_ui/static/`; no third-party JS, no CDN.
- **Auth-mode UI credential flow (R8-SecF3).** The client-side Basic
  header built after the first API 401 is held in page memory only
  (no persistent JS storage — no `localStorage`/`sessionStorage`) and a
  page reload re-prompts; `prompt()` is same-origin only, so this flow
  adds no cross-origin surface.
- **Frontend test coverage (Tests M-1, accepted residual risk).** The
  UI's client-side `api()` fetch wrapper orchestration (the Basic-auth
  prompt/retry flow — prompt budget, cancelled-prompt give-up,
  retry-once) and the `refresh()` poll loop are not exercised by
  automated tests: `tests/frontend/helpers.test.mjs` pins the pure
  decision helpers, but the integration around them is unverified.
  R11 (round-11, Bugs M-1): the poll-payload acceptance decision
  (`pollAccepts()` — accept ONLY an HTTP 200 whose body carries a
  `models` array; the path where a 401 error envelope used to
  dead-end the UI on stale data) is now extracted into that block and
  pinned. Accepted at LAN scale.
- **Civitai update checks (Bugs HIGH-1 / HIGH-2).** The check fetches
  the model and picks the LATEST version (newest `createdAt`); a new
  RELEASE is now detectable (previously only in-place mutation of the
  same recorded version id could fire the badge), and records imported
  without version metadata settle on their first successful update
  check.
