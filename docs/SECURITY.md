# Security notes

Threat model: a **LAN-only tool on a home server**. The following risks are
accepted by design; everything else was hardened.

## Accepted by design

- **Unauthenticated API + host port 8080 + no TLS (M-4).** With
  neither `HF_UI_USERNAME` / `HF_UI_PASSWORD` set **nor** the OIDC
  triple (`HF_UI_OIDC_ISSUER` + `HF_UI_OIDC_CLIENT_ID` +
  `HF_UI_OIDC_CLIENT_SECRET`) configured, the app runs **open by
  default** — documented policy. Configure Basic auth or OIDC before
  exposing 8080 beyond the LAN. In Basic mode the auth comparison is
  constant-time and the middleware covers every route except
  `/api/health` (auth-exempt on purpose: it exposes nothing
  sensitive, so credential-less probes — Dockerfile `HEALTHCHECK`,
  orchestrators — read a healthy app as up). In OIDC mode the
  `/api/auth/*` routes are exempt by design (the mode probe / the
  pre-authentication login flow / the deliberate no-auth logout —
  see “OIDC login” below).
- **No rate limiting / unbounded job queue (L-5).** In open mode a hostile
  client can queue downloads until the disk fills. LAN-only use
  mitigates this; do not publish 8080 without auth.
- **Unauthenticated `import-all` in open mode (Sec L1).** In open mode
  an unauthenticated caller can `POST /api/discovered/import-all`,
  which queues one tracked job that walks EVERY untracked on-disk
  model and does a best-effort remote Civitai metadata fetch for each
  Civitai item (sequential; the shared remote-lookup semaphore still
  bounds concurrency at 4), and
  the caller can keep re-queueing work against the remote endpoints
  after each run. Same LAN-only accepted risk as the unbounded job
  queue above; do not publish 8080 without auth.
- **Remote-controlled `downloadUrl` (L-1 + M-1 + M-2, hardened).**
  Civitai file URLs come from the upstream API response. The initial
  `downloadUrl` host is now allowlisted (Security M-2 — see Hardened),
  and the downloader refuses non-HTTPS initial URLs AND verifies every
  redirect hop — including the final URL — stays on `https://` before
  reading a single byte, logging each hop. The redirect HOPS do **not**
  enforce a CDN host allowlist (civitai.red's CDN hosts vary), so a
  response served from an allowlisted Civitai host could still redirect
  the download to any HTTPS host — but never at plain-HTTP or
  other-scheme destinations (review Security M-1). The Civitai API key
  RIDES ALONG on those hops — it is appended to the initial URL as
  `?token=...` before redirects are followed (`sources/civitai.py`:
  `start_download` -> `_stream_to`), so any HTTPS redirect target
  receives the full URL including the token query — the
  scheme-checked-not-host-allowlisted hop policy is what confines this
  to HTTPS hosts (Security L-2, themed review).
- **Single-process assumption (Arch m13).** `state.json` is written
  atomically (temp file + `os.replace`) but has no file lock. Run exactly
  one server instance per `STATE_FILE`.
- **Repo-controlled file names materialized by `snapshot_download`
  (R8-SecF4).** `snapshot_download(local_dir=…)` writes the file paths
  served by the HF API as-is; `huggingface_hub` does not re-sanitize
  each path, so a hostile relative name (`sub/../../x`) would resolve
  outside `local_dir` if the platform ever allowed it. The defense
  layers, in order: (1) the request-time entry policy
  `local_dir.check_local_dir` anchors a bare relative `local_dir` under
  `$MODEL_ROOT` and applies strict realpath containment + the
  reserved-dir exclusion (L-NEW-2) before anything is persisted;
  (2) every job-time site re-validates the persisted value with the
  shared policy function `local_dir.check_persisted_local_dir` BEFORE
  touching the filesystem — `start_download`, `_seed_hot_local_dir`
  (make-hot's hot-side materialization — it refuses to derive a hot
  artifact from a value outside the managed roots, and for a local_dir
  that is itself under `$HOT_MODEL_ROOT` the dir serves from itself,
  no copy), `start_delete`,
  and `unhot`'s artifact removal (the shared
  `_remove_hot_local_dir_artifact` helper; a policy refusal there logs
  a warning and SKIPS the removal — never a `rmtree` outside the
  managed roots) — the helper's self-delete case (derived artifact
  realpath == local_dir realpath, `MODEL_ROOT == HOT_MODEL_ROOT`) is
  unreachable by construction: the artifact derivation returns
  nothing whenever `local_dir` is already under `$HOT_MODEL_ROOT`;
  (3) `huggingface_hub`'s own
  `_validate_relative_filename` rejects `..` segments and absolute
  names before any filesystem access — in the pinned 1.31.0 it is
  called on BOTH the cache-mode download path and the local_dir
  materialization path (`file_download.py` ->
  `get_local_download_paths` -> `_local_folder.py:248`, Security
  LOW-1) — but it validates the repo-served FILENAME only, never the
  destination dir, so layer (1)/(2) containment is still what confines
  the materialized dir;
  (4) HuggingFace rejecting `..` in file paths at upload time (an
  external trust boundary). The derived make-hot ARTIFACT destination
  (`$HOT_MODEL_ROOT/<local_dir's path relative to $MODEL_ROOT>`) is
  validated separately at every mutation entry point —
  `local_dir.check_hot_artifact_destination` (job_make_hot,
  job_download's R6-B1 hot-resync sub-step, job_delete, the
  synchronous unhot route, and the set-local-dir clear-while-hot
  branch — A1, round 6 — 409 on refusal) plus a config-only backstop
  at the seed-copy site and the removal helper's rmtree site (the
  helper relocated from sources/huggingface.py to local_dir.py in
  round 6, A1-cause): it refuses to merge into / rmtree an artifact
  that is / contains a reserved hf-ui infrastructure path or is
  ANOTHER record's claimed `local_dir` (C1, themed review). Blast
  radius is confined to the two managed
  roots (`$MODEL_ROOT` / `$HOT_MODEL_ROOT` — a `local_dir` record whose
  dir is already under the hot root serves from it) and away from
  hf-ui's reserved infrastructure dirs (L-NEW-2 / R8-ArchM2), so such
  a name can no longer reach the state dir. Inverse case
  (Bugs-replay L1): a repo that legitimately contains a file named
  like hf's own download-metadata path
  (`.cache/huggingface/download/<x>.metadata`) has that file removed
  from the make-hot artifact by the seed step's metadata strip; if the
  file is part of the commit's tree listing, the offline sha-pinned
  verify then counts it as missing and fails EXPLICITLY (the job
  settles `status=error`, naming nothing) — recoverable online, where
  the verify pass re-downloads the file and the pass succeeds.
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
  call above).** `POST /api/models/{id}/unhot` deletes the hot-side
  artifacts inline instead of in a background job: for cache-mode records
  that is the hot-cache repo dir (`$HF_HOME_HOT/hub/models--org--repo`);
  for `local_dir` records it is that dir PLUS the model's real file tree
  under `$HOT_MODEL_ROOT` (the hot copy IS the plain model dir —
  potentially TB-scale; one `unlink` per file, minutes on network file
  systems). The per-record busy-guard means parallel unhots of several
  records would otherwise pin multiple job workers. A multi-TB hot copy
  on a slow network mount can hold the request thread for a while; the
  operator model is "unhot one model at a time". The cold side and the
  record's own `local_dir` are never touched by unhot (lossless
  semantics — delete is what removes the record's own dir).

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
  by `REMOTE_LOOKUP_SEM` (defined in `sources/base.py` at width `config.MAX_CONCURRENT_REMOTE_CALLS = 4` and acquired directly by both the routes and `discovery.import_one`), refusing
  with 429 past the cap — otherwise an open-mode hostile LAN client
  opening >40 concurrent Civitai adds/imports could starve polling
  and every other route. The HF paths make no remote calls and stay
  unbounded. **Three independent limiters (themed review, Arch M1):**
  those are THREE INDEPENDENT limiters of the same width 4
  (`REMOTE_LOOKUP_SEM` for the add/import remote portions, `_CHECK_SEM`
  for check-one, and the check-all nested pool — `job_check_all`'s
  4-worker thread pool in `workflows.py`), not one shared budget of 4:
  the worst case is ~12 concurrent outbound calls (4+4+4), and each
  limiter enforces its own cap (and its own 429 posture on the
  request-path routes) independently.
- **Non-loopback bind refusal in open mode (Security H-1).** A direct
  run (`python -m hf_ui --host ...`) refuses a non-loopback bind
  (anything other than `127.0.0.1` / `localhost` / `::1`) with exit
  code 2 when NEITHER mechanism is configured (no Basic vars AND no
  OIDC vars) — open mode on a LAN interface would serve
  unauthenticated model downloads on the network — unless
  `HF_UI_ALLOW_OPEN_BIND=1` is set explicitly. The Docker entrypoint
  is unaffected: the container binds `0.0.0.0` internally, and
  host-side port mapping is the exposure control (see README).
  **Accepted asymmetry (ratified in writing — themed project-wide
  review, decision D1):** the refusal above is CLI-path-only by
  design. `entrypoint.sh` — the Docker deployment path — binds
  `0.0.0.0` inside the container with **no** refusal: inside a
  container `0.0.0.0` is the ordinary bind, and the exposure control
  is host-side port mapping plus network scope (an unpublished port
  is unreachable). This asymmetry is a documented, accepted policy
  decision under the same LAN threat model as every other accepted
  risk in this document — not an oversight. If exposure beyond a
  trusted LAN is ever contemplated, close the unit together:
  TLS-terminating reverse proxy in front, Basic or OIDC auth
  enabled, `HF_UI_OIDC_REDIRECT_URI` set explicitly when the proxy
  presents a different public URL, and Civitai API key rotation as a
  standing habit (the key rides `?token=…` on redirect hops — see
  the Civitai bullets above).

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
  routes — but it covers them all, including `POST /api/auth/logout`.

## Route blocking policy (themed review, Arch M9)

Which routes block the request thread, and how the blocking is bounded —
documented so an operator can reason about worst-case request latency.

- **Remote-lookup-bound synchronous routes.** `POST /api/models`
  (add) blocks on the Civitai `resolve()` call (up to ~30 s
  `_search`/`fetch_model`), `POST /api/discovered/import` blocks on
  the Civitai metadata fetch (`discovery.import_one`), and
  `POST /api/models/{id}/check-updates` (check-one) blocks on the
  ~30 s remote check — all on the request path, each bounded by a
  non-blocking width-4 semaphore (`REMOTE_LOOKUP_SEM` —
  `sources/base.py` — for the add + import
  remote portions; `_CHECK_SEM` for check-one) and refused with 429
  past the cap ("too many concurrent adds in flight; retry shortly" /
  "too many concurrent imports in flight; retry shortly" / "too many
  update checks in flight; retry shortly") instead of blocking.
  The HF paths of add / import make no remote calls and stay unbounded
  (Security M-3 / R6-P4 — see the Synchronous update-check cap bullet
  above).
- **Purely-synchronous LOCAL routes.** `POST /api/models/{id}/unhot`
  deletes the hot copy inline (see "Synchronous `unhot` rmtree on the
  request path" above) and `POST /api/normalize-gguf` runs a purely
  local one-level walk + pattern match under `$MODEL_ROOT/gguf` —
  no remote calls, no per-model busy state.
- **Background-job routes.** Download (enqueued by `POST /api/models`
  after its synchronous resolve), make-hot
  (`POST /api/models/{id}/hot`), delete (`DELETE /api/models/{id}`),
  check-all (`POST /api/models/check-updates`) and import-all
  (`POST /api/discovered/import-all`) are submitted to the JobRunner
  (2 workers) and the route returns immediately (202 +
  `queued`); progress is reported via the record status + the job
  layer, so the request thread never blocks on the work itself.

## OIDC login (session security)

When `HF_UI_OIDC_ISSUER` + `HF_UI_OIDC_CLIENT_ID` +
`HF_UI_OIDC_CLIENT_SECRET` are ALL set (all-or-nothing), the auth gate
switches from HTTP Basic to the OIDC session cookie. The OIDC flow's
design is in `hf_ui/oidc.py`; the app-wide auth gate's design is in
`hf_ui/auth.py` (Arch Major-1, themed project-wide review — the
gate moved out of oidc.py into its own module). Both are
unit-pinned by `tests/unit/test_oidc.py` (the gate-behavior pins
stay in that file because the gate contract is part of the OIDC
deployment story); the wiring-level mode matrix is pinned by
`tests/api/test_oidc_auth.py`.

- **Session cookie.** `hfui_oidc_token` carries the RAW id_token — the
  IdP's signature is the trust anchor, so there is no second session
  secret to manage or rotate, and session lifetime == token lifetime.
  Attributes: `HttpOnly=True` (page JS cannot read it — the
  client-side esc() XSS model above stays effective), `SameSite=Lax`
  (the cookie is not sent on cross-site sub-requests — the standard
  first line against cookie-based CSRF), `Path=/`, `Max-Age` = the
  token's remaining lifetime at set time (the cookie dies with the
  token), and `Secure` set ONLY when the request actually arrives over
  HTTPS (direct, or via a TLS-terminating proxy advertising
  `X-Forwarded-Proto`) — deliberately absent on a plain-HTTP LAN
  deployment, where a `Secure` cookie would never be sent back.
- **Per-request verification.** Every non-exempt request verifies the
  cookie's id_token against the issuer's JWKS (RS256/ES256; signature
  + `exp` + `aud` == client_id + `iss` == issuer, and a PRESENT
  `token_use` claim that is not `"id"` is rejected outright — L-1,
  themed project-wide review: OIDC Core §3.1.3.12 requires token_use
  to be "id" on an ID token, and an IdP access token such as
  Keycloak's `"token_use": "access"` would otherwise pass every other
  check; a missing claim stays accepted). The issuer metadata
  (1 h) and JWKS (15 min) are TTL-cached in-process, so key rotation
  is picked up within the quarter-hour without per-request network
  calls. An invalid/expired/unknown-kid token is a clean 401, never a
  500-class crash, and the user object surfaced by
  `GET /api/auth/status` is built exclusively from a VERIFIED
  id_token (missing claims -> null fields).
- **Malformed IdP-served input (themed review).** Anything the IdP
  *serves* is hostile input here: a non-object metadata/JWKS document,
  a non-object JWK entry, a JWK entry missing `n`/`e` (or EC
  components), and an id_token missing `exp` or carrying a
  non-numeric one all normalize to clean envelope responses at the
  source (401/400-class — the login route's own upstream-fetch-failure
  path is the 502 envelope) — NEVER a 500-class crash. The gate adds a
  backstop that fails CLOSED: any unexpected verification exception
  the normalizers did not catch is treated as unauthenticated (401),
  with a scrubbed log line.
- **Negative caching of failed IdP fetches (themed review).** A failed
  metadata/JWKS fetch is cached for ~15 s, so an IdP outage does not
  re-issue a fresh 10 s fetch on every request (retry amplification);
  repeat calls inside the window get the scrubbed "recent failure
  still cached; retry shortly" message (same envelope shapes).
- **Event-loop offload (themed review).** The gate runs
  `is_authenticated()` via `anyio.to_thread.run_sync` (worker-thread
  pool) on purpose: on a metadata/JWKS cache miss that check makes
  blocking `requests.get(timeout=10)` calls, and on the event loop
  they would freeze the WHOLE app (every in-flight request included)
  for up to ~20-40 s against a slow or unreachable IdP.
- **Authorization-code flow.** `GET /api/auth/login` mints a
  256-bit cryptographically random `state` (`secrets.token_urlsafe`),
  stored single-use for 10 minutes; the callback validates + consumes
  it BEFORE the code exchange (an un-minted or replayed `state` is a
  400 that never reaches the token endpoint — the standard
  CSRF protection of the authorization-code flow). The code exchange
  sends `client_secret` server-side to the IdP only; the secret never
  appears in any response or header, and it is added to the
  secret-scrub pass (HP-1) alongside `CIVITAI_API_KEY` / `HF_TOKEN`.
- **`redirect_uri` derivation (themed review, Security M-1).** When
  `HF_UI_OIDC_REDIRECT_URI` is unset, BOTH `login` and `callback`
  derive `redirect_uri` as `<public origin>/api/auth/callback` from
  the request's `X-Forwarded-Proto` / `X-Forwarded-Host` headers (via
  `util.public_origin`), falling back to the server's own `Host`
  header when the headers are absent. The derivation is therefore
  request-driven: behind a TLS-terminating / port-translating reverse
  proxy the IdP's registered redirect URI must match the PUBLIC URL
  the proxy presents (the XFH/XFP values), and on a direct-LAN
  deployment it matches
  `http://<server-host>:<port>/api/auth/callback` — setting
  `HF_UI_OIDC_REDIRECT_URI` explicitly overrides the derivation (use
  it when the derived value would be ambiguous, e.g. multiple
  hostnames behind one proxy).
- **Bounded `state` store (themed review).** The single-use `state`
  store is capped at 10,000 entries (evict-oldest — an evicted state
  simply hits the existing unknown-state 400 path, so the cap adds no
  new failure mode). The cap bounds UNAUTHENTICATED memory usage:
  `GET /api/auth/login` is auth-exempt, so minting is reachable
  without any credentials and an uncapped store would grow without
  limit under an unauthenticated client.
- **Logout.** `POST /api/auth/logout` deletes the cookie (Max-Age=0)
  and is deliberately unauthenticated: logging out a session that is
  already invalid is harmless, and the worst case of a cross-origin
  forced logout is making the victim log in again (no data access). The
  CSRF origin guard covers the route as defense in depth. Accepted
  trade-off (single-process LAN model): logout does not revoke the
  id_token at the IdP — a stolen cookie stays valid until the token's
  `exp`. Configure the IdP's ID-token lifetime accordingly (that is
  the whole session lifetime; short-lived tokens are the stronger
  posture). hf-ui deliberately holds no other session state.
- **Basic escape hatch.** When the Basic vars are ALSO set, a matching
  `Authorization: Basic` header authenticates requests alongside the
  cookie (curl/API clients keep working). The browser UI never uses
  this path in OIDC mode — a 401 sends it to the IdP flow, not a
  Basic prompt. The comparison is constant-time
  (`hmac.compare_digest`) and any malformed / non-ASCII Authorization
  value yields a clean 401, never a 500 (Security L-3, the
  exception-path branch is pinned by
  `tests/api/test_security.py::test_auth_middleware_exception_path_yields_401_never_500`).
- **Known limitations (accepted).** Any authenticated user is
  treated as **admin** — hf-ui performs no role/claim checking on the
  id_token, so anyone the IdP lets through has full control; restrict
  the IdP realm/application accordingly. The OIDC `nonce` parameter is
  **not** verified (there is no client-side expectation to bind) —
  the authorization-flow CSRF protection is the single-use 10-minute
  `state` plus the `aud` == client_id / `iss` == issuer checks on the
  exchanged id_token, which is the standard mitigation when the
  relying party has no persistent per-user session state to bind a
  nonce to.
- **Dependency note.** `pyjwt==2.15.1` is explicitly pinned
  (`requirements.txt` carries the rationale): PyJWT < 2.12.0 accepted
  a JWS carrying a `crit` header parameter it does not understand
  (CVE-2026-32597, CVSS 7.5). JWKS key conversion is delegated to
  PyJWT's own `from_jwk` (dispatched on `kty`, RSA/EC), and everything
  it raises is wrapped into the same clean-failure contract — side
  benefit: an EC JWK missing `crv` is now rejected instead of being
  implicitly interpreted as P-256 (the accepted RS256/ES256 set is
  unchanged).
- **`GET /` entry redirect.** In OIDC mode an unauthenticated browser
  hitting `/` gets a 302 to `/api/auth/login` ISSUED BY THE AUTH GATE
  ITSELF — `auth.auth_middleware` (hf_ui/auth.py, Arch Major-1) issues
  the redirect directly; the
  page route no longer re-verifies (themed review: the gate already
  ran the verification for this request, so passing the path through
  would have paid for the SAME JWT verification twice on this hot
  route); every other unauthenticated API path gets 401 +
  `WWW-Authenticate: Bearer realm="hf-ui"`.
- **Multi-value `X-Forwarded-Proto` (themed review).** A
  comma-separated `X-Forwarded-Proto` (multi-proxy chains) takes the
  RIGHTMOST entry — the proxy closest to us — the same idiom as the
  `X-Forwarded-Host` split; without it a double-proxied request would
  use the whole `"https, http"` string as the scheme, deriving a
  garbage public origin (and with it the redirect URI and the cookie
  `Secure` decision).
- **Single-process assumption.** The `state` store and the
  metadata/JWKS caches are in-process (module-level dict + lock, the
  same treatment as every other hf-ui cache — no file locks), so the
  documented one-instance-per-`STATE_FILE` assumption applies to them
  as well. Auth mode was already immune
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
  pinned. **Accepted in writing (ratified — themed project-wide
  review, decision D2):** the larger residual is the same shape:
  `render()` and the ~20 interaction handlers in the single-file UI
  have no execution coverage at all, and there are zero DOM tests
  (~45% of the frontend JS never runs). This is accepted as a
  deliberate trade-off consistent with the zero-JS-dependency,
  no-build-step design (the file is served verbatim from
  `hf_ui/static/`), at the LAN threat model scale documented here.
  XSS containment rests on the `esc()` discipline, which is verified
  and test-pinned (`tests/frontend/helpers.test.mjs`); the CSP's
  `script-src 'unsafe-inline'` makes CSP defense-in-depth only, not
  an XSS blocker. Recorded alternative (not adopted): extract
  `callOp`'s status→action decision into a marked pure block
  testable with the existing `node --test` harness — revisit if the
  frontend grows beyond this single file. Accepted at LAN scale.
- **Civitai update checks (Bugs HIGH-1 / HIGH-2).** The check fetches
  the model and picks the LATEST version (newest `createdAt`); a new
  RELEASE is now detectable (previously only in-place mutation of the
  same recorded version id could fire the badge), and records imported
  without version metadata settle on their first successful update
  check.
- **The SSE stream's authentication is connect-only (accepted
  limitation).** `/api/events` is authorized once, at the moment the
  browser opens the stream, and never again for the life of that stream:
  the route is auth-exempt at the middleware (`/api/events` in
  `hf_ui/auth.py`'s `_AUTH_EXEMPT_PATHS` — an exempt path passes the gate
  BEFORE any auth decision) and does its own check at entry
  (`events_route`'s `auth.is_exempt("/api/events")`). OIDC mode rides the
  same-origin `samesite=lax` cookie the browser attaches automatically;
  Basic mode is deliberately excluded — `maybeStartSse()` returns before
  `new EventSource` because EventSource cannot carry an Authorization
  header, and per spec a 401 would close the stream permanently — so
  Basic keeps polling. Consequences stated plainly: revoking or rotating a
  session does NOT close an already-open stream (the Logout non-revocation
  above, but for the socket itself — an open stream outlives logout until
  the page reloads), and mid-stream event writes carry no per-frame
  identity (the middleware's request-scoped `audit_actor` does not
  survive the queue handoff into the generator — writes fall back to the
  connect-time-captured identity or `system`). The stream carries only
  job/model/log events — no privileged read — so the exposure equals
  "events keep flowing to a page that was authorized when it connected".
  Accepted for the single-operator trust model. Stream-lifetime
  mechanics are pinned by `tests/unit/test_sse.py` (backpressure,
  disconnect liveness) + `tests/api/test_sse_events.py` (envelope,
  heartbeat, MAX_SUBSCRIBERS 503).
