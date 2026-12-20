# hf-ui

A small web UI + FastAPI backend for managing model downloads from
**Hugging Face** and **Civitai** (civitai.com + civitai.red).

Plain and small on purpose: FastAPI + a JSON state file + one static
`index.html` (vanilla JS, no frameworks, no build step). No database, no
over-engineering. Optional auth: HTTP Basic (`HF_UI_USERNAME` /
`HF_UI_PASSWORD`) or OIDC single sign-on against your own identity
provider (Keycloak / Authentik / Authelia — `HF_UI_OIDC_ISSUER` +
`HF_UI_OIDC_CLIENT_ID` + `HF_UI_OIDC_CLIENT_SECRET`) — required whenever
port 8080 is reachable beyond your LAN.

## Features

- **Add models** from Hugging Face (`org/repo`, optional `local_dir`
  materialized dir + include patterns + optional git `revision`
  (branch/tag/PR ref — the record tracks THAT revision, and update
  checks compare against its head)) or Civitai (name search, numeric id,
  or `https://civitai.com/models/<id>/...` URL; ambiguous names show a
  candidate picker).
- **Download jobs** run in the background, at most 2 concurrent. HF downloads use
  `huggingface_hub.snapshot_download` against the cold HF cache
  (`$HF_HOME_COLD`); Civitai files stream to `$MODEL_ROOT/civitai/<id>-<slug>/`
  (`.part` file + atomic rename).
- **Make hot**: copies the model into the hot roots
  (`$HF_HOME_HOT` / `$HOT_MODEL_ROOT/civitai`) and, for Hugging Face,
  **repairs shared-blob symlinks** (the Xet `../../blobs/73/<hash>` case)
  and then **re-runs `snapshot_download` against the hot cache**
  (`cache_dir=$HF_HOME_HOT/hub`) so anything missing or corrupt gets
  (re)downloaded there — this fixes the "hot copy sometimes incomplete"
  problem of plain rsync. It is idempotent: make-hot on an already-hot
  model returns `{"hot": true}` immediately without re-copying the model
  (Perf M3).
- **Remove from hot** (hot copy only, cold keeps).
- **Update check**: HF compares the remote head commit (`HfApi.repo_info().sha`)
  against the commit recorded at download time; Civitai picks the LATEST
  version (newest `createdAt`) and detects new RELEASES (not just in-place
  file mutation), then compares file SHA256/size and version `updatedAt`
  within the same version id. Network failures mark the model
  "unknown" (`?`) and do **not** refresh the 6 h throttle stamp.
  "Check all" runs as a tracked background job, skips models checked within
  the last 6 h (UI force checkbox / POST body `{"force": true}` overrides).
- **Update**: re-downloads the current remote state.
- **Discovered models**: models already on disk (cold/hot HF cache
  `models--*` dirs, civitai dirs) but not tracked are listed under
  *Unmanaged on disk* with **Import** — so models downloaded outside hf-ui can
  be imported and managed without re-downloading. **Import all** imports the
  whole list as one tracked background job ("import-all", sequential —
  each item goes through the same per-model import core as the per-row
  **Import** button); it queues unconditionally, so with a
  fully-managed library the job simply logs its no-op summary and
  exits. Loose **destination dirs** under `$MODEL_ROOT` (files
  materialized by `snapshot_download(local_dir=...)` or moved there by
  hand) are discovered too: their repo id is not recoverable from the
  files, so the row carries an `org/repo` prompt, and importing records
  them as HF `local_dir` models (a best-effort remote sha capture gives
  the record its update baseline; without it the first successful update
  check adopts one). Destination-dir rows are skipped by import-all —
  they need the per-row repo-id prompt.
- **Delete**: removes cold + hot copies (guarded to `$MODEL_ROOT` /
  `$HOT_MODEL_ROOT`) and the state record.
- **Normalize GGUF links**: one button creates the stable-name symlinks
  (`model.gguf` / `mmproj.gguf` / `draft.gguf`) in every directory under
  `$MODEL_ROOT/gguf` — parity with the download script this tool
  replaced. Matched case-insensitively, first match in sorted order,
  relative targets, symlinks never selected as targets; a destination
  that exists as a real file is skipped, never clobbered; re-runs are
  idempotent. Embedding GGUFs are a FALLBACK for `model.gguf` (only
  when no main-quant pattern matched) — not an overwrite.
- **Live updates (SSE)**: the UI subscribes to `GET /api/events` (a
  server-sent-events stream) and refreshes on record mutations instead
  of only on the 5 s/15 s adaptive poll; log lines reach the Logs tab
  within ~0.5 s instead of up to 4 s. While the stream is alive the
  adaptive poll relaxes to a 60 s safety-net timer. In **basic-auth**
  deployments the stream cannot authenticate (EventSource cannot set
  an `Authorization` header) and the UI permanently falls back to
  polling — today's behavior, not a regression (see Notes / limitations).
## Building the image

```bash
cd hf-ui
docker build -t registry.mortimer.website/l3tum/hf-ui:<release-tag> .
docker push registry.mortimer.website/l3tum/hf-ui:<release-tag>
```

(Use your actual release tag — don't copy a tag out of an old doc.)

Alternatively, publish a release on the repo and the CI workflow
(`.github/workflows/docker.yaml`) pushes `l3tum/hf-ui:<release-tag>` plus
`:latest` to the same registry.

## Deploying

`docker-compose.snippet.yml` in this repo is ready to paste into your
compose file (it carries the full service block: image + ports + memory
limit + volumes + env, with the uid-1000 note). Two things you must
still adapt yourself:

- point `volumes:` at **your** model roots (the snippet's are
  examples from its author's machine), and
- set `HF_UI_USERNAME`/`HF_UI_PASSWORD` (see Authentication below)
  **or** OIDC login (see OIDC login below) if port 8080 is reachable
  beyond your LAN.

No env var needed for the default layout: the cold-cache root defaults to
`$MODEL_ROOT/huggingface/.cache` and hf-ui reads `<root>/hub` as the HF
cache (downloads land at `<root>/hub/models--<org>--<name>/`). If your
cache lives somewhere else, point `HF_HOME_COLD` (or the legacy
`HF_HOME`) at that root - always the **in-container** path, not the
host path (a host path points at a directory that does not exist
inside the container; the symptom is an empty model list).

Then `docker compose up -d hf-ui` and open `http://<host>:8080`.

### Authentication

Set `HF_UI_USERNAME` and `HF_UI_PASSWORD` to enable HTTP Basic auth for the
entire API **and** the UI (the browser will prompt). This is required if port
8080 is reachable from beyond your LAN: the API can download, delete, and
re-arrange your model storage. When both variables are unset the app runs
unauthenticated and logs a loud warning at startup. In auth mode the
browser prompts when the page loads, and the UI itself prompts for the
same credentials on the first API call — `fetch()` does not replay the
page-load Basic challenge — and keeps them in page memory only: they are
never written to `localStorage`/`sessionStorage`, and a page reload
re-prompts.

### OIDC login (single sign-on)

Instead of — or alongside — Basic auth, hf-ui can log users in through
your own identity provider (Keycloak / Authentik / Authelia, or any
standard OpenID Connect IdP) using the authorization-code flow:

- set **all three** of `HF_UI_OIDC_ISSUER`, `HF_UI_OIDC_CLIENT_ID`,
  `HF_UI_OIDC_CLIENT_SECRET` (all-or-nothing: a partially set OIDC
  config is treated as unset);
- register an OIDC/OAuth2 client at the IdP whose **redirect URI** is
  `<your-hf-ui-origin>/api/auth/callback` (e.g.
  `https://hf-ui.example.com/api/auth/callback` behind a proxy);
- the app discovers everything else from the issuer's
  `/.well-known/openid-configuration` (TTL-cached for 1 h).

A non-`https://` issuer URL is accepted but triggers a startup
warning (not a refusal): the issuer metadata/JWKS fetches are the
OIDC trust anchor and would be MITM-able over plaintext.

Flow: an unauthenticated browser hitting `/` is redirected to
`/api/auth/login`, which 302s to the IdP's authorization endpoint; after
the IdP authenticates the user, the browser is sent back to
`/api/auth/callback`, which exchanges the one-time code, verifies the
returned `id_token` against the IdP's JWKS, sets the `HttpOnly` session
cookie (`hfui_oidc_token`, `SameSite=Lax`, `Max-Age` = the token's
remaining lifetime), and 302s back to `/`. The UI shows a **Sign in**
link in the header when signed out and a signed-in identity chip with a
**Sign out** button when logged in; while the session cookie is missing
or expired, API calls answer 401 with
`WWW-Authenticate: Bearer realm="hf-ui"` and the UI sends the browser
back into the IdP login flow. `POST /api/auth/logout` deletes the
cookie.

`HF_UI_OIDC_REDIRECT_URI` overrides the callback URL (empty = derived
from each request's public origin, honoring `X-Forwarded-Proto` /
`X-Forwarded-Host` behind a TLS-terminating proxy). The session cookie
is marked `Secure` only when the request actually arrives over HTTPS —
on a plain-HTTP LAN deployment it is intentionally **not** `Secure`,
or the browser would never send it back. For non-loopback / proxied
deployments, set `HF_UI_OIDC_REDIRECT_URI` explicitly to the URI
registered at the IdP — the derived value follows the request's `Host`
/ `X-Forwarded-Host` headers, which are attacker-influenced behind
some proxies (the IdP's registered-URI exact-match enforcement is the
backstop, but an explicit value removes any doubt). Loopback dev
deployments can rely on the derived default.

If you ALSO set `HF_UI_USERNAME`/`HF_UI_PASSWORD`, a matching
`Authorization: Basic` header authenticates requests even without the
session cookie — the escape hatch that keeps curl/API clients working
alongside OIDC (the browser UI always uses the cookie flow). See
docs/SECURITY.md ("OIDC login") for the session-security details.

Module layout (Arch Major-1, themed project-wide review): the
app-wide auth gate — the middleware that guards every non-exempt
request in every auth mode (open / Basic / OIDC / OIDC+Basic escape
hatch) — lives in `hf_ui/auth.py`; the OIDC flow (issuer
metadata/JWKS discovery, token verification, the state store, the
`/api/auth` router) lives in `hf_ui/oidc.py`. The gate imports from
the flow, never the reverse (acyclic).

Note: **any authenticated user is treated as admin** — hf-ui
deliberately performs no role/claim checking yet, so anyone your IdP
lets through gets full control of the app. Use a dedicated IdP
realm/application restricted to the people who should have hf-ui.

### Behind a reverse proxy (Caddy / nginx / Authelia)

hf-ui works behind a TLS-terminating reverse proxy with no extra
configuration. The origin guard on mutating routes trusts
`X-Forwarded-Host` / `X-Forwarded-Proto` when present - Caddy sets both
automatically, and the standard nginx proxy snippet sets them too - so
the UI's `https://hf-ui.example.com` origin validates against the
public endpoint even though the app itself only sees the internal
`http://...:8080` hop (without those headers every UI action would be
rejected as cross-origin). Requests that carry no `X-Forwarded-Host`
(direct access, curl) are validated against the raw `Host` header as
before. If the container's port 8080 is itself reachable from beyond
your LAN, keep `HF_UI_USERNAME`/`HF_UI_PASSWORD` set (above) - a
client that bypasses the proxy entirely also bypasses this
validation.

## Environment variables

All paths are env-overridable (defaults match the container setup):

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_ROOT` | `/models` | cold models root |
| `HOT_MODEL_ROOT` | `/hot_models` | hot models root |
| `HF_HOME_COLD` | `$MODEL_ROOT/huggingface/.cache` | cold HF cache |
| `HF_HOME` | `—` | legacy cold-cache root, honored when `HF_HOME_COLD` is unset |
| `HF_HOME_HOT` | `$HOT_MODEL_ROOT/huggingface/.cache` | hot HF cache |
| `HF_TOKEN` | `""` | HF Hub token (gated repos) |
| `CIVITAI_API_KEY` | `""` | Civitai API key (optional; only needed for gated downloads) |
| `STATE_FILE` | `$MODEL_ROOT/.hf-ui/state.json` | JSON state file |
| `AUDIT_FILE` | `$MODEL_ROOT/.hf-ui/audit.jsonl` | persistent task/audit log (JSONL, append-only — see "Audit log") |
| `HF_UI_AUDIT_MAX_BYTES` | `5242880` | rotation threshold in bytes for the audit log's current generation (`0` or a negative value disables rotation entirely — the audit is kept indefinitely) |
| `HF_UI_PORT` | `8080` | UI port |
| `HF_UI_USERNAME` | `""` | HTTP Basic auth user (auth is OFF when unset) |
| `HF_UI_PASSWORD` | `""` | HTTP Basic auth password |
| `HF_UI_OIDC_ISSUER` | `""` | OIDC issuer URL (auth switches to OIDC only when issuer + client id + client secret are ALL set; a non-`https://` issuer logs a startup warning) |
| `HF_UI_OIDC_CLIENT_ID` | `""` | OIDC client id |
| `HF_UI_OIDC_CLIENT_SECRET` | `""` | OIDC client secret (sent to the IdP only; scrubbed from all errors/logs) |
| `HF_UI_OIDC_REDIRECT_URI` | `""` | OIDC callback URL override (empty = derived per request from the public origin + `/api/auth/callback`) |
| `HF_UI_CHECK_INTERVAL` | `21600` | seconds before `check-updates` (all) re-checks a model again |
| `HF_UI_ALLOW_OPEN_BIND` | `""` | set to `1` to allow a non-loopback bind in open mode (direct runs only; see Security H-1 in `docs/SECURITY.md`) |

Civitai files live in `$MODEL_ROOT/civitai/<modelId>-<slug>/` (cold) and
`$HOT_MODEL_ROOT/civitai/...` (hot).

> **Single-process assumption.** `state.json` is written atomically but has
> **no file lock**; run **one** server instance per `STATE_FILE` (the default
> compose/Dockerfile setup does). Running `uvicorn --workers N` against the
> same state file can silently lose concurrent writes (Arch m13).

## How update-checking / make-hot work

- **HF update check**: `GET https://huggingface.co/api/models/{id}`
  (`HfApi.repo_info(repo_id).sha`) → remote head commit vs the commit
  recorded at download time (`remote_sha`; recorded from local `refs/main` in
  cache mode and from the API in `local_dir` mode, where `refs/main` does not
  exist). Different → "new version" badge; *Update* re-runs
  `snapshot_download` (only changed files are fetched).
- **HF make-hot**:
  - **Cache-mode records** — the repo's files are physically **copied** to the hot HF cache
    (`$HF_HOME_HOT/hub/models--org--repo`, `copytree(..., symlinks=True)` with shared-blob
    symlinks whose target escapes the repo dir fixed by copying the file from the cold hub
    root), then verified by re-running `snapshot_download` against the record's tracked
    revision (branch/tag) when the record has one — a revision-less record runs the
    pre-revision call shape (the library's default-branch behavior). Nothing is moved —
    the cold cache stays intact.
  - **`local_dir` records** — the destination dir's model files are **copied** to a plain
    model dir at `$HOT_MODEL_ROOT/<destination's path under $MODEL_ROOT>` (NOT the HF cache
    layout — nothing lands under the hot cache's `snapshots/`), and the cold repo cache's
    `refs/` + `trees/` subtrees are **mirrored** into the hot HF home — in the pinned
    huggingface_hub 1.31.0 the `refs/` mirror is what offline branch-name resolution reads
    (`refs/<branch>` from the hot repo dir), while the repo-dir `trees/` mirror is
    defense-in-depth: local_dir mode reads its tree listing from the HOT COPY'S OWN
    `.cache/huggingface/trees/` (carried by the model-dir copy above), never from the repo
    dir. The derived artifact destination is validated before every merge/removal
    (make-hot refuses — loudly, at the job/route layer — when it would destroy reserved
    hf-ui infrastructure or overwrite another record's claimed `local_dir`; unhot answers
    409). In a custom layout where a record's DERIVED hot artifact would
    destroy reserved infrastructure but the `local_dir` itself is not reserved (nor
    an ancestor of a reserved path), make-hot/unhot/delete for that record are
    refused at job time until the user clears `local_dir` (set-local-dir with
    `null`) (F1, themed review round 2). The per-file download metadata
    (`.cache/huggingface/download/*.metadata`) is stripped from the copy, so hf's zero-work
    fast path (which requires intact per-file download metadata) is impossible and the
    check always does real work.
  - **Verification** — runs `snapshot_download` **in local_dir mode against the hot copy**,
    pinned to the record's commit sha (a sha-less record verifies at the tracked branch /
    default branch): the mode whose per-file check has teeth — HEAD per file, LFS files
    content-hashed locally and compared against the remote etag, missing files downloaded;
    offline it is an explicit presence check instead of the cache-mode pass's silent no-op.
    A record whose `local_dir` is already under `$HOT_MODEL_ROOT` serves from its own dir —
    make-hot makes **no copy** (no duplicate anywhere) and the verification runs in place.
    The user's original `local_dir` always survives make-hot (**copy, never move**); unhot
    removes only the hot-side artifacts (the hot model dir + the mirrored hot cache repo
    dir).
  - **Failure policy (standing design decision)** — the two verify passes treat failure
    differently by design: the cache-mode pass settles **done** when the network fails
    mid-check, with the failure said out loud in the record message (the local copy is
    trusted — the cache-mode check is a pointer-existence short-circuit that would pass
    corrupt files anyway); the local_dir-mode pass settles `status=error` / `hot=False`
    on **any** failure (including transient Hub 401/5xx), because there the check IS the
    verification. Consequence: a local_dir make-hot is network-sensitive in a way a
    cache-mode make-hot is not. A sha-less record verified by branch name **offline** can
    only resolve its commit when the mirrored `refs/<branch>` (or `refs/main` for a
    revision-less record) carries the commit sha AND that commit's tree listing is
    cached in the hot copy's own `.cache/huggingface/trees/` — otherwise the library's
    presence check never runs at all, and the record says so in its message instead of
    claiming a completed check (the "the check ran" claim is made only when the app can
    verify the library's actual resolution inputs: the raw ref file content and the
    listing filename the library would use).
  - **Costs** — local_dir make-hot content-hashes (full read) every LFS file of the hot
    copy, and updating an already-hot record re-runs make-hot, so each update pays the
    full re-copy + full re-hash (not incremental); a sha-less record additionally pays
    one HEAD request **per file** per verification pass; `unhot` of a local_dir record is
    synchronous on the request path — a `rmtree` of a real model file tree (see
    docs/SECURITY.md, "Synchronous `unhot` rmtree"); the seed step mirrors only the
    cold repo cache's `refs/` + `trees/`, never its blob store. A hot local_dir
    model's /update or /redownload re-syncs the hot copy UNCONDITIONALLY — a full
    artifact re-copy plus full sha256 content hashing even when the remote head has
    not moved (hours-scale for TB-scale models). A skip-when-remote_sha-unchanged
    fast path was considered and deferred: it needs a persisted 'sha at last
    make-hot' field (a schema change).
- **Updating a HOT model**: the update re-downloads into the cold root,
  then re-syncs the hot copy (make-hot runs again) so the hot copy serves
  the new version instead of silently keeping the old one. If the hot
  re-sync fails, the record settles to `status=error` with `hot=True` —
  the old-version hot copy is kept intact (it is still the last working
  copy) — and you recover by re-running update (or delete +
  re-make-hot).
- **Make-hot refuses `status="error"` records with 409** (Security L-2):
  this prevents serving a partial Civitai download, but also refuses the
  "download finished, make-hot failed" case where re-making-hot would be
  safe, and the UI shows no Update button when `update_available` is
  false. Recovery: run *Update* first (it re-runs the download; for HF
  models that is a cheap cache-hit re-run that resets the record to
  `status="done"`, after which make-hot works) — or delete + re-add the
  model.
- **Civitai update check**: `GET {base}/api/v1/models/{modelId}` → pick the
  LATEST version (newest `createdAt`) and compare its version id with the
  recorded one — a new release fires the badge; when the version id is
  unchanged, each file's SHA256/size (matched by raw API file name) and
  the version `updatedAt` are still diffed against the recorded values.
  Records imported without version metadata settle on their first
  successful update check (the latest version becomes their baseline).
- civitai.com and civitai.red expose the identical API v1 with the same
  model IDs; only the `downloadUrl` host differs, so a model downloaded from
  one domain is tracked under the other equally well.

## API overview

| Method | Path | Notes |
|---|---|---|
| GET | `/` | the UI |
| GET | `/api/health` | `{"ok": true}` |
| GET | `/api/models` | tracked models (+computed sizes) and `discovered` on-disk models |
| POST | `/api/models` | add + queue download → 202; 409 with `candidates` for ambiguous Civitai names |
| GET | `/api/models/{id}` | full record (live progress) |
| PUT | `/api/models/{id}/note` | set or clear the model's free-form note (`{"note": "..."}`; `null` or `""` clears); no busy guard — the note is metadata, so it stays editable while the model is downloading |
| POST | `/api/models/{id}/hot` | queue make-hot → 202 |
| POST | `/api/models/{id}/unhot` | remove hot copy only |
| POST | `/api/models/{id}/update` | re-download current remote state → 202 |
| POST | `/api/models/{id}/redownload` | 'verify' (HF only): re-runs the download job without an update check — snapshot_download HEAD-checks every file and fetches only missing/changed ones; a hot record re-verifies/re-syncs its hot copy; the update badge is left alone → 202 |
| DELETE | `/api/models/{id}` | queue delete → 202 |
| POST | `/api/models/{id}/check-updates` | check this model now |
| POST | `/api/models/check-updates` | check all → 202 background job — body `{"force": bool}` required (422 without); `{"queued": true, "force": ...}` when accepted, `{"queued": false, "reason": "check already running"}` when the job is already running |
| GET | `/api/audit` | the persistent task/audit log, incrementally (`?after=<seq>`) — events survive restarts (see "Audit log") |
| GET | `/api/events` | SSE live-update stream: `data: {"type":"model","id":...,"status":...}` per record mutation (status `null` on remove) and `data: {"type":"logs","entries":[...],"last":...}` batches of server log lines (same `seq` values as `/api/logs` — the UI cursor dedupes); idle streams get a `: keepalive` comment every 20 s; NOT auth-exempt (log lines can carry sensitive paths) — 503 envelope past the 16-subscriber cap |
| GET | `/api/auth/status` | auth-mode probe: `{"mode": "oidc"\|"basic"\|"open", "authenticated": bool, "user": {sub,name,email}\|null}` — auth-exempt (the UI calls it on load) |
| GET | `/api/auth/login` | OIDC mode only: 302 to the IdP's authorization endpoint (400 envelope when OIDC is not configured; 502 envelope when the IdP's metadata fetch fails) |
| GET | `/api/auth/callback?code=&state=` | OIDC mode only: ends the flow — sets the session cookie + 302 to `/` (unknown/expired `state` → 400 envelope; code exchange / id_token verification failure → 401 envelope) |
| POST | `/api/auth/logout` | deletes the session cookie → `{"ok": true}`; no auth required by design |
| POST | `/api/models/{id}/local-dir` | assign (or clear) a destination dir on a tracked HF record (`{"local_dir": path}` / `null`); validated like the add route (containment, reserved paths, must exist) + single-ownership 409; updates sync into it, make-hot seeds from it, delete removes it |
| POST | `/api/discovered/import` | track an existing on-disk model without downloading; for Civitai dirs a best-effort remote metadata fetch records version id + files so the update badge settles; for HF destination dirs pass `local_dir` (plus `repo_id`) |
| POST | `/api/discovered/import-all` | import every unmanaged on-disk model → 202 background job — `{"queued": true}` whenever the runner accepts (even for a fully-managed library; the job then logs its no-op summary and exits); refusals are `{"queued": false, "reason": "import already running"}` while a previous import-all still holds the key, or `503 {"error": "server is shutting down"}` when the JobRunner has shut down (server exiting — every queue route answers the same 503 envelope for "not accepting work") |
| POST | `/api/normalize-gguf` | create the `model.gguf` / `mmproj.gguf` / `draft.gguf` symlinks in every dir under `$MODEL_ROOT/gguf`; returns the per-dir summary (`{linked, unchanged, skipped, missing, dirs[]}`) |

Notes on the API:

- **Health is auth-exempt.** `/api/health` is reachable without
  credentials even when `HF_UI_USERNAME`/`HF_UI_PASSWORD` are set — it
  exposes nothing sensitive, so credential-less probes (the Dockerfile
  `HEALTHCHECK`, orchestrators) read a healthy app as up. In OIDC mode
  the `/api/auth/*` routes are likewise exempt by design (status is
  the pre-auth mode probe; login/callback are pre-authentication by
  nature; logout documents why it needs no auth).
- **Interactive docs are off.** `/docs`, `/redoc` and `/openapi.json`
  return 404: in open mode Swagger would be a click-playground for the
  destructive endpoints. This README documents the API instead.
- **Paths are validated.** `local_dir` must resolve under `$MODEL_ROOT` or
  `$HOT_MODEL_ROOT` (400 otherwise) and must not fall inside hf-ui's own
  infrastructure sub-paths (`$MODEL_ROOT/civitai`, the state dir, the cold
  HF cache, and the hot-side equivalents `$HOT_MODEL_ROOT/civitai` /
  `$HF_HOME_HOT` — a hostile repo's file names would otherwise become a
  write primitive there) — huggingface_hub applies no sandboxing to `local_dir`
  and the remote repo controls file names + content. The entry policy
  ALSO refuses a `local_dir` that is an ANCESTOR of those reserved
  paths (delete's `rmtree` would destroy the shared cold/hot HF home)
  — same reserved-path 400 at add / set-local-dir (F1, themed review
  round 2). Records created before the round-2 F1 fix with a local_dir
  that is now refused at entry (e.g. local_dir=$MODEL_ROOT/huggingface
  in the default layout, or $MODEL_ROOT/store in a layout where
  HF_HOME_COLD=$MODEL_ROOT/store/hf-cache) refuse make-hot/unhot/delete
  until their local_dir is cleared (set-local-dir with null) — the
  refusal never touches the record's own files. Changing a HOT
  record's local_dir is refused until unhot — unhot first (it removes
  the hot artifact derived from the old local_dir), then reassign;
  clearing local_dir to null while hot stays allowed (Bugs F3, themed
  review round 4).
  `model_dir` on import must be an existing single directory directly under
  `$MODEL_ROOT/civitai`. Destructive operations additionally verify
  `realpath` containment before touching anything.
- **Concurrency**: at most 2 jobs overall; operations on the same model are
  serialized (one job key per model). Delete/hot/update refuse with 409
  while the model has a running job. The check-all job uses a nested
  4-thread pool *inside* one of those two workers (bounded, throttled
  to 6 h per model by default) — acceptable at LAN scale, and the reason
  a single slow update-check can delay other queued jobs.
- **Repo names containing `--`** (Arch Minor 3): the record-id ↔
  cache-dir mapping is lossy for HF repo ids that themselves contain
  `--` (e.g. `a--b/c--d`) — such models may show "Unmanaged on disk"
  and their import can 409. Legal but rare on the Hub; the other
  sources are unaffected.
- **Revisions (HF)**: `revision` pins the record to a branch/tag/PR ref
  (e.g. `main-gs128`); downloads, make-hot verification and update
  checks all target THAT revision. One record per repo: re-adding the
  same repo at another revision 409s — delete + re-add to switch.
  The HF cache dir is keyed by repo, not revision, so two revisions of
  one repo would share a cache dir; that is why records are per-repo.
- **Failed delete**: if the delete job fails partway (e.g. a path guard
  refusal or an IO error), the record stays in `status: "error"` with the
  reason in `message`/`error` so the files are not abandoned untracked;
  fix the cause and retry DELETE.

## State file

`state.json` = `{"version": 1, "models": {<id>: <record>}}` — plain JSON,
written atomically (temp file + `os.replace`) under a lock. You can read it
by hand; records carry `source`, `repo_id` / `civitai_model_id`,
`files[]`, `hot`, `status`, `note` (free-form user note; `null` = none),
`remote_sha`, `update_available`, etc.

Hand-edits are expected, so both edges of the file are governed by ONE
declarative table — `hf_ui/schema.py` (`FIELDS`, 27 persisted keys): the
**load** edge repairs, the **save** edge refuses. On **load**: a file that
is not valid JSON (or whose envelope is not `{"version": …, "models": {…}}`)
is moved aside to `state.json.corrupt-<timestamp>.bak` and the app starts
with an empty library — the damaged file is kept under the backup name for
you to fix by hand. Inside a readable file, a `models` entry that is not an
object is dropped, that ONE entry only — sibling records are untouched. A
key the schema does not name is **kept verbatim** (hand-edits and a newer
build's fields are your data, and the app never reads a key it does not
name): it is reported once per load by a warning naming it, survives every
future write, and alone never rewrites the file. A known field with a
wrong-typed value is **repaired** to its declared default and the healed
file is persisted: a non-bool `hot` — even `1`, never coerced — becomes
`false`; a wrong-typed or NUL-containing path string (`local_dir`,
`civitai_dir`, `revision`) is cleared to unset (treated as "no destination
dir"); a non-int `size_bytes` becomes "not yet measured" (a live re-walk,
never a fake 0); in `include` / `files` only the unusable ELEMENTS are
dropped, the good ones are kept. `id` is forced to equal its key under
`models` (the key is canonical); a missing or unknown `status` becomes
`"error"` with the explanation in `error` — never `"pending"`, which would
freeze the record behind the busy guards forever; a null `added_at` heals to
`""` rather than an invented timestamp (which would silently re-sort your
list). Absent optional keys stay absent and a clean minimal record is never
rewritten, so a hand-written file keeps its shape. A `version` this build
does not know still loads AS-IS, with one warning line. On the **save**
side the rules are stricter, and they police the app rather than you: an
unknown key raises before anything mutates (a typo'd field name can never
be persisted), and a wrong-typed VALUE arriving from a remote payload is
logged at ERROR and dropped — that one key only, the rest of the write
applies — so the file never stores a value the app cannot vouch for.

## Audit log

hf-ui keeps a persistent task/audit log next to the state file:
every user command (add, note, make-hot, delete, check, import, ...),
each background job's lifecycle (queued / started / finished / failed),
and every record-field transition (field, before → after value) is one
JSONL line in `$MODEL_ROOT/.hf-ui/audit.jsonl` (env: `AUDIT_FILE`,
rotation cap `HF_UI_AUDIT_MAX_BYTES`). Each line carries **who** (the
authenticated identity — the OIDC `sub` claim (a verified token
WITHOUT a `sub` claim is attributed to the sentinel `oidc-nosub`,
never `anonymous`) or the Basic username;
`anonymous` in open mode), **what** (`kind` + `action`), **which record**,
and the result; the UI's **Activity** panel (header button) tails it
incrementally, and because the file survives restarts it doubles as
"what happened to my library" history. In a genuinely multi-user OIDC
deployment, note that `GET /api/audit` is readable by any authenticated
principal (and by anyone who can reach the port in open mode), so the
log discloses every OTHER user's identity + actions — a documented
design decision (scope it later if multi-user use is pursued). The log is best-effort by
design: writes never raise into app code (the same swallow contract as
the server log buffer), and it is deliberately WEAKER than
`state.json`'s durability — no per-line fsync, so a crash at worst
loses the most recent events, never the library. When the current
generation outgrows its byte cap it rotates to `audit.jsonl.1` (one
generation kept on disk for manual inspection, never served).

## Notes / limitations

- Civitai **anonymous** downloads work for public files; gated/restricted
  files need `CIVITAI_API_KEY`. (If your network/region blocks anonymous
  Civitai downloads entirely, search/metadata still work and the download
  step will report the error in the model's `message`.)
- Without `HF_UI_USERNAME`/`HF_UI_PASSWORD` **and** without OIDC
  configured the API is unauthenticated — only expose the port to a
  trusted LAN. A direct `python -m hf_ui --host <non-loopback>` in open
  mode (neither mechanism configured) is refused with exit code 2
  unless `HF_UI_ALLOW_OPEN_BIND=1` is set explicitly (Security H-1);
  the Docker entrypoint is unaffected (host-side port mapping is the
  exposure control).
- The container runs as an unprivileged user: the build-time `hfui` user
  (uid 1000) by default, or any uid you pass at **runtime** with
  `docker run --user 10000:10000` / compose `user: "10000:10000"` — no
  rebuild needed (`/app` is world-readable and the entrypoint fixes up
  `HOME` + the bytecode cache for arbitrary uids). Bind-mounted model
  dirs must be writable by the EFFECTIVE uid either way; build with
  `--build-arg HFUI_UID=<your uid>` if you prefer matching at build time.
- `record_size()` reports **cold/managed bytes only**; the hot copy size is
  `hot_size_bytes` (the UI shows `+ N hot`).
- **Hot artifact dirs are app-claimed (B1, themed review round 6):**
  the make-hot artifact dir (`$HOT_MODEL_ROOT/<path relative to
  $MODEL_ROOT>`) is app-claimed by construction — unhot / delete /
  clearing a `local_dir` assignment rmtree's whatever sits there even
  if the record was never made hot; do not store unrelated data under
  `$HOT_MODEL_ROOT`.
- `fastapi`/`starlette` are pinned (`requirements.txt`) to versions that
  fix the HTTP request-smuggling / auth-bypass advisory (CVE-2026-48710,
  needing `starlette >=1.0.1`). `starlette` is pinned explicitly so a
  future `fastapi` bump cannot silently regress it.
- `pyjwt` is pinned to 2.15.1 (`requirements.txt`, explicit pin):
  PyJWT < 2.12.0 accepted JWSes carrying a `crit` header parameter it
  does not understand (CVE-2026-32597, CVSS 7.5) — kept explicit so a
  future bump cannot silently regress the OIDC verification path.
- **Startup reconciliation:** records left in a busy status by a dead
  process are settled to `error` at boot and stale `*.part` Civitai files
  are swept (full treatment: `docs/SECURITY.md` — Stuck jobs / CRIT-2).
- **Stop semantics:** the job pool runs on daemon threads, so
  `docker stop` exits promptly without waiting out multi-hour downloads;
  interrupted downloads are caught by startup reconciliation
  (`docs/SECURITY.md`).
- **Secret scrubbing:** the Civitai API key and the HF token are
  redacted out of errors before they reach state.json, HTTP responses, or
  the server log (`docs/SECURITY.md` — HP-1 / Security L-1).
- **Resumable Civitai downloads:** when a Civitai file download fails
  mid-stream, the partial `.part` file — plus a tiny `.part.meta`
  sidecar identifying the logical file — is **kept**, so the next
  attempt continues via HTTP `Range` from the last byte instead of
  restarting from byte 0 (multi-GB friendly). If the server ignores
  `Range` the download simply restarts. Trade-off vs the old F3
  "always remove the partial on failure" behavior: stale `.part` files
  are still swept at startup, so nothing survives a restart — resume
  only works within one server lifetime.
- **State writes:** every mutation rewrites `state.json` immediately
  (temp file + `os.replace` + fsync). The former L-2/L-5 coalescing
  machinery was removed (review High #8): its only remaining call site
  was a per-file progress string, so at LAN state-file sizes immediate
  writes are the simpler, lower-risk behavior.
- **Live updates (SSE):** `GET /api/events` pushes record mutations
  ("state changed, refetch" notifications — no payload duplication) and
  batched log lines to the UI. The stream passes through the standard
  `/api` auth gate like every other route (it is NOT in the
  auth-exempt set — log lines can carry sensitive paths). In
  **basic-auth** mode the browser's `EventSource` cannot send an
  `Authorization` header, so the gate 401s the stream and the browser
  closes it permanently — the UI then stays on its existing 5 s/15 s
  adaptive polling forever (today's behavior; open mode and OIDC mode
  both stream for free — the OIDC cookie is sent automatically by
  EventSource). The server caps live streams at 16 per process (DoS
  guard for open-mode LAN deployments) and answers a 503 envelope to
  the overflowed subscriber; per-subscriber queues are bounded and
  SLOW subscribers DROP (events are regenerable — the next mutation or
  the 60 s safety-net poll heals the UI). Behind a proxy that strips
  response headers (e.g. some nginx setups), set `proxy_buffering off;`
  on this location or the stream will not arrive in real time; the
  response already sets `X-Accel-Buffering: no` for stock nginx.
- **State `version` field (Arch L-4):** the `version` field in
  `state.json` (currently `1`) is surfaced but not yet used for
  migrations — informational only; a future schema change would bump
  it.

## Tests

```bash
pip install -r requirements-dev.txt     # = requirements.txt + pytest/ruff/coverage
python3 -m pytest tests/ -v            # offline suite, no network needed
python3 -m coverage run -m pytest -q tests/ && python3 -m coverage report
ruff check hf_ui/ tests/               # lint (repo standard: zero findings)
node --test "tests/frontend/*.test.mjs"  # frontend esc()/formatters pins (node:test)
```

The suite is offline by design: the sources' HTTP sessions are
monkeypatched where needed. Layout is layered:

- `tests/unit/` — pure unit tests (no HTTP client): state store
  (schema/concurrency), stats, sources, job runner, startup recovery,
  check-all semantics.
- `tests/api/` — API-level via `TestClient`: routes, auth/security
  gates, the poll-path performance guard.
- `tests/e2e/` — full-lifecycle tests with only the network boundary
  faked (the offline counterpart of `scripts/smoke_test.sh`).

The client-side `esc()` / `humanSize()` / `fmtDate()` helpers in the
single-file UI are pinned by `tests/frontend/helpers.test.mjs` (Node
builtins only — zero JS dependencies); it extracts the marked helper
block from `hf_ui/static/index.html` verbatim.

`scripts/smoke_test.sh` is intentionally **not** run in CI: it needs a
live network, live Hugging Face / Civitai repos, and writes to the hot
cache — run it manually before releases.

Coverage is gated: `.coveragerc` enables branch coverage (`branch =
true`) and sets `fail_under = 95` (measured branch-inclusive baseline
at introduction: 98%). CI fails if the library's coverage falls below
the floor.

## Development / smoke test

```bash
pip install -r requirements.txt
bash scripts/smoke_test.sh     # end-to-end against temp roots + live network
```

The smoke test uses `MODEL_ROOT=/tmp/hf-ui-test/models`,
`HOT_MODEL_ROOT=/tmp/hf-ui-test/hot_models`, live Hugging Face + Civitai
network, and cleans up after itself.
