# hf-ui

A small web UI + FastAPI backend for managing model downloads from **Hugging Face** and **Civitai** (civitai.com +
civitai.red).

Stack: FastAPI backend, one static `index.html` (vanilla JS, no build step), JSON state file. Optional auth: HTTP Basic (`HF_UI_USERNAME` /
`HF_UI_PASSWORD`) or OIDC single sign-on against your own identity provider (`HF_UI_OIDC_ISSUER` + `HF_UI_OIDC_CLIENT_ID` + `HF_UI_OIDC_CLIENT_SECRET`).

## Features

- **Add models** from Hugging Face (`org/repo`, optional `local_dir` materialized dir + include patterns + optional git `revision`) or Civitai
  (name search, numeric id, or `https://civitai.com/models/<id>/...` URL; ambiguous names show a candidate picker).

- **Download jobs** run in the background, at most 2 concurrent. HF downloads use `huggingface_hub.snapshot_download` against the cold HF cache (`$HF_HOME_COLD`);
  Civitai files stream to `$MODEL_ROOT/civitai/<id>-<slug>/` (`.part` file + atomic rename).

- **Make hot**: copies the model into the hot roots (`$HF_HOME_HOT` / `$HOT_MODEL_ROOT/civitai`) and, for Hugging Face, repairs shared-blob symlinks and
  re-verifies against the hot cache (mechanics: "Update check & make-hot in plain terms"). Idempotent: make-hot on an
  already-hot model returns `{"hot": true}` immediately without re-copying.

- **Remove from hot** (hot copy only, cold keeps).

- **Update check**: badges a model when the remote moved (comparison semantics: see "Update check & make-hot in plain
  terms"). Network failures mark the model "unknown" (`?`) and do **not** refresh the throttle stamp. "Check all" runs as
  a tracked background job and skips models checked within the check interval (`HF_UI_CHECK_INTERVAL`; UI force checkbox / POST body `{"force": true}`
  overrides).

- **Update**: re-downloads the current remote state.

- **Discovered models**: models already on disk (cold/hot HF cache `models--*` dirs, civitai dirs) but not tracked are listed
  under *Unmanaged on disk* with **Import** — models downloaded outside hf-ui are managed without re-downloading. **Import
  all** imports the whole list as one sequential tracked background job; it queues unconditionally. Loose **destination
  dirs** under `$MODEL_ROOT` need an `org/repo` prompt and are skipped by import-all.

- **Delete**: removes cold + hot copies (guarded to `$MODEL_ROOT` / `$HOT_MODEL_ROOT`) and the state record.

- **Normalize GGUF links**: one button creates the stable-name symlinks (`model.gguf` / `mmproj.gguf` / `draft.gguf`) in every directory under `$MODEL_ROOT/gguf`;
  idempotent, never clobbers an existing real file (matching rules: `docs/design.md`).

- **Live updates (SSE)**: the UI subscribes to `GET /api/events` and refreshes on record mutations instead of only on the 5 s/15 s
  adaptive poll (which relaxes to a 60 s safety-net timer while the stream is alive); log lines reach the Logs tab within
  ~0.5 s. In basic-auth deployments the stream cannot authenticate and the UI stays on polling — see Notes / limitations.

## Building the image

```bash
cd hf-ui
docker build -t registry.mortimer.website/l3tum/hf-ui:<release-tag> .
docker push registry.mortimer.website/l3tum/hf-ui:<release-tag>
```

Alternatively, publish a release on the repo and the CI workflow (`.github/workflows/docker.yaml`) pushes `l3tum/hf-ui:<release-tag>` plus `:latest` to the same registry.

## Deploying

`docker-compose.snippet.yml` in this repo is ready to paste into your compose file (the full service block: image, ports, memory limit, volumes,
env, uid-1000 note). Two things you must still adapt:

- point `volumes:` at **your** model roots (the snippet's are examples from its author's machine), and

- set `HF_UI_USERNAME`/`HF_UI_PASSWORD` (see Authentication below) **or** OIDC login (see OIDC login below).

No env var needed for the default layout: the cold-cache root defaults to `$MODEL_ROOT/huggingface/.cache` and hf-ui reads `<root>/hub` as the HF cache
(downloads land at `<root>/hub/models--<org>--<name>/`). If your cache lives somewhere else, point `HF_HOME_COLD` (or the legacy `HF_HOME`) at that root — always the
**in-container** path, not the host path (a host path points at a directory that does not exist inside the container;
the symptom is an empty model list).

Then `docker compose up -d hf-ui` and open `http://<host>:8080`.

### Run directly (no Docker)

```bash
pip install -r requirements.txt
MODEL_ROOT=/path/to/models HOT_MODEL_ROOT=/path/to/hot_models \
  python -m hf_ui --host 127.0.0.1
# then open http://127.0.0.1:8080
```

`--host` defaults to `127.0.0.1`; `--port` defaults to `HF_UI_PORT` or `8080`. An open (no auth) non-loopback bind is refused at startup with exit
code 2 unless `HF_UI_ALLOW_OPEN_BIND=1` is set; the Docker entrypoint is unaffected.

### Authentication

Set `HF_UI_USERNAME` and `HF_UI_PASSWORD` to enable HTTP Basic auth for the entire API **and** the UI (the browser will prompt). This is required
if port 8080 is reachable from beyond your LAN: the API can download, delete, and re-arrange your model storage. When
both variables are unset the app runs unauthenticated and logs a loud warning at startup. In auth mode the browser
prompts when the page loads, and the UI itself prompts for the same credentials on the first API call — `fetch()` does not
replay the page-load Basic challenge — and keeps them in page memory only: never in `localStorage`/`sessionStorage`, and a page reload
re-prompts.

### OIDC login (single sign-on)

Instead of — or alongside — Basic auth, hf-ui can log users in through your own identity provider (Keycloak / Authentik
/ Authelia, or any standard OpenID Connect IdP) using the authorization-code flow:

- set **all three** of `HF_UI_OIDC_ISSUER`, `HF_UI_OIDC_CLIENT_ID`, `HF_UI_OIDC_CLIENT_SECRET` (all-or-nothing: a partially set OIDC config is treated as unset);

- register an OIDC/OAuth2 client at the IdP whose **redirect URI** is `<your-hf-ui-origin>/api/auth/callback` (e.g. `https://hf-ui.example.com/api/auth/callback` behind a proxy);

- the app discovers everything else from the issuer's `/.well-known/openid-configuration` (TTL-cached for 1 h).

A non-`https://` issuer URL is accepted but triggers a startup warning (not a refusal): the issuer metadata/JWKS fetches are
the OIDC trust anchor and would be MITM-able over plaintext.

Flow: an unauthenticated browser hitting `/` is redirected to `/api/auth/login`, 302s to the IdP, and returns via `/api/auth/callback` (code exchange,
`id_token` verified against the IdP's JWKS, `HttpOnly` session cookie set, 302 back to `/`). The UI shows a **Sign in** link when
signed out and an identity chip with a **Sign out** button when logged in; while the cookie is missing or expired, API
calls answer 401 and the UI re-enters the IdP flow. `POST /api/auth/logout` deletes the cookie.

`HF_UI_OIDC_REDIRECT_URI` overrides the per-request derived callback URL (the derivation honors `X-Forwarded-Proto` / `X-Forwarded-Host` behind a TLS-terminating proxy). Set
it explicitly for non-loopback / proxied deployments: the derived value follows request `Host` / `X-Forwarded-Host` headers, which are
attacker-influenced behind some proxies — the IdP's registered-URI exact-match enforcement is the backstop, an explicit
value removes any doubt. If you ALSO set `HF_UI_USERNAME`/`HF_UI_PASSWORD`, a matching `Authorization: Basic` header authenticates requests even without the session
cookie — the escape hatch that keeps curl/API clients working alongside OIDC (the browser UI always uses the cookie
flow). Cookie attributes, verification and state-store internals: `docs/SECURITY.md` ("OIDC login").

Note: **any authenticated user is treated as admin** — hf-ui deliberately performs no role/claim checking yet, so anyone
your IdP lets through gets full control of the app. Use a dedicated IdP realm/application restricted to the people who
should have hf-ui. The app-wide auth gate lives in `hf_ui/auth.py`, the OIDC flow in `hf_ui/oidc.py` (module-layout note: `docs/design.md`).

### Behind a reverse proxy (Caddy / nginx / Authelia)

hf-ui works behind a TLS-terminating reverse proxy with no extra configuration. The origin guard on mutating routes
trusts `X-Forwarded-Host` / `X-Forwarded-Proto` when present (Caddy and the standard nginx proxy snippet set both), so the UI's public origin validates
even though the app only sees the internal `http://...:8080` hop. Requests that carry no `X-Forwarded-Host` (direct access, curl) validate against
the raw `Host` header as before. If port 8080 is itself reachable beyond your LAN, keep Basic auth set — a client that
bypasses the proxy also bypasses this validation.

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
| `HF_UI_ALLOW_OPEN_BIND` | `""` | set to `1` to allow a non-loopback bind in open mode (direct runs only; see "Non-loopback bind refusal in open mode" in `docs/SECURITY.md`) |

Civitai files live in `$MODEL_ROOT/civitai/<modelId>-<slug>/` (cold) and `$HOT_MODEL_ROOT/civitai/...` (hot).

> **Single-process assumption.** `state.json` is written atomically but has **no file lock**; run **one** server instance per `STATE_FILE`
> (the default compose/Dockerfile setup does). Running `uvicorn --workers N` against the same state file can silently lose concurrent
> writes.

## Update check & make-hot in plain terms

Update checks are cheap metadata comparisons: HF diffs the remote head commit against the recorded `remote_sha`; Civitai picks
the LATEST version (newest `createdAt`) and diffs version id, file SHA256/size and `updatedAt`. Make-hot **copies** (never moves) the
model into the hot roots, then **verifies** the hot copy with `snapshot_download` pinned to the record's revision; the cache-mode and
`local_dir`-mode passes differ in copy shape and failure policy — cache mode settles `done` on a mid-check network failure (the
local copy is trusted), `local_dir` mode errors on any failure (there the check IS the verification). Updating a HOT model
re-downloads into the cold root, then re-syncs the hot copy; a failed re-sync leaves `status=error` with `hot=True` and the old working
copy intact — re-run update (or delete + re-make-hot). Make-hot refuses `status="error"` records with 409: it protects against
serving a partial Civitai download, but also the safe "download finished, make-hot failed" case; recovery: run *Update*
first (a cheap cache-hit re-run for HF models) or delete + re-add. civitai.com and civitai.red share API v1 and model
ids — only the `downloadUrl` host differs, so a model downloaded from one domain is tracked under the other equally well. Full
mechanics (copy/mirror shapes, refs/trees resolution, failure-policy rationale, costs), the state-file heal policy, the
module-layout note and the GGUF matching rules: `docs/design.md`.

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
| GET | `/api/logs` | the in-memory server-log ring buffer (does NOT survive restarts), incrementally (`?after=<seq>`) → `{"entries": [...], "last": <seq>}`; the same `seq` values the `/api/events` log batches carry; NOT auth-exempt (log lines can carry sensitive paths) |
| GET | `/api/events` | SSE live-update stream: `data: {"type":"model","id":...,"status":...}` per record mutation (status `null` on remove) and `data: {"type":"logs","entries":[...],"last":...}` batches of server log lines (the same `seq` values as `/api/logs` — the UI cursor dedupes); idle streams get a `: keepalive` comment every 20 s; NOT auth-exempt (log lines can carry sensitive paths) — 503 envelope past the 16-subscriber cap |
| GET | `/api/auth/status` | auth-mode probe: `{"mode": "oidc"\|"basic"\|"open", "authenticated": bool, "user": {sub,name,email}\|null}` — auth-exempt (the UI calls it on load) |
| GET | `/api/auth/login` | OIDC mode only: 302 to the IdP's authorization endpoint (400 envelope when OIDC is not configured; 502 envelope when the IdP's metadata fetch fails) |
| GET | `/api/auth/callback?code=&state=` | OIDC mode only: ends the flow — sets the session cookie + 302 to `/` (unknown/expired `state` → 400 envelope; code exchange / id_token verification failure → 401 envelope) |
| POST | `/api/auth/logout` | deletes the session cookie → `{"ok": true}`; no auth required by design |
| POST | `/api/models/{id}/local-dir` | assign (or clear) a destination dir on a tracked HF record (`{"local_dir": path}` / `null`); validated like the add route (containment, reserved paths, must exist) + single-ownership 409; updates sync into it, make-hot seeds from it, delete removes it |
| POST | `/api/discovered/import` | track an existing on-disk model without downloading; for Civitai dirs a best-effort remote metadata fetch records version id + files so the update badge settles; for HF destination dirs pass `local_dir` (plus `repo_id`) |
| POST | `/api/discovered/import-all` | import every unmanaged on-disk model → 202 background job — `{"queued": true}` whenever the runner accepts (even for a fully-managed library; the job then logs its no-op summary and exits); refusals are `{"queued": false, "reason": "import already running"}` while a previous import-all still holds the key, or `503 {"error": "server is shutting down"}` when the JobRunner has shut down (server exiting — every queue route answers the same 503 envelope for "not accepting work") |
| POST | `/api/normalize-gguf` | create the `model.gguf` / `mmproj.gguf` / `draft.gguf` symlinks in every dir under `$MODEL_ROOT/gguf`; returns the per-dir summary (`{linked, unchanged, skipped, missing, dirs[]}`) |

Notes on the API:

- **Health is auth-exempt.** `/api/health` is reachable without credentials even when auth is on — it exposes nothing sensitive, so
  credential-less probes (the Dockerfile `HEALTHCHECK`, orchestrators) read a healthy app as up. In OIDC mode the `/api/auth/*` routes are
  likewise exempt by design (status is the pre-auth probe; login/callback are pre-authentication by nature; logout needs
  no auth by design).

- **Interactive docs are off.** `/docs`, `/redoc` and `/openapi.json` return 404: in open mode Swagger would be a click-playground for the
  destructive endpoints. This README documents the API instead.

- **Paths are validated.** `local_dir` must resolve under `$MODEL_ROOT` or `$HOT_MODEL_ROOT` (400 otherwise) and must not fall inside — or be an ANCESTOR
  of — hf-ui's reserved infrastructure paths (`$MODEL_ROOT/civitai`, the state dir, the cold HF cache, and the hot-side equivalents `$HOT_MODEL_ROOT/civitai` /
  `$HF_HOME_HOT`; rationale: `docs/design.md`). Records whose `local_dir` is refused by that policy refuse make-hot/unhot/delete until it is cleared
  (set-local-dir with `null`); the refusal never touches the record's own files. Changing a HOT record's `local_dir` is refused until
  unhot (unhot first — it removes the hot artifact derived from the old `local_dir` — then reassign); clearing it to `null` while
  hot stays allowed. `model_dir` on import must be an existing single directory directly under `$MODEL_ROOT/civitai`. Destructive operations
  additionally verify `realpath` containment before touching anything.

- **Concurrency**: operations on the same model are serialized (one job key per model); delete/hot/update refuse with 409
  while the model has a running job. The check-all job uses a nested 4-thread pool *inside* one of the two workers
  (per-model throttle: `HF_UI_CHECK_INTERVAL`) — acceptable at LAN scale, and the reason a single slow update-check can delay other queued
  jobs.

- **Repo names containing `--`**: the record-id ↔ cache-dir mapping is lossy for HF repo ids that themselves contain `--`
  (e.g. `a--b/c--d`) — such models may show "Unmanaged on disk" and their import can 409. Legal but rare on the Hub; the other
  sources are unaffected.

- **Revisions (HF)**: `revision` pins the record to a branch/tag/PR ref (e.g. `main-gs128`); downloads, make-hot verification and update
  checks all target THAT revision. One record per repo: re-adding the same repo at another revision 409s — delete + re-add
  to switch.

- **Failed delete**: if the delete job fails partway (e.g. a path guard refusal or an IO error), the record stays in `status: "error"`
  with the reason in `message`/`error` so the files are not abandoned untracked; fix the cause and retry DELETE.

## State file

`state.json` = `{"version": 1, "models": {<id>: <record>}}` — plain JSON, rewritten immediately on every mutation, atomically (temp file + `os.replace` + fsync) under a lock. You
can read and hand-edit it; records carry `source`, `repo_id` / `civitai_model_id`, `files[]`, `hot`, `status`, `note` (free-form user note; `null` = none), `remote_sha`,
`update_available`, etc. Both edges of the file are governed by ONE declarative table, `hf_ui/schema.py` (`FIELDS`): the **load** edge repairs
wrong-typed values to their declared defaults, backs a non-parseable file aside as `state.json.corrupt-<timestamp>.bak` instead of starting broken, and
keeps unknown keys verbatim; the **save** edge refuses unknown keys before anything mutates and drops wrong-typed remote
values rather than persisting them. Full heal policy: `docs/design.md`. The `version` field (currently `1`) is informational — surfaced,
not yet used for migrations.

## Audit log

hf-ui keeps a persistent task/audit log next to the state file: every user command (add, note, make-hot, delete, check,
import, ...), each background job's lifecycle (queued / started / finished / failed), and every record-field transition
(field, before → after value) is one JSONL line in `$MODEL_ROOT/.hf-ui/audit.jsonl` (env: `AUDIT_FILE`, rotation cap `HF_UI_AUDIT_MAX_BYTES` — past the cap the current generation
rotates to `audit.jsonl.1`, one generation kept on disk for manual inspection, never served). Each line carries **who** (the OIDC
`sub` claim — a verified token WITHOUT a `sub` claim is attributed to the sentinel `oidc-nosub`, never `anonymous` — the Basic username, or
`anonymous` in open mode), **what** (`kind` + `action`), **which record**, and the result; the UI's **Activity** panel tails it
incrementally, and because the file survives restarts it doubles as "what happened to my library" history. In a
genuinely multi-user OIDC deployment, note that `GET /api/audit` is readable by any authenticated principal (and by anyone who can
reach the port in open mode), so the log discloses every OTHER user's identity + actions — a documented design decision.
The log is best-effort: writes never raise into app code, and there is no per-line fsync — a crash at worst loses the
most recent events, never the library.

## Notes / limitations

- Civitai **anonymous** downloads work for public files; gated/restricted files need `CIVITAI_API_KEY`. If your network/region blocks
  anonymous downloads entirely, search/metadata still work and the download step reports the error in the model's `message`.

- The container runs as an unprivileged user: the build-time `hfui` user (uid 1000) by default, or any uid you pass at
  **runtime** with `docker run --user 10000:10000` / compose `user: "10000:10000"` — no rebuild needed (`/app` is world-readable; the entrypoint fixes up `HOME` + the
  bytecode cache for arbitrary uids). Bind-mounted model dirs must be writable by the EFFECTIVE uid either way (`--build-arg HFUI_UID=<your uid>`
  matches at build time instead).

- `record_size()` reports **cold/managed bytes only**; the hot copy size is `hot_size_bytes` (the UI shows `+ N hot`).

- **Hot artifact dirs are app-claimed:** the make-hot artifact dir (`$HOT_MODEL_ROOT/<path relative to $MODEL_ROOT>`) is claimed by construction — unhot / delete /
  clearing a `local_dir` rmtree's whatever sits there even if the record was never made hot; do not store unrelated data under
  `$HOT_MODEL_ROOT`.

- **Security pins:** `fastapi`/`starlette` and `pyjwt` are explicitly pinned for CVE fixes (HTTP request smuggling / auth bypass, and JWS
  `crit`-header handling) — each advisory, and the reason the pin stays explicit, is commented in `requirements.txt`.

- **Startup reconciliation / stop semantics:** the daemon-thread job pool lets `docker stop` exit promptly; busy-status records and
  stale `*.part` files are reconciled at boot (`docs/SECURITY.md`, "Stuck jobs").

- **Secret scrubbing:** the Civitai API key and the HF token are redacted out of errors before they reach state.json,
  responses, or the log (`docs/SECURITY.md`, "`CIVITAI_API_KEY` leakage").

- **Resumable Civitai downloads:** when a Civitai file download fails mid-stream, the partial `.part` file — plus a tiny `.part.meta`
  sidecar identifying the logical file — is **kept**, so the next attempt continues via HTTP `Range` from the last byte
  (multi-GB friendly). If the server ignores `Range` the download simply restarts. Stale `.part` files are swept at startup, so
  resume only works within one server lifetime.

- **Live updates (SSE):** in **basic-auth** mode the browser's `EventSource` cannot send an `Authorization` header, so the auth gate 401s `GET /api/events`
  and the browser closes it permanently — the UI then stays on its 5 s/15 s adaptive polling forever (open mode and OIDC
  mode both stream for free — the OIDC cookie is sent automatically by EventSource). The server caps live streams at 16
  per process (DoS guard) with a 503 envelope for overflowed subscribers; bounded queues drop slow subscribers (the next
  mutation or the 60 s safety-net poll heals the UI). Behind a buffering proxy set `proxy_buffering off;` on this location; full design: `docs/research-sse.md`.

## Tests

```bash
pip install -r requirements-dev.txt  # = requirements.txt + pytest, ruff, coverage, pytest-timeout, mypy, librt
python3 -m pytest tests/ -v          # offline suite, no network needed
python3 -m coverage run -m pytest -q tests/ && python3 -m coverage report
ruff check hf_ui/ tests/             # lint (repo standard: zero findings)
node --test "tests/frontend/*.test.mjs"  # frontend esc()/formatters pins (node:test)
```

CI (`.github/workflows/docker.yaml`) runs those gates plus `python -m mypy` (state-boundary type check), `npm ci` + `npm run lint:js`, and `npm run test:js:coverage` (the frontend pin run with a built-in
V8 coverage gate).

The suite is offline by design: the sources' HTTP sessions are monkeypatched where needed. Layout is layered:

- `tests/unit/` — pure unit tests (no HTTP client): state store (schema/concurrency), stats, sources, job runner, startup recovery,
  check-all semantics.

- `tests/api/` — API-level via `TestClient`: routes, auth/security gates, the poll-path performance guard.

- `tests/e2e/` — full-lifecycle tests with only the network boundary faked (the offline counterpart of `scripts/smoke_test.sh`).

The client-side `esc()` / `humanSize()` / `fmtDate()` helpers are pinned by `tests/frontend/helpers.test.mjs` (Node builtins only; it extracts the marked helper block from
`hf_ui/static/index.html` verbatim). Coverage is gated: `.coveragerc` enables branch coverage and sets `fail_under = 95`.

`scripts/smoke_test.sh` is intentionally **not** run in CI: it needs a live network, live Hugging Face / Civitai repos, and writes to the
hot cache — run it manually before releases.

## Development / smoke test

```bash
pip install -r requirements.txt
bash scripts/smoke_test.sh     # end-to-end against temp roots + live network
```

The smoke test uses `MODEL_ROOT=/tmp/hf-ui-test/models`, `HOT_MODEL_ROOT=/tmp/hf-ui-test/hot_models`, live Hugging Face + Civitai network, and cleans up after itself.

## License

hf-ui is licensed under the **GNU GPLv3** (see [LICENSE](LICENSE)).

    Copyright (C) 2026 L3tum
    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

