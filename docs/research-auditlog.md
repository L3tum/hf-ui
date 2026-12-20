# Research handoff: persistent task/audit log

Provenance: produced by a dedicated RESEARCH subagent (read-only exploration of
`hf_ui/server.py`, `hf_ui/jobs.py`, `hf_ui/workflows.py`, `hf_ui/state.py`,
`hf_ui/logbuf.py`, `hf_ui/config.py`, `hf_ui/auth.py`, `hf_ui/oidc.py`,
`hf_ui/reconcile.py`). The decisions below are the agent's confirmed calls,
backed by file:line evidence it verified against source. Items marked
OPEN are for the implementer to decide from source.

## Goal

A persistent task/audit log that lists **every executed command/task and every
changed value**, persisted across restarts. Must fit the app's "plain and
small on purpose" philosophy (FastAPI + JSON state file + one static
index.html; no database).

## Confirmed decisions

### 1. Storage
- **Format**: append-only **JSONL** (one line per event), recommended over
  alternatives by research (a second JSON state file would fight
  `StateStore`'s atomic-write semantics; JSONL append needs no read-modify-write).
- **Path**: `$MODEL_ROOT/.hf-ui/audit.jsonl` — the same directory that holds
  `state.json` (`config.py: STATE_FILE = _env("STATE_FILE", os.path.join(MODEL_ROOT, ".hf-ui", "state.json"))`).
  Note: `os.path.dirname(STATE_FILE)` is already in `config.reserved_model_paths()`
  (a model `local_dir` may never resolve there), so the audit file can't be
  clobbered by model operations.
- **Writer**: new module `hf_ui/audit.py`, thread-safe **open-per-write
  append** (open in append mode per write, write line, close — safe from FastAPI
  route threads, the 2 job worker threads, and logging threads, without a
  shared persistent fd). OPEN for implementer: whether to fsync per line
  (research leaned toward NOT fsyncing per line — audit is lower-stakes than
  the state file; document the choice).
- **Contract**: audit writes must NEVER raise into app code (same contract as
  `logbuf.RingBufferHandler.emit()`'s try/except-swallow).

### 2. Actor ("who")
- Resolved **at the auth middleware** (`hf_ui/auth.py`): set
  `request.state.actor` from the authenticated identity (HTTP Basic username /
  OIDC subject claim; verify exact claim semantics in `oidc.py`), with a
  sensible value for open/unauthenticated mode (e.g. `"anonymous"`).
- Then **threaded into job execution at enqueue time** (the
  `server.py._queue_model_job` path): route handlers capture the actor and pass
  it into the job function so job-thread emissions can attribute the user who
  triggered the job.

### 3. Emission points — ~14 SEMANTIC sites (NOT StateStore interception)
Research deliberately chose semantic emission points over instrumenting
`StateStore.update/upsert/remove` (which would emit raw "field changed" noise
without the command context). The ~14 sites:
- **Every state-changing route in `hf_ui/server.py`**:
  POST `/api/models` (add), PUT `/api/models/{mid}/note` (note before/after
  incl. clear→null), POST `.../hot` (make-hot), POST `.../unhot`,
  POST `.../local-dir`, POST `.../update`, POST `.../redownload`,
  DELETE `/api/models/{mid}`, POST `/api/models/{mid}/check-updates` (one),
  POST `/api/models/check-updates` (all), POST `/api/discovered/import`
  (single + import-all), POST `/api/normalize-gguf`.
- **Job lifecycle from `hf_ui/jobs.py`**: queued / started / finished / failed
  (with job kind + model id + result).
- **Record status transitions in `hf_ui/workflows.py`** where before/after
  values are actually available (e.g. `_persist_job_success`, `_settle_error`,
  `_apply_job_changes`, `_persist_sizes`) — implementer picks the sites where
  before/after is cheaply obtainable; "~14" is research's count, a few more or
  fewer semantic sites is fine if justified.

"Changed value" events record the specific field(s) changed with before and
after values (e.g. note text, hot flag, status transitions, recorded sha,
local_dir, sizes). OPEN: do NOT audit per-file Civitai progress messages
(`_report_progress`) — too chatty; those are log lines, not commands.

### 4. Entry schema (JSONL, one line per event — keep lines small)
```
ts        ISO timestamp
actor     user identity (or "anonymous")
kind      "api-call" | "job-lifecycle" | "state-change" | "system"
action    machine-readable verb, e.g. "model.add", "model.note.set",
          "job.started", "status.changed"
model     record id + display name (if applicable)
params    small dict of command parameters (may be empty)
changes   dict of field -> {before, after} (may be empty)
result    "ok" | "error" | "refused" (+ short error message if error)
job       job id (when applicable)
```
Implementer may refine field names but keep it minimal and consistent.

### 5. Retention / rotation
- Size cap via env var `HF_UI_AUDIT_MAX_BYTES`, **default 5 MiB**
  (research's proposed default, now adopted).
- On exceed: rotate current file to `audit.jsonl.1` (one generation), start a
  fresh `audit.jsonl`.
- **Read API exposes current generation only** (research's recommendation,
  now adopted); `audit.jsonl.1` remains on disk for manual inspection.

### 6. API
- **GET `/api/audit`** with cursor semantics **modeled on GET `/api/logs`**
  (read that route + `hf_ui/logbuf.py` first and mirror its integer `after`
  cursor pattern — the UI's Logs tab already uses exactly this polling
  contract). Return entries oldest→newest with a high-water cursor the client
  stores.
- Filters: keep minimal. OPEN for implementer: no filters at all, or a single
  trivial one (e.g. `kind` or `model`) only if it costs ~5 lines. Plain-and-small wins.
- **No clear/truncate endpoint** (default call): rotation handles growth;
  manual file editing is the escape hatch. Add one only if you can justify it
  in one sentence in your final report.

### 7. UI — "Activity" tab in `hf_ui/static/index.html`
- New tab following the existing **Logs tab pattern** (poll `/api/audit` with
  the cursor every ~4 s while the tab is visible; render entries as a compact
  list: time, actor, action + model, result, changed fields before→after).
- Plain vanilla JS consistent with the rest of the page; monospace for the
  entries list (matches the Logs tab).
- **Must work with plain polling** — SSE live updates are a sibling feature in
  flight (see docs/research-sse.md) and will be layered later; do not build
  SSE coupling into the tab.

### 8. Tests
Research planned **~13 unit tests**. Cover at least:
- `hf_ui/audit.py`: append, line format, rotation trigger (small cap via
  monkeypatched env/config), thread-safety smoke (concurrent appends from
  threads), never-raise on write failure (e.g. unwritable path).
- `GET /api/audit`: empty log, cursor semantics (`after` returns only newer
  entries, high-water advances), shape of entries after representative
  mutations (add model + note change + job lifecycle).
- Emission points: a few representative routes (add, note, delete) + one job
  lifecycle path assert the audit file contains the expected events with
  correct actor + before/after values.
- The coverage gate (`.coveragerc`: `fail_under = 95`, branch-inclusive on
  `source = hf_ui`) must stay green — every new branch in `audit.py` and the
  new route needs coverage.

## Config / env additions
- `HF_UI_AUDIT_MAX_BYTES` (default 5 MiB) in `hf_ui/config.py` following the
  existing `_env()` pattern (env captured at import time; tests monkeypatch the
  config module constants, not the process env — see the pattern in
  `tests/unit/test_round5_pins.py` / conftest).

## Risks / trade-offs (research)
- Append cost on every change: trivial at this app's mutation rate (dozens of
  writes per day, worst case check-all over a big library).
- Disk growth: bounded by the cap + one rotation generation (≤ ~10 MiB steady
  state).
- Sensitive data: user notes / model paths land in the audit file — same
  trust level as `state.json` (which already stores notes); the file sits in
  the same directory, same exposure. Accepted — and since this fix cycle
  the exposure claim is ENFORCED, not assumed: `hf_ui/audit.py`'s
  `record()` creates every fresh generation with mode 0600 AT OPEN TIME
  (`os.open(..., _FILE_MODE)` — no chmod-after-the-fact window where a
  brand-new `audit.jsonl` would be umask-readable), and a pre-existing
  world-readable generation (one created before the fix, or by hand) is
  tightened on the next append: the WORLD bits are cleared while owner and
  GROUP bits are deliberately left alone (a deliberate 0640 for a group
  log-shipper survives; a 0600 file is never re-chmod-ed). Pinned by
  `tests/unit/test_audit.py`:
  `test_new_audit_file_is_0600_under_a_permissive_umask`,
  `test_pre_existing_world_readable_file_is_tightened_on_next_append`,
  `test_tightening_never_chmods_a_0600_file`.
- Ordering: single-writer-per-line append with open-per-write is effectively
  ordered for a single process; the app is single-process by design (verify in
  `__main__.py`/README).
- Multi-user "who" attribution relies on the actor threading decision above —
  job events carry the enqueuing user, not the worker thread identity.
