# Research spec: SSE live updates

Provenance: produced by a dedicated RESEARCH subagent (read-only exploration of
`hf_ui/static/index.html`, `hf_ui/server.py`, `hf_ui/jobs.py`, `hf_ui/state.py`,
`hf_ui/logbuf.py`, `hf_ui/auth.py`, `hf_ui/oidc.py`, `tests/conftest.py`).
Design decisions below were verified against source with file:line evidence.
Where the spec defers a detail to implementation, it says so explicitly.

Repo: `/home/tom/workspace/hf-ui` — FastAPI + JSON-state model download manager
(HF + Civitai). Single static frontend `hf_ui/static/index.html` (~1251 lines
vanilla JS). Auth: HTTP Basic **or** OIDC (or open mode). Python 3.12/3.13;
pinned deps `fastapi==0.165.0`, `starlette==1.10.0` (explicit pin ≥1.0.1 for
CVE-2026-48710), `uvicorn==0.30.0`, `httpx==0.29.0`, `anyio==4.16.0`.

---

## 1. Frontend map — how the UI learns about state today

All in `hf_ui/static/index.html`:

| Mechanism | Where | Behavior |
|---|---|---|
| `refresh()` | line 759 | Full `GET /api/models` (via `api()` wrapper, line 670) → `render()`. Self-rescheduling via `scheduleRefresh()` (line 754) with adaptive interval `POLL_ACTIVE_MS = 5000` / `POLL_IDLE_MS = 15000` (lines 519–525, `pickPollIntervalMs(changed)`): 5 s while the payload keeps changing, 15 s when idle. Guards: `refreshing` in-flight flag (line 750), `document.hidden` defers to a later tick (line 760), `lastRenderKey` JSON comparison skips re-render when payload unchanged (lines 776–782). |
| Post-action `refresh()` calls | lines 919, 958, 981, 988, 997, 1056, 1077, 1109, 1120, 1135, 1176 | Every user action (add model, confirm candidate, delete, hot/unhot, local-dir, note save/clear, import, import-all, update/redownload, normalize-gguf) fires a manual `refresh()` immediately after the mutating API call. |
| `pollLogs()` | lines ~1216–1227 | `GET /api/logs?after=${lastLogSeq}` every **4000 ms** via `logsTimer = setInterval(pollLogs, 4000)` (line 1232), started lazily when the Logs panel is first shown; idles out via hidden-panel guard (line 1218). Seq cursor `lastLogSeq` dedupes; `-1` sentinel means "resync" after clear-view (line 1240). `appendLogEntries()` (line ~1208) appends `ts level src: msg` lines, caps the view at 2000 lines, auto-scrolls only when the user is within 40 px of the bottom. |
| `probeAuthStatus()` | line 836 | One-shot `GET /api/auth/status` at page load (not polled). Sets `_authMode` ("oidc"\|"basic"\|"open", starts "pending") which drives the 401 handling policy in `api()` (`onUnauthorizedAction`, line 588). |
| Toast timer | line 647 | `setTimeout(…4000)` cosmetic hide — not state. |

There is **no other** `setInterval`/`setTimeout`/`fetch` state-learning path, and
**no existing EventSource** anywhere in the repo.

### What users wait for today, and what SSE improves

- **Download/job finishing** (status `downloading`/`updating` → `done`/`error`,
  final `message`): today ≤ ~5 s latency while the adaptive poll is in "active"
  cadence; worse when the tab is hidden (`refresh()` defers while
  `document.hidden`). **SSE: immediate.**
- **Per-file progress updates** (Civitai `downloading X (i/n)...` via
  `workflows.py:182` `st.update(record_id, message=...)`, one per file — Civitai
  progress is per-file, not per-chunk; HF downloads emit no progress callback at
  all): today up to one 5 s poll tick of lag. **SSE: immediate.**
- **Status flips from OTHER tabs or API clients** (two browser tabs: a job
  started in tab A appears in tab B only on tab B's next poll tick; queued-jobs
  visibility with max-2 concurrency): today 5–15 s. **SSE: immediate.**
- **New log lines** in the Logs tab: today up to 4 s. **SSE: immediate
  (batched ~0.5–1 s).**
- **Check-all / import-all progress** (per-record `last_update_check`/
  `update_available` badge flips, discovered-panel changes): these mutate records
  through `StateStore.update()/upsert()` anyway, so they're covered by the same
  "record changed" event. **SSE: immediate.**
- **Not improved meaningfully:** nothing else — the UI has no other asynchronous
  state sources. Every state change in the app funnels through `StateStore`
  mutation methods or the log ring buffer (verified below), so two event kinds
  cover the whole UI.

---

## 2. Backend state-change points + threading model

### The threading model (decisive for the publisher)

- **Event loop**: uvicorn's asyncio loop (`__main__.py` line ~117:
  `uvicorn.run("hf_ui.server:app", host=…, port=…)` — default settings, **no
  SSE-specific uvicorn configuration exists or is needed**; SSE is just a
  long-lived `StreamingResponse`).
- **Worker threads**: `jobs.JobRunner` (`hf_ui/jobs.py`) — 2 daemon threads
  (`max_workers=2`, line 17), `queue.Queue`-fed (`submit()`, line 74). Job bodies
  (`workflows.job_download/job_make_hot/job_delete`, etc.) run in these threads
  and mutate state via `st.update()/upsert()/remove()`.
- **Anyio thread pool**: every FastAPI route in `server.py` is a synchronous
  `def` handler (e.g. `add_model` line 570, `set_note` line 656, `check_one`
  line 978, `import_discovered` line 1048) → FastAPI runs them in anyio's
  worker-thread pool → **also off the event loop**.
- **Logging threads**: `RingBufferHandler.emit()` (`logbuf.py`) can be called
  from ANY thread that logs (`hf_ui.*` loggers).

So the publisher is called from ≥3 kinds of non-loop threads. **It must be
thread-safe.**

### Decision: simplest correct mechanism

**Per-subscriber bounded `asyncio.Queue` + `loop.call_soon_threadsafe()` for
cross-thread delivery.**

- `publish(event)` (callable from any thread): if `_loop` is bound and
  subscribers exist, for each subscriber queue call
  `loop.call_soon_threadsafe(_try_put, q, event)`; `_try_put` does
  `q.put_nowait(event)` on the loop thread and increments a drop counter on
  `asyncio.QueueFull` (slow-subscriber policy: **drop**, never block the
  publisher — events here are near-idempotent "state changed, refetch"
  notifications; the UI's next event or its periodic safety-net poll catches up).
- The API is `call_soon_threadsafe` (there is no `call_soon_threaded` in
  asyncio). Subtleties handled: (a) it is safe from any thread **including the
  loop thread** (it just schedules); (b) it raises `RuntimeError` if the loop is
  closed (lifespan shutdown race) → wrap in `try/except RuntimeError: pass` —
  publish must never raise, because it is called from
  `logging.Handler.emit()` and from state mutations on the shutdown path;
  (c) before loop binding (publish at import/startup before lifespan) → no-op,
  which is harmless (no subscribers exist yet; the UI full-refreshes on load).
- **Loop binding**: `events.bind_loop(asyncio.get_running_loop())` called at the
  top of `_lifespan()` startup in `server.py` (line ~152–177: startup runs
  `run_startup_reconciliation()` then creates the lifespan-scoped `runner`);
  unbind (`loop = None`) at the end of lifespan shutdown, after
  `runner.shutdown(wait=False)`. This is the natural seam: the lifespan already
  brackets "event loop is alive" for the rest of the process.
- **Rejected alternatives** (for the spec's rationale section): unbounded
  shared `queue.Queue` + a poller task (blocks a thread or needs `to_thread` per
  read — more moving parts); `threading.Event` per subscriber (busy-wake
  latency, no natural async integration); `asyncio` primitives only without
  `call_soon_threadsafe` (not thread-safe).

### Instrumentation points — exactly TWO (this is the "plain and small" win)

**Point A — `StateStore` mutations (`hf_ui/state.py`):**
- `upsert()`: mutates under `self._lock`, then `self._save()` (fsync'd atomic
  write).
- `update()`: mutates + deep-copies under lock, then `self._save()`, returns the
  new record.
- `remove()`: pops under lock, then `self._save()`.

All **record mutations in the whole app go through these three methods** —
complete call-site map (grep-verified): `add_model.py:296` (upsert on add),
`discovery.py:304` (upsert in `settle_imported`), `reconcile.py:39` (startup
reconcile `st.update`), `update_checks.py:98` (`check_record` badge/throttle
writes — called from sync route AND from the check-all job thread),
`workflows.py:76` (`_persist_sizes`), `workflows.py:108`
(`_apply_job_changes`), `workflows.py:130` (`_persist_job_success`),
`workflows.py:149` (`_settle_error`), `workflows.py:164` (job start status set),
`workflows.py:182`/`296` (per-file progress via `_report_progress`),
`workflows.py:283` (make-hot start), `workflows.py:347` (delete start),
`workflows.py:359`/`385` (`st.remove`).

**Instrument after `self._save()` returns** (= "state is durable") → emit
`{type: "model", id: <record id>, status: <new status>}`. For `update()`, `mid`
is the store key and the returned record carries the new status; for
`upsert()`, `record["id"]`; for `remove()`, emit `{type: "model", id: mid,
status: null}` (record gone — the UI's next `refresh()` will re-render without
it).

**Why not instrument `jobs.py`**: job queued/started/finished/failed is *fully
subsumed* by record status flips (`pending→downloading→done/error` are all
`st.update` calls in `workflows.py`), and the two job keys that have no record
status (`check-all`, `import-all`) don't need UI push — their visible effects
are per-record updates (model events) and the user's own post-click
`refresh()`. Emitting job-lifecycle events would double-report every status
change. **Deliberately no `jobs.py` instrumentation.**

**Point B — `RingBufferHandler.emit()` (`hf_ui/logbuf.py`):** after appending
`{seq, ts, level, src, msg}` to `_buf` under `_lock`, hand the same entry dict to
the event bus (`events.enqueue_log(entry)` — the entry is immutable after
append, so no copy needed). `emit()` already has the "logging must never raise
into the app" contract (its existing `try/except: return`), so the bus enqueue
must honor the same (the bus's `publish()` is exception-swallowing by design).

Log volume estimate: log lines are app `log.info/error/warning` calls only (the
ring buffer mirrors the `hf_ui` logger — tqdm/huggingface_hub progress bars do
**not** go through it). Volume is modest (one line per file download
start/end, job start/finish, check results). **Batch on the server side**:
accumulate log entries and flush as one `logs` event per ~500 ms window or when
a batch reaches ~50 entries (whichever first).

### `StateStore` mutation rate = event rate (good news)

`update()` docs confirm the old coalescing machinery was deliberately removed —
"every write is immediate and durable" — so each `st.update()` = one event.
Worst realistic burst: check-all over a library of dozens of models = dozens of
events in a row; a subscriber queue of 128–256 events absorbs that easily.

---

## 3. Auth investigation (`hf_ui/auth.py` + `hf_ui/oidc.py`) — EventSource
cannot set headers

### The gate (`auth_middleware`, `auth.py`)

- Exempt paths: `/api/health`, `/api/auth/*` only. Everything else is gated.
- **Open mode**: passes through.
- **Basic mode** (both `HF_UI_USERNAME`+`HF_UI_PASSWORD` set, OIDC not
  configured): compares `Authorization: Basic …` with `hmac.compare_digest`
  against an expected header computed **per request** from config attrs
  (monkeypatchable in tests). Mismatch → `401 {"error":
  "authentication required"}` + `WWW-Authenticate: Basic realm="hf-ui"`.
- **OIDC mode** (all three `HF_UI_OIDC_*` set): a verifying
  `hfui_oidc_token` cookie authenticates (cookie = raw IdP-signed id_token,
  verified against JWKS with TTL cache — `oidc.py` `verify_id_token`); Basic
  header also accepted as escape hatch. Unauthenticated non-`/` path → `401` +
  `WWW-Authenticate: Bearer`.
- OIDC session cookie attributes (`oidc.py` callback): `httponly=True,
  samesite="lax", path="/", secure=<scheme=="https">`, `max_age` = token
  lifetime. **Same-origin cookie → automatically sent by EventSource.**

### What "EventSource can't set headers" means for Basic auth — findings

1. **Spec-level behavior** (WHATWG HTML standard §9.2): if the EventSource
   response status is not 2xx **or** Content-Type is not `text/event-stream`,
   the user agent "fails the connection": `readyState = CLOSED` + `error` event,
   and **"it does not attempt to reconnect"**. Network failure (vs. HTTP
   failure) is different: the UA re-establishes indefinitely, firing `error`
   each time, waiting the reconnection time (default ~3 s, settable via the
   stream's `retry:` field), sending `Last-Event-ID` if events carried `id:`
   fields.
2. **App-local observed behavior** (`index.html` R8-SecF3 note): the app's
   authors observed that **the browser's page-load Basic challenge is NOT
   replayed on fetch() calls** — which is why the UI builds its own in-memory
   `Authorization` header (`_authHeader`) via its own `prompt()` flow on first
   401. Since EventSource can't attach that header either, in Basic-auth
   deployments the SSE request arrives unauthenticated → gate 401s → per spec
   (1) the EventSource closes permanently and the client's `onerror` sees
   `readyState === CLOSED` → deterministic fallback signal.
3. **Browser variability**: some browser versions attempt the native Basic
   prompt on challenged subresource connections. The design therefore
   **must not depend on credentials being replayed**; it only needs the
   401→CLOSED→fallback path to be clean, which it is per spec. (If a browser
   does replay cached page-load credentials, SSE incidentally works in Basic
   mode too — pure upside, no design dependency.)

### Recommendation — ONE primary path + fallback

**Primary path: same-origin `EventSource("/api/events")` with NO dedicated SSE
auth mechanism.**
- **Open mode**: works out of the box (gate passes through).
- **OIDC mode**: works out of the box — the `hfui_oidc_token` cookie is sent
  automatically on same-origin EventSource GETs; the gate's cookie verification
  accepts it. Zero extra work.
- **Basic mode**: the request arrives without `Authorization` → 401 →
  EventSource permanently closes → client falls back to polling. If a browser
  happens to replay cached credentials, it works — bonus, not a dependency.

**Fallback: the existing polling paths, re-enabled deterministically when SSE is
unavailable** (see §6 client design). This is the documented fallback for
Basic-auth deployments and for any deployment behind a proxy that mangles
streaming.

**Rejected options (with rationale, per the app's "plain and small"
philosophy):**
- **Short-lived signed ticket/token in query param** (UI would fetch a ticket via
  its existing Basic-header `api()` flow, then open
  `EventSource("/api/events?token=…")`): would need a NEW signing secret (the
  app has none — no token machinery exists anywhere), a new endpoint, token
  verification, client re-mint/reconnect logic, and would leak a live
  credential into access logs / proxy logs / `Referer` headers. The app
  deliberately keeps secrets out of persistent stores and URL surfaces
  (memory-only `_authHeader`). Not worth it for the minority Basic-auth case
  whose users already get a fully functional polling UI.
- **Reject SSE behind Basic auth with an explicit 501**: functionally identical
  to letting the existing gate 401 it (EventSource treats any non-2xx
  identically). Keep the gate as the single decision point — no special-case
  code.
- **Reject SSE entirely (polling only)**: loses the whole feature in the two
  modes that work for free.

**Security note**: `/api/events` is **not** auth-exempt — log lines can carry
sensitive paths (same reasoning as the `/api/logs` docstring), so the stream is
gated like every other `/api` route. In open mode anyone on the LAN can open
streams → bounded by the max-subscriber cap (§4) and the bounded per-subscriber
queues.

---

## 4. Event bus design (new module `hf_ui/events.py`)

```
subscribe() -> (sid, asyncio.Queue)     # called from the SSE route (loop thread)
unsubscribe(sid) -> None                # called from the stream generator's finally
publish(event: dict) -> None            # thread-safe; called from worker threads,
                                        # anyio pool threads, and logging.emit()
enqueue_log(entry: dict) -> None        # feeds the batched log stream
bind_loop(loop) / unbind()              # called from _lifespan start/stop
subscriber_count() -> int               # test/ops hook
```

- **Subscriber storage**: `dict[sid -> asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_MAX)]`
  (recommend 128–256) + `threading.Lock` (same idiom as `state.py`'s RLock,
  `logbuf._lock`, `oidc._state_store_lock`).
- **Max subscribers**: cap at e.g. **16 per process** (DoS guard for open-mode
  LAN deployments; browsers open one stream per tab and a user realistically
  has 1–3 tabs). On overflow: refuse the new subscription — at the HTTP level,
  the route returns a 503 envelope (or immediately closes the stream after
  sending a terminal event); simplest is checking the cap in the route before
  creating the StreamingResponse.
- **Slow subscriber**: when a subscriber's queue is full, **drop the new event**
  and increment a per-process drop counter (log at most once at debug).
  Rationale: events are "dirty-flag" notifications whose payload is
  regenerable by the UI's next full fetch; unbounded buffering risks memory
  growth from a wedged client, and backpressure would stall the event loop
  fan-out. Dropped model events cost ≤ one missed UI tick (the next mutation or
  the safety-net poll heals); dropped log batches cost a few lines, healed by
  the client's `after`-cursor resync on reconnect (the ring buffer retains
  1000 lines).
- **Cleanup on disconnect** (three layers, each suffices):
  1. **starlette-level**: `StreamingResponse.__call__` runs the body stream with
     a disconnect listener that cancels the streaming task when the client goes
     away → the async generator is closed → its `finally:` runs →
     `unsubscribe(sid)`.
  2. **Heartbeat-level belt & braces**: each iteration of the stream generator
     (every event or every heartbeat tick) checks
     `await request.is_disconnected()` → `break` out of the loop → `finally` →
     unsubscribe. Bounds worst-case cleanup latency to one heartbeat.
  3. **Process-level**: lifespan unbind sets `_loop = None`; any in-flight
     publish becomes a no-op.
- **`publish()` must never raise** (called from `logging.Handler.emit()` and
  from state mutations that run during shutdown).

### Event catalog (minimal set)

| Event | Shape | Fired from |
|---|---|---|
| `model` | `{"type": "model", "id": "<record id>", "status": "<status>"}` (status `null` on remove) | `StateStore.upsert/update/remove` after `_save()` |
| `logs` | `{"type": "logs", "entries": [{seq, ts, level, src, msg}, …], "last": <high-water seq>}` — batched ≤50 entries, flushed every ≤500 ms | `RingBufferHandler.emit()` |
| heartbeat | SSE comment `: keepalive` every **20 s** (under nginx's default `proxy_read_timeout` 60 s; WHATWG authoring notes recommend ~15 s) | stream generator |
| (initial) | `retry: 3000` field + an opening comment line | stream generator on connect |

**No separate `job-started`/`job-finished` events** — subsumed by `model`
status events (see §2). **No `id:` fields / Last-Event-ID replay** — on
(re)connect the client does a full `refresh()` + log-cursor resync instead;
rationale: the full `/api/models` payload is KB-scale (dozens of records), so a
full refetch after reconnect is cheaper to build correctly than a replay
buffer, is idempotent by construction, and survives process restarts (replay
state would be lost on restart anyway, making replay semantics partial and
confusing).

### SSE endpoint (in `hf_ui/server.py`, next to the other routes)

```
@app.get("/api/events")
async def events(request: Request):
    # 503 envelope if subscriber cap hit
    sid, q = events_mod.subscribe()
    async def gen():
        try:
            yield "retry: 3000\n\n"
            while True:
                if await request.is_disconnected(): break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=HEARTBEAT_SECONDS)
                    yield format_sse(ev)          # "data: {...}\n\n"
                except asyncio.TimeoutError:
                    # flush any pending log batch too, else:
                    yield ": keepalive\n\n"
        finally:
            events_mod.unsubscribe(sid)
    return StreamingResponse(gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
```

- `media_type="text/event-stream"` is REQUIRED — per spec the UA fails the
  connection if Content-Type isn't `text/event-stream`.
- `X-Accel-Buffering: no` disables nginx response buffering **for this
  response only** without config changes.
- Route is `async def` (must be — it awaits the queue); runs on the event loop;
  passes through the existing auth middleware and CSRF middleware untouched
  (GET is not CSRF-guarded; the guard only covers POST/PUT/DELETE).
- **No uvicorn configuration change needed** (verified: `__main__.py` uses
  defaults; uvicorn has no response-timeout that would kill a streaming body).

---

## 5. Client-side design (`index.html`)

- **Open the stream at page load** (next to `probeAuthStatus(); refresh()` at
  page init), but **only when `_authMode !== "basic"`** — the mode probe is
  best-effort and starts "pending", so wait for the probe to resolve before
  deciding (the probe is a fast same-origin GET that fires at load in
  parallel).
- **EventSource lifecycle**:
  - `onopen` → set `sseAlive = true`; **call `refresh()` once** (full refetch
    heals any events missed while disconnected — this is the
    reconnect-catch-up mechanism replacing Last-Event-ID).
  - `onmessage` → `JSON.parse(data)`; `type === "model"` → coalesced
    `refresh()` (the existing `refreshing` flag already collapses overlapping
    calls — if a refresh is in flight, the event is effectively skipped and the
    next event/safety-net tick catches up); `type === "logs"` →
    `ingestLogBatch(entries, last)` — the ONE append gate shared with
    `pollLogs()` (**as-built correction, Bugs LOW-2**: this spec claimed
    sharing the cursor made “double-appending impossible by construction —
    the cursor only ever advances”, and that exact claim was the bug: each
    path read the cursor BEFORE its `await` and committed it after, so a
    poll still in flight when the stream opened re-appended rows the stream
    had already painted). The shared seq cursor `lastLogSeq` is now
    consulted AT APPEND TIME by the pure `takeSeqStream()`: a batch keeps
    only rows whose seq is above the cursor as it is NOW, and the cursor
    advances as a MAX (a stale response can never rewind it and re-admit
    drawn rows); `pollLogs()` additionally stands down while `sseAlive`,
    and decides what it may render after its own `await`. Pinned by
    `tests/frontend/glue.test.mjs` (interleaved poll/SSE against a real
    cursor) + `tests/frontend/helpers.test.mjs` (`takeSeqStream` arms).
  - `onerror` → inspect `readyState`: `CONNECTING (0)` = mid-reconnect, the
    browser auto-retries (spec behavior) — keep waiting; `CLOSED (2)` =
    terminal failure (server returned non-2xx, e.g. Basic-mode 401, or we closed
    it) → **fall back to polling permanently**: set `sseAlive = false`, ensure
    the adaptive models poll chain is running (it always is — `refresh()`
    self-reschedules), and if the Logs panel is visible the existing 4 s
    `logsTimer` resumes doing real work (gate `pollLogs()` on `!sseAlive` so
    both mechanisms never append simultaneously).
  - **Watchdog against half-open/reconnect-storm**: after N consecutive `error`
    events without an `open` (recommend 3, ≈9 s at the default 3 s reconnection
    time), call `es.close()` and enter the polling fallback — EventSource never
    gives up on network errors by itself, and a server that is down shouldn't
    be re-polled by the browser forever in the background.
- **Avoiding double updates** (the explicit requirement):
  - Models: `refresh()` is already deduplicated three ways (`refreshing`
    in-flight guard, `lastRenderKey` no-change skip, `document.hidden`
    deferral). With SSE alive, **relax the adaptive poll to a coarse safety
    net** (while `sseAlive`, run `refresh()` on a fixed 60 s timer instead of
    the 5 s/15 s adaptive chain; on SSE death, resume the exact current
    adaptive behavior). This removes steady-state redundant GETs while keeping
    a self-heal path if the SSE stream silently dies.
  - Logs: seq-cursor dedup (SSE batches carry the same `seq` values from the
    same ring buffer that `GET /api/logs?after=` serves).
  - Post-action `refresh()` calls stay unchanged — they remain correct and
    cheap with the guards.
- **Hidden tabs**: EventSource's network stream is not subject to tab-timer
  throttling, so the connection stays alive while hidden; the server side just
  buffers (then drops per §4). On `visibilitychange` → visible, call
  `refresh()` once (cheap resync after any drops). No special close/reopen
  needed.
- **Basic-mode UX**: identical to today (browser page-load prompt + UI
  prompt-flow + adaptive polls) — the SSE layer simply never starts. Document
  this in the README.

---

## 6. Test plan (existing pytest setup)

Fixture context (`tests/conftest.py`): `client` = `with TestClient(app) as c` —
**context-managed, so lifespan startup/shutdown runs** (the ASGI app executes on
an anyio portal thread's event loop; `events.bind_loop()` therefore binds to
that loop during tests). Tests run in **open auth mode** by default (conftest
pops `HF_UI_USERNAME`/`HF_UI_PASSWORD`/OIDC vars). `temp_store`/`_clean_state`
fixtures install a fresh `StateStore` per test. `pytest.ini`:
`--timeout=30 --timeout-method=thread` (hang protection for streaming tests).
**Coverage gate**: `.coveragerc` `fail_under = 95` with branch coverage on
`source = hf_ui` — the new `events.py` module and its branches must be tested
(drop path, cap path, unbound-loop path, subscribe/unsubscribe).

New file `tests/api/test_sse_events.py` (+ optionally pure-asyncio unit tests
in `tests/unit/test_events_bus.py`):

1. **Event format + live delivery**: `with client.stream("GET",
   "/api/events") as r:` (httpx 0.29 streaming; TestClient supports
   `iter_lines()`); assert `r.status_code == 200` and
   `Content-Type: text/event-stream`. From the **test thread** (off-loop,
   exercising the real `call_soon_threadsafe` path):
   `state_mod.store().upsert(new_record(id="sse-test", …))` → expect a
   `data: {"type": "model", "id": "sse-test", "status": …}` line within the
   timeout; `logging.getLogger("hf_ui.test").info("sse probe line")` → expect a
   `logs` batch containing that entry with its `seq`. Assert the wire format
   (`data: ` prefix, blank-line event terminator).
2. **Heartbeat**: monkeypatch the module's `HEARTBEAT_SECONDS` to ~0.2 s; with
   no events pending, assert a `: keepalive` comment line arrives within ~1 s.
3. **Disconnect cleanup**: open stream, read one event, close the stream
   context, briefly wait, assert `events_mod.subscriber_count() == 0`.
   (Caveat to verify empirically: whether httpx's ASGITransport delivers
   `http.disconnect` on stream close — if not, the deterministic variant is a
   unit test that drives the generator directly with a fake
   `request.is_disconnected()` returning True and asserts the `finally`
   unsubscribes.)
4. **Auth gate**: set `config.HF_UI_USERNAME`/`config.HF_UI_PASSWORD`
   (monkeypatch config attrs — the gate computes the expected header per
   request, so config-attr monkeypatching works) → unauthenticated
   `GET /api/events` (plain `client.get`, not stream) → assert **401**
   `{"error": "authentication required"}` + `WWW-Authenticate: Basic
   realm="hf-ui"`; and the same request WITH a valid `Authorization: Basic …`
   header → 200 stream start. This pins "SSE gets the same gate treatment as
   every other /api route, no exemption".
5. **Subscriber cap**: subscribe until the cap, assert the next subscription is
   refused (or the HTTP-level variant: the N+1-th concurrent stream gets the
   503 envelope).
6. **Slow-subscriber drop**: create a subscriber with a tiny queue (or fill its
   queue without consuming), publish beyond capacity from another thread,
   assert no exception escaped and the drop counter advanced.
7. **No-publish-before-loop** (branch coverage): call
   `events_mod.publish({...})` with `_loop` unbound → no exception, no effect.

The node `--test` suite (`package.json` exposes `lint:js` via
`scripts/lint-js.mjs`) runs marked "pure-helpers" and "glue" blocks with
fetch/window shims — if SSE client logic is placed in marked blocks, it can be
pinned there too, but the browser-only `EventSource` parts are lint-only (the
existing pattern for browser-API glue).

---

## 7. Risks, operational concerns, external facts

1. **Proxy buffering (nginx)**: `proxy_buffering on` is the default → SSE
   events would arrive in bulk. Mitigated by the response header
   `X-Accel-Buffering: no` the server sends (nginx honors it per-response);
   deployments that strip response headers need `proxy_buffering off;` in the
   SSE location + `proxy_read_timeout` ≥ heartbeat×2. **Caddy needs nothing.**
   Document both in the README.
2. **Per-origin HTTP/1.1 connection limit (~6 in browsers)**: each SSE stream
   holds one connection; with many tabs, remaining same-origin requests queue
   behind them. At this app's scale (1–2 tabs) it's not a problem; noted in the
   spec. HTTP/2 behind a proxy sidesteps it entirely.
3. **`document.hidden` + server drops**: hidden-tab subscribers' queues fill →
   server drops events → on re-show the client does one `refresh()` + log
   cursor resync. Bounded cost by design.
4. **Restart semantics**: process restart kills all streams; browser
   EventSource auto-reconnects; `retry: 3000` keeps the first retry prompt; the
   `onopen` full-refresh heals state; no replay needed.
5. **TestClient streaming**: `client.stream()` works with starlette's
   TestClient (httpx ASGITransport); the 30 s pytest timeout guards against a
   hung generator. The generator's `asyncio.wait_for(q.get(), timeout=…)`
   guarantees periodic yields, so no test can deadlock indefinitely waiting for
   a line.
6. **Coverage gate (95%, branch-inclusive)**: every new branch in `events.py`
   (loop-unbound, cap-exceeded, queue-full-drop, disconnect-break,
   RuntimeError-swallow) needs at least one test — planned above.
7. **No new external dependencies**: SSE uses only the stdlib (`asyncio`,
   `queue`, `threading`) + starlette's existing `StreamingResponse`. Nothing
   added to `requirements.txt`.

---

## 8. Potential conflicts / blockers

- **None blocking.** No existing SSE/event code to collide with. The only
  "conflicts" are deliberate:
  - (a) Basic-auth deployments get polling-only live updates (documented, not a
    regression — today's behavior);
  - (b) the adaptive 5 s/15 s poll chain's constants (`POLL_ACTIVE_MS`/
    `POLL_IDLE_MS`, `pickPollIntervalMs`) are pinned by the node --test suite —
    the SSE-alive relaxation must be implemented as new constants/logic without
    changing the pinned pure-helper contract (or by extending the marked blocks
    deliberately);
  - (c) `state.py`'s `_save()` contract ("every update()/upsert()/remove() still
    returns only after its state is on disk") must be preserved — publish
    happens **after** `_save()`, never inside the lock, so the store's
    durability contract is untouched;
  - (d) `logbuf.emit()`'s "never raise" contract is preserved by the bus's
    exception-swallowing `publish()`.

Key integration seams, precisely:
- New module `hf_ui/events.py` (bus; imports only `asyncio`, `threading`,
  `itertools`, `logging` — no dependency on other hf_ui modules, keeping the
  layering clean: `state.py` and `logbuf.py` import it, `server.py` imports
  it).
- `hf_ui/state.py`: one `events.publish(...)` call at the end of each of
  `upsert()`/`update()`/`remove()` (after `_save()`).
- `hf_ui/logbuf.py`: one `events.enqueue_log(entry)` call in
  `RingBufferHandler.emit()` after the `_buf.append(...)`.
- `hf_ui/server.py`: `_lifespan()` startup → `events.bind_loop(asyncio.get_running_loop())`;
  `_lifespan()` shutdown → `events.unbind()`; new `GET /api/events` route
  (async def, StreamingResponse, `text/event-stream`,
  `X-Accel-Buffering: no`).
- `hf_ui/static/index.html`: EventSource lifecycle + fallback logic in the glue
  layer; SSE-alive safety-net timer; `pollLogs()` gated on SSE state;
  `visibilitychange` resync.
