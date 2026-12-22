// Round-13 review (Test M1 + Arch Minor-1): the frontend GLUE layer —
// api()'s fetch/rejection handling + 401-retry loop, refresh()'s poll
// scheduler + pollAccepts() gate — was linted but NEVER executed by
// any test: the suite only ran the pure-helpers block. A regression
// that stopped calling pollAccepts() — or passed the wrong status —
// kept the entire suite green, and part of the stored-XSS/auth model
// rests on this glue behaving.
//
// HOW IT WORKS
// ------------
// index.html marks the glue layer with the hf-ui:begin-glue /
// hf-ui:end-glue markers (from `function toast` through the end of
// `probeAuthStatus()` — the mode probe is glue because it owns the
// _authMode state). This harness extracts that block together with the
// pure-helpers block it depends on and evaluates both in ONE
// `new Function(...)` scope, supplying shims for everything the glue
// touches at run time:
//   fetch(path, opts)      -> test-configurable: return a fake
//                             Response or THROW (the rejection path)
//   prompt()               -> queued answers (null = cancelled);
//                             every call increments state.promptCalls
//   document               -> { hidden: false, getElementById,
//                             createElement } (createElement serves
//                             renderAuthArea()'s Sign in / identity
//                             elements when a probe resolves)
//   window                 -> { location: { href } } — the OIDC
//                             401 branch sets window.location.href;
//                             the harness reads it back through
//                             state.windowLocationHref
//   render()               -> records calls
//   $(id)                  -> fake element bag (toast text capture)
//   setTimeout/clearTimeout-> record only (no real timers: refresh's
//                             self-rescheduling must not schedule a
//                             real 5 s timer into the test process)
// lastData is passed as a parameter binding, so the glue's
// `lastData = data` commit is observable from the test afterwards.
//
// Zero dependencies (Node builtins only) — same invariant as
// helpers.test.mjs. Run: node --test "tests/frontend/*.test.mjs"

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const html = readFileSync(new URL("../../hf_ui/static/index.html", import.meta.url), "utf8");

const pureBlock = html
  .split("/* hf-ui:begin-pure-helpers */")[1]
  .split("/* hf-ui:end-pure-helpers */")[0];
const glueBlock = html
  .split("/* hf-ui:begin-glue */")[1]
  .split("/* hf-ui:end-glue */")[0];
assert.ok(
  pureBlock && pureBlock.length > 0 && glueBlock && glueBlock.length > 0,
  "pure-helper or glue block missing: were the hf-ui:begin/end markers removed from index.html?",
);

// Build the harness: evaluate pure + glue in one scope with shims.
// The glue's `lastData = data` COMMIT rebinds the Function-scope
// parameter, so the harness returns closure getters over the
// bindings (reading the original object from the test would keep
// seeing the pre-commit reference).
// Returns { api, post, refresh, probeAuthStatus, lastData(),
// lastRenderKey() } plus `state` (observability: fetchCalls, toasts,
// renderCalls, timersScheduled, promptCalls, windowLocationHref).
function buildHarness({ fetchImpl, promptAnswers = [], lastData, lastRenderKey = null } = {}) {
  const state = { fetchCalls: [], toasts: [], renderCalls: 0,
                  timersScheduled: [], promptCalls: 0 };
  // Themed review (Tests M1): the OIDC 401 branch of api() sets
  // window.location.href = "/api/auth/login" — the harness supplies a
  // window shim so that branch is executable AND observable instead
  // of throwing ReferenceError: window is not defined.
  const windowShim = { location: { href: "" } };
  Object.defineProperty(state, "windowLocationHref", {
    get: () => windowShim.location.href,
  });
  const $ = (id) => {
    if (id === "toast") {
      return {
        set textContent(v) { state.toasts.push(v); },
        set className(v) {},
        style: {},
      };
    }
    // appendChild: renderAuthArea() attaches the Sign in / identity
    // elements to #auth-area when a probe resolves to oidc mode.
    return { innerHTML: "", style: {}, appendChild: () => {} };
  };
  const fetch = async (path, opts) => {
    state.fetchCalls.push({ path, opts });
    return fetchImpl(path, opts);
  };
  // state.promptCalls counts EVERY prompt() call (username + password
  // are separate calls) so a pin can assert "the prompt never fired".
  const prompt = () => {
    state.promptCalls++;
    return promptAnswers.length ? promptAnswers.shift() : null;
  };
  const api = new Function(
    "fetch", "prompt", "document", "window", "render", "$",
    "setTimeout", "clearTimeout", "lastData", "lastRenderKey",
    pureBlock + "\n" + glueBlock +
    "\nreturn { api, post, refresh, probeAuthStatus, "
    + "get lastData() { return lastData; }, "
    + "get lastRenderKey() { return lastRenderKey; } };",
  )(
    fetch,
    prompt,
    { hidden: false,
      getElementById: (id) => $(id),
      createElement: () => ({ style: {}, appendChild: () => {} }) },
    windowShim,
    () => { state.renderCalls++; },
    $,
    (fn, ms) => { state.timersScheduled.push(ms); return state.timersScheduled.length; },
    () => {},
    lastData,
    lastRenderKey,
  );
  // pollAccepts is a pure helper from the pure block — pull it out
  // through a second evaluation (it has no dependencies). Properties
  // are attached to the Function-return object directly (NOT spread:
  // spreading would freeze the lastData/lastRenderKey getters at their
  // pre-commit values).
  const pure = new Function(
    pureBlock + "\nreturn { pollAccepts };",
  )();
  api.pollAccepts = pure.pollAccepts;
  api.state = state;
  return api;
}

// The report's headline pin: fetch rejection -> status 0 ->
// pollAccepts false -> lastData untouched (the UI self-heals on the
// next healthy poll instead of freezing on stale data).
test("glue: fetch rejection -> status 0 -> pollAccepts false -> lastData untouched", async () => {
  const h = buildHarness({
    lastData: { models: [{ id: "m1", name: "keep-me" }], discovered: [] },
    fetchImpl: async () => { throw new Error("server gone"); },
  });
  const resp = await h.api("/api/models");
  assert.deepEqual(resp, { status: 0, body: null },
    "api() must convert a fetch REJECTION to { status: 0, body: null } (R8-Archm4)");
  assert.equal(h.pollAccepts(resp), false,
    "a status-0 response must never be accepted for commit");
  await h.refresh();
  assert.deepEqual(h.lastData, { models: [{ id: "m1", name: "keep-me" }], discovered: [] },
    "lastData must be untouched after a rejected fetch");
  assert.equal(h.state.renderCalls, 0, "no render on a rejected poll");
  assert.ok(h.state.toasts.some((t) => String(t).includes("request failed")),
    "the rejection surfaces exactly once as an error toast (R8-Archm4)");
  assert.ok(h.state.timersScheduled.length >= 1,
    "refresh must still reschedule itself after a rejected poll (self-heal)");
});

test("glue: healthy 200 poll with models array commits lastData and renders", async () => {
  const after = { models: [{ id: "new" }], discovered: [] };
  const h = buildHarness({
    lastData: { models: [{ id: "old" }], discovered: [] },
    fetchImpl: async () => ({ status: 200, json: async () => after }),
  });
  await h.refresh();
  assert.equal(h.lastData, after,
    "lastData must be exactly the committed payload object");
  assert.equal(h.state.renderCalls, 1, "a changed payload renders exactly once");
});

test("glue: 401 auth-required envelope is never committed (R11-M1 through the glue)", async () => {
  // Mode still "pending" (no probe call) -> onUnauthorizedAction
  // yields "none": no prompt, no retry; the 401 envelope {"error":
  // ...} is truthy but must NOT land in lastData (pre-R11-M1 it did,
  // freezing the UI).
  const h = buildHarness({
    lastData: { models: [{ id: "m1" }], discovered: [] },
    fetchImpl: async () => ({ status: 401, json: async () => ({ error: "authentication required" }) }),
  });
  await h.refresh();
  assert.deepEqual(h.lastData, { models: [{ id: "m1" }], discovered: [] },
    "the 401 envelope must not be committed to lastData");
  assert.equal(h.state.renderCalls, 0);
  assert.equal(h.state.fetchCalls.length, 1, "action 'none' -> no retry");
  assert.equal(h.state.promptCalls, 0, "pending mode -> no prompt either");
});

test("glue: 200 with non-JSON body -> body null -> never committed", async () => {
  const h = buildHarness({
    lastData: { models: [], discovered: [] },
    fetchImpl: async () => ({ status: 200, json: async () => { throw new SyntaxError("not json"); } }),
  });
  const resp = await h.api("/api/models");
  assert.deepEqual(resp, { status: 200, body: null });
  assert.equal(h.pollAccepts(resp), false,
    "pollAccepts requires resp.body != null — a non-JSON 200 must not pass");
  await h.refresh();
  assert.deepEqual(h.lastData, { models: [], discovered: [] });
  assert.equal(h.state.renderCalls, 0);
});

test("glue: basic mode 401 -> prompted credentials -> single retry carries Authorization header", async () => {
  // The probe resolves to mode "basic" FIRST (page load does this in
  // parallel with the first poll) — only once the mode is known is
  // the R8-SecF3 Basic prompt flow active for a 401.
  const after = { models: [{ id: "m2" }], discovered: [] };
  let calls = 0;
  const h = buildHarness({
    lastData: { models: [], discovered: [] },
    promptAnswers: ["alice", "s3cret"],
    fetchImpl: async (path) => {
      if (path === "/api/auth/status") {
        return { ok: true, status: 200,
                 json: async () => ({ mode: "basic", authenticated: false,
                                     user: null }) };
      }
      calls++;
      if (calls === 1) {
        return { status: 401, json: async () => ({ error: "authentication required" }) };
      }
      return { status: 200, json: async () => after };
    },
  });
  await h.probeAuthStatus();
  await h.refresh();
  assert.equal(calls, 2, "the failed call must be retried exactly once");
  assert.equal(
    h.state.fetchCalls[1].opts.headers["Authorization"],
    "Basic " + Buffer.from("alice:s3cret").toString("base64"),
    "the retry must carry the in-memory Basic header (R8-SecF3)");
  assert.equal(h.lastData, after, "the retried 200 payload is committed");
});

// Themed review (Tests M1): the OIDC 401 -> /api/auth/login navigation
// branch of api() was structurally untestable before the harness had a
// window shim + an exposed probeAuthStatus() (the branch threw
// ReferenceError: window is not defined, and _authMode had no way to
// be set). The documented contract ("OIDC mode NEVER falls back to
// the Basic prompt") is now pinned end to end: probe -> oidc, then a
// 401 navigates the full page to the IdP login and NEVER fires
// window.prompt().
test("glue: OIDC mode 401 -> full-page navigation to /api/auth/login, prompt NEVER fires", async () => {
  const h = buildHarness({
    lastData: { models: [], discovered: [] },
    fetchImpl: async (path) => {
      if (path === "/api/auth/status") {
        return { ok: true, status: 200,
                 json: async () => ({ mode: "oidc", authenticated: false,
                                     user: null }) };
      }
      return { status: 401, json: async () => ({ error: "authentication required" }) };
    },
  });
  await h.probeAuthStatus();
  const r = await h.api("/api/models");
  assert.equal(r.status, 401);
  assert.equal(r.body, null, "the login branch returns { status, body: null }");
  assert.equal(h.state.windowLocationHref, "/api/auth/login");
  assert.equal(h.state.promptCalls, 0,
    "OIDC mode NEVER falls back to the Basic prompt (documented contract)");
});

// Themed review (Bugs LOW-2): while the mode probe is unresolved
// (_authMode === "pending" — the initial value), a 401 must fire
// NEITHER the Basic prompt NOR the OIDC navigation: in a pure-OIDC
// deployment the prompt can never succeed (the page-load race runs
// probeAuthStatus() and refresh() in parallel), and in a basic
// deployment the prompt simply fires on the next action once the
// probe resolves milliseconds later. Action "none" returns the
// response normally, so the 401 envelope IS the body.
test("glue: pending mode 401 -> no prompt, no navigation, envelope returned normally", async () => {
  const h = buildHarness({
    lastData: { models: [], discovered: [] },
    fetchImpl: async () => ({ status: 401, json: async () => ({ error: "authentication required" }) }),
  });
  const r = await h.api("/api/models");   // no probe call: mode stays "pending"
  assert.equal(r.status, 401);
  assert.deepEqual(r.body, { error: "authentication required" },
    "action 'none' falls through to the normal json() path");
  assert.equal(h.state.promptCalls, 0,
    "no Basic prompt while the probe is unresolved");
  assert.equal(h.state.windowLocationHref, "", "no OIDC navigation either");
});

// Themed review (Bugs LOW-2, fallback half): a probe FAILURE (here:
// fetch throws) explicitly sets _authMode back to "open" — the
// documented pre-OIDC fallback — so the Basic prompt flow still works
// on a Basic-auth deployment whose /api/auth/status probe is broken.
// "open" is reachable ONLY through those explicit fallbacks now; the
// initial value is the "pending" sentinel.
test("glue: probe failure falls back to open mode -> Basic prompt still fires on 401", async () => {
  const h = buildHarness({
    lastData: { models: [], discovered: [] },
    promptAnswers: ["alice", "s3cret"],
    fetchImpl: async (path) => {
      if (path === "/api/auth/status") throw new Error("probe down");
      return { status: 401, json: async () => ({ error: "authentication required" }) };
    },
  });
  await h.probeAuthStatus();   // throws internally -> caught -> "open"
  const r = await h.api("/api/models");
  assert.equal(h.state.promptCalls, 2,
    "open mode (pre-OIDC behavior): username + password prompts fire");
  assert.equal(r.status, 401, "the single retry (fresh header) is still 401");
  assert.equal(h.state.windowLocationHref, "", "no navigation in open mode");
});

// ---------------- Bugs LOW-2 / LOW-3: the live-update wiring harness
// setTab() / pollLogs() / pollActivity() and the SSE log-delivery path
// sit OUTSIDE both marked regions (they are DOM-, timer- and fetch-bound),
// so the extraction above cannot reach them — which is exactly how the
// two live-update defects survived: Bugs LOW-2 (the poll and the stream
// both append the same rows) and Bugs LOW-3 (the first-open catch-up
// poll can never run). This harness slices those top-level functions out
// of the SAME extracted script and evaluates them over the pure block
// with a fake $/fetch/clock, so the interleaving of the two delivery
// paths and the tab-bar catch-up run AS WRITTEN. The view sinks
// (appendLogEntries/appendActivityEvents) are recorded rather than
// rendered: they are pure DOM, and what is under test is who may append,
// in what order, with what cursor.
// Convention the slice relies on: a top-level function in this file
// closes with `}` at column 0 — asserted through brace balance, so an
// edit that breaks the convention fails LOUDLY instead of running a
// truncated body.
const scriptSrc = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function sliceTopLevel(name) {
  const at = scriptSrc.search(new RegExp(`^(?:async )?function ${name}\\(`, "m"));
  assert.ok(at >= 0, `${name}() is gone from index.html — the wiring harness cannot run it`);
  const close = scriptSrc.indexOf("\n}", at);
  assert.ok(close > at, `${name}() has no column-0 closing brace — the slice convention broke`);
  const body = scriptSrc.slice(at, close + 2);
  const opened = (body.match(/\{/g) || []).length;
  const closed = (body.match(/\}/g) || []).length;
  assert.equal(opened, closed, `${name}() slice is brace-imbalanced — wrong span sliced`);
  return body;
}

// Returns { h, calls, logRows, activityRows, intervals, settle, flush }.
// `h` is the wiring scope (the sliced functions + closure accessors for
// logsTimer/activityTimer/lastLogSeq/lastActivitySeq/sseAlive). api()
// PARKS each request, so a test decides WHEN a response lands — the whole
// point of the interleaving pins. `flush()` drains the poll's
// continuation (its await resumes as a microtask).
function buildWiring(names = ["setTab", "pollLogs", "pollActivity", "ingestLogBatch"]) {
  const slices = names.map(sliceTopLevel).join("\n\n");
  const calls = [];
  const logRows = [];
  const activityRows = [];
  const intervals = [];
  const parked = [];
  const els = new Map();
  const $ = (id) => {
    if (!els.has(id)) els.set(id, { hidden: false, textContent: "", classList: { toggle: () => {} } });
    return els.get(id);
  };
  const api = (url) => {
    calls.push(url);
    return new Promise((resolve) => parked.push(resolve));
  };
  const settle = (body, status = 200) => {
    const resolve = parked.shift();
    assert.ok(resolve, "settle(): no in-flight request to answer");
    resolve({ status, body });
  };
  const h = new Function(
    "$", "api", "setInterval", "appendLogEntries", "appendActivityEvents",
    pureBlock + "\n\n" + slices + `
  let logsTimer = null, activityTimer = null;
  let lastLogSeq = 0, lastActivitySeq = 0, sseAlive = false;
  return { ${names.join(", ")},
    get logsTimer() { return logsTimer; },
    get activityTimer() { return activityTimer; },
    get lastLogSeq() { return lastLogSeq; }, set lastLogSeq(v) { lastLogSeq = v; },
    get lastActivitySeq() { return lastActivitySeq; }, set lastActivitySeq(v) { lastActivitySeq = v; },
    get sseAlive() { return sseAlive; }, set sseAlive(v) { sseAlive = v; } };`,
  )(
    $, api,
    (fn, ms) => { intervals.push({ fn, ms, id: intervals.length + 1 }); return intervals[intervals.length - 1]; },
    (entries) => { logRows.push(...entries); },
    (entries) => { activityRows.push(...entries); },
  );
  return {
    h, calls, logRows, activityRows, intervals, els, settle,
    flush: () => new Promise((resolve) => setTimeout(resolve, 0)),
  };
}

const logEntry = (seq) => ({ seq, ts: "00:00:00", level: "info", src: "hf_ui", msg: `line ${seq}` });
const auditEntry = (seq) => ({ seq, ts: "00:00:00", actor: "tom", action: `act${seq}`, result: "ok" });

// The defect: both delivery paths read the cursor for their `after=`
// BEFORE the await and committed it AFTER, so whenever they overlapped the
// second one re-appended rows the first had already painted. The server
// guarantees both speak ONE seq space (tests/api/test_sse_events.py spec
// item 5: the SSE log batches carry the same seq values GET /api/logs
// serves, "the client cursor dedupes") — it is the client that never
// honoured it.
test("Bugs LOW-2: a poll that lands after the SSE batch already rendered its rows adds nothing", async () => {
  const w = buildWiring();
  w.h.sseAlive = false;                 // polling fallback (basic mode)
  w.h.setTab("logs");                   // arms the interval + the catch-up poll
  assert.match(w.calls[0], /\/api\/logs\?after=0$/, "the poll asks for the cursor it read");
  w.h.sseAlive = true;                  // the stream opens while the poll is in flight
  w.h.ingestLogBatch([logEntry(1), logEntry(2), logEntry(3)], 3);
  w.settle({ entries: [logEntry(1), logEntry(2), logEntry(3), logEntry(4)], last: 4 });
  await w.flush();
  assert.deepEqual(w.logRows.map((e) => e.seq), [1, 2, 3, 4],
    "exactly one row per event, in order — the stale poll body may only contribute seq 4");
  assert.equal(w.h.lastLogSeq, 4);
});

test("Bugs LOW-2: the same interleave the other way round (poll first, stream second) stays one row per event", async () => {
  const w = buildWiring();
  w.h.sseAlive = false;
  w.h.setTab("logs");
  w.settle({ entries: [logEntry(1), logEntry(2), logEntry(3), logEntry(4)], last: 4 });
  await w.flush();
  w.h.ingestLogBatch([logEntry(1), logEntry(2), logEntry(3)], 3);
  assert.deepEqual(w.logRows.map((e) => e.seq), [1, 2, 3, 4],
    "the stream's re-delivery of 1..3 must be dropped, not appended");
  assert.equal(w.h.lastLogSeq, 4, "an entirely-old batch must not rewind the cursor");
});

test("Bugs LOW-2: a stale poll response cannot rewind the cursor and re-admit rendered rows", async () => {
  const w = buildWiring();
  w.h.sseAlive = false;
  w.h.setTab("logs");                   // in flight: after=0
  w.h.ingestLogBatch([logEntry(1), logEntry(2)], 2);
  w.settle({ entries: [], last: 1 });   // a response from the OLD high-water
  await w.flush();
  assert.equal(w.h.lastLogSeq, 2, "the cursor stays at the stream's 2, not the stale 1");
  w.h.sseAlive = true;
  w.h.ingestLogBatch([logEntry(3)], 3);
  assert.deepEqual(w.logRows.map((e) => e.seq), [1, 2, 3]);
});

test("Bugs LOW-2: two overlapping Activity polls for the same window render one row per event", async () => {
  // Activity has no SSE path at all, so its duplicates come from the 4 s
  // interval firing while an earlier poll is still awaiting (neither poll
  // has an in-flight guard): both request the same `after=`, both append.
  const w = buildWiring();
  w.h.setTab("activity");
  const tick = w.intervals.find((i) => i.ms === 4000);
  assert.ok(tick, "the Activity interval must be armed lazily by the first open");
  tick.fn();                            // overlapping tick, same cursor
  assert.equal(w.calls.filter((c) => c.startsWith("/api/audit")).length, 2);
  w.settle({ entries: [auditEntry(1), auditEntry(2)], last: 2 });
  w.settle({ entries: [auditEntry(1), auditEntry(2)], last: 2 });
  await w.flush();
  assert.deepEqual(w.activityRows.map((e) => e.seq), [1, 2],
    "the second copy of the same window must render nothing");
  assert.equal(w.h.lastActivitySeq, 2);
});

test("the clear-view -1 marker still re-baselines without replaying (now through the dedupe)", async () => {
  const w = buildWiring();
  w.h.setTab("logs");
  w.settle({ entries: [logEntry(1)], last: 1 });
  await w.flush();
  w.h.lastLogSeq = -1;                  // what $("logs-clear") does
  const poll = w.h.pollLogs();
  assert.match(w.calls[1], /\/api\/logs\?after=-1$/, "the marker goes out as the cursor");
  w.settle({ entries: [logEntry(2), logEntry(3)], last: 3 });
  await poll;
  assert.deepEqual(w.logRows.map((e) => e.seq), [1],
    "the backlog below the marker is NOT replayed into the cleared view");
  assert.equal(w.h.lastLogSeq, 3, "the cursor re-baselines onto the server high-water");
});

// The dead code: setTab() called pollLogs()/pollActivity() BEFORE
// assigning the lazy interval, and both polls open with
// `if (!logsTimer || …) return` — so on the FIRST open of a tab the
// "catch up immediately" call was rejected by its own idle guard and the
// panel stayed empty until the first 4 s tick. Made reachable (not
// deleted): for Activity that tick is the only path to any content at
// all (audit events are not streamed), so the dead call was 4 s of empty
// panel, not a duplicate-fetch optimisation.
test("Bugs LOW-3: the first open of the Activity tab catches up immediately, not on the first tick", async () => {
  const w = buildWiring(["setTab", "pollLogs", "pollActivity"]);
  w.h.setTab("activity");
  assert.equal(w.calls.length, 1,
    "setTab('activity') must issue its catch-up request at once — a poll that "
    + "cannot get past its own idle guard is dead code (it ran before activityTimer existed)");
  assert.match(w.calls[0], /^\/api\/audit\?after=0$/);
  assert.ok(w.h.activityTimer, "the lazy interval is still armed on first open");
  assert.equal(w.intervals.length, 1, "exactly one interval armed, lazily");
  w.settle({ entries: [auditEntry(1)], last: 1 });
  await w.flush();
  assert.deepEqual(w.activityRows.map((e) => e.seq), [1], "the catch-up really renders");
});

test("Bugs LOW-3: opening the Logs tab catches up immediately too (and arms one lazy interval)", async () => {
  const w = buildWiring();
  w.h.setTab("logs");
  assert.equal(w.calls.length, 1, "setTab('logs') must catch up immediately");
  assert.match(w.calls[0], /^\/api\/logs\?after=0$/);
  assert.ok(w.h.logsTimer, "the lazy interval is still armed on first open");
  assert.equal(w.intervals.length, 1);
  w.settle({ entries: [], last: 0 });
  await w.flush();
});

test("Bugs LOW-3: re-opening a tab still catches up and does NOT arm a second interval", async () => {
  const w = buildWiring(["setTab", "pollLogs", "pollActivity"]);
  w.h.setTab("activity");
  w.settle({ entries: [], last: 0 });
  await w.flush();
  w.h.setTab("models");                 // hides both panels (the interval idles out)
  w.h.setTab("activity");               // second open: the timer already exists
  assert.equal(w.intervals.length, 1, "the lazy guard still arms the interval only once");
  assert.equal(w.calls.filter((c) => c.startsWith("/api/audit")).length, 2, "both opens caught up");
});

// The defect (UI request): the tab bar toggled ONLY the two log
// panels, so with Logs/Activity open the base view (add form + models
// table + discovery, now wrapped in #models-view) stayed painted above
// them — you had to scroll past the whole model list to see the log.
// The tabs are now three exclusive views.
test("tabs are exclusive views: Logs/Activity hide the Models base view, Models restores it", async () => {
  const w = buildWiring(["setTab", "pollLogs", "pollActivity"]);
  const hidden = (id) => w.els.get(id).hidden;
  w.h.setTab("logs");
  assert.equal(hidden("models-view"), true, "base view must hide under Logs — it used to tower over the panel");
  assert.equal(hidden("logs-panel"), false);
  assert.equal(hidden("activity-panel"), true);
  w.h.setTab("activity");
  assert.equal(hidden("models-view"), true, "and under Activity");
  assert.equal(hidden("logs-panel"), true, "the other log stays closed");
  assert.equal(hidden("activity-panel"), false);
  w.h.setTab("models");
  assert.equal(hidden("models-view"), false, "Models restores the base view");
  assert.equal(hidden("logs-panel"), true);
  assert.equal(hidden("activity-panel"), true);
  await w.flush();
});

// The search input lives INSIDE the base view, so once the tabs became
// exclusive views a "/" pressed under Logs/Activity would .focus() a
// hidden input — a silent no-op. The handler must therefore run
// setTab("models") FIRST. The keydown listener is DOM-bound glue (not a
// sliceTopLevel-able function), so this slices it by its unique
// `document.addEventListener("keydown"` opener and column-0 `});`
// closer and runs it AS WRITTEN over fakes, recording the call order.
test("the / key opens the Models tab BEFORE focusing the search (hidden-input focus no-ops)", () => {
  const at = scriptSrc.indexOf('document.addEventListener("keydown"');
  assert.ok(at >= 0, "the document keydown listener is gone from index.html");
  const close = scriptSrc.indexOf("\n});", at);
  assert.ok(close > at, "keydown listener has no column-0 `});` closer — slice convention broke");
  const body = scriptSrc.slice(at, close + 3);
  assert.equal((body.match(/\{/g) || []).length, (body.match(/\}/g) || []).length,
    "keydown listener slice is brace-imbalanced — wrong span sliced");

  const order = [];
  const els = new Map();
  const $ = (id) => {
    if (!els.has(id)) els.set(id, {
      hidden: false,
      focus: () => order.push(`focus:${id}`),
      classList: { toggle: () => {}, contains: () => false },   // no modal open
    });
    return els.get(id);
  };
  let docHandler = null;
  const document = { addEventListener: (type, fn) => { if (type === "keydown") docHandler = fn; } };
  new Function("document", "$", "setTab", "closeNote", "closeDel", "closeCand", "restoreFocus", body)(
    document, $, (tab) => order.push(`setTab:${tab}`),
    () => {}, () => {}, () => {}, () => {},
  );
  assert.ok(docHandler, "the listener registers itself on keydown");

  let prevented = false;
  docHandler({ key: "/", preventDefault: () => { prevented = true; }, target: { tagName: "BODY" } });
  assert.ok(prevented, "the / is consumed, not typed into the page");
  assert.deepEqual(order, ["setTab:models", "focus:model-search"],
    "the tab switch must come before the focus — the reverse order focuses a hidden input");

  order.length = 0;
  prevented = false;
  docHandler({ key: "/", preventDefault: () => { prevented = true; }, target: { tagName: "INPUT" } });
  assert.deepEqual(order, [], "typing / inside a field must stay typing");
  assert.equal(prevented, false, "and must not be preventDefault-ed");
});

test("Bugs LOW-3: the catch-up keeps the idle guard honest — no request while the panel is closed", async () => {
  const w = buildWiring(["setTab", "pollLogs", "pollActivity"]);
  w.h.setTab("activity");
  w.settle({ entries: [], last: 0 });
  await w.flush();
  w.h.setTab("models");                 // both panels hidden
  const tick = w.intervals.find((i) => i.ms === 4000);
  tick.fn();
  tick.fn();
  await w.flush();
  assert.equal(w.calls.filter((c) => c.startsWith("/api/audit")).length, 1,
    "the interval keeps running while hidden but must idle out (no fetch)");
});
