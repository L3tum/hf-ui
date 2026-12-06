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
// `refresh()`). This harness extracts that block together with the
// pure-helpers block it depends on and evaluates both in ONE
// `new Function(...)` scope, supplying shims for everything the glue
// touches at run time:
//   fetch(path, opts)      -> test-configurable: return a fake
//                             Response or THROW (the rejection path)
//   prompt()               -> queued answers (null = cancelled)
//   document               -> { hidden: false, getElementById }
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
// Returns { api, post, refresh, lastData(), lastRenderKey() } plus
// `state` (observability).
function buildHarness({ fetchImpl, promptAnswers = [], lastData, lastRenderKey = null } = {}) {
  const state = { fetchCalls: [], toasts: [], renderCalls: 0, timersScheduled: [] };
  const $ = (id) => {
    if (id === "toast") {
      return {
        set textContent(v) { state.toasts.push(v); },
        set className(v) {},
        style: {},
      };
    }
    return { innerHTML: "", style: {} };
  };
  const fetch = async (path, opts) => {
    state.fetchCalls.push({ path, opts });
    return fetchImpl(path, opts);
  };
  const prompt = () => (promptAnswers.length ? promptAnswers.shift() : null);
  const api = new Function(
    "fetch", "prompt", "document", "render", "$",
    "setTimeout", "clearTimeout", "lastData", "lastRenderKey",
    pureBlock + "\n" + glueBlock +
    "\nreturn { api, post, refresh, "
    + "get lastData() { return lastData; }, "
    + "get lastRenderKey() { return lastRenderKey; } };",
  )(
    fetch,
    prompt,
    { hidden: false, getElementById: (id) => $(id) },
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
  // prompt() cancelled (no answers queued) -> _authGivenUp, no retry;
  // the 401 envelope {"error": ...} is truthy but must NOT land in
  // lastData (pre-R11-M1 it did, freezing the UI).
  const h = buildHarness({
    lastData: { models: [{ id: "m1" }], discovered: [] },
    fetchImpl: async () => ({ status: 401, json: async () => ({ error: "authentication required" }) }),
  });
  await h.refresh();
  assert.deepEqual(h.lastData, { models: [{ id: "m1" }], discovered: [] },
    "the 401 envelope must not be committed to lastData");
  assert.equal(h.state.renderCalls, 0);
  assert.equal(h.state.fetchCalls.length, 1, "cancelled prompt -> no retry");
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

test("glue: 401 -> prompted credentials -> single retry carries Authorization header", async () => {
  const after = { models: [{ id: "m2" }], discovered: [] };
  let calls = 0;
  const h = buildHarness({
    lastData: { models: [], discovered: [] },
    promptAnswers: ["alice", "s3cret"],
    fetchImpl: async () => {
      calls++;
      if (calls === 1) {
        return { status: 401, json: async () => ({ error: "authentication required" }) };
      }
      return { status: 200, json: async () => after };
    },
  });
  await h.refresh();
  assert.equal(calls, 2, "the failed call must be retried exactly once");
  assert.equal(
    h.state.fetchCalls[1].opts.headers["Authorization"],
    "Basic " + Buffer.from("alice:s3cret").toString("base64"),
    "the retry must carry the in-memory Basic header (R8-SecF3)");
  assert.equal(h.lastData, after, "the retried 200 payload is committed");
});
