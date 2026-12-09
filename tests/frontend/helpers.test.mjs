// Tests M1 (review finding): no automated tests for the client-side
// escape helper esc() / size + date formatters.
//
// WHY THIS FILE EXISTS
// --------------------
// hf-ui's single-file vanilla-JS frontend (hf_ui/static/index.html)
// renders user- and model-controlled strings (model names, file
// listings) into the DOM. The stored-XSS fix the security model relies
// on (docs/SECURITY.md) is the client-side esc() helper: it is the ONLY
// XSS defense on the client side — no third-party JS, no framework
// template engine to sanitize through. This file pins esc()'s
// contract, plus humanSize()/fmtDate() as the two sibling formatters in
// the same marked block, so a future "cleanup" cannot quietly weaken
// the escaping or change the rendered output.
//
// HOW IT WORKS
// ------------
// index.html marks the pure helpers with two comment lines
// (the hf-ui:begin-pure-helpers / hf-ui:end-pure-helpers markers,
// inserted around `function esc(s)` ... `function discItemHtml(d)`).
// The marked block contains no DOM access (fmtDate calls esc, which
// lives in the same block; the R6-T2 render-string builders call
// esc/humanSize/fmtDate, all in-block), so we extract it verbatim and
// evaluate it in isolation with Node's built-in test runner — zero
// dependencies, zero DOM. If someone deletes the markers from
// index.html, both splits below yield undefined and the assertion
// fails: that is the intended regression tripwire for the extraction
// mechanism itself.
//
// Run: node --test "tests/frontend/*.test.mjs"
//
// NOTE: this file intentionally uses only Node builtins (node:test,
// node:assert/strict, node:fs) — the repo has zero JS dependencies and
// must stay that way.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

// Load index.html relative to this test file (works from any cwd).
const html = readFileSync(new URL("../../hf_ui/static/index.html", import.meta.url), "utf8");

// Extract the marked pure-helper block (begin marker .. end marker).
const block = html
  .split("/* hf-ui:begin-pure-helpers */")[1]
  .split("/* hf-ui:end-pure-helpers */")[0];
assert.ok(
  block && block.length > 0,
  "pure-helper block missing: were the hf-ui:begin/end-pure-helpers markers removed from index.html?",
);

// Evaluate the block in isolation and pull out the helpers.
// Function declarations are hoisted, so `return { ... }` sees all of
// them. R6-T2 (review finding Tests Major-2): the render-string
// builders (srcBadge/nameLink/rowHtml/discItemHtml) joined the marked
// block so hostile records can be run through their ~40 interpolation
// sites — previously only esc()/humanSize()/fmtDate() were pinned.
const {
  esc, humanSize, fmtDate,
  srcBadge, nameLink, rowHtml, discItemHtml, noteHtml,
  pickPollIntervalMs, filterModels, buildDeleteItems,
  POLL_ACTIVE_MS, POLL_IDLE_MS,
  AUTH_MAX_PROMPTS, authNextAction, buildBasicAuthHeader,
  onUnauthorizedAction, authHeaderState,
  pollAccepts,
} = new Function(
  block + "\nreturn { esc, humanSize, fmtDate, srcBadge, nameLink, rowHtml, discItemHtml, noteHtml, "
        + "pickPollIntervalMs, filterModels, buildDeleteItems, POLL_ACTIVE_MS, POLL_IDLE_MS, "
        + "AUTH_MAX_PROMPTS, authNextAction, buildBasicAuthHeader, "
        + "onUnauthorizedAction, authHeaderState, pollAccepts };",
)();

// ---------------------------------------------------------------- esc()
// esc is the stored-XSS defense: every HTML-significant character in
// rendered data (& < > " ') must come out as an entity reference.

test("esc escapes ALL five HTML-significant characters", () => {
  assert.equal(esc("&<>\"'"), "&amp;&lt;&gt;&quot;&#39;");
});

test("esc neutralizes a stored-XSS payload (Tests M1 / SECURITY.md fix)", () => {
  // A <img onerror=...> payload stored in a model/file name must come
  // out inert: every < and > becomes an entity, so the browser parses
  // the rendered text as text, never as a tag.
  assert.equal(
    esc("<img src=x onerror=alert(1)>"),
    "&lt;img src=x onerror=alert(1)&gt;",
  );
});

test("esc re-escapes already-escaped text (contract)", () => {
  // Double-escaping is the contract: esc() is applied to RAW source
  // data at render time, so if it ever sees pre-escaped text, "&amp;"
  // must become "&amp;amp;" — it must never collapse back to "&".
  assert.equal(esc("a&amp;b"), "a&amp;amp;b");
});

test("esc(String(s ?? '') contract: null/undefined -> \"\")", () => {
  assert.equal(esc(null), "");
  assert.equal(esc(undefined), "");
});

test("esc passes through plain text unchanged", () => {
  assert.equal(esc("plain"), "plain");
});

// ----------------------------------------------------------- humanSize()
// Algorithm (from the source): falsy input -> "0 B"; otherwise divide by
// 1024 per step until n < 1024 or the unit table (B KB MB GB TB) is
// exhausted; byte values render Math.round(n) + " B", higher units
// render n.toFixed(1) + " " + unit.

test("humanSize: falsy input and byte values render as 'N B'", () => {
  assert.equal(humanSize(0), "0 B"); // falsy short-circuit, not the round branch
  assert.equal(humanSize(512), "512 B"); // i === 0 branch: Math.round(n)
});

test("humanSize: binary units with one decimal place", () => {
  assert.equal(humanSize(1024), "1.0 KB");
  assert.equal(humanSize(1536), "1.5 KB");
  assert.equal(humanSize(1048576), "1.0 MB");
  assert.equal(humanSize(1073741824), "1.0 GB");
  assert.equal(humanSize(1099511627776), "1.0 TB"); // top of the unit table
});

test("humanSize: null/undefined = unmeasured -> em-dash (R12-SecL4)", () => {
  // The API's null size_bytes/hot_size_bytes sentinel means 'not yet
  // measured' (e.g. an HF record whose head commit is not a 40-hex
  // sha) — it must render like fmtDate's null placeholder, NOT as
  // '0 B' (a model that was never measured is not a model that
  // measured as zero bytes).
  assert.equal(humanSize(null), "\u2014");
  assert.equal(humanSize(undefined), "\u2014");
  // A genuine 0 stays '0 B' — the measured-zero sentinel is distinct.
  assert.equal(humanSize(0), "0 B");
});

// ---------------------------------------------------------------- fmtDate()
// Algorithm (from the source): falsy input -> "—" (em-dash placeholder);
// otherwise new Date(s); unparseable (isNaN) -> esc(s) passthrough,
// valid date -> d.toLocaleDateString().

test("fmtDate: falsy input -> em-dash placeholder", () => {
  assert.equal(fmtDate(""), "\u2014");
  assert.equal(fmtDate(null), "\u2014");
});

test("fmtDate: valid ISO date -> locale date string (valid-date branch)", () => {
  // Locale-dependent by design, so pin against the same expression the
  // helper uses rather than a hardcoded locale-specific string.
  assert.equal(
    fmtDate("2024-03-01T00:00:00Z"),
    new Date("2024-03-01T00:00:00Z").toLocaleDateString(),
  );
});

test("fmtDate: unparseable input -> esc(s) passthrough (isNaN branch)", () => {
  // The isNaN branch returns esc(s); "not-a-date" contains no
  // escapable characters, so the result is the input itself.
  assert.equal(fmtDate("not-a-date"), "not-a-date");
});

// ------------------------------------------------------- R6-T2: hostile
// R6-T2 (review finding Tests Major-2): esc() was pinned, but the ~40
// interpolation SITES (rowHtml/discItemHtml/...) were never executed —
// a future change rendering `${m.name}` raw would have passed the whole
// suite. These pins run hostile records through the real builders and
// assert every payload character comes out entity-escaped: the output
// is what innerHTML would receive, so "no raw payload tags" here is
// the stored-XSS application-surface guarantee.

const hostileRecord = {
  id: "evil--id",
  source: "huggingface",
  repo_id: "<img src=x onerror=alert(1)>",
  name: `"><svg onload=alert(2)>`,
  message: "<script>alert(3)</script>",
  error: `' onmouseover="alert(4)"`,
  status: "<b>done</b>",
  size_bytes: 2048,
  hot: true,
  hot_size_bytes: 4096,
  update_available: true,
  downloaded_at: null,
  publish_date: "<script>alert(5)</script>",
  // Model-notes feature: the note is another stored-XSS surface (a
  // user-stored string rendered into the name cell via noteHtml()).
  note: "<script>alert(7)</script>",
  busy: false,
};

test("rowHtml: hostile record fields render entity-escaped (no raw payload tags)", () => {
  const out = rowHtml(hostileRecord);
  // Every HTML-significant character from every hostile field must be
  // an entity: no raw <img>/<script>/<b>/<svg> tag may survive.
  assert.ok(!out.includes("<img"), "raw <img payload leaked into rowHtml");
  assert.ok(!out.includes("<script>"), "raw <script> payload leaked into rowHtml");
  assert.ok(!out.includes("<b>"), "raw <b> payload leaked into rowHtml");
  assert.ok(!out.includes("<svg"), "raw <svg payload leaked into rowHtml");
  // Positive checks: the escaped forms ARE present (esc applied exactly
  // once at each site).
  assert.ok(out.includes("&lt;img src=x onerror=alert(1)&gt;"));
  assert.ok(out.includes("&quot;&gt;&lt;svg onload=alert(2)&gt;"));
  assert.ok(out.includes("&lt;script&gt;alert(3)&lt;/script&gt;"));
  assert.ok(out.includes("&#39; onmouseover=&quot;alert(4)&quot;"));
  // status flows into a CSS class (st-...) AND visible text — both escaped.
  assert.ok(out.includes("st-&lt;b&gt;done&lt;/b&gt;"));
  // publish_date is unparseable -> fmtDate isNaN branch -> esc(s) passthrough.
  assert.ok(out.includes("&lt;script&gt;alert(5)&lt;/script&gt;"));
  // The hostile note renders entity-escaped inside the note line (the
  // raw <script> is already covered by the no-raw-tag checks above;
  // this pins the escaped form specifically in the note line).
  assert.ok(out.includes(
    '<span class="note-line" title="&lt;script&gt;alert(7)&lt;/script&gt;">'
    + "&lt;script&gt;alert(7)&lt;/script&gt;</span>"));
  // The row still renders its own static structure (we escaped data,
  // not the template).
  assert.ok(out.startsWith("<tr>"));
});

test("rowHtml: civitai hostile record escapes the name + badge text", () => {
  const out = rowHtml({
    id: "civitai-7--x",
    source: "civitai.com",
    civitai_model_id: 7,
    name: `" onclick="alert(6)"`,
    message: null,
    error: null,
    status: "done",
    size_bytes: 1024,
    hot: false,
    update_available: null,
    downloaded_at: "2024-01-01T00:00:00Z",
    publish_date: "2024-01-01T00:00:00Z",
    busy: false,
  });
  // name = `" onclick="alert(6)"` — the double quotes must come out as
  // entities, so the raw attribute-injection payload never appears.
  assert.ok(!out.includes(`onclick="alert(6)"`),
    "raw attribute-injection payload leaked into rowHtml");
  assert.ok(out.includes("&quot; onclick=&quot;alert(6)&quot;"));
});

// --------------------------------------------------------------- model note
// The note renders into the name cell via noteHtml() (pure, inside the
// marked block): visible text ellipsis-truncated by CSS, full note in
// the title tooltip. Both sites must be esc()'d (stored-XSS surface —
// the note is user-stored data just like name/message/error).

test("noteHtml: null/empty/missing note renders nothing", () => {
  assert.equal(noteHtml({ note: null }), "");
  assert.equal(noteHtml({ note: "" }), "");
  assert.equal(noteHtml({}), "");
});

test("noteHtml: plain note renders escaped text and full text in title", () => {
  assert.equal(
    noteHtml({ note: "7B LoRA for character RP" }),
    '<span class="note-line" title="7B LoRA for character RP">7B LoRA for character RP</span>',
  );
});

test("noteHtml: hostile note stays escaped in text AND title (no attribute breakout)", () => {
  // Raw payload: quote + '>' closes the title attribute, then a
  // <svg onload=...> tag is injected.
  const out = noteHtml({ note: '"><svg onload=alert(7)>' });
  assert.ok(!out.includes("<svg"), "raw <svg payload leaked");
  assert.ok(!out.includes('onload="alert(7)"'), "raw attribute payload leaked");
  assert.ok(out.includes('title="&quot;&gt;&lt;svg onload=alert(7)&gt;"'));
  assert.ok(out.includes("&quot;&gt;&lt;svg onload=alert(7)&gt;</span>"));
});

test("rowHtml: note renders in the name cell; a record without a note renders no note line", () => {
  const out = rowHtml({
    id: "org--noted",
    source: "huggingface",
    repo_id: "org/noted",
    name: "org/noted",
    note: "the good one",
    status: "done",
    size_bytes: 0,
    hot: false,
    update_available: false,
    downloaded_at: "2024-01-01T00:00:00Z",
    publish_date: "2024-01-01T00:00:00Z",
    busy: false,
  });
  assert.ok(out.includes(
    '<span class="note-line" title="the good one">the good one</span>'));

  const bare = rowHtml({
    id: "org--bare", source: "huggingface", repo_id: "org/bare",
    name: "org/bare", status: "done", size_bytes: 0, hot: false,
    update_available: false, busy: false,
  });
  assert.ok(!bare.includes("note-line"), "no note -> no note line in the cell");
});

test("discItemHtml: hostile discovered item stays inside its attribute quotes", () => {
  const out = discItemHtml({
    source: "huggingface",
    repo_id: `' onclick="alert(1)"`,
    cache_dir: "<b>cache</b>",
    size_bytes: 10,
    hot: false,
  });
  // repo_id flows into esc(nm) (visible text) AND into the JSON body of
  // the data-body='...' attribute (single-quoted). The raw payload with
  // unescaped quotes must never appear; the entity form must.
  assert.ok(!out.includes(`onclick="alert(1)"`),
    "raw attribute-injection payload leaked into discItemHtml");
  assert.ok(out.includes("&#39; onclick=&quot;alert(1)&quot;"));
  // cache_dir is escaped in the "cache: ..." subtitle.
  assert.ok(!out.includes("<b>cache</b>"));
  assert.ok(out.includes("cache: &lt;b&gt;cache&lt;/b&gt;"));
});

// ------------------------------------------------------------- Security L-1
// Security L-1 (round-12 pass re-review): `source` is operator-controlled
// input (a hand-edited state.json value flows into an href) — only the
// two registry Civitai hosts may become link targets. Pre-fix ANY
// civitai-prefixed source became an href target, so a source of
// "civitai.evil.example" was an open redirect behind a model name
// (click required). These pins lock the allowlist AND the legitimate
// link behavior.

test("Security L-1: nameLink — civitai.com record links to https://civitai.com/models/<id>", () => {
  assert.equal(
    nameLink({ source: "civitai.com", civitai_model_id: 42, name: "Nice Model" }),
    '<a href="https://civitai.com/models/42" target="_blank" rel="noopener">Nice Model</a>',
  );
});

test("Security L-1: nameLink — civitai.red record links to https://civitai.red/models/<id>", () => {
  assert.equal(
    nameLink({ source: "civitai.red", civitai_model_id: 7, name: "Red Model" }),
    '<a href="https://civitai.red/models/7" target="_blank" rel="noopener">Red Model</a>',
  );
});

test("Security L-1: nameLink — huggingface record links to the repo page", () => {
  assert.equal(
    nameLink({ source: "huggingface", repo_id: "org/repo", name: "HF Model" }),
    '<a href="https://huggingface.co/org/repo" target="_blank" rel="noopener">HF Model</a>',
  );
});

test("Security L-1: nameLink — civitai-prefixed NON-allowlisted source renders plain text (no open redirect)", () => {
  // "civitai.evil.example" starts with "civitai" — pre-fix it became an
  // href target. It must now render as plain text.
  const out = nameLink({ source: "civitai.evil.example", civitai_model_id: 1, name: "Evil" });
  assert.equal(out, "Evil");
  assert.ok(!out.includes("href"), "non-allowlisted source must not produce a link");
  assert.ok(!out.includes("civitai.evil.example"), "the hostile host must not appear in the output");
});

test("Security L-1: nameLink — allowlist-suffix trick 'civitai.com.evil.example' renders plain text", () => {
  assert.equal(
    nameLink({ source: "civitai.com.evil.example", civitai_model_id: 1, name: "Suffix Trick" }),
    "Suffix Trick",
  );
});

test("Security L-1: nameLink — allowlisted host WITHOUT civitai_model_id renders plain text", () => {
  // Pre-existing guard (no id -> no linkable URL); unchanged.
  assert.equal(nameLink({ source: "civitai.com", name: "No Id" }), "No Id");
});

// --------------------------------------------------------------- R8-T1
// R8-T1 (review finding Tests Major-1): ~250 lines of app logic had no
// tests; the three pure decision points (adaptive-poll choice, the
// hot/not-hot/all filter predicate, the delete-confirm file list) were
// moved into the marked block and are pinned here against their exact
// pre-extraction behavior.

test("R8-T1: POLL_ACTIVE_MS / POLL_IDLE_MS pin the interval literals", () => {
  assert.equal(POLL_ACTIVE_MS, 5000);
  assert.equal(POLL_IDLE_MS, 15000);
});

test("R8-T1: pickPollIntervalMs — changed -> active (5000), unchanged -> idle (15000)", () => {
  assert.equal(pickPollIntervalMs(true), 5000);
  assert.equal(pickPollIntervalMs(false), 15000);
});

// filterModels fixture: hot:true / hot:false / hot key MISSING (twice).
// The "hot" filter must be `m.hot === true` — a model missing the key
// must NOT appear; "not-hot" is `!m.hot`, which INCLUDES missing-key.
const filterFixture = [
  { name: "hot-model", hot: true },
  { name: "cold-model", hot: false },
  { name: "no-key-a" },
  { name: "no-key-b" },
];

test("R8-T1: filterModels 'hot' -> only m.hot === true (missing key excluded)", () => {
  assert.deepEqual(
    filterModels(filterFixture, "hot").map((m) => m.name),
    ["hot-model"],
  );
});

test("R8-T1: filterModels 'not-hot' -> everything with hot !== true (missing key included)", () => {
  assert.deepEqual(
    filterModels(filterFixture, "not-hot").map((m) => m.name),
    ["cold-model", "no-key-a", "no-key-b"],
  );
});

test("R8-T1: filterModels 'all' -> everything", () => {
  assert.deepEqual(
    filterModels(filterFixture, "all").map((m) => m.name),
    ["hot-model", "cold-model", "no-key-a", "no-key-b"],
  );
});

// buildDeleteItems pins the EXACT strings the confirm modal renders
// (verbatim from the pre-extraction inline code in askDelete).
test("R8-T1: buildDeleteItems — HF model (hot + local_dir) -> 4 lines in order", () => {
  assert.deepEqual(
    buildDeleteItems({ source: "huggingface", repo_id: "org/repo", hot: true, local_dir: "/models/org/repo" }),
    [
      "cold cache: $HF_HOME_COLD/hub/models--org--repo",
      "hot cache: $HF_HOME_HOT/hub/models--org--repo",
      "materialized dir: /models/org/repo",
      "the tracking record in state.json",
    ],
  );
});

test("R8-T1: buildDeleteItems — HF model without hot/local_dir -> 2 lines", () => {
  assert.deepEqual(
    buildDeleteItems({ source: "huggingface", repo_id: "org/repo" }),
    [
      "cold cache: $HF_HOME_COLD/hub/models--org--repo",
      "the tracking record in state.json",
    ],
  );
});

test("R8-T1: buildDeleteItems — Civitai model (hot) -> cold files + hot files + tracking record", () => {
  assert.deepEqual(
    buildDeleteItems({ source: "civitai.com", civitai_dir: "42-x", hot: true }),
    [
      "cold files: $MODEL_ROOT/civitai/42-x",
      "hot files: $HOT_MODEL_ROOT/civitai/42-x",
      "the tracking record in state.json",
    ],
  );
});

test("R8-T1: buildDeleteItems — Civitai model without hot -> 2 lines", () => {
  assert.deepEqual(
    buildDeleteItems({ source: "civitai.com", civitai_dir: "42-x" }),
    [
      "cold files: $MODEL_ROOT/civitai/42-x",
      "the tracking record in state.json",
    ],
  );
});

test("R8-T1: buildDeleteItems — unknown source -> only the tracking-record line", () => {
  assert.deepEqual(buildDeleteItems({}), ["the tracking record in state.json"]);
});

// --------------------------------------------------------------- R8-SecF3
// R8-SecF3 (round-8 security re-review, finding F-3): in auth mode the
// browser's page-load Basic challenge is NOT replayed on fetch() calls,
// so api() prompts for credentials on the first HTTP 401, builds an
// in-memory Basic header, attaches it to every subsequent call, and
// retries the failed call once. The decision (prompt / giveup / none)
// and the header builder are pure and live in the marked block; these
// pins lock the prompt budget and the give-up semantics.

test("R8-SecF3: AUTH_MAX_PROMPTS === 3", () => {
  assert.equal(AUTH_MAX_PROMPTS, 3);
});

test("R8-SecF3: authNextAction(200, 0, false) === 'none'; authNextAction(0, 0, false) === 'none' (fetch rejection never prompts)", () => {
  assert.equal(authNextAction(200, 0, false), "none");
  assert.equal(authNextAction(0, 0, false), "none");
});

test("R8-SecF3: authNextAction(401, 0, false) === 'prompt'", () => {
  assert.equal(authNextAction(401, 0, false), "prompt");
});

test("R8-SecF3: authNextAction(401, 3, false) === 'giveup' (budget exhausted)", () => {
  assert.equal(authNextAction(401, 3, false), "giveup");
});

test("R8-SecF3: authNextAction(401, 0, true) === 'giveup' (cancelled earlier); authNextAction(401, 2, true) === 'giveup'", () => {
  assert.equal(authNextAction(401, 0, true), "giveup");
  assert.equal(authNextAction(401, 2, true), "giveup");
});

test("R8-SecF3: buildBasicAuthHeader('tom', 's3cr3t') === 'Basic ' + btoa('tom:s3cr3t')", () => {
  assert.equal(buildBasicAuthHeader("tom", "s3cr3t"), "Basic " + btoa("tom:s3cr3t"));
});

test("R8-SecF3: buildBasicAuthHeader('', '') === 'Basic ' + btoa(':') (degenerate but valid header)", () => {
  assert.equal(buildBasicAuthHeader("", ""), "Basic " + btoa(":"));
});

test("R8-SecF3: buildBasicAuthHeader('bad', 'pw€') === null (€ is U+20AC, outside Latin-1 -> btoa throws)", () => {
  assert.equal(buildBasicAuthHeader("bad", "pw€"), null);
});

// --------------------------------------------------------------- OIDC wave 2
// OIDC login UX (wave 2): the server gains /api/auth/status (the
// auth-exempt mode probe), a full-page IdP login flow, and a session
// cookie. The two new pure decision points live in the marked block:
// onUnauthorizedAction() decides what the page does with a response
// given the probed auth mode (OIDC -> full-page login navigation,
// never a Basic prompt; basic/open -> the R8-SecF3 prompt/giveup flow
// delegated to authNextAction()); authHeaderState() decides what the
// header's auth area shows (identity chip / Sign in link / nothing).

test("OIDC wave 2: onUnauthorizedAction — non-401 is 'none' in every mode", () => {
  assert.equal(onUnauthorizedAction("oidc", 200, 0, false), "none");
  assert.equal(onUnauthorizedAction("oidc", 0, 0, false), "none");
  assert.equal(onUnauthorizedAction("basic", 200, 0, false), "none");
  assert.equal(onUnauthorizedAction("open", 500, 0, false), "none");
});

test("OIDC wave 2: onUnauthorizedAction — OIDC mode 401 -> 'login' (never the Basic prompt, even when given up or budget exhausted)", () => {
  assert.equal(onUnauthorizedAction("oidc", 401, 0, false), "login");
  assert.equal(onUnauthorizedAction("oidc", 401, 3, false), "login");
  assert.equal(onUnauthorizedAction("oidc", 401, 0, true), "login");
});

test("OIDC wave 2: onUnauthorizedAction — basic/open modes delegate to authNextAction byte-for-byte", () => {
  assert.equal(onUnauthorizedAction("basic", 401, 0, false), "prompt");
  assert.equal(onUnauthorizedAction("open", 401, 0, false), "prompt");
  assert.equal(onUnauthorizedAction("basic", 401, 3, false), "giveup");
  assert.equal(onUnauthorizedAction("open", 401, 0, true), "giveup");
  assert.equal(onUnauthorizedAction("basic", 401, 2, true), "giveup");
});

// Themed review (Bugs LOW-2): the "pending" sentinel (the initial
// _authMode value while the /api/auth/status probe is unresolved —
// page load runs the probe and the first poll IN PARALLEL) suppresses
// the 401 action entirely: neither prompt nor navigation, in every
// prompt/giveup state, until the mode is actually known.
test("Bugs LOW-2: onUnauthorizedAction — pending sentinel 401 -> 'none' (no prompt, no giveup, no navigation)", () => {
  assert.equal(onUnauthorizedAction("pending", 401, 0, false), "none");
  assert.equal(onUnauthorizedAction("pending", 401, 3, false), "none");
  assert.equal(onUnauthorizedAction("pending", 401, 0, true), "none");
  assert.equal(onUnauthorizedAction("pending", 401, 2, true), "none");
  // Non-401s are "none" in pending too (authNextAction's own rule).
  assert.equal(onUnauthorizedAction("pending", 200, 0, false), "none");
  assert.equal(onUnauthorizedAction("pending", 0, 0, false), "none");
});

test("OIDC wave 2: authHeaderState — OIDC authenticated -> identity chip with display name user.name || user.sub", () => {
  assert.deepEqual(
    authHeaderState({ mode: "oidc", authenticated: true,
                     user: { sub: "u-1", name: "Alice", email: "a@b" } }),
    { kind: "identity", name: "Alice" },
  );
  // name missing/empty -> fall back to sub.
  assert.deepEqual(
    authHeaderState({ mode: "oidc", authenticated: true,
                     user: { sub: "u-1", name: "", email: "a@b" } }),
    { kind: "identity", name: "u-1" },
  );
  assert.deepEqual(
    authHeaderState({ mode: "oidc", authenticated: true,
                     user: { sub: "u-1", email: "a@b" } }),
    { kind: "identity", name: "u-1" },
  );
});

test("OIDC wave 2: authHeaderState — OIDC anonymous -> 'signin' (the header's Sign in link)", () => {
  assert.deepEqual(
    authHeaderState({ mode: "oidc", authenticated: false, user: null }),
    { kind: "signin" },
  );
});

test("OIDC wave 2: authHeaderState — authenticated but no usable user -> defensive 'signin' (never a blank identity chip)", () => {
  assert.deepEqual(
    authHeaderState({ mode: "oidc", authenticated: true, user: null }),
    { kind: "signin" },
  );
  assert.deepEqual(
    authHeaderState({ mode: "oidc", authenticated: true,
                     user: { sub: "", name: "" } }),
    { kind: "signin" },
  );
});

test("OIDC wave 2: authHeaderState — basic/open modes -> 'none' (no auth UI at all)", () => {
  assert.deepEqual(authHeaderState({ mode: "basic", authenticated: false, user: null }), { kind: "none" });
  assert.deepEqual(authHeaderState({ mode: "open", authenticated: false, user: null }), { kind: "none" });
});

test("OIDC wave 2: authHeaderState — null/missing status body -> 'none' (probe never answered)", () => {
  assert.deepEqual(authHeaderState(null), { kind: "none" });
  assert.deepEqual(authHeaderState({}), { kind: "none" });
});

// --------------------------------------------------------------- R11-M1
// R11-M1 (round-11 Bugs M-1): refresh() used to commit whatever body
// the /api/models poll returned to lastData without checking the HTTP
// status. In Basic-auth mode a 401 poll delivers body
// {"error":"authentication required"} (truthy!), which then broke
// render() (lastData.models.filter -> TypeError, swallowed by
// refresh()'s catch{}), freezing the UI on stale data with no
// self-heal path while the 401 persisted. pollAccepts() is the
// extracted pure decision: accept ONLY an HTTP 200 whose body
// carries a `models` array.

test("R11-M1: pollAccepts — 200 + {models, discovered} -> accepted", () => {
  assert.equal(
    pollAccepts({ status: 200, body: { models: [{ id: "m1" }], discovered: [] } }),
    true,
  );
});

test("R11-M1: pollAccepts — 401 + error envelope (the M-1 bug) -> rejected", () => {
  assert.equal(
    pollAccepts({ status: 401, body: { error: "authentication required" } }),
    false,
  );
});

test("R11-M1: pollAccepts — status 0 + body null (fetch rejected) -> rejected", () => {
  assert.equal(pollAccepts({ status: 0, body: null }), false);
});

test("R11-M1: pollAccepts — 200 + body null (non-JSON response) -> rejected", () => {
  assert.equal(pollAccepts({ status: 200, body: null }), false);
});

test("R11-M1: pollAccepts — 200 + error-envelope body (no models array) -> rejected", () => {
  assert.equal(
    pollAccepts({ status: 200, body: { error: "something went wrong" } }),
    false,
  );
  // models present but NOT an array is also a rejection (render() would
  // throw on .filter).
  assert.equal(
    pollAccepts({ status: 200, body: { models: "not-an-array" } }),
    false,
  );
});

// ------------------------------------------------------------- search (UI request)
// filterModels' third argument: a free-text query matched
// case-insensitively against name / repo_id / id / note.
const searchFixture = [
  { name: "Daisy Rose 27B", repo_id: "radixark/daisyrose-27b-nvfp4", note: "main coder" },
  { name: "qwen-coder", repo_id: "qwen/qwen3-coder-30b", note: null },
  { id: "civitai-99-sdxl", name: "sdxl", hot: true },
];

test("search: empty/absent query behaves like no filter (all modes)", () => {
  assert.equal(filterModels(searchFixture, "all", "").length, 3);
  assert.equal(filterModels(searchFixture, "all").length, 3);
  assert.equal(filterModels(searchFixture, "hot", "").length, 1);
});

test("search: matches name / repo_id / id / note case-insensitively", () => {
  assert.deepEqual(
    filterModels(searchFixture, "all", "DAISY").map((m) => m.name),
    ["Daisy Rose 27B"]);
  assert.deepEqual(
    filterModels(searchFixture, "all", "qwen3").map((m) => m.name),
    ["qwen-coder"]);
  assert.deepEqual(
    filterModels(searchFixture, "all", "civitai-99").map((m) => m.name),
    ["sdxl"]);
  assert.deepEqual(
    filterModels(searchFixture, "all", "main coder").map((m) => m.name),
    ["Daisy Rose 27B"]);
});

test("search: no match -> empty; combines with the hot/not-hot filter", () => {
  assert.deepEqual(filterModels(searchFixture, "all", "nope-nowhere"), []);
  assert.deepEqual(
    filterModels(searchFixture, "not-hot", "sdxl").map((m) => m.name),
    [], "sdxl is hot -> excluded by the not-hot filter even on a match");
  assert.deepEqual(
    filterModels(searchFixture, "hot", "sdxl").map((m) => m.name),
    ["sdxl"]);
});

test("search: non-string query is ignored (defensive)", () => {
  assert.equal(filterModels(searchFixture, "all", undefined).length, 3);
  assert.equal(filterModels(searchFixture, "all", null).length, 3);
});
