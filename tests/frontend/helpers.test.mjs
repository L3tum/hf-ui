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
// Tests #3 (round-15 review) added destSelHtml(), the last render
// builder in the block that no test had ever executed, and Lint M2
// added the srcBadge() pins that justify its binding in this harness.
const {
  esc, humanSize, fmtDate,
  srcBadge, nameLink, rowHtml, discItemHtml, noteHtml, destSelHtml,
  pickPollIntervalMs, filterModels, buildDeleteItems,
  POLL_ACTIVE_MS, POLL_IDLE_MS,
  AUTH_MAX_PROMPTS, authNextAction, buildBasicAuthHeader,
  onUnauthorizedAction, authHeaderState,
  pollAccepts,
  sortModels, statusCounts, chipsHtml,
  sseErrorDecision, SSE_ERROR_BUDGET,
  takeSeqStream, fmtActivityEvent,
} = new Function(
  block + "\nreturn { esc, humanSize, fmtDate, srcBadge, nameLink, rowHtml, discItemHtml, noteHtml, "
        + "destSelHtml, "
        + "pickPollIntervalMs, filterModels, buildDeleteItems, POLL_ACTIVE_MS, POLL_IDLE_MS, "
        + "AUTH_MAX_PROMPTS, authNextAction, buildBasicAuthHeader, "
        + "onUnauthorizedAction, authHeaderState, pollAccepts, "
        + "sortModels, statusCounts, chipsHtml, "
        + "sseErrorDecision, SSE_ERROR_BUDGET, "
        + "takeSeqStream, fmtActivityEvent };",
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
  // Tests #3: local_dir is a hand-editable state.json field, and it is
  // also what destSelHtml() puts into an <option value> AND its label.
  // alert(8) keeps it distinguishable from the repo_id/name payloads.
  local_dir: `"><img src=x onerror=alert(8)>`,
  busy: false,
};

// Tests #3: the sibling `discovered` list rowHtml() receives. Its
// dest_dir names come from a disk scan, so they are attacker-shapeable
// the same way. It is a sibling fixture (not folded into
// hostileRecord) because the existing rowHtml() pin calls the builder
// with NO second argument, and silently changing that call would
// weaken the pin above rather than extend it.
const hostileDiscovered = [
  { dest_dir: `'"><svg onload=alert(9)>`, size_bytes: 1 },
  { dest_dir: "/models/legit/dir", size_bytes: 2 },
  { repo_id: "org/not-a-dest", cache_dir: "/cache/x", size_bytes: 3 },
];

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

// --------------------------------------------------------------- Tests #3
// Tests #3 (round-15 review): destSelHtml() — the destination-dir
// dropdown in every HF row — sits INSIDE the pinned block but had ZERO
// coverage. No test ever called it, so its five interpolation sites
// (the select's data-dest-for, the assigned dir's option value AND
// label, and every discovered dir's option value AND label) had never
// been executed, let alone with hostile data. Both fields are
// attacker-shapeable: local_dir is a hand-editable state.json field,
// dest_dir is a directory name read off disk during discovery.
//
// EMPIRICAL RESULT — NO XSS FOUND. The probe behind these pins ran
// `"><img src=x onerror=alert(1)>`, `' onmouseover='alert(2)'`, a
// backtick/& variant and a `</option><option>` splice through every
// site: each came out entity-escaped (esc() applied at value AND
// label), so index.html needed NO change. What was missing was the
// PIN: with nothing calling destSelHtml(), dropping any one of those
// esc() calls would have kept all 91 tests green. That is the hole
// these tests close.

const destBase = {
  id: "org--dest", source: "huggingface", repo_id: "org/dest", name: "org/dest",
  status: "done", size_bytes: 0, hot: false, update_available: false, busy: false,
};

test("Tests #3: destSelHtml — only huggingface records get a select at all", () => {
  assert.equal(destSelHtml({ ...destBase, source: "civitai.com" },
    [{ dest_dir: "/models/a" }]), "");
  assert.equal(destSelHtml({ ...destBase, source: "civitai.red" }, null), "");
  assert.equal(destSelHtml({ ...destBase, source: null }, null), "");
});

test("Tests #3: destSelHtml — unassigned record: 'assign dir…' selected, no clear option", () => {
  const out = destSelHtml({ ...destBase }, [{ dest_dir: "/models/a" }]);
  assert.ok(out.startsWith('<select class="dest-sel"'), out);
  assert.ok(out.endsWith("</select>"), out);
  assert.ok(out.includes('<option value="" selected>assign dir…</option>'), out);
  assert.ok(!out.includes("__clear__"), "nothing assigned -> nothing to clear");
  assert.equal((out.match(/ selected/g) || []).length, 1, "exactly one selected option");
  assert.ok(!out.includes(" disabled"));
});

test("Tests #3: destSelHtml — assigned record: its dir is selected + 'clear assignment' appears", () => {
  const out = destSelHtml({ ...destBase, local_dir: "/models/a" },
    [{ dest_dir: "/models/b" }]);
  assert.ok(out.includes('<option value="">assign dir…</option>'),
    "the placeholder must NOT stay selected once a dir is assigned");
  assert.ok(out.includes('<option value="/models/a" selected>/models/a</option>'), out);
  assert.ok(out.includes('<option value="/models/b">/models/b</option>'), out);
  assert.ok(out.includes('<option value="__clear__">clear assignment</option>'), out);
  assert.equal((out.match(/ selected/g) || []).length, 1);
  // __clear__ is the sentinel the glue turns into local_dir: null — pin
  // the spelling, the server contract depends on it.
});

test("Tests #3: destSelHtml — only discovered entries WITH dest_dir become options", () => {
  const out = destSelHtml({ ...destBase }, [
    { dest_dir: "/models/a" },
    { repo_id: "org/untracked", cache_dir: "/cache/x" },   // HF cache candidate
    { source: "civitai.com", cache_dir: "/c" },            // Civitai candidate
  ]);
  assert.ok(out.includes('value="/models/a"'));
  assert.ok(!out.includes("org/untracked"), "cache candidates must not join the dest list");
  assert.ok(!out.includes("/cache"), "cache candidates must not join the dest list");
});

test("Tests #3: destSelHtml — null/missing discovered list yields the placeholder alone", () => {
  const only = '<option value="" selected>assign dir…</option></select>';
  assert.ok(destSelHtml({ ...destBase }, null).endsWith(only));
  assert.ok(destSelHtml({ ...destBase }).endsWith(only));
});

test("Tests #3: destSelHtml — a busy record's select is disabled (no assigning mid-job)", () => {
  assert.ok(destSelHtml({ ...destBase, busy: true }, []).includes(" disabled"));
  assert.ok(!destSelHtml({ ...destBase, busy: false }, []).includes(" disabled"));
});

test("Themed round-16: destSelHtml — a dir that is BOTH assigned and discovered renders ONCE, selected (dedupe)", () => {
  // THE CONSCIOUS EDIT the old pinned quirk asked for: the option list
  // is now deduped by path. The assigned option (the one carrying
  // `selected`) is the survivor; the discovered copy is skipped. The
  // posted value is the same string either way, so this is purely the
  // cosmetic duplicate-option defect going away.
  const out = destSelHtml({ ...destBase, local_dir: "/models/a" },
    [{ dest_dir: "/models/a" }, { dest_dir: "/models/b" }]);
  assert.equal(out.split('<option value="/models/a"').length - 1, 1,
    "assigned dir that is also discovered must render exactly one option");
  assert.ok(out.includes('<option value="/models/a" selected>/models/a</option>'),
    "the surviving option is the assigned one AND stays selected: " + out);
  assert.ok(out.includes('<option value="/models/b">/models/b</option>'),
    "other discovered dirs keep rendering, unselected");
  assert.ok(out.includes('<option value="__clear__">clear assignment</option>'));
  assert.equal((out.match(/ selected/g) || []).length, 1,
    "exactly one selected option");
});

test("Themed round-16: destSelHtml — dedupe compares paths verbatim (a different dir is NOT skipped)", () => {
  // The dedupe gate is `d.dest_dir === cur`, not a prefix/substring
  // match: /models/a must not swallow /models/ab or /models/a/extra.
  const out = destSelHtml({ ...destBase, local_dir: "/models/a" },
    [{ dest_dir: "/models/ab" }, { dest_dir: "/models/a" }]);
  assert.equal(out.split("<option").length - 1, 4,
    "placeholder + selected /models/a + /models/ab + clear: " + out);
  assert.ok(out.includes('<option value="/models/ab">/models/ab</option>'));
});

test("Tests #3: destSelHtml — hostile local_dir stays escaped in the option value AND the label", () => {
  const payload = `"><img src=x onerror=alert(8)>`;
  const out = destSelHtml({ ...destBase, local_dir: payload }, null);
  assert.ok(!out.includes(payload), "raw attribute-breakout leaked into the option");
  assert.ok(!out.includes("<img"), "raw <img> tag leaked into the option");
  assert.ok(out.includes('value="&quot;&gt;&lt;img src=x onerror=alert(8)&gt;" selected>'), out);
  assert.ok(out.includes('>&quot;&gt;&lt;img src=x onerror=alert(8)&gt;</option>'), out);
});

test("Tests #3: destSelHtml — hostile dest_dir (a scanned directory name) stays escaped", () => {
  const payload = `'"><x y=&z>`;
  const out = destSelHtml({ ...destBase }, [{ dest_dir: payload }]);
  assert.ok(!out.includes(payload), "raw payload leaked into the option list");
  assert.ok(out.includes('value="&#39;&quot;&gt;&lt;x y=&amp;z&gt;"'), out);
  assert.ok(out.includes('>&#39;&quot;&gt;&lt;x y=&amp;z&gt;</option>'), out);
});

test("Tests #3: destSelHtml — a </option> splice cannot inject an extra option", () => {
  const out = destSelHtml({ ...destBase },
    [{ dest_dir: `</option><option value="x">injected</option>` }]);
  // The hostile dir is ONE option whose text is the whole payload; the
  // injected attribute/value must not survive as markup.
  assert.equal(out.split("<option").length - 1, 2, "placeholder + the one hostile option");
  assert.ok(!out.includes('value="x">injected'), out);
});

test("Tests #3: destSelHtml — hostile record id stays escaped in data-dest-for", () => {
  const out = destSelHtml({ ...destBase, id: `" onmouseover="alert(9)"` }, null);
  assert.ok(!out.includes(`" onmouseover="alert(9)"`), "raw attribute payload leaked");
  assert.ok(out.includes('data-dest-for="&quot; onmouseover=&quot;alert(9)&quot;"'), out);
});

test("Tests #3: rowHtml — hostile local_dir + dest_dir flow through the row's dest select escaped", () => {
  const out = rowHtml(hostileRecord, hostileDiscovered);
  assert.ok(out.startsWith("<tr>"), "the row template itself still renders");
  assert.equal((out.match(/<select /g) || []).length, 1, "one dest select per HF row");
  assert.ok(!out.includes(`"><img src=x onerror=alert(8)>`), "raw local_dir payload leaked");
  assert.ok(!out.includes(`'><svg onload=alert(9)>`), "raw dest_dir payload leaked");
  assert.ok(!out.includes("<svg"), "raw <svg> payload leaked");
  assert.ok(out.includes("&quot;&gt;&lt;img src=x onerror=alert(8)&gt;"), out);
  assert.ok(out.includes("&#39;&quot;&gt;&lt;svg onload=alert(9)&gt;"), out);
  // The benign dir still renders, so escaping did not swallow the list.
  assert.ok(out.includes('<option value="/models/legit/dir">/models/legit/dir</option>'), out);
});

test("Tests #3: discItemHtml — the dest_dir branch escapes its label, element id and data-dir", () => {
  const payload = `"><img src=x onerror=alert(8)>`;
  const out = discItemHtml({ dest_dir: payload, size_bytes: 1 });
  assert.ok(!out.includes(payload), "raw attribute payload leaked");
  assert.ok(!out.includes("<img"), "raw <img> payload leaked");
  assert.ok(out.includes('id="disc-repo-&quot;&gt;&lt;img src=x onerror=alert(8)&gt;"'), out);
  assert.ok(out.includes('data-dir="&quot;&gt;&lt;img src=x onerror=alert(8)&gt;"'), out);
  assert.ok(out.includes('<span class="nm">&quot;&gt;&lt;img src=x onerror=alert(8)&gt;'), out);
});

// --------------------------------------------------------------- Lint M2
// Lint M2 (round-15 review): widening the ESLint gate to
// tests/frontend/ flagged `srcBadge` as bound-but-never-used. Checked
// before deleting: `git log -S 'srcBadge('` shows ZERO direct calls in
// EVERY revision of this file, so this was an UNWRITTEN pin, not a
// silently-dropped one — deleting the binding would have buried the
// gap instead of closing it. srcBadge() has two esc() sites over
// `source`, which Security L-1 established is operator-controlled
// state.json data, and its unknown-source branch was executed by no
// test at all. These pins are why the binding stays.

test("Lint M2: srcBadge — huggingface renders the fixed HF badge (interpolates no data)", () => {
  assert.equal(srcBadge({ source: "huggingface" }), '<span class="badge src-hf">HF</span>');
});

test("Lint M2: srcBadge — a civitai host renders its source text, escaped", () => {
  assert.equal(srcBadge({ source: "civitai.red" }),
    '<span class="badge src-civitai">civitai.red</span>');
});

test("Lint M2: srcBadge — hostile source is escaped on BOTH the civitai and the unknown branch", () => {
  const p = `"><img src=x onerror=alert(1)>`;
  assert.equal(srcBadge({ source: p }),
    '<span class="badge">&quot;&gt;&lt;img src=x onerror=alert(1)&gt;</span>');
  assert.equal(srcBadge({ source: `civitai${p}` }),
    '<span class="badge src-civitai">civitai&quot;&gt;&lt;img src=x onerror=alert(1)&gt;</span>');
});

test("Lint M2: srcBadge — missing source renders the '?' placeholder", () => {
  assert.equal(srcBadge({}), '<span class="badge">?</span>');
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

// ------------------------------------------------------------- UI/UX pass
// The UI/UX research pass added three pure decision points to the
// marked block: sortModels (the sortable model-table columns),
// statusCounts (the per-status tallies behind the status chips), and
// chipsHtml (the chips row + "N of M models" count line). Plus two
// behavioral additions to existing helpers: filterModels' fourth
// argument (the status dimension) and rowHtml's third argument (the
// in-flight "checking…" indicator). These pins lock the pre-render
// semantics the UI depends on.

const sortFixture = [
  { name: "beta-model", status: "done", size_bytes: 2048,
    downloaded_at: "2024-02-01T00:00:00Z", publish_date: "2023-05-01T00:00:00Z" },
  { name: "Alpha-model", status: "error", size_bytes: null,
    downloaded_at: null, publish_date: "2024-01-01T00:00:00Z" },
  { name: "gamma", status: "downloading", size_bytes: 512,
    downloaded_at: "2024-01-01T00:00:00Z", publish_date: null },
];

test("UI/UX: sortModels — null/unknown key returns the input UNCHANGED (server order is the default)", () => {
  assert.equal(sortModels(sortFixture, null, 1), sortFixture);
  assert.equal(sortModels(sortFixture, undefined, 1), sortFixture);
  assert.equal(sortModels(sortFixture, "last-check", 1), sortFixture);   // not a sortable column
});

test("UI/UX: sortModels — name is case-insensitive asc/desc", () => {
  assert.deepEqual(
    sortModels(sortFixture, "name", 1).map((m) => m.name),
    ["Alpha-model", "beta-model", "gamma"]);
  assert.deepEqual(
    sortModels(sortFixture, "name", -1).map((m) => m.name),
    ["gamma", "beta-model", "Alpha-model"]);
});

test("UI/UX: sortModels — status string order (case-insensitive)", () => {
  // "done" < "downloading" lexicographically ('n' < 'w' at position 2).
  assert.deepEqual(
    sortModels(sortFixture, "status", 1).map((m) => m.status),
    ["done", "downloading", "error"]);
  assert.deepEqual(
    sortModels(sortFixture, "status", -1).map((m) => m.status),
    ["error", "downloading", "done"]);
});

test("UI/UX: sortModels — size compares numerically; nulls LAST in BOTH directions", () => {
  assert.deepEqual(
    sortModels(sortFixture, "size", 1).map((m) => m.size_bytes),
    [512, 2048, null]);
  assert.deepEqual(
    sortModels(sortFixture, "size", -1).map((m) => m.size_bytes),
    [2048, 512, null]);
});

test("UI/UX: sortModels — downloaded/published ISO dates order chronologically; nulls last", () => {
  assert.deepEqual(
    sortModels(sortFixture, "downloaded", 1).map((m) => m.downloaded_at),
    ["2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z", null]);
  assert.deepEqual(
    sortModels(sortFixture, "published", -1).map((m) => m.publish_date),
    ["2024-01-01T00:00:00Z", "2023-05-01T00:00:00Z", null]);
});

test("UI/UX: sortModels — returns a NEW array and never mutates the input", () => {
  const out = sortModels(sortFixture, "name", 1);
  assert.notEqual(out, sortFixture);
  assert.deepEqual(
    sortFixture.map((m) => m.name),
    ["beta-model", "Alpha-model", "gamma"],
    "input order must be untouched by sortModels");
});

test("UI/UX: statusCounts — per-status tallies + the 'updates' attention count", () => {
  const counts = statusCounts([
    { status: "done", update_available: true },
    { status: "done", update_available: false },
    { status: "error" },
    { update_available: true },   // missing status -> "unknown"
  ]);
  assert.deepEqual(counts, { done: 2, error: 1, unknown: 1, updates: 2 });
});

test("UI/UX: statusCounts — empty/null list -> only the (zero) updates key", () => {
  assert.deepEqual(statusCounts([]), { updates: 0 });
  assert.deepEqual(statusCounts(null), { updates: 0 });
});

test("UI/UX: filterModels — 4th arg status: exact status match", () => {
  const models = [
    { name: "a", status: "done" },
    { name: "b", status: "error" },
    { name: "c", status: "error", update_available: true },
  ];
  assert.deepEqual(
    filterModels(models, "all", "", "error").map((m) => m.name),
    ["b", "c"]);
  assert.deepEqual(
    filterModels(models, "all", "", "done").map((m) => m.name),
    ["a"]);
});

test("UI/UX: filterModels — the 'updates' pseudo-status selects update_available === true", () => {
  const models = [
    { name: "a", status: "done", update_available: true },
    { name: "b", status: "done", update_available: false },
    { name: "c", status: "error" },                 // key missing -> not true
  ];
  assert.deepEqual(
    filterModels(models, "all", "", "updates").map((m) => m.name),
    ["a"]);
});

test("UI/UX: filterModels — status arg absent/null = no constraint (pre-pass 3-arg behavior)", () => {
  const models = [{ name: "a", status: "done" }, { name: "b", status: "error" }];
  assert.equal(filterModels(models, "all", "", null).length, 2);
  assert.equal(filterModels(models, "all", "", undefined).length, 2);
  assert.equal(filterModels(models, "all", "").length, 2);
});

test("UI/UX: filterModels — status combines with the hot/not-hot mode and the query", () => {
  const mixed = [
    { name: "hot-err", status: "error", hot: true },
    { name: "cold-err", status: "error", hot: false },
    { name: "cold-done", status: "done", hot: false },
  ];
  assert.deepEqual(
    filterModels(mixed, "hot", "", "error").map((m) => m.name),
    ["hot-err"]);
  assert.deepEqual(
    filterModels(mixed, "not-hot", "err", "error").map((m) => m.name),
    ["cold-err"]);
  assert.deepEqual(filterModels(mixed, "all", "zzz", "error"), []);
});

test("UI/UX: chipsHtml — non-zero statuses render in attention order (error first), with the count line", () => {
  const html = chipsHtml({ done: 14, updating: 2, error: 1, updates: 2 }, null, 17, 17);
  assert.ok(html.indexOf('data-status="error"') < html.indexOf('data-status="updating"'));
  assert.ok(html.indexOf('data-status="updating"') < html.indexOf('data-status="done"'));
  assert.ok(html.includes('data-status="updates"'), "attention chip for available updates");
  assert.ok(html.includes("17 models"), "visible === total -> plain 'N models'");
  assert.ok(!html.includes("active"), "no chip active when the filter is unset");
});

test("UI/UX: chipsHtml — zero-count statuses omitted; the active chip is marked; 'N of M' when filtered", () => {
  const html = chipsHtml({ error: 1 }, "error", 1, 5);
  assert.ok(html.includes('class="status-chip active attention"'));
  assert.ok(!html.includes('data-status="done"'), "zero-count status must not render");
  assert.ok(html.includes("1 of 5 models"));
  // The single-model grammar: "1 model" (no plural s) when visible === total === 1.
  assert.ok(chipsHtml({ done: 1 }, null, 1, 1).includes("1 model"));
  // Empty library.
  assert.ok(chipsHtml({ updates: 0 }, null, 0, 0).includes("0 models"));
});

test("UI/UX: chipsHtml — unexpected status values trail the fixed order alphabetically", () => {
  const html = chipsHtml({ zeta: 1, alpha: 1, done: 1, updates: 0 }, null, 3, 3);
  assert.ok(html.indexOf('data-status="alpha"') < html.indexOf('data-status="zeta"'));
  assert.ok(html.indexOf('data-status="done"') < html.indexOf('data-status="alpha"'));
});

test("UI/UX: chipsHtml — hostile status value is entity-escaped (state-file data)", () => {
  const html = chipsHtml({ "<b>x</b>": 1 }, "<b>x</b>", 1, 1);
  assert.ok(!html.includes("<b>x</b>"));
  assert.ok(html.includes("&lt;b&gt;x&lt;/b&gt;"));
});

test("UI/UX: rowHtml — checkingIds marks the check button 'checking…' + disabled", () => {
  const m = {
    id: "org--x", source: "huggingface", repo_id: "org/x", name: "org/x",
    status: "done", size_bytes: 10, hot: false, update_available: false,
    downloaded_at: "2024-01-01T00:00:00Z", publish_date: "2024-01-01T00:00:00Z",
    busy: false,
  };
  const plain = rowHtml(m);
  assert.ok(plain.includes(">check</button>"), "default renders the 'check' label");
  const checking = rowHtml(m, [], new Set(["org--x"]));
  assert.ok(checking.includes("checking…"), "in-flight -> 'checking…' label");
  assert.ok(
    /data-action="check-one"[^>]*disabled/.test(checking),
    "in-flight check button must be disabled (no double-click)");
  assert.ok(!checking.includes(">check</button>"));
  // A DIFFERENT id is not marked.
  const other = rowHtml(m, [], new Set(["civitai-9-y"]));
  assert.ok(!other.includes("checking…"));
  // No third argument (legacy 2-arg call) -> never checking.
  assert.ok(!rowHtml(m).includes("checking…"));
});

// ------------------------------------------------------- SSE watchdog
// The EventSource onerror state machine — extracted PURE into the
// marked block (sseErrorDecision + SSE_ERROR_BUDGET) so these pins
// execute it (Perf #4 review fix): CLOSED = terminal (permanent
// polling fallback, never re-open), CONNECTING = count strikes until
// the budget exhausts (es.close() + fallback). The remaining glue
// (scheduleRefresh's sseAlive branch, pollLogs's ungating) stays
// lint-only per research-sse §6 — this is the piece that is state
// logic.

test("SSE watchdog: SSE_ERROR_BUDGET === 3 (the strike literal)", () => {
  assert.equal(SSE_ERROR_BUDGET, 3);
});

test("SSE watchdog: CLOSED (readyState 2) -> 'fallback' — terminal, permanent polling, no es.close() needed", () => {
  assert.deepEqual(sseErrorDecision(2, 0), { action: "fallback", strikes: 0 });
  // Strikes are moot in the terminal state — whatever the count was,
  // the decision is the same.
  assert.deepEqual(sseErrorDecision(2, 5), { action: "fallback", strikes: 5 });
});

test("SSE watchdog: CONNECTING (readyState 0) -> strikes 1..2 -> 'count' (the browser auto-retries)", () => {
  assert.deepEqual(sseErrorDecision(0, 0), { action: "count", strikes: 1 });
  assert.deepEqual(sseErrorDecision(0, 1), { action: "count", strikes: 2 });
});

test("SSE watchdog: CONNECTING with the budget exhausted -> 'giveup' (es.close() + polling fallback)", () => {
  assert.deepEqual(sseErrorDecision(0, 2), { action: "giveup", strikes: 3 });
  // Beyond the budget (defensive: the glue stops counting after
  // giveup, but the decision must stay terminal).
  assert.deepEqual(sseErrorDecision(0, 3), { action: "giveup", strikes: 4 });
});

test("SSE watchdog: the budget RESETS when the stream opens (a fresh stream starts at strikes=0)", () => {
  // The glue does `sseErrors = 0` in es.onopen — the pure contract
  // that reset feeds: after an open, the NEXT error is strike 1
  // again even though strikes piled up before the open.
  const preOpen = sseErrorDecision(0, 1);    // strike 2 pre-open
  const postOpen = sseErrorDecision(0, 0);   // post-open: budget reset
  assert.equal(postOpen.action, "count");
  assert.equal(postOpen.strikes, 1);
  assert.notEqual(preOpen.strikes, postOpen.strikes);
});

test("SSE watchdog: OPEN (readyState 1) never reaches onerror per spec — must not claim the terminal 'fallback'", () => {
  // Spec-wise unreachable (onerror fires only from CONNECTING or
  // CLOSED); the decision must at minimum keep counting.
  const d = sseErrorDecision(1, 0);
  assert.equal(d.action, "count");
});

// ------------------------------------- Bugs LOW-2: the seq-cursor dedupe
// The two live-update delivery paths — the 4 s poll and the SSE "logs"
// batch — feed ONE view out of ONE server-side seq space. That contract
// is server-side already (tests/api/test_sse_events.py spec item 5: the
// SSE log batches carry the SAME seq values GET /api/logs serves, so
// "the client cursor dedupes"). The client never honoured it: each path
// read the cursor BEFORE its await and committed it AFTER, so whenever
// both were in flight the second response re-appended rows the first had
// already painted. takeSeqStream() is the missing client half — what a
// batch may render, decided against the cursor as it is NOW. The real
// wiring (both paths, interleaved) runs in tests/frontend/glue.test.mjs.
// Contract: { entries: rows not yet rendered, input order kept;
//             last: the new high-water, never below the incoming cursor }.

const seqRow = (seq) => ({ seq, level: "info", ts: "00:00:00", src: "t", msg: `line ${seq}` });

test("takeSeqStream: a batch ahead of the cursor renders whole and moves the cursor to its high-water", () => {
  const b = takeSeqStream(0, [seqRow(1), seqRow(2)], 2);
  assert.deepEqual(b.entries.map((e) => e.seq), [1, 2]);
  assert.equal(b.last, 2);
});

test("takeSeqStream: rows the cursor already passed are dropped — that IS the dedupe", () => {
  // The poll body was fetched with after=0; while it was in flight the
  // stream rendered seqs 1..3 and advanced the cursor. Appending the
  // body as-is is the duplicate-row defect.
  const b = takeSeqStream(3, [seqRow(1), seqRow(2), seqRow(3), seqRow(4)], 4);
  assert.deepEqual(b.entries.map((e) => e.seq), [4]);
  assert.equal(b.last, 4);
});

test("takeSeqStream: a stale batch can never REWIND the cursor", () => {
  // A plain commit (`cursor = body.last`) here would put the cursor back
  // to 4, and the next poll would re-serve 5.. — i.e. re-render rows
  // already on screen. The high-water is a max, not an assignment.
  const b = takeSeqStream(10, [], 4);
  assert.deepEqual(b.entries, []);
  assert.equal(b.last, 10);
});

test("takeSeqStream: `last` advances the cursor even when nothing is fresh", () => {
  // The server returns its high-water with an EMPTY entry list so a
  // client cursor always moves forward (the documented /api/logs +
  // /api/audit protocol: "last returned even when the entry list is
  // empty so the cursor always advances").
  const b = takeSeqStream(5, [], 9);
  assert.deepEqual(b.entries, []);
  assert.equal(b.last, 9);
});

test("takeSeqStream: input order is preserved — it never re-sorts a batch", () => {
  // The other path may already have painted rows BELOW these, so
  // re-sorting here would interleave the new rows under existing ones.
  // The batch keeps its own arrival order and the cursor still lands on
  // the highest seq it carries.
  const b = takeSeqStream(0, [seqRow(3), seqRow(1), seqRow(2)], 3);
  assert.deepEqual(b.entries.map((e) => e.seq), [3, 1, 2]);
  assert.equal(b.last, 3);
});

test("takeSeqStream: the -1 clear-view marker still renders a LIVE batch", () => {
  // -1 is the clear-view marker: "re-baseline, do not replay". The POLL
  // honours that by not appending at all (glue-side, pinned in
  // glue.test.mjs); for the shared helper -1 is simply OLDER than every
  // served row. It must never swallow a batch, because while the stream
  // is alive pollLogs() returns early and never consumes the marker —
  // research-sse §5: the stream paints even while the panel is hidden.
  const b = takeSeqStream(-1, [seqRow(7), seqRow(8)], 8);
  assert.deepEqual(b.entries.map((e) => e.seq), [7, 8]);
  assert.equal(b.last, 8);
});

test("takeSeqStream: a row with no numeric seq is rendered and never moves the cursor", () => {
  // Both server paths stamp seq on EVERY entry (hf_ui/logbuf.py,
  // hf_ui/audit.py), so this is defensive only: unnumbered data cannot
  // take part in the contract, and dropping it would silently lose a
  // row. Rendering it risks at most one duplicate, which is the
  // cheaper failure for a "what happened" view.
  const b = takeSeqStream(5, [{ msg: "unnumbered" }], undefined);
  assert.equal(b.entries.length, 1);
  assert.equal(b.last, 5);
});

test("takeSeqStream: a missing or malformed batch renders nothing and keeps the cursor", () => {
  assert.deepEqual(takeSeqStream(4, undefined, undefined), { entries: [], last: 4 });
  assert.deepEqual(takeSeqStream(4, null, null), { entries: [], last: 4 });
  assert.deepEqual(takeSeqStream(4, [], undefined), { entries: [], last: 4 });
  assert.deepEqual(takeSeqStream(4, "nope", "nope"), { entries: [], last: 4 });
});

// ------------------------------------- fmtActivityEvent (coverage gap)
// fmtActivityEvent() is the Activity tab's whole row formatter and used
// to sit in the un-extracted tail: no test had ever RUN it (the one test
// that named it asserted only that it does not escape, which it could
// not check without calling it). Moving it into the marked block is
// behaviour-preserving — the block is DOM-free and this function is pure
// string building. Its sink is appendActivityEvents()'s `line.textContent`
// (text, never innerHTML), which is why the no-escaping decision below is
// the right one and stays unpinned by esc().
// Entry shape = hf_ui/audit.py's record(): top-level seq/ts/actor/action
// /model/params/changes/result/error/job.

test("fmtActivityEvent: '<ts> <actor> <action>' with the anonymous + '?' placeholders", () => {
  assert.equal(
    fmtActivityEvent({ ts: "12:00:00", actor: "admin", action: "add", result: "ok" }),
    "12:00:00 admin add");
  // Missing actor -> the server's own "anonymous" default (audit.record).
  assert.equal(
    fmtActivityEvent({ ts: "12:00:00", action: "scan", result: "ok" }),
    "12:00:00 anonymous scan");
  // Missing ts / action -> the "?" placeholders, never "undefined".
  assert.equal(fmtActivityEvent({ actor: "a", action: "x" }), "? a x");
  assert.equal(fmtActivityEvent({ ts: "T", actor: "a", action: "" }), "T a ?");
});

test("fmtActivityEvent: the target prefers the model NAME, then its id, then the job", () => {
  const ev = (extra) => fmtActivityEvent({ ts: "T", actor: "a", action: "x", ...extra });
  assert.equal(ev({ model: { id: "org--m", name: "My Model" } }), "T a x My Model");
  assert.equal(ev({ model: { id: "org--m" } }), "T a x org--m");
  // A model without an id does NOT win the slot (the gate is on .id), so
  // the job bracket renders instead.
  assert.equal(ev({ model: { name: "Nameless" }, job: "job-9" }), "T a x [job-9]");
  assert.equal(ev({ job: "job-9" }), "T a x [job-9]");
  assert.equal(ev({}), "T a x");
});

test("fmtActivityEvent: changes render 'field: before → after' with the (none) sentinel", () => {
  const ev = (changes) => fmtActivityEvent({ ts: "T", actor: "a", action: "set", changes });
  assert.equal(
    ev({ quant: { before: "fp16", after: "q8_0" }, note: { before: null, after: "hi" } }),
    "T a set  quant: fp16 → q8_0, note: (none) → hi");
  // "" counts as "no previous value" alongside null/undefined.
  assert.equal(ev({ f: { before: "", after: "x" } }), "T a set  f: (none) → x");
  assert.equal(ev({ f: { before: "x" } }), "T a set  f: x → (none)");
  // An empty changes object contributes no clause at all.
  assert.equal(ev({}), "T a set");
});

test("fmtActivityEvent: params render k=v, drop null/undefined, keep 0 and false", () => {
  const p = { count: 0, force: false, path: null, miss: undefined };
  assert.equal(
    fmtActivityEvent({ ts: "T", actor: "a", action: "scan", params: p }),
    "T a scan  count=0, force=false");
  // Empty params object -> no clause (the guard is on keys().length).
  assert.equal(fmtActivityEvent({ ts: "T", actor: "a", action: "scan", params: {} }), "T a scan");
});

test("fmtActivityEvent: result 'ok' is silent, anything else and the error are labelled", () => {
  const ev = (extra) => fmtActivityEvent({ ts: "T", actor: "a", action: "check", ...extra });
  assert.equal(ev({ result: "ok" }), "T a check");
  assert.equal(ev({ result: "refused" }), "T a check  result=refused");
  assert.equal(ev({ result: "error", error: "no route" }), "T a check  result=error  error=no route");
  // An empty error string is falsy -> no label (record() omits it too).
  assert.equal(ev({ error: "" }), "T a check");
});

test("fmtActivityEvent: every part joins with TWO spaces (the row's visual rhythm)", () => {
  const line = fmtActivityEvent({
    ts: "T", actor: "a", action: "set", model: { id: "i", name: "N" },
    changes: { f: { before: 1, after: 2 } }, params: { p: 3 },
    result: "refused", error: "x",
  });
  assert.equal(line, "T a set N  f: 1 → 2  p=3  result=refused  error=x");
  assert.ok(!line.includes("   "), "never a triple space");
});

test("fmtActivityEvent: NO escaping — its sink is textContent, so raw text is inert", () => {
  // The deliberate sibling of rowHtml() (whose sink IS innerHTML and
  // which must esc()): escaping here would show literal &amp;lt; in a
  // plain-text row. appendActivityEvents() builds the row with
  // createElement + textContent, so the payload below reaches the DOM as
  // text. Pinned BOTH ways: raw in the output, and no entity mangling.
  const payload = '<img src=x onerror=alert(1)>';
  const line = fmtActivityEvent({ ts: "T", actor: payload, action: "x", job: payload });
  assert.ok(line.includes(payload), "raw passthrough (textContent sink)");
  assert.ok(!line.includes("&lt;"), "must not entity-encode");
  // A hostile __proto__ KEY in an audit line stays a key: JSON.parse
  // makes it an own property (no prototype swap), so it renders as text
  // and pollutes nothing.
  const evil = JSON.parse('{"ts":"T","actor":"a","action":"x","params":{"__proto__":{"polluted":1}}}');
  const row = fmtActivityEvent(evil);
  assert.ok(row.includes("__proto__="), `__proto__ renders as a param: ${row}`);
  assert.equal({}.polluted, undefined, "no prototype pollution from the audit line");
});
