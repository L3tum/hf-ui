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
// index.html marks the three pure helpers with two comment lines
// (the hf-ui:begin-pure-helpers / hf-ui:end-pure-helpers markers,
// inserted around `function esc(s)` ... `function fmtDate(s)`). The
// marked block contains no DOM access (fmtDate calls esc, which lives
// in the same block), so we extract it verbatim and evaluate it in
// isolation with Node's built-in test runner — zero dependencies,
// zero DOM. If someone deletes the markers from index.html, both
// splits below yield undefined and the assertion fails: that is the
// intended regression tripwire for the extraction mechanism itself.
//
// Run: node --test tests/frontend/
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

// Evaluate the block in isolation and pull out the three functions.
// Function declarations are hoisted, so `return { ... }` sees all three.
const { esc, humanSize, fmtDate } = new Function(
  block + "\nreturn { esc, humanSize, fmtDate };",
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
