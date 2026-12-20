#!/usr/bin/env node
// R11-LintM1 (Lint M1): ESLint gate over the inline <script> block in
// hf_ui/static/index.html.
//
// The frontend is a single-file vanilla-JS page with exactly one
// inline <script> (no src=, no other script tags). We extract that
// block verbatim, write it to a temp file under .lint-tmp/ (gitignored),
// and lint it with ESLint v9's flat config (eslint.config.mjs at the
// repo root) via ESLint's Node API. Exits non-zero when any error is
// reported.
//
// R15-LintM2 (finding "Lint M2"): the gate covered ONLY that extracted
// block, so two whole zones of hand-written JS were never linted — the
// frontend test harness (tests/frontend/*.test.mjs) and this script's
// own directory (scripts/*.mjs). A blind spot that size hides real
// findings: the unused `srcBadge` binding in helpers.test.mjs sat there
// unnoticed. The gate now lints three zones: the extracted inline
// script, every .mjs in tests/frontend/, and every .mjs in scripts/.
// Each zone must exist and yield at least one file, so a renamed or
// emptied zone FAILS the gate (exit 2) instead of quietly linting
// nothing — the same tripwire logic the frontend harness applies to its
// marker comments. Output format and the exit contract (0 clean, 1 on
// any error, 2 when the gate itself cannot see its inputs) are
// unchanged.
//
// Run via: npm run lint:js   (from the repo root)

import { readFileSync, mkdirSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import process from "node:process";
import { ESLint } from "eslint";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const htmlPath = path.join(root, "hf_ui", "static", "index.html");

const html = readFileSync(htmlPath, "utf8");
// index.html carries exactly one inline <script> block (no attributes
// on the tag). The non-greedy match stops at its closing tag.
const match = html.match(/<script>([\s\S]*?)<\/script>/);
if (!match) {
  console.error("lint-js: no inline <script> block found in " + htmlPath);
  process.exit(2);
}

const tmpDir = path.join(root, ".lint-tmp");
mkdirSync(tmpDir, { recursive: true });
const tmpFile = path.join(tmpDir, "inline-script.mjs");
writeFileSync(tmpFile, match[1] + "\n");

// R15-LintM2: the linted zones. Files are enumerated here (not passed
// as globs) so that a missing or empty zone is DETECTED rather than
// silently tolerated — ESLint's lintFiles happily matches zero files,
// which is exactly how a gate turns into theatre. The walk is recursive
// to stay in step with the `tests/**/*.mjs` / `scripts/**/*.mjs` scope
// eslint.config.mjs assigns these zones.
const ZONES = [
  { name: "inline <script>", files: [tmpFile] },
  { name: "tests/frontend", dir: path.join(root, "tests", "frontend"), ext: ".mjs" },
  { name: "scripts", dir: path.join(root, "scripts"), ext: ".mjs" },
];

function walk(dir, ext) {
  const found = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, entry.name);
    if (entry.isDirectory()) found.push(...walk(p, ext));
    else if (entry.isFile() && entry.name.endsWith(ext)) found.push(p);
  }
  return found;
}

const targets = [];
for (const zone of ZONES) {
  let files = zone.files;
  if (!files) {
    if (!existsSync(zone.dir)) {
      console.error(`lint-js: zone "${zone.name}" directory is missing: ${zone.dir}`);
      process.exit(2);
    }
    files = walk(zone.dir, zone.ext).sort();
  }
  if (files.length === 0) {
    console.error(`lint-js: zone "${zone.name}" yielded no ${zone.ext} files — nothing is being linted`);
    process.exit(2);
  }
  targets.push(...files);
}

// Default discovery picks eslint.config.mjs from cwd (repo root).
const eslint = new ESLint({ cwd: root });
const results = await eslint.lintFiles(targets);

let errorCount = 0;
let warningCount = 0;
for (const result of results) {
  for (const msg of result.messages) {
    const level = msg.severity === 2 ? "error" : "warning";
    if (msg.severity === 2) errorCount += 1;
    else warningCount += 1;
    console.log(
      `  ${path.relative(root, result.filePath)}:${msg.line}:${msg.column}  ${level}  ${msg.message} (${msg.ruleId})`,
    );
  }
}
console.log(`lint-js: ${errorCount} error(s), ${warningCount} warning(s)`);
process.exit(errorCount > 0 ? 1 : 0);
