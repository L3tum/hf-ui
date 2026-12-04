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
// Run via: npm run lint:js   (from the repo root)

import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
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

// Default discovery picks eslint.config.mjs from cwd (repo root).
const eslint = new ESLint({ cwd: root });
const results = await eslint.lintFiles([tmpFile]);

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
