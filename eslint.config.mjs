// R11-LintM1 (Lint M1): flat ESLint v9 config for the JS lint gate over
// the inline <script> block in hf_ui/static/index.html (extracted by
// scripts/lint-js.mjs and linted via ESLint's Node API).
//
// eslint:recommended + browser globals (window, document, fetch,
// prompt, btoa, setTimeout, clearTimeout, alert, confirm, console,
// navigator, URL, ...) + ES2022, sourceType module.
//
// Lint M-1 (round-13 review): naming-convention gate via the core
// `camelcase` rule — JS identifiers must be camelCase (UPPER_CASE
// constants allowed via `allow`). API FIELD names (local_dir, repo_id,
// ...) are data, not code: `camelcase` does NOT check property
// accesses by default (properties: "never"), so `body.local_dir` reads
// and `{ local_dir: localDir }` payload keys stay in their wire
// spelling while local variables themselves must be camelCase —
// the pre-fix `const local_dir = ...` in addModel() is exactly what
// this rule now rejects (ruff N806-style, the round-13 finding).
//
// R15-LintM2 (finding "Lint M2"): the gate used to reach ONLY the
// extracted inline script — tests/frontend/*.test.mjs and scripts/*.mjs
// were never linted, which is how an unused binding (srcBadge) sat
// unnoticed in the harness. Those two zones are now in the gate (see
// scripts/lint-js.mjs) and get the Node globals layered ON TOP of the
// browser set below: the harnesses evaluate the browser-side source
// in-process, so both environments really are in scope there. This is
// environment knowledge only — no rule is relaxed, no file is ignored,
// and there is no eslint-disable anywhere.
import js from "@eslint/js";
import globals from "globals";

export default [
  js.configs.recommended,
  {
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: "module",
      globals: { ...globals.browser },
    },
    rules: {
      // "^[A-Z0-9_]+$" allows UPPER_CASE constants (POLL_ACTIVE_MS,
      // AUTH_MAX_PROMPTS, ...) while flagging snake_case identifiers
      // (the ruff N806 class). properties: "never" exempts property
      // names/keys — API field names (local_dir, repo_id) in object
      // literals and reads are wire-format data, not code.
      camelcase: [
        "error",
        { properties: "never", allow: ["^[A-Z0-9_]+$"] },
      ],
    },
  },
  {
    // R15-LintM2: the Node-side zones. `globals` MERGES across matching
    // flat-config objects, so these files see browser + Node globals;
    // every rule above (including `camelcase`) applies unchanged. The
    // pattern is the broader *.mjs (not *.test.mjs) so it stays aligned
    // with what scripts/lint-js.mjs enumerates — a helper module placed
    // in one of these zones must not fall back to browser-only globals.
    files: ["tests/**/*.mjs", "scripts/**/*.mjs"],
    languageOptions: {
      globals: { ...globals.node },
    },
  },
];
