// R11-LintM1 (Lint M1): flat ESLint v9 config for the JS lint gate over
// the inline <script> block in hf_ui/static/index.html (extracted by
// scripts/lint-js.mjs and linted via ESLint's Node API).
//
// eslint:recommended + browser globals (window, document, fetch,
// prompt, btoa, setTimeout, clearTimeout, alert, confirm, console,
// navigator, URL, ...) + ES2022, sourceType module.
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
  },
];
