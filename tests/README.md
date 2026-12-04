# tests/

Each themed review round (rounds 2, 4, 5, 6, 7, 8, 9, 10) produced findings
that were fixed and then pinned by regression tests named after that round, so
a finding id in a report traces straight to the test that guards it.
Topic-named files (`test_api_paths.py`, `test_job_success.py`,
`test_civitai_pipeline.py`, ...) hold the standing suite that is not tied to
a single round's findings.

| File | Pins |
|---|---|
| `unit/test_review_fixes.py` | round-2 fixes (unit): failed delete settles `error` (not stuck `deleting`), `record_size()` → `None` for unmeasurable sources, state updates write immediately (no flush delay) |
| `api/test_review_api_fixes.py` | round-2 fixes (API): unhot unknown source → 400 not 500, field-level persistence, reserved hot-side paths → 400, slugified Civitai import id, tracked `--` repo stays out of `discovered`, list omits `files[]` metadata, Arch m4/m6 make-hot + add-route refusal contracts |
| `api/test_error_envelope.py` | Arch M5: app-level HTTPException handler re-renders every error as `{"error": ...}` — the single envelope (Pydantic validation errors → 422 with the same shape) |
| `api/test_concurrent_add.py` | F3: two concurrent `POST /api/models` for the same NEW model — the second request settles `queued` instead of mistaking `submit() → False` for a shutdown (no 503, no record settled `error`) |
| `api/test_include_filter.py` | F2 / Tests H-2: the `include` file filter is honored by the make-hot step (`allow_patterns`), not only by the download step |
| `api/test_security.py` | security gate (C1/H1 findings + fixes): Civitai import-wipe path-escape refusal, `local_dir` validation, auth mode (open / 401 / 200 / malformed header → 401 never 500 / username-without-password stays open), busy-guard 409, check-all 202, symlink-escape refusal, ambiguous-search 409 candidates, the CSRF Origin-guard battery (cross-origin / null-Origin / wrong-port rejected; same-origin + no-Origin pass; GET exempt) |
| `api/test_api_paths.py` | P1-1 standing API route tests: happy paths + endpoint-hardening regressions (health/index/404s, interactive docs disabled L-NEW-1, clickjacking headers L-NEW-7, `/api/health` auth-exempt Arch Minor 8, reserved `local_dir` sub-paths L-NEW-2, API-level F1 regression) |
| `unit/test_round4_pins.py` | H-1 make-hot failure settles `error`, H-3/R6-B4 `JobRunner.reset()` sentinel purge + surviving-job drop, R6-T1 worker exception propagation, M-1 update delegates to `start_download` |
| `api/test_round4_pins.py` | H-4 Civitai add-route happy path end-to-end, M-2 hot-size poll TTL cache |
| `unit/test_round5_pins.py` | Security H-1 open-bind refusal (+ CLI exit 2), R6-Sec-M1 half-configured auth, Security L-1 traceback scrubbing, Tests M3 duplicate-name dedupe, Tests M4 HF source behavior, m3/m5/m7 Civitai + HF edge arms, R6-Lint-2 port-env fallback |
| `api/test_round5_pins.py` | Security M-1 chunked TE → 411, Security L-2 middleware order, Security M-3 check-one cap → 429, Perf M3 make-hot idempotency, Arch Minor 3 `RemoteLookupError` → 400, m1/m2/m4 route-gap pins |
| `api/test_round7_pins.py` | Security L-NEW-1 (CWE-117) log-injection filter: newline escaping + handler-level attachment |
| `api/test_followup_pins.py` | R8-F4 case-variant HF import tracks the canonical id (remote_sha from the actual on-disk dir, absent-in-every-case stays 400, size + head-commit measured from the actual dir), R8-ArchM2 reserved-path re-check at the job layer (start_download / start_delete refuse a poisoned local_dir), R8-T3c non-numeric Civitai dir import takes no remote fetch |
| `unit/test_followup_pins.py` | R8-Archm3 record-schema drift tripwire (ModelRecord vs new_record() field sets, `busy` the one sanctioned divergence), R8-T3a _job_check_all(force=False) with nothing due runs no check, R8-T3b CivitaiSource.unhot() with an absent hot dir does not raise |
| `unit/test_check_record_fields.py` | R8-F3 check_record persists only the fields the check changed (no rollback of a concurrent update settle, settle-on-first-check intact, unchanged check writes nothing), R8-L2 discover_head_commit negative TTL, Minor-1 #4 branch pins (hot_size unknown source → 0, util.dir_size OSError fallback → 0) |
| `unit/test_update_hot_resync.py` | R6-B1 update hot-resync failure settles `error` + keeps hot copy, R6-Arch-3 pre-job snapshot deepcopy |
| `api/test_poll_perf.py` | S-3 / Perf F10 + M-1: poll path serves persisted sizes without disk walks (call counters, not timing), discover head-commit / repo-size / dir-size TTL caches |
| `api/test_round9_pins.py` | round-9 security fixes: Security L-1 scrub at job settle (not just at persist), L-2 discover-head-miss short TTL + `HEAD_MISS` sentinel, L-3 `local_dir` revalidation + reserved-path check at download/delete time, L-4 make-hot refuses `error`-state records with 409, Civitai update check moved onto the source, HF update skips hot-resync when not hot |
| `api/test_round10_pins.py` | R10-H1: a case-variant on-disk dir is NOT listed as discovered next to its tracked twin (the ghost-loop pin), R10-S1: malformed Origin ports (`http://x:99999` out-of-range, `http://x:abc` non-numeric) → 403 never 500, same-origin control pin |
| `unit/test_round10_pins.py` | R10-H1: make_hot resolves a case-variant cold dir (hot copy lands in the lowercased canonical dir), start_delete removes EVERY case variant on both sides, unhot removes a case-variant hot dir, start_download reuses the case-variant dir (case-matched id to `snapshot_download`, canonical record id stays lowercase) + lowercased-dir control, `hf_repo_dir(s)_on_disk` resolver pins; R10-H2: a legitimately `.part`-named file survives `_prune_stale_files` (stale leftovers still pruned) |
| `unit/test_hf_source.py` | P0-4: HuggingFaceSource offline (`snapshot_download` / `HfApi` faked) — resolve / start_download / make_hot / unhot / start_delete / record_size / check_for_updates |
| `unit/test_civitai_pipeline.py` | P0-2: the Civitai download pipeline offline (resolve → fetch_model → `_version_files` → per-file `_stream_to` with `.part` + `os.replace` → recorded `files[]`), incl. the security-critical `_stream_to` pins |
| `unit/test_job_success.py` | P0-3 / F1 regression: the job-SUCCESS persistence contract (transient status write → source settles the record → post-source re-read — the coverage gap that let F1 ship) |
| `unit/test_check_all_semantics.py` | P2-5: the intentional BUSY-vs-MUTATING distinction (BUSY drives the 409 guard incl. `pending`; check-all skips only actively-mutating records) |
| `unit/test_startup_recovery.py` | P0-1: startup reconciliation (records left busy by a dead process → `error`) + stale `*.part` / `.state-*.tmp` cleanup (CRIT-2) |
| `unit/test_state_concurrency.py` | P1-5: StateStore lock under concurrent writers (8 threads × 50 field updates, no torn reads / lost updates) |
| `unit/test_state_copies.py` | Arch M7: StateStore deep-copy contract (`files` lists and their dicts not aliased between store and callers) |
| `unit/test_state_schema.py` | P2-3: StateStore load paths (corrupt JSON, wrong schema, unknown version, missing version) + the corrupt-file backup mechanism |
| `unit/test_stats_extended.py` | P1-2/P1-3/P1-4: stats.py unit gaps — TTL semantics, Civitai change detection, size edge cases |
| `unit/test_unit.py` | standing unit tests (no network): StateStore upsert/get/load, JobRunner submit/reset/shutdown, slugify + `repo_dir_name` layout, `_downloaded_commit_sha` refs read, make-hot shared-blob symlink repair/refusal |
| `unit/test_branch_pins.py` | round-10 Tests m-1..m-5: job wrappers on a record gone before job start (quiet no-op), `record_size` warn-once + success-discards-id semantics, `dir_size` broken-symlink OSError guard, `_gc_orphaned_hot_blobs` branch pins, `scrub_error` falsy-path-constant branch, `_stream_to` empty-`.part` no-Range branch |
| `e2e/test_e2e_offline.py` | S-5: offline end-to-end bridge — the whole model lifecycle through the real API routes, job wrappers, and source code with only the network boundaries faked |
| `frontend/helpers.test.mjs` | frontend (Node built-in test runner — run `node --test "tests/frontend/*.test.mjs"` from the repo root): `esc()` / `humanSize()` / `fmtDate()` XSS-escape + formatter contract, R8-T1 `filterModels` + `buildDeleteItems` exact-strings pins, R8-SecF3 auth decision pins (prompt budget, cancelled-prompt give-up, Basic header builder) |
