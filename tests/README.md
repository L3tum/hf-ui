# tests/

Each themed review round (rounds 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, and the themed project-wide review) produced findings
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
| `api/test_security.py` | security gate (C1/H1 findings + fixes): Civitai import-wipe path-escape refusal, `local_dir` validation, auth mode (open / 401 / 200 / malformed header → 401 never 500 / username-without-password stays open), busy-guard 409, check-all 202, symlink-escape refusal, ambiguous-search 409 candidates, the CSRF Origin-guard battery (cross-origin / null-Origin / wrong-port rejected; same-origin + no-Origin pass; GET exempt), R11-SecL1 malformed-origin battery (schemeless `//host` + explicit port 0 → 403, same-origin control), R11-TestsM1-sec auth middleware `except Exception → 401 never 500` branch pinned by direct call |
| `api/test_round11_pins.py` | R11-SecL4 AddModelRequest length caps (name 256 / local_dir 1024 → 422, exact-cap control), R11-BugsL3 non-HF `local_dir` refusal (civitai.com + civitai.red + would-pass-containment arms, HF acceptance control), R11-BugsI1 cross-host Civitai dedup (same civitai_model_id via the other host → 409 both directions, HF control) |
| `api/test_round12_pins.py` | R12-BugsL1: `include` sent with a non-HF source is refused with 400 before any remote lookup (pre-R12 silently ignored — Civitai's downloader never reads include patterns) |
| `unit/test_round12_pins.py` | R12-SecM1 `repo_info(timeout=30)` wired, R12-BugsL2 `job_delete` on a source-ABSENT record removes the record, R12-BugsL3 load-time id-mismatch heal (adopt the store key), R12-SecL4 non-sha-head `hf_repo_size` → None + `record_size` passes a source-level None through without the spurious failure warning, R12-BugsL4 Civitai `hot_size` fallback-dir resolution, H-1 poll-path TTL caches serve cached None (the unmeasurable-sentinel class, superseded by round-13's `TTL_MISS` accessor — pins updated in place), Tests m-1 `discover_untracked` skips stray non-`models--` hub entries |
| `unit/test_round13_pins.py` | round-13 fixes: `util.part_leftovers` shared `.part` leftover-vs-recorded predicate semantics (R10-H2/R11-BugsL2 rule in one place), two distinct jobs executing concurrently in the 2-worker pool (Tests m1), middleware execution order pinned (Arch Minor-2 — csrf-origin → auth → body-size), one shared WIDTH constant (`config.MAX_CONCURRENT_REMOTE_CALLS`) wired into THREE INDEPENDENT limiter sites (Arch Medium-3 / Perf F-5; themed review Arch M1 — the check-one semaphore, the remote-lookup semaphore, and the check-all fan-out pool each enforce their own cap at that width) |
| `unit/test_gguf_normalize.py` | Round-14 review (GGUF folder normalization — script parity with the old download script's link_gguf_subfolders): the shared matching semantics — case-insensitive (`find -iname`), sorted-first determinism (`sort` then `head -n1`), symlink candidates excluded, RELATIVE link targets, subdir patterns anchored at the model dir (`MTP/*.gguf` = direct children only), embedding as FALLBACK not overwriter (the script bug this fixes — an embedding link replaced a matched main-model link; Themed review Tests P1: that pin was false-green because the fixture `Qwen3-Embedding-0.6B-Q8_0.gguf` ALSO matched the primary pattern `*Q*_*.gguf`, so the fixture was replaced (underscore-free) so ONLY the fallback pattern matches, and the pin now asserts the "via fallback pattern" log line proving the branch ran), a real file at a destination never clobbered (deliberate deviation from `ln -sfn`), idempotent re-runs + retargeting, missing root / non-dir top-level entries → clean empty summary, Perf MEDIUM-2 (themed project-wide review): exactly ONE os.walk per model dir during a normalize run (counting os.walk wrapper over N dirs incl. an embedding-only dir where model.gguf's primary set misses and the fallback set is consulted — the case that previously triggered extra walks) |
| `unit/test_import_one.py` | discovery.import_one() — the per-model import core shared by the single-import route and the import-all background job (round-15 F-6): the HF success settle contract (record stamped + settled via settle_imported), every precondition refusal byte-identical to the old inline route's error texts (missing repo, bad repo_id shape, already-tracked HF + Civitai, model_dir validation rejections incl. the civitai-root escape, unknown source) — now carried as ImportRefusal(reason + status_code) instead of bare reason strings (Themed review, Arch Medium-4), the 429-class budget-exhausted answer (no record written), and the Civitai best-effort remote fetch (stamped success + fetch failure keeps the unresolved record + non-numeric dir makes no remote call at all — R8-T3c) |
| `unit/test_oidc.py` | wave-1 OIDC core (offline: requests.get/post monkeypatched at the requests-module level; real RS256/ES256 id_tokens over throwaway keypairs — genuine signature math, not stubs): the config matrix, metadata/JWKS discovery + cache-hit no-second-request, verify_id_token's rejection battery (wrong issuer / wrong audience / expired / same-kid-different-key / unknown kid / missing kid / malformed garbage token → scrubbed OIDCError never an uncaught DecodeError / unsupported JWK kty), the single-use authorization-code state store (+ cap eviction; failed-IdP-fetch negative cache — Themed review retry-amplification fix), the /api/auth router contract (status shape, login redirect, full-page callback round trip, logout), the auth middleware accept/reject arms + gate backstop (the gate now lives in `hf_ui/auth.py` — Arch Major-1, themed project-wide review; the gate-behavior pins travel with their functions and stay in this file because the gate contract is part of the OIDC deployment story), malformed-input battery, callback exp handling, forwarded-proto multi-value (rightmost wins), the gate-issued unauthenticated `GET /` → 302 (Themed review) |
| `unit/test_tracked_sets.py` | discovery.tracked_sets() — the documented single owner of the tracked-set derivation (record ids / HF repo_ids / Civitai model dirs) every discover_untracked() call site feeds from the st.models(strip_files=True) view (Themed review, Arch Minor-6): the three set comprehensions pinned DIRECTLY (previously exercised only indirectly through the discover/import paths — Themed review, Tests m6) against records with all the key shapes, the .get()-guarded missing-optional-keys case (hand-edited state.json shapes), and the empty-records case |
| `api/test_gguf_endpoint.py` | Round-14 review (script parity): POST /api/normalize-gguf — the route returns the summary dict and the links land on disk under $MODEL_ROOT/gguf (relative targets, readable via os.readlink); idempotent re-run reports the unchanged link; a missing gguf dir is a clean empty summary |
| `api/test_revision.py` | Round-14 review (script parity): HF revision tracking — the add route stores `revision` on the record AND the cold snapshot_download honors it (huggingface_hub monkeypatched at module level), the update check queries that revision's head (the revision's head sha is the update-check baseline), a revision sent with a non-HF source is refused with 400 BEFORE any remote lookup (same class as local_dir/include), an over-cap revision fails pydantic validation with 422 |
| `api/test_notes.py` | Model notes — free-form user metadata on a record, editable at ANY time (the PUT endpoint has no busy guard by design — even a busy `pending` record accepts the write with the job status untouched): POST /api/models carries `note` through to the persisted record (absence defaults to None), records are serialized whole so `note` lands in both the list and detail GET responses, PUT /api/models/{id}/note set / overwrite / clear semantics (`{"note": null}` and `{"note": ""}` both store null), unknown model → 404, over-length (max 1024) → 422 through the single `{"error": ...}` envelope (never `{"detail"}`; the offending field is named) |
| `api/test_oidc_auth.py` | OIDC wiring (wave 2) — the auth-mode matrix as the API sees it through the real app (conftest `client` fixture): open / basic / oidc / oidc+basic modes, the OIDC session contract (401 + WWW-Authenticate: Bearer challenge without the cookie; 200 with a valid id_token cookie), the /api/auth route set (status shape in each mode, login 302, the full-page callback round trip, logout + unauthenticated state after), `GET /` in OIDC mode redirecting an unauthenticated browser to /api/auth/login while serving a valid session (and a Basic header when both mechanisms are configured), the CSRF origin guard covering POST /api/auth/logout, and `TestStartupWarning` — the import-time warning branches exercised ONLY via fresh subprocesses importing hf_ui.server (the warning fires only when NEITHER mechanism is configured; half-configured OIDC still warns — Themed review test-gap pin; a non-https issuer warns at startup — Security L3, Themed review; Arch Major-1, themed review round 3: the roots-conflict warning — MODEL_ROOT == HOT_MODEL_ROOT → "roots conflict" on stderr, the degenerate layout that would otherwise let the gate's reserved-ancestor check refuse EVERY local_dir assignment; distinct roots → NO warning — the control). Fully offline: the IdP's metadata/JWKS/token endpoints are monkeypatched |
| `api/test_import_all.py` | POST /api/discovered/import-all (round-15 F-6): import EVERY unmanaged on-disk model as one tracked background job — always 202; `{"queued": true}` whenever the runner accepts it (Themed review, Perf #2: the route no longer pre-scans the discovered list on the request path — an empty list simply queues and the job logs the no-op summary with the "nothing to import" wording); `{"queued": false, "reason": ...}` on runner refusal with the two causes distinguished ("import already running" vs "server is shutting down" — Themed review, Bugs LOW-3 + Tests m4). The job reuses discovery.import_one() per item: expected preconditions arrive as ImportRefusal and count as skipped (status 409) / failed (any other code — Arch Medium-4: the code, not the reason text, classifies), EXCEPT a 429 (shared remote-lookup budget exhausted) which is transient contention retried in place up to 2 times (3 attempts total) before it counts as failed (Arch M2 + Tests m2); an UNEXPECTED core exception is logged (message AND traceback scrubbed — a real configured secret value proves the scrub — Arch Medium-5) and the loop continues, ending with the "N imported, M skipped (already tracked), K failed" summary line (+ "nothing to import" suffix) |
| `api/test_dest_dir_api.py` | destination-dir features at the API level (UI request round): POST /api/discovered/import with local_dir (the import panel's destination-dir rows settle an HF local_dir record and leave the discovered panel immediately) + POST /api/models/{id}/local-dir assign/clear (validation parity with the add route — containment/reserved/existence, single ownership, Civitai 400, unknown 404, busy guard, discovery-cache invalidation). F-1 (themed review, round 4): the ownership refusal asserts the containment-aware message "local_dir overlaps the local_dir of record {owner}" + BOTH containment directions on the set-local-dir route (new value CONTAINING an existing record's local_dir → 409 naming the owner; REVERSE — new value UNDER the existing record's local_dir → 409). Security LOW-1 (round 4): a NUL-byte `local_dir` value → 400 "local_dir is not a valid path" at BOTH the import route and the set-local-dir route (pre-round-4: 500). Tests M1/M2 (round 4): the reserved-ancestor entry refusal on BOTH routes (custom-layout idiom — HF_HOME_COLD=$MODEL_ROOT/store/hf-cache monkeypatched to call time; local_dir=$MODEL_ROOT/store → 400 "must not contain" wording at each route). Bugs F3 (round 4): reassigning local_dir on a HOT record → 409 "unhot the record before changing local_dir (the hot artifact is derived from the current local_dir)" BEFORE any validation, the record untouched; clearing (null) while hot stays allowed (200) — and since round 7 (Bugs F1) a successful clear-while-hot persists hot=False + hot_size_bytes=0 (the rmtree above the update removed the record's only serving bytes at the hot root; pre-round-7 the record kept lying hot=True with a no-op make-hot repair button). H1 (Bugs MEDIUM-1, themed review, round 5): clearing local_dir (null) on a HOT record REMOVES the DERIVED hot artifact ($HOT_MODEL_ROOT/<local_dir's relpath>, sentinel file proves the removal) BEFORE local_dir=None persists — and since round 7 (Bugs F1) the successful clear also persists hot=False + hot_size_bytes=0 (pre-round-7 hot stayed True); the SELF-SERVING control (local_dir under $HOT_MODEL_ROOT) has nothing derived → the removal is a natural no-op (the record's own dir survives on disk), but the clear still persists hot=False + hot_size_bytes=0. H2 (Bugs MEDIUM-2, round 5): the reverse-direction entry scan (find_artifact_overlap) at BOTH this file's routes — a candidate claiming ANOTHER record's DERIVED artifact territory is refused with 409 naming the owner's id (import route: "destination dir overlaps the hot artifact of record {owner}"; set-local-dir route: "local_dir overlaps the hot artifact of record {owner}"); claiming an UNOWNED $HOT_MODEL_ROOT dir still succeeds. A1 (Bugs F1 / Architecture F1, themed review, round 6): the clear-while-hot branch's gate refusal — record A clearing local_dir (null) while hot with record B's local_dir NESTED INSIDE A's derived artifact territory (the hand-edited-state.json configuration the entry scans refuse at creation) → 409 "clear refused: ... overlaps the local_dir of record {owner}" with the record UNTOUCHED (local_dir NOT cleared, hot stays True) and the artifact sentinel surviving (nothing rmtree'd); the empirical-proof arm asserts unhot refuses 409 identically in the same configuration (the unhot route's gate semantics the clear branch now mirrors exactly — the 5th gate site) |
| `api/test_api_paths.py` | P1-1 standing API route tests: happy paths + endpoint-hardening regressions (health/index/404s, interactive docs disabled L-NEW-1, clickjacking headers L-NEW-7, `/api/health` auth-exempt Arch Minor 8, reserved `local_dir` sub-paths L-NEW-2, API-level F1 regression). Themed review round 3 add-route pins: the second `POST /api/models` with a local_dir already claimed by another record → 409 BEFORE any record creation (the add route was the ONE entry point that never ran the single-owner scan — the first record's doomed job settles deterministically via the raising-offline-fake idiom, so nothing outlives the test); a traversal-shaped `revision` ("../x") → 400 "revision is not a valid git ref name" before record creation (the git-ref-shape allowlist — hf's offline branch-resolution would otherwise read refs/<revision> escaping refs/), the shape-valid "main" control proceeds normally (202, revision stored on the record); the NUL-byte-`local_dir` load-heal consumer pin (a poisoned state.json — NUL-containing string + hot=True — loads healed at construction with local_dir cleared to None, and `GET /api/models` answers 200 with the record listed at hot_size_bytes=None; pre-round-3 the value reached os.path.realpath in TWO consumers — the size poll chain and discovery's tracked-dir realpath set — and 500'd the whole list endpoint on every poll). F-1 (themed review, round 4): the owner-scan pin now asserts the containment-aware message "destination dir overlaps the local_dir of record {owner}" (the scan was equality-only pre-round-4) + BOTH containment directions at the add route (new record's local_dir INSIDE an existing record's local_dir → 409 naming the owner; REVERSE — existing record claims a dir UNDER the candidate's → 409 naming the owner). Security LOW-1 (round 4): a NUL-byte `local_dir` at the add route → 400 "local_dir is not a valid path" (pre-round-4 the value reached os.path.realpath in the containment check → 500). Security LOW-3 (round 4) + B2d (themed review, round 6): the entry arms of the git-ref allowlist beyond traversal — the over-cap arm (`"a"*256`) moved to the SCHEMA layer with B2d (max_length 256 → 255, aligned with valid_git_ref_name's bound) → 422 through the single `{"error": ...}` envelope (the pin updated in place and renamed `test_add_model_invalid_git_ref_names_refused` — it now asserts BOTH refusal layers); absolute path (`/x`) + off-allowlist charset (`"a$b"`) pass the schema and are refused at the app layer with 400 "revision is not a valid git ref name" before record creation. H2 (Bugs MEDIUM-2, themed review, round 5): the add route's reverse-direction entry scan — POST /api/models with a local_dir claiming ANOTHER record's DERIVED artifact territory ($HOT_MODEL_ROOT/<owner's relpath>) → 409 "destination dir overlaps the hot artifact of record {owner}" naming the owner's id BEFORE any record creation |
| `unit/test_round4_pins.py` | H-1 make-hot failure settles `error`, R6-T1 worker exception propagation, M-1 update delegates to `start_download` (Arch Major-3 + Ponytail D1: the H-3/R6-B4 `JobRunner.reset()` sentinel-purge + surviving-job-drop pin was removed WITH the mechanism — the runner is now lifespan-scoped) |
| `api/test_round4_pins.py` | H-4 Civitai add-route happy path end-to-end, M-2 hot-size poll TTL cache |
| `unit/test_round5_pins.py` | Security H-1 open-bind refusal (+ CLI exit 2 — the emitted refusal message no longer carries the "Security H-1" round-ID prefix; the pins assert on the operator-facing "refusing to bind" content), R6-Sec-M1 half-configured auth (the pins now run through `config.auth_configured()` — Maintainability M10's single read point over import-time config constants; main() no longer reads the Basic vars from the process env), Security L-1 traceback scrubbing, Tests M3 duplicate-name dedupe, Tests M4 HF source behavior, m3/m5/m7 Civitai + HF edge arms, R6-Lint-2 port-env fallback. F3 (themed review) + High-2 + Ponytail D1 (themed review, round 4): the startup roots-conflict warning now has ONE owner — the `hf_ui/server.py` module-level `log.warning` at server-app import (CLI + Docker paths; the server-side emission is pinned by the `TestStartupWarning` subprocess tests in `api/test_oidc_auth.py`). The in-process pin runs `main()` with `uvicorn.run` mocked (the server module is never imported, so the server-side warning can never fire in-process) and asserts the DEDUP: MODEL_ROOT == HOT_MODEL_ROOT → `main()` still starts (serving local_dir records directly from $HOT_MODEL_ROOT is an approved design — an equal/nested root pair is warned at the server side, never refused) AND `WARNING:` is NOT in captured stderr (pre-round-4 `__main__.py` printed its own copy of the same warning — every startup logged it twice). Distinct non-nested roots → no WARNING — negative control (untouched by D1) |
| `api/test_round5_pins.py` | Security M-1 chunked TE → 411, Security L-2 middleware order, Security M-3 check-one cap → 429, Perf M3 make-hot idempotency, Arch Minor 3 `RemoteLookupError` → 400, m1/m2/m4 route-gap pins |
| `api/test_round7_pins.py` | Security L-NEW-1 (CWE-117) log-injection filter: newline escaping + handler-level attachment |
| `api/test_followup_pins.py` | R8-F4 case-variant HF import tracks the canonical id (remote_sha from the actual on-disk dir, absent-in-every-case stays 400, size + head-commit measured from the actual dir), R8-ArchM2 reserved-path re-check at the job layer (start_download / start_delete refuse a poisoned local_dir), R8-T3c non-numeric Civitai dir import takes no remote fetch |
| `unit/test_followup_pins.py` | R8-Archm3 record-schema drift tripwire (ModelRecord vs new_record() field sets, `busy` the one sanctioned divergence), R8-T3a job_check_all(force=False) with nothing due runs no check, R8-T3b CivitaiSource.unhot() with an absent hot dir does not raise |
| `unit/test_check_record_fields.py` | R8-F3 check_record persists only the fields the check changed (no rollback of a concurrent update settle, settle-on-first-check intact, unchanged check writes nothing), R8-L2 discover_head_commit negative TTL, Minor-1 #4 branch pins (hot_size unknown source → 0, util.dir_size OSError fallback → 0) |
| `unit/test_update_hot_resync.py` | R6-B1 update hot-resync failure settles `error` + keeps hot copy, R6-Arch-3 pre-job snapshot deepcopy. R6-B1 round-2: the hot-resync REFUSAL path (make_hot raising the R6-B1 refusal for an artifact that would destroy reserved infrastructure settles `error` keeping hot=True — the same settle contract as the failure path, message names the reserved path in scrubbed form) |
| `api/test_poll_perf.py` | S-3 / Perf F10 + M-1: poll path serves persisted sizes without disk walks (call counters, not timing), discover head-commit / repo-size / dir-size TTL caches |
| `api/test_round9_pins.py` | round-9 security fixes: Security L-1 scrub at job settle (not just at persist), L-2 discover-head-miss short TTL + `HEAD_MISS` sentinel, L-3 `local_dir` revalidation + reserved-path check at download/delete time, L-4 make-hot refuses `error`-state records with 409, Civitai update check moved onto the source, HF update skips hot-resync when not hot |
| `api/test_round10_pins.py` | R10-H1: a case-variant on-disk dir is NOT listed as discovered next to its tracked twin (the ghost-loop pin), R10-S1: malformed Origin ports (`http://x:99999` out-of-range, `http://x:abc` non-numeric) → 403 never 500, same-origin control pin |
| `unit/test_round10_pins.py` | R10-H1: make_hot resolves a case-variant cold dir (hot copy lands in the lowercased canonical dir), start_delete removes EVERY case variant on both sides, unhot removes a case-variant hot dir, start_download reuses the case-variant dir (case-matched id to `snapshot_download`, canonical record id stays lowercase) + lowercased-dir control, `hf_repo_dir(s)_on_disk` resolver pins; R10-H2: a legitimately `.part`-named file survives `_prune_stale_files` (stale leftovers still pruned) |
| `unit/test_round11_pins.py` | R11-BugsL1 null-`repo_id` `start_delete` + `job_delete` record removal (stuck-delete-loop pin), R11-BugsL2 recorded `*.part` file survives the startup sweep + `make_hot` (genuine temp files + sidecars still swept, untracked-dir control), R11-BugsL4 falsy-head `hf_repo_size` → None (measured-zero control), R11-PonytailS1 single-write heal (3-defect file exactly one write, clean file zero writes, missing-id-only control), R11-TestsM1-blob `_fix_shared_blob_links` early-exit branches, R11-TestsM2 JobRunner queue depth beyond `max_workers` (4 distinct-key jobs all run + fifth accepted) |
| `unit/test_hf_source.py` | P0-4: HuggingFaceSource offline (`snapshot_download` / `HfApi` faked) — resolve / start_download / make_hot / unhot / start_delete / record_size / hot_size / check_for_updates; R11-BugsL4 falsy-head size → None pin (supersedes the measured-zero pin); R6-B2 head-commit resolution (non-main ref, no refs → latest snapshot, ambiguous refs); revision tracking across download / update-check / make-hot verification; progress-sink semantics (tqdm events, sink-crash swallowing, fallback messages). HF `local_dir` make-hot semantics (make-hot rework): the PLAIN model dir is copied to `$HOT_MODEL_ROOT/<relpath>` (NOT the HF cache layout — nothing lands under `snapshots/`), ONLY the cold repo cache's `refs/` + `trees/` subtrees are mirrored (F4 selective mirror — the cache-mode blob store is never mirrored), per-file download metadata is stripped from the artifact (kills hf's mtime fast path), verification runs `snapshot_download` in local_dir mode against the hot copy pinned at the recorded commit sha (sha-less records fall back to the tracked revision; revision-less records keep the pre-revision call shape), verification failure is LOUD (raises → `status='error'`, `hot=False`) against cache-mode's settle-done-with-message asymmetry (in local_dir mode the check IS the verification), a record whose local_dir is already under `$HOT_MODEL_ROOT` serves from its own dir with no copy, and the user's original local_dir always survives make-hot (copy, never move); unhot removes the hot-side artifacts (hot cache repo dir + hot model dir) but never the user's dir; Security LOW-1 offline-no-pin message (exact wording). H2 pins: `_seed_hot_local_dir`'s containment refusal (an outside-root poisoned local_dir is refused before anything is copied), unhot + start_delete deriving nothing from an outside-root value (sentinel dir survives; delete raises the exact containment wording before any rmtree), unhot never removing a local_dir that is itself the hot copy; + the review-fix battery: unhot's policy gate warns + skips a reserved poisoned local_dir yet still settles `hot=False`, MODEL_ROOT == HOT_MODEL_ROOT self-delete refusal, start_delete's strict-mode raise keeping the pre-existing wording, HOT-root-first derivation ordering (nested roots), `config.roots_conflict()`'s matrix (distinct / equal / HOT-under-MODEL / MODEL-under-HOT). H3 (themed project-wide review, Tests Major-1): `remote_head_commit()`'s REAL body executed directly against a fake `HfApi` (timeout=30 + revision= forwarding, `SHA_RE` validation of the short-sha fast path, non-sha / null-sha rejection, `Exception → None` fail-soft — the previously-unexecuted failure paths that would otherwise pass the suite green). Review Tests m3 residual-branch pins (make-hot rework): the mirror step carrying refs/ from a CASE-VARIANT cold dir when the canonical lowercased dir is absent (R8-F4), a poisoned non-sha `remote_sha` falling through to the tracked revision (never passed as the pin), `hot_size()` measuring a self-dir local_dir record's own dir + returning None for a poisoned outside-root value, unhot with NO hot-side artifacts present (double-unhot idempotency — the route has no duplicate-click guard). C1 (themed review) source-level backstops (config-only, no store access — sources stay store-free): `_seed_hot_local_dir` refuses to copy INTO an artifact that is / contains a reserved infrastructure path (local_dir=$MODEL_ROOT/huggingface is legal at entry but its artifact is the PARENT of the default HF_HOME_HOT — refused loudly before anything is copied) and `_remove_hot_local_dir_artifact` refuses to rmtree such an artifact (strict mode raises the exact wording; non-strict mode logs + SKIPS the removal — never a rmtree of hf-ui's own hot-side infrastructure). H2 (themed review) offline branch-name verification-input pins: the "the check ran" claim is made ONLY when the app can verify the library's actual resolution inputs — refs/<revision> resolvable in the HOT repo dir + the commit's tree listing cached in the hot dir's own `.cache/huggingface/trees/` → NO skip claim (the presence check ran and passed); `revision=None` is resolved by the library itself to `constants.DEFAULT_REVISION` ("main") — the no-skip claim keys off the resolved `refs/main`; a trailing-newline-poisoned ref (hf reads the ref file RAW — `f.read()`, no strip — and uses the value verbatim as the listing filename) → the tree lookup misses → the record claims the pass was SKIPPED (exact wording pinned). F6 (themed review): a failed make_hot leaves `record["hot"]` UNTOUCHED at the source level in BOTH entry states (fresh hot=False stays False; an already-hot record stays hot=True — a failed make_hot must not un-hot it; the job layer's R6-B1 settle decides resync semantics). F1 (themed review, round 2): `start_delete`'s rmtree-site inverse predicate (the documented custom-layout probe — HF_HOME_COLD=$MODEL_ROOT/store/hf-cache + local_dir=$MODEL_ROOT/store passes every entry/persisted check, but the source dir's own rmtree would destroy the shared cold HF home → refused with the reserved-infrastructure wording BEFORE any rmtree; sentinel files on both sides survive). ARM X (themed review, round 2): the artifact-IS-inside-a-reserved-path arm (sibling of the reserved-PARENT arms above; unreachable under the DEFAULT layout — the source gate's own reserved check refuses the local_dir first — reachable under a custom disjoint HF_HOME_COLD): `_remove_hot_local_dir_artifact`'s strict raise + non-strict warn-and-skip (sentinel survives) + `_seed_hot_local_dir`'s make_hot refusal (nothing copied, the record does not claim hot). H2-b round-2 pin: the REGEX-FAILURE path of the offline branch-name heuristic (refs/main holding a NON-SHA value fails SHA_RE outright → the tree-listing lookup is never even attempted → the same 'pass skipped' claim; the sibling trailing-newline pin reaches `ran=False` the other way — its value still matches SHA_RE, and the RAW-value-as-filename lookup misses). Themed review round 3 (Bugs LOW): `hot_size()` on a record whose local_dir is a NUL-byte STRING (hand-edited state.json pre-dating the load-heal — the value would reach os.path.realpath in the derivation → ValueError → 500 on every list poll) is unmeasurable → None (never a fake 0, never a raise), and the NON-STRING (int) sibling class is skipped by the isinstance guard → cache-mode measurement → None here; the C1 reserved-artifact-parent backstop pin now documents that its value is entry-refused since round-2 F1 (kind='reserved_ancestor' — Arch Minor 6), so the pin directly exercises the source-level backstop with a value the entry policy can no longer create (the hand-edited state.json class). Themed review round 4: Security LOW-2 the `_remove_hot_local_dir_artifact` early-return for a NUL-containing OR non-string persisted local_dir (the guard's documented poison class — no derivable artifact → return before ANY rmtree, sentinel user-dir + would-be-artifact files both survive; round 3 added the non-string side, round 4 completes it with the NUL string that would ValueError inside realpath); Security LOW-3 the `util.valid_git_ref_name` predicate pin (the single shared owner of the git-ref-shape allowlist — [A-Za-z0-9._/-]+, no '..', not absolute, <=255 chars: absolute-path / over-cap / off-allowlist-charset / traversal / empty / None negative arms + sha / branch / tag / exactly-255 positive controls) + the job-time guard raise (a hand-persisted traversal-shaped revision in a direct store write bypassing entry validation → RuntimeError "not a valid git ref name" in `start_download` BEFORE snapshot_download is invoked); Tests M3 start_delete's ARTIFACT-side pre-rmtree refusal (Security-LOW-1 round 3's preflight — the derived artifact's reserved-infrastructure collision checked BEFORE the source-dir rmtree; reachable only under a CUSTOM layout with a disjoint HF_HOME_COLD, where local_dir=$MODEL_ROOT/huggingface passes the source-side gate and its artifact $HOT_MODEL_ROOT/huggingface is the PARENT of the default HF_HOME_HOT → raise naming the artifact before any rmtree, sentinels survive) + the DEFAULT-layout firing-order pin documenting that the source-side require_rm_safe gate fires FIRST there (every default-layout value whose derived artifact collides with reserved infrastructure is itself reserved or reserved-ancestor — the artifact-side arm is live under custom layouts only). H4 (themed review, round 5 — round-4 fix-site execution pins): the JOB-TIME revision guard at the `_verify_hot_local_dir` site (Security LOW-3's start_download twin — a sha-less record with a hand-persisted traversal-shaped revision, direct store write bypassing entry validation → RuntimeError "not a valid git ref name" BEFORE snapshot_download is invoked, no library fake needed) + the THREE job-time kind="invalid" (NUL-byte local_dir) RuntimeError renderings, each driven directly against the as-stored value with NO filesystem touched: `start_download` ("not a usable path"), `start_delete` ("refusing to delete ... not a usable path (invalid bytes in persisted value)"), `_seed_hot_local_dir` ("not a usable path (invalid bytes in persisted value)"). A2 (Security LOW-1, themed review, round 6): the JOB-TIME revision guard at the third `snapshot_download(revision=...)` site — `_verify_hot_cache` (the cache-mode verification pass reads the record's revision VERBATIM — no remote_sha sha-short-circuit on this site) — a hand-persisted traversal-shaped revision (direct store write, no 40-hex remote_sha) raises RuntimeError "not a valid git ref name" BEFORE the call (the guard precedes snapshot_download, so no library fake / no network needed). Sec LOW-1 (themed review, round 7): `valid_git_ref_name` is now TOTAL over non-string inputs (int / dict / bytes / None → False, never raising — pre-round-7 the truthy non-strings crashed inside the predicate: TypeError from `len(123)`, AttributeError from the dict's missing `startswith`, TypeError from `b"main".startswith("/")`; None already short-circuited on `bool()`) + the site-level twin at `_verify_hot_cache` (a record carrying a NON-STRING revision — an int in a hand-edited state.json — raises the SAME clean RuntimeError; pre-round-7 the value TypeError'd from `SHA_RE.match` before the predicate was ever consulted; all three revision-guard sites in sources/huggingface.py now use the single `valid_git_ref_name` expression) |
| `unit/test_library_canary.py` | Library-semantics canary (Arch M-2): huggingface_hub 1.31.0's REAL offline local_dir-mode `snapshot_download` semantics pinned against the ACTUAL installed library (no monkeypatching of snapshot_download/HfApi/http internals other than the offline-flag fixture): the SHA-PINNED offline path (a complete dir is accepted as-is — content UNVERIFIED offline; a listed-but-missing file raises `LocalEntryNotFoundError` with the GENERIC message that does NOT name the file; NO tree listing at all → `OfflineModeIsEnabled` propagates — never a silent pass) + the BRANCH-NAME offline path (cases 4–6 — what sha-less records hit through the app's offline make-hot verification): `revision=None` is resolved to `constants.DEFAULT_REVISION` ("main") INSIDE the library before any resolution; `refs/<branch>` is read RAW (`f.read()`, no strip) and used VERBATIM as the tree-listing filename under the local_dir's OWN `.cache/huggingface/trees/` — a trailing newline poisons the lookup; clean ref + cached listing + a listed file missing → `IncompleteSnapshotError` NAMING up to 3 missing files; clean ref but NO cached listing → the library returns the existing dir AS-IS, nothing checked, no exception (the silent pass); poisoned ref (trailing newline) → the same silent pass. On a future library version change altering any of these semantics this file fails LOUDLY — the app's offline make-hot semantics (and the e2e fake in `tests/e2e/test_e2e_offline.py`) must be re-verified before upgrading |
| `unit/test_hot_artifact_destination.py` | C1 (themed review): the destination-side gate for the make-hot ARTIFACT derived from a record's persisted `local_dir` (`check_hot_artifact_destination` — round 4: moved from `hf_ui/workflows.py` into `hf_ui/local_dir.py`; runs at EVERY mutation entry point, job_make_hot / job_download's R6-B1 hot-resync sub-step / job_delete / the synchronous unhot route, immediately before the source call that would merge into or rmtree the derived destination `$HOT_MODEL_ROOT/<local_dir's path relative to $MODEL_ROOT>`): refusal class (b) cross-record single-owner — now the containment-aware BOTH-directions scan (record B claims local_dir=$HOT_MODEL_ROOT/foo, record A's artifact is that same path → A is refused naming B's record id with the stable substring "overlaps the local_dir of record {owner}", replacing round-2's equality-only "already the local_dir of record", AND B is refused in turn by ARM Z naming A — both directions of the one configuration pinned in a single test; B's own artifact is B's own local_dir and is NEVER self-refused via `exclude_id`), refusal class (a) reserved infrastructure (local_dir=$MODEL_ROOT/huggingface PASSES the entry policy but its artifact contains the default HF_HOME_HOT → the refusal names the reserved path), a record without local_dir (cache mode) has no artifact → None, a poisoned outside-root local_dir derives NO artifact (`hot_local_dir_for` returns None) → the gate returns None — that failure space is handled by the source-level policy gates, the two layers partition it deliberately — + direct pins of `find_reserved_infra_in` (equal / ancestor / disjoint). Round-2 additions: refusal class (a)'s INSIDE arm (local_dir itself inside a reserved path → the derived artifact is likewise inside one — the inside arm was never pinned pre-round-2; the reserved-PARENT arms live in `test_hf_source.py`) + the NON-STRING `local_dir` guard (Security-LOW-1, round 2: an int value in a hand-edited state.json has no derivable artifact → the gate returns None instead of feeding the value to path derivation). Round-3 additions (ARM Y + ARM Z, Security M-1 / Bugs MEDIUM trigger 1): ARM Y's two containment directions — an artifact UNDER another record's local_dir (make-hot would merge A's files INTO B's dir) and an artifact CONTAINING another record's local_dir (that record's delete would rmtree its files) — each refused naming the other record; ARM Z's REVERSE direction (`find_artifact_overlap` — this record's local_dir equals/under/contains ANOTHER record's hot-side territory, the derived artifact OR the record's own dir when it is already under $HOT_MODEL_ROOT: the "newcomer claims the incumbent's artifact" configuration is refused with "overlaps the hot copy of record {owner}" naming the incumbent) + the positive control (a local_dir under $HOT_MODEL_ROOT that is nobody's artifact passes — the scans exclude the record's own id). Round-4 additions (F-1 ARM W + Tests m1): ARM W — the SOURCE-side mirror of ARM Y, catching hand-edited state.json and PRE-EXISTING nested local_dir pairs that the containment-aware entry scan (F-1) stops only at creation: two records whose local_dirs NEST in the same root ($MODEL_ROOT/a vs $MODEL_ROOT/a/b) are mutually destructive at mutation time (deleting either record rmtree's the other's user files) — BOTH directions refused, each naming the OTHER record's id ("overlaps the local_dir of record {owner}"), + the SIBLING control ($MODEL_ROOT/a vs $MODEL_ROOT/b — no containment either way → ARM W silent, gate returns None with no other arm firing) + ARM Z's two CONTAINMENT directions as unit pins (the under-direction: this record's local_dir=$HOT_MODEL_ROOT/parent/nested under the incumbent's artifact $HOT_MODEL_ROOT/parent → refused naming the incumbent; the containing-direction: this record's local_dir=$HOT_MODEL_ROOT/wrap-src CONTAINING the incumbent's artifact $HOT_MODEL_ROOT/wrap-src/x → refused naming the incumbent). L2 (themed review, round 5): the ARM W + ARM Z refusal messages now NAME THE RECOVERY STEP — ARM Z "; to resolve, reassign or clear that record's local_dir" (F2, round 7 — pre-round-7 ARM Z said "; to resolve, unhot that record or reassign its local_dir", unresolvable by construction: territory derivation is flag-independent, so unhot can never remove another record's territory from the scan), ARM W "; to resolve, reassign or clear that record's local_dir" (first clauses byte-identical to pre-round-5 — the pre-round-5 overlap pair froze against every mutation op with no hint of the unlock) — pinned on the both-directions ARM W pin and BOTH ARM Z unit pins. The module-level import targets `hf_ui.local_dir`'s true home (the `hf_ui.workflows` re-export is no longer used by this pin) |
| `unit/test_civitai_pipeline.py` | P0-2: the Civitai download pipeline offline (resolve → fetch_model → `_version_files` → per-file `_stream_to` with `.part` + `os.replace` → recorded `files[]`), incl. the security-critical `_stream_to` pins |
| `unit/test_job_success.py` | P0-3 / F1 regression: the job-SUCCESS persistence contract (transient status write → source settles the record → post-source re-read — the coverage gap that let F1 ship). Bugs F2 (themed review, round 4): the make-hot RETRY stale-message pin — a record persisted with status="error", error_op="make_hot" and message="make hot failed: boom" runs the make-hot job seam with a source fake that leaves `record["message"]` UNTOUCHED (so the settle value can only come from job_make_hot's job-start clear of the dict's message, added by F2) — the settled store record has status="done", message="", error/error_op=None (pre-round-4 the stale failure message would ride status=done into state.json and suppress the source's falsy-only notices) |
| `unit/test_check_all_semantics.py` | P2-5: the intentional BUSY-vs-MUTATING distinction (BUSY drives the 409 guard incl. `pending`; check-all skips only actively-mutating records) |
| `unit/test_startup_recovery.py` | P0-1: startup reconciliation (records left busy by a dead process → `error`) + stale `*.part` / `.state-*.tmp` cleanup (CRIT-2); Arch Major-3 + Ponytail D1: an interrupted job never re-runs on the next boot (record settled `error` by reconciliation, fresh per-cycle runner starts empty) |
| `unit/test_state_concurrency.py` | P1-5: StateStore lock under concurrent writers (8 threads × 50 field updates, no torn reads / lost updates) |
| `unit/test_state_copies.py` | Arch M7: StateStore deep-copy contract (`files` lists and their dicts not aliased between store and callers) |
| `unit/test_state_schema.py` | P2-3: StateStore load paths (corrupt JSON, wrong schema, unknown version, missing version) + the corrupt-file backup mechanism; Bugs-replay M1-M3: the load-time NON-STRING `local_dir` heal (an int in a hand-edited state.json is cleared to None at load — the make-hot rework's local_dir consumers, `hot_size()`'s poll chain / `find_local_dir_overlap`'s containment-aware ownership scan / `start_delete`'s policy gate, all treat None as 'nothing to do' instead of TypeError-ing on `os.path.realpath`). Themed review round 3 (Bugs LOW): the load-time NUL-BYTE-STRING `local_dir` heal (a NUL-containing STRING passes the non-string check above but kills the realpath consumers — cleared to None at load the same way, the healed file persisted, the warning naming the record id) |
| `unit/test_sizes_update_checks.py` | P1-2/P1-3/P1-4: unit gaps in the OWNING modules (renamed from `test_stats_extended.py` — stats.py no longer exists, the pure re-export façade was deleted this round; Ponytail S4 (themed project-wide review)): sizes.py TTL semantics (`ttl_lookup`/`ttl_store` with the promoted public `TTL_MISS` miss sentinel, `discover_cache` namespacing + no speculative eviction, the `POLL_SIZE_TTL_SECONDS` strictly-above-the-UI-poll-interval invariant, `record_size` warns-again-after-recovery, `poll_record_size` failure negative-cache + one-time warning), update_checks.py `check_record` (Civitai change detection — new file / sha change / size change beyond tolerance / within-tolerance ignored / updatedAt change / non-primary files ignored; unknown source returns the record unchanged; HF missing repo_id does not raise; `HF_UI_CHECK_INTERVAL` env parsing — F7 set-but-empty/malformed + F-C (themed project-wide review) non-positive arms), discovery.py's `DISCOVER_TTL_SECONDS` as the TTL window |
| `unit/test_unit.py` | standing unit tests (no network): StateStore upsert/get/load, JobRunner submit/shutdown, slugify + `repo_dir_name` layout, `_downloaded_commit_sha` refs read, make-hot shared-blob symlink repair/refusal |
| `unit/test_branch_pins.py` | round-10 Tests m-1..m-5: job wrappers on a record gone before job start (quiet no-op), `record_size` warn-once + success-discards-id semantics, `dir_size` broken-symlink OSError guard, `_gc_orphaned_hot_blobs` branch pins, `scrub_error` falsy-path-constant branch, `_stream_to` empty-`.part` no-Range branch |
| `unit/test_dest_dirs.py` | Destination-dir discovery + import (UI request round): `discover_destination_dirs`' $MODEL_ROOT scan (candidates, reserved-path pruning, tracked-local_dir pruning, subtree claiming, hidden/symlink/depth rules — incl. the H2 pins: MODEL_ROOT-absent early return + symlink-alias single-report), `discovery.import_one`'s local_dir branch (add-route validation idioms, single-owner refusal, best-effort remote-sha capture), `check_for_updates`' baseline adoption (an imported destination-dir record adopts the remote head on its first successful check). F-1 (themed review, round 4): the single-owner refusal asserts the containment-aware message "destination dir overlaps the local_dir of record {owner}" (was "destination dir already tracked by {owner}" when the scan was equality-only) + the import route's OWN containment pin (a destination dir NESTED UNDER an existing record's local_dir → 409 naming the owner — the pre-round-4 equality-only scan missed it). H2 (Bugs MEDIUM-2, themed review, round 5): the import route's reverse-direction scan (find_artifact_overlap) — a candidate claiming ANOTHER record's DERIVED artifact territory ($HOT_MODEL_ROOT/<owner's relpath>) → 409 "destination dir overlaps the hot artifact of record {owner}" naming the owner + the UNOWNED-$HOT_MODEL_ROOT-dir success control (the scan must not over-refuse the whole hot root). H4-c (round 5): the scan's poison-class tracked-value guard — a tracked set carrying a NUL-byte STRING + a NON-STRING int (hand-upserted past the load-heal) is excluded from the prune set: the scan completes WITHOUT ValueError/TypeError and still reports the dir a clean value would have pruned |
| `unit/test_add_one.py` | H4 (themed project-wide review, Arch H-1): the extracted `add_model.add_one` business core, unit-tested WITHOUT importing the app assembly — the leaf-import isolation check itself (no `logbuf.install()` side effects at import), unknown-source refusal, empty-name refusal, `local_dir` with a Civitai source refused, outside-root `local_dir` refused (400-class `AddRefusal`), reserved-infra `local_dir` refused (L-NEW-2) |
| `unit/test_logbuf.py` | M2 (themed project-wide review, Bugs M2): `logbuf` defensive guards — `snapshot(after)` cursor semantics (an invalid `after` cursor falls back to zero instead of silently resetting the UI's incremental-poll cursor) and `RingBufferHandler.emit` never raising when `record.getMessage()` raises (a broken log record must not take down the request path) |
| `unit/test_local_dir_policy.py` | H1 (themed project-wide review, Arch H-2): the consolidated `local_dir` policy (`hf_ui/local_dir.py`) — `check_local_dir`'s entry-point contract (normalize → containment → reserved-path refusal → existence → non-emptiness, in order), `check_persisted_local_dir`'s job-time contract (the stored value as-is, NO normalization — byte-identical to the pre-H1 per-site semantics, including the whitespace-only stored-value refusal), and `find_local_dir_overlap`'s containment-aware single-owner scan (equals / under / containing — F-1, round 4; the equality-only `find_local_dir_owner` was deleted in round 5 — zero production call sites, superseded by this scan). F4 (themed review): the owner-scan's NON-STRING guard — a non-str `local_dir` value (an int in a hand-edited state.json; state.py's load-heal clears such values on LOAD, but the scan runs over whatever store/view the caller passes) is treated as UNSET, never fed to `os.path.realpath()` (which would raise TypeError on non-str), and the string record's claim is still found alongside it. F1 (themed review, round 2): the entry-side inverse predicate — a local_dir that is an ANCESTOR of reserved infrastructure is refused with kind='reserved_ancestor' (Arch Minor 6, round 3: the ancestor class carries its OWN kind — was 'reserved' in round 2 — so the refusal sites can word the two directions honestly: 'must not contain ...' vs 'must not be under ...') (custom-layout probe: HF_HOME_COLD=$MODEL_ROOT/store/hf-cache + local_dir=$MODEL_ROOT/store; default layout: local_dir=$MODEL_ROOT/huggingface is the ancestor of the default HF_HOME_COLD) + the ordinary-dir control (the new step does not fire for a plain user dir). Security LOW-2 (themed review, round 4): the scan family's NUL-STRING skip — NUL-string values raise ValueError in os.path.realpath, and the documented poison-class convention is SKIP, never crash, on BOTH sides across BOTH scans (`find_local_dir_overlap` / `find_artifact_overlap`): a candidate-side NUL value returns None (no raise), and a store-side NUL value (a hand-edited dict upserted past the load-heal — StateStore.upsert stores the dict verbatim, no heal at write time) is skipped while the good record's claim is still found. H3 (themed review, round 5): `check_persisted_local_dir`'s truthy NON-STR totality (42 → kind='invalid' WITHOUT raising TypeError; falsy None/0/'' keep the 'unset' ok contract — the pre-round-5 fix raised TypeError from os.path.realpath). H4-d (round 5 execution pins): the poison-class verdicts on BOTH policy functions (`check_local_dir("x\u0000y")` and `check_persisted_local_dir("x\u0000y")` → kind='invalid' — the 400-class 'not a valid path' / 'not a usable path' renderings' shared verdict) + `require_rm_safe=True` on a value CONTAINING reserved infrastructure (default layout: local_dir=$MODEL_ROOT/huggingface contains the default HF_HOME_COLD) → kind='reserved_ancestor', on a clean value → ok (the rmtree-site flag adds the arm, not a new refusal class). Round-6 (Tests Major, themed review): the scan family's STORE-SIDE skip lines now EXECUTE — the round-4 pin passed for the wrong reason (in its store the healthy record territory-matches FIRST, so both scans returned before visiting the NUL record — the suite stayed green with find_artifact_overlap's store-side skip line deleted, demonstrated): the pin now drives only-NUL / only-cache-mode (local_dir=None) / only-outside-root stores through BOTH scans, so every store-side arm executes (without find_local_dir_overlap's skip line the NUL value reaches os.path.realpath — ValueError: embedded null character — the regression that would crash check_hot_artifact_destination's ARM Y / ARM W calls against a poisoned store) |
| `e2e/test_e2e_offline.py` | S-5: offline end-to-end bridge — the whole model lifecycle through the real API routes, job wrappers, and source code with only the network boundaries faked: the cache-mode lifecycle (add → download → make-hot → update-check → DELETE, the model root surviving), the update hot-resync success path (the hot snapshot ends with the NEW version's bytes; `update_available=False` affirms "HOT and up to date") + the R6-B1 failure path (make-hot failing mid-resync settles `error` + keeps `hot=True` — the stale hot copy is the last working copy, the cold side DID receive the new version); the `local_dir` lifecycle end to end (download into the user's destination dir → make-hot copies the PLAIN model dir to `$HOT_MODEL_ROOT/<relpath>` + mirrors refs/main from the cold repo cache → local_dir-mode verification content-checks every file against the hot copy; nothing lands under the hot cache's `snapshots/` — the "NOT CACHE" guarantee; unhot removes the hot-side artifacts but never the user's dir; DELETE then removes EVERYTHING — the record itself, the record's own local_dir, and any hot-side artifacts), the offline "actual full verification" failure path (a hot copy missing a file settles `error`, not done — the sha-pinned offline verification reads the commit's tree listing from the hot dir's own `.cache` and raises `LocalEntryNotFoundError` WITHOUT naming the file — the failure the old cache-mode pass hid as a silent no-op; with no listing at all the path raises `OfflineModeIsEnabled`, never a silent pass), and the already-under-hot-root record (approved design: NO copy, the in-place verification has teeth — a corrupt file is re-downloaded, a missing file is downloaded, the dir ends byte-identical to the remote tree); + C1 (themed review) the cross-record artifact-collision scenario end to end (record B claims local_dir=$HOT_MODEL_ROOT/foo, record A's derived make-hot artifact is that same path: A's make-hot settles `error` naming B's record id — round 3: the refusal renders the containment-aware scan's "overlaps the local_dir of record {owner}" wording and the pin's assertions follow it — no merge into B's user files, the synchronous unhot route answers 409 "unhot refused", and A's DELETE settles `error` keeping record A retryable — B's files stay byte-identical at every step). F1 (themed review, round 2): the API-level entry-refusal pin (custom layout: HF_HOME_COLD=$MODEL_ROOT/store/hf-cache + POST /api/models with local_dir=$MODEL_ROOT/store → 400 through the real route with the round-3 ancestor-direction "must not contain" wording — kind='reserved_ancestor', Arch Minor 6 — no record created, the shared cold home's sentinel survives). Round-3 additions: ARM Y's containment-direction collision END TO END (record A's artifact NESTED INSIDE record B's local_dir — the configuration round-2's equality-only scan missed — A's make-hot settles `error` with the "overlaps the local_dir of record" wording naming B, B's files byte-identical) + the synchronous unhot route's reserved-ancestor gate end to end (a hand-edited record with local_dir=$MODEL_ROOT/huggingface + hot=True → POST /unhot → 409 "unhot refused" + "would destroy the reserved infrastructure path" — the destructive rmtree site is never reached, the record stays untouched). Tests m2 (themed review, round 4): DELETE of an ALREADY-HOT self-serving record (local_dir under $HOT_MODEL_ROOT + hot=True — the approved "already hot" class whose own dir IS its hot copy) end to end through the real DELETE route + job_delete + start_delete: the record is removed from the store and its local_dir removed from disk (delete is "delete everything" — for this record class the local_dir IS the hot-side destination; `hot_local_dir_copy()` derives no separate artifact, so the source-dir rmtree is the only removal) |
| `frontend/helpers.test.mjs` | frontend (Node built-in test runner — run `node --test "tests/frontend/*.test.mjs"` from the repo root): `esc()` / `humanSize()` / `fmtDate()` XSS-escape + formatter contract, R8-T1 `filterModels` + `buildDeleteItems` exact-strings pins, R8-SecF3 auth decision pins (prompt budget, cancelled-prompt give-up, Basic header builder), R11-M1 `pollAccepts` poll-acceptance pins (200 + `models` array accepted; 401 error envelope / status 0 / null body / non-array `models` rejected) |
| `frontend/glue.test.mjs` | round-13 (Test M1 + Arch Minor-1): the frontend GLUE layer executed against fetch/window shims — fetch rejection → status 0 → `pollAccepts` false → `lastData` untouched (the headline pin), healthy 200 commit + single render, 401 envelope never committed (R11-M1 through the glue), non-JSON 200 → null body rejected, 401 → prompted credentials → single retry carrying the Authorization header (R8-SecF3) |

## Accepted untested branches (H2 regeneration, themed project-wide review)

The coverage gate (`.coveragerc`, `fail_under=95`; branch-inclusive)
measures **98%** (measured 2026-12-16, after the make-hot rework + the
Tests m3 pins + the round-2 pins; the 99% at the H2 regeneration
predates the rework). The
previous table was keyed by line number and had rotted (the H2
finding, Tests Major-2: it adjudicated a `workflows.py:174` hot-resync
guard that no longer exists anywhere in the repo, and it never
adjudicated `sources/huggingface.py`'s `remote_head_commit` /
`_write_hot_refs` / `_seed_hot_from_local_dir` lines). This regeneration
therefore:

1. **Pins the previously-unadjudicated security-relevant lines
   directly** instead of accepting them — `_seed_hot_local_dir`'s
   containment refusal + the unhot/delete artifact-derivation refusals
   (an outside-root poisoned local_dir derives nothing — the sentinel
   dir survives; a local_dir that is itself the hot copy is never
   removed — `test_hf_source.py`'s "H2 pins"),
   `discover_destination_dirs`' MODEL_ROOT-absent early return +
   symlink-alias single-report (`test_dest_dirs.py`'s "H2 pins"), and
   `remote_head_commit()`'s real body (H3's direct-execution pins).
2. **Keys the remaining accepted entries by module + function + branch
   name ONLY** — line numbers are NOT in the keys (themed review,
   Architecture M4 + Tests F2: the parenthetical line numbers from the
   2026-12-16 regeneration re-rotted on the make-hot rework's ~580-line
   insertion — `(801)`/`(849)` pointed into unrelated docstrings — and
   the previous table was rejected for exactly this rot mode). A key
   names the branch unambiguously without any position reference.

Every residual line/branch below was individually inspected against
the 2026-12-16 `coverage report`. They are **accepted, not bugs**:
testing them would pin accident, not contract.

| Branch (module · function) | What it is | Why it is accepted |
|---|---|---|
| `workflows._persist_sizes — except Exception` | `except Exception: log.exception("size persistence failed")` | The suite now deterministically does NOT reach these lines: every test runs with the conftest fixture's pre-initialized `state_mod._store` swap, so a StateStore write raising mid-job cannot happen in-process — and the leaked-worker race that previously covered them non-reproducibly was eliminated by P1. Substantive acceptance reason (unchanged): size-persistence failure mid-job is a defensive log-only path; the job itself is unaffected. |
| `util.dir_size — except OSError` | `except OSError: continue` in the entry enumeration | `entry.stat()` raising on a file that disappears mid-walk (TOCTOU race with concurrent download/delete) — not deterministically reproducible in a test. |
| `gguf._collect_candidates — except OSError` | `except OSError: return None` in the folder-listing walk | A file/dir vanishing mid-walk (TOCTOU race with concurrent download/delete) — not deterministically reproducible in a test. |
| `gguf._find_first_match — walk-failure propagation` | `return None` when `_collect_candidates()` yields None; `rel = None` (every link spec for that dir reports "missing") | Same TOCTOU class as the `except OSError` rows above. |
| `gguf.normalize_gguf_folders — except OSError around _place_link` | link-creation failure → log + "skipped" summary entry | Defensive; a healthy filesystem does not fail link creation mid-normalize. |
| `local_dir.check_local_dir — scandir OSError fallback` | An unlistable dir is treated as EMPTY (refused, not crashed) in the `require_nonempty` empty-check | TOCTOU class — same accepted class as `util.dir_size`'s `except OSError` row above. |
| `discovery.discover_destination_dirs — claimed symlink-alias prune` | The `claimed` set's "inside an already-reported dir" prune | Only reachable via a symlink INSIDE $MODEL_ROOT pointing at an already-reported dir, and it fires only when readdir order processes the alias's parent frame after the target's frame. The OUTCOME contract (a model is reported exactly once, through its real dir, never through the alias) is pinned by `test_scan_reports_model_once_despite_symlink_alias`; this line is the defense-in-depth twin of the post-report descent block (`dirnames[:] = []`), which does the actual work. |
| `logbuf.install — idempotency-scan loop edge` | The edge where `install()`'s handler scan sees a non-RingBufferHandler handler before the ring handler | Never happens in-process: the "hf_ui" logger receives handlers via `install()` first (in tests the fixture installs into a clean logger). Defensive against an externally-attached handler. |
| `reconcile._clean_stale_part_files — non-list files skip` | `isinstance(files, list)` FALSE edge — a record whose `files` is not a list is skipped from the `.part` leftover index | Pathological hand-edited `state.json` shape; the suite's records always carry list `files`. |
| `server (module import) — auth-warning skip + non-https-issuer warning` | The no-auth warning's configured-side skip + the non-https-issuer warning body | Subprocess-only coverage — see the note below: exercised by `TestStartupWarning`'s fresh subprocesses, which cannot contribute to in-process coverage. |
| `server._request_validation_exception_handler — non-dict error entry / non-prefix loc` | `msgs.append(str(d)); continue` for a non-dict error entry + the `loc_parts[0]`-is-not-a-routing-prefix fall-through | Pathological Pydantic error shapes (an error entry that is not the standard dict; a `loc` that is empty or does not start with `body`/`path`/`query`/`header`) — defensive against a Pydantic version quirk. |
| `sources.base.ModelSource — no-op default bodies` | `check_for_updates` `pass`, `hot_size` `return 0` | ABC defaults overridden by BOTH concrete sources — unreachable through the concrete-class dispatch that every test and the server use. |
| `sources.huggingface._ReportingTqdm.update — reporting-skip edges` | Skip the progress-reporting block when `n` is falsy or `desc` is empty | Cosmetic reporting-only skip edges — the download itself is unaffected by skipping a report (and the "never let reporting break a download" `except Exception: pass` IS covered). |
| `sources.huggingface file-walk OSError fallbacks` | `hf_repo_dirs_on_disk` hub listing → `[]`; `hf_head_commit`'s `refs/main` read → None and single-other-ref read → None | Defensive fallbacks — file-vanishing mid-walk (TOCTOU class) and pathological record shapes; inspected individually this pass; none reachable by a legitimate record flow on a healthy on-disk layout. |
| `sources.huggingface._fix_shared_blob_links — already-present / source-absent skips` | Skip a symlink whose target already exists; skip the copy when the cold-blob source is absent | Benign idempotency/failure edges of the repair pass (nothing to repair / source already gone). |
| `sources.huggingface.start_delete lock-dir cleanup — other-repo lock skip` | The "delete everything" lock-dir loop in `start_delete` skips lock dirs belonging to OTHER repos | The suite only ever creates one repo's lock dir; multi-repo lock-dir coexistence is a production-only scenario. |
| `sources.huggingface.hot_size — no repo_id guard` | `return None` when the record has no `repo_id` (hand-edited `state.json`) | "Unmeasurable" (`None`), never a persisted fake 0 — the R12-SecL4 contract; a record without `repo_id` cannot arise through the API (every creation path sets it). |
| `local_dir.hot_local_dir_copy — poison-guard early return` | `return None` for a non-string or NUL-containing `local_dir` (local_dir.py:381) | Same poison-class convention as the sibling consumers' guards, whose sites ARE pinned (the gate-level derivation-None contract in `unit/test_hot_artifact_destination.py::test_non_string_local_dir_returns_none`; the removal site's own early return in `unit/test_hf_source.py::test_remove_hot_artifact_nul_and_nonstring_local_dir_noop`) — this direct-call line is not executed by the suite: no test feeds a non-string / NUL value straight to `hot_local_dir_copy`, where it would otherwise reach `os.path.realpath` (TypeError / ValueError). Tests Minor-1 (themed review, round 7): the round-6 adjudication carried this branch at local_dir.py:376; the 376→381 line-number drift (the round-4 NUL-string half of the guard) is itself evidence of the table's former line-number keying rot — the key here is branch-name-only. |

(The former row `sources.huggingface.unhot — case-variant-absent +
hot-dir-already-absent` is removed: the branch is now PINNED by
`test_unhot_with_no_hot_side_artifacts_is_idempotent` — see the m3
adjudication section below.)

## Review Tests m3 adjudication (make-hot rework, 2026-12-11)

The make-hot-rework review's Tests m3 listed four residual branches in
`sources/huggingface.py`. Criterion: cheap to pin AND guards real
behavior. All four are PINNED in `unit/test_hf_source.py`'s
"review Tests m3 residual-branch pins" section:

1. **case-variant cold-dir fallback at the local_dir mirror site** —
   TEST: an original-case download outside hf-ui leaves the cold repo
   dir in its original case (R8-F4); without the fallback the mirror
   would silently skip `refs/` and offline branch-name resolution for a
   sha-less local_dir record would find nothing.
2. **poisoned non-sha `remote_sha` fall-through** — TEST: a
   hand-edited state.json value must never be passed to
   `snapshot_download` as the verification pin (a phantom pin
   "verifies" against a commit that never existed); the fall-through
   to the tracked revision is the contract.
3. **`hot_size()` self-dir + poisoned value** — TEST: the approved
   no-copy design (a local_dir under `$HOT_MODEL_ROOT` serves from its
   own dir) measures that dir itself; a poisoned outside-root value is
   unmeasurable → `None` (never a fake 0).
4. **unhot on an already-absent hot dir (idempotency)** — TEST: the
   `/unhot` route has no duplicate-click short-circuit (only the
   busy-status guard), so a double unhot reaches the hot-dir-absent
   path; the pre-rework acceptance of this branch (the table row above,
   now removed) covered only the old single-rmtree semantics — unhot
   now removes TWO artifacts through the policy gate.

The same pass inspected the post-rework coverage residuals and
adjudicated two further branches NO-TEST (pinning them would pin dead
code, not contract): `_remove_hot_local_dir_artifact`'s `strict=True`
raise (its only strict caller, `start_delete`, pre-gates with
`check_persisted_local_dir(require_rm_safe=True)` AND — since
Security-LOW-1 round 3 — with its own ARTIFACT-side pre-rmtree
preflight (the same `reserved_infra_collision` check, the same
wording, re-run before the source-dir rmtree; both pre-gate arms now
pinned by the Tests M3 pins in `unit/test_hf_source.py`) and raises
the identical wording first)
and its self-delete equality refusal (`hot_local_dir_copy`'s
HOT-root-first check returns `None` first, so the equality arm is
unreachable through unhot / start_delete — and through direct calls).
(C1 update: the strict raise's RESERVED-ADJACENT-ARTIFACT arm is now
PINNED directly by `test_remove_hot_artifact_reserved_parent_strict_raises`
— the containment-refusal arm above remains accepted on its pre-gate
rationale, which does not cover the reserved case: a legal
local_dir like $MODEL_ROOT/huggingface passes `check_persisted_local_dir`
and reaches the backstop.)
The remaining residual lines (`hot_local_dir_copy`'s escape-check
return, `_seed_hot_local_dir`'s "cannot derive" raise — documented
unreachable after the policy gate, the metadata-strip loop's
non-`.metadata` arm) are defensive edges of the same class: accepted
untested.

## Accepted behavioral residuals (themed review, round 3)

- **Entry-time mixing residual** — **SUPERSEDED (round 5, Bugs
  MEDIUM-2 / H2)**: the statement below is contradicted by the round-5
  H2 entry scan (`find_artifact_overlap` at the add route, the
  set-local-dir route, and the destination-dir import), which now
  refuses this configuration at entry with 409 naming the
  incumbent's record id. Pins covering it:
  `test_add_model_overlaps_other_record_hot_artifact_409`
  (`api/test_api_paths.py`),
  `test_import_route_overlaps_other_record_hot_artifact_409` +
  `test_set_local_dir_overlaps_other_record_hot_artifact_409`
  (`api/test_dest_dir_api.py`),
  `test_import_one_local_dir_overlaps_hot_artifact_409`
  (`unit/test_dest_dirs.py`). Original statement, kept for history —
  a new record could still be added claiming a `local_dir` EQUAL to
  an existing record's DERIVED make-hot artifact — the entry scan
  compares local_dir vs local_dir only (containment-aware since F-1,
  round 4, but it never scans against another record's derived
  artifact). All destructive ops on that configuration are refused at
  mutation time by the gate arms: the newcomer's delete / unhot by
  the reverse-direction arm (ARM Z) and the incumbent's own
  make-hot/unhot/delete by ARM Y; the entry itself only mixes files
  and is recoverable by re-download.

## Accepted behavioral residuals (themed review, round 5)

- **Partial-artifact clear-time residual**: clearing `local_dir`
  (null) on a `hot=False` record whose failed make-hot left a
  PARTIAL artifact does NOT remove the artifact at clear time —
  pre-round-5 behavior, kept by contract: the round-5 H1 fix is
  scoped to `hot=True` records per the review contract; the partial
  artifact is removed by record DELETE (`start_delete`'s
  "delete everything" covers it).
- **Round-5 items explicitly deferred to a follow-up pass**
  (review-directed, not defects): Arch M2's
  `reserved_artifact_refusal` extraction (the four byte-identical
  reserved-artifact compositions stay in sync at their sites,
  test-pinned), the ARM-Z-on-unhot exemption for self-serving
  records (failsafe over-refusal — no destruction), and the
  `_resolve_cold_repo_dir` → `_resolve_repo_dir` rename.

## Accepted behavioral residuals (themed review, round 6)

- **B3 (Bugs F3, display-only)** — **RESOLVED (round 7, Bugs
  F1)**: the statement below is fixed — the set-local-dir clear
  branch (POST /api/models/{mid}/local-dir with null) now ends
  with `store().update(mid, local_dir=None, hot=False,
  hot_size_bytes=0)`, so a record cleared-while-hot persists
  `hot=False` + `hot_size_bytes=0` (the artifact rmtree above the
  update removed the record's only serving bytes at the hot root;
  persisting hot=True would have lied about serving state AND made
  the make-hot route's idempotency short-circuit an unrepairable
  no-op; for non-hot records the update is an idempotent no-op). The
  make-hot route's short-circuit is unchanged (a hot record
  make-hotted again returns the record as-is). Pins updated in
  place in `api/test_dest_dir_api.py`: `test_assign_local_dir_
  hot_record_409_clear_allowed` + `test_set_local_dir_clear_
  hot_removes_derived_artifact` + `test_set_local_dir_clear_
  hot_self_serving_dir_survives` now assert `hot is False` +
  `hot_size_bytes == 0` after a successful clear. Original
  statement, kept for history — a record cleared-while-hot ends
  with `hot=True` + `local_dir=None` → `hot_size()`'s cache-mode
  branch walks a nonexistent directory → the UI shows the HOT
  badge + "0 B" forever, and a subsequent `/update` silently
  converts it to cache-mode semantics. (Accepted unfixed in round
  6: display-only (no data destruction, no security impact), and
  the fix — settling `hot=False` for an artifact-absent record at
  clear time — would change the round-5 H1 contract (hot stays
  True through a successful clear) and needs its own scope
  decision.)

## Deferred to follow-up pass (themed review, round 6)

Review-directed, not defects (same convention as the round-5 line
above):

- Arch F4 / Ponytail S1 — extract the inline poison-class predicate
  (isinstance + NUL check, ~8 sites) into `poisoned(v)`.
- Arch F3 — the entry-scan pair is hand-paired at 3 sites; consolidate
  into one `ownership_overlap()` wrapper (atomicity).
- Ponytail S2 (`hot_local_dir_for` re-derivation) / S3
  (`reserved_infra_collision`'s merge half re-implements
  `config.is_reserved_model_path`'s loop) / S4
  (`_resolve_cold_repo_dir`'s name now lies at one call site).
- Arch F5 — `local_dir.py` claims to be a "leaf module" but carries
  deferred imports from `sources/base.py` (wording).
- Performance P2 — the gate does ~8N realpath calls + up to 3
  whole-store deep-copy snapshots (measured 6.18 ms median at N=100;
  sub-millisecond at the app's realistic scale of tens of records;
  matters most on the synchronous unhot path over slow NFS — revisit
  only if the gate moves to a higher-frequency path).
- Performance P3 — clear-while-hot extends the accepted
  synchronous-rmtree residual to one more route (same operational
  model as unhot — accepted).
- Ponytail N1 — ~73% of `local_dir.py`'s growth is prose ("themed
  review" appears 34 times in that file); trim round-history
  narration to one-line pointers.
- Lint m-1 — inconsistent finding-ID citation styles (Security-LOW-1
  hyphenated vs Security LOW-1 spaced, even within one comment
  block) — defeats the grep-by-ID that this README's inventory
  relies on.
- Lint m-2 — triple construction of refusal messages
  (borderline-by-design).
- Lint m-3 — JSONResponse formatting in the unhot route.
- Tests nit — `_wait_runner_settled` duplicated across
  test_api_paths.py / test_e2e_offline.py → consolidate into
  conftest.
- Tests minor — unexecuted-line adjudication entries for
  local_dir.py:376 and sources/huggingface.py's reserved-identity
  arm (the :493/:496 pair is RESOLVED by the round-6 Tests Major pin
  in `unit/test_local_dir_policy.py` — the store-side skip lines of
  BOTH scans now execute).
- e2e note — the e2e fake emulates only the sha-pinned offline path
  (documented; the library canary covers the real-library side —
  consider a known-gaps line).
- CI watch — test_make_hot_local_dir_record_accepted_and_settles
  failed once non-reproducibly on first run, then passed in
  isolation + two subsequent full runs (cold-start transient,
  monitoring).

## Deferred to follow-up pass (themed review, round 7)

Review-directed, not defects (same convention as the round-6
section above):

- Arch M1 — migration discontinuity for pre-existing hot local_dir
  records (old snapshots/<sha>/ seed layout -> plain dir +
  refs/trees mirror): README upgrade note and/or a startup flag
  for hot=True local_dir records lacking a new-layout artifact
  dir.
- Tests Major-1 — nondeterministic stale-"done"-poll race in
  test_make_hot_local_dir_record_accepted_and_settles (poll can
  exit on the record's INITIAL status="done" before the worker
  writes "making_hot"; pre-existing, fail-loud only, observed once
  as a cold-start transient) — wait for the job to have run before
  the terminal poll; consolidate `_wait_runner_settled` into
  conftest while at it (Tests Minor-3).
- Perf LOW-1 + Ponytail S1/S2 — gate re-resolves realpath ~4x per
  invocation (measured 812 syscalls / 207 distinct values at N=200)
  + 3 full-store deep-copy passes, now on the sync request path:
  resolve MODEL_ROOT/HOT_MODEL_ROOT once per invocation, add a
  lightweight (id, local_dir) store view, and/or merge the three
  scans into one pass over the 2x2 overlap matrix — preserving the
  behavior-pinned ARM Y->Z->W precedence and wording substrings.
  Negligible at documented scale; matters at N>=1000 on NFS/SMB.
- `find_local_dir_overlap` / `find_artifact_overlap` structural
  identity (territory-mapping the only difference) — optional
  consolidation, flagged so the duplication is a conscious choice;
  entry points now run two O(N) scans where they previously ran
  zero/one (same fix).
- Arch M2 / Lint M1 — rename `_remove_hot_local_dir_artifact` ->
  `remove_hot_local_dir_artifact` (three-module-shared primitive
  imported by underscore-prefixed name).
- `local_dir.py` scope framing ("policy + hot-artifact derivation
  + cross-record scans + artifact removal + rendered user-facing
  wording" vs the leaf-module framing) — rename + docstring
  section, or extract `hf_ui/hot_artifact.py`; consider a
  structured refusal (kind, involved_record_id, artifact_path)
  with per-site rendering.
- Lint M2 — tests import `hot_local_dir_copy`/
  `hot_local_dir_for` from the re-exporting module instead of
  owner `hf_ui.local_dir`.
- Bugs F3 + Arch m2 — update-job + clear-while-hot interleave can
  re-seed the old local_dir from a start-of-job snapshot after the
  clear's rmtree (disk-space only, potentially TB-scale);
  reassigning local_dir on a non-hot record orphans a failed
  make-hot's partial artifact — mitigations: re-read store state
  right before the clear's rmtree / job's hot-resync re-checks the
  store's local_dir / mirror the removal in set_local_dir's SET
  branch.
- Arch m1 — ARM W is over-strict at unhot (never touches
  local_dir) — deliberate conservative superset; select arms per
  entry point or document as accepted.
- Ponytail N2 — poison-class guard idiom (`not isinstance(v, str)
  or "\x00" in v`) copy-pasted 9x -> single owner
  (`is_usable_path_value`) so the convention can't drift.
- Ponytail N1 — `_verify_hot_local_dir` re-implements the library's
  ref-resolution semantics; managed by the canary suite — standing
  rule: any further library-internal mirror must extend
  `test_library_canary.py` in the same commit.
- Sec LOW-2 — SHA_RE uses `$` (matches 40-hex + trailing newline);
  harmless for all current callers (canary-pinned), prefer `\Z` for
  future callers. (The redundant-SHA_RE-conjunct half of this
  finding was RESOLVED by this round's Sec LOW-1 site fix — note
  that on the line.)
- Sec LOW-3 / Arch t2 — stale `config.py` comment claiming
  `hf_ui.__main__` prints the startup warning; the single emission
  site is now `server.py` module import.
- Lint m5 — `test_hot_artifact_destination.py` header docstring
  omits ARM W, which the file pins and tests/README.md credits.
- Tests Minor-1 — local_dir.py:381 (the poison-guard `return None`
  in `hot_local_dir_copy`) lacked an "Accepted untested branches"
  table entry (added above; note the 376→381 line-number drift is
  itself evidence of table-rot).
- Nits bucket (one combined line): Lint m1 backslash line
  continuations; Lint m3 unannotated `st` params vs discovery.py's
  `st: StateStore` idiom; Lint m4 single-line JSONResponse returns
  vs the file's two-line idiom; Arch m3 `_resolve_cold_repo_dir`
  naming (resolves both homes); Arch m4 duplicated
  reserved-collision refusal wording across three backstop sites;
  Arch t1 `else: # "reserved_ancestor"` catch-all rendering in
  add_model.py; Tests Minor-2 pre-existing no-pin for
  `_fix_shared_blob_links`' containment guard; Tests Minor-4
  documented e2e fake gap.

## Round-8 fix + deferred to follow-up pass (themed review, round 8)

- **Round-8 fix — F1-settle regression guard** (the round-7 F1
  unconditional settle's cache-mode regression): the clear-while-hot
  `hot=False, hot_size_bytes=0` settle in `set_local_dir` is now
  guarded on `rec.get("hot") and rec.get("local_dir")` — it runs ONLY
  for the branch that actually removed the record's serving bytes at
  the hot root (a local_dir-bearing record). Hot cache-mode records
  posting `{"local_dir": null}` KEEP `hot=True` / `hot_size_bytes`
  (pre-guard the unconditional settle demoted them: badge lied +
  R6-B1 hot-resync skip -> stale forever). New pin:
  `api/test_dest_dir_api.py::
  test_set_local_dir_clear_hot_cache_mode_keeps_hot_state` (cache-mode
  null-POST — NO local_dir key, hot=True, hot_size_bytes=4096 -> 200
  with hot state UNCHANGED).
- Review-directed, not defects (same convention as the round-7
  section above), non-blocking, in priority order:
  1. Operator-model sign-off on the offline-skip-done trade-off
     (Security M-1 / Architecture Major-1 pairing — the offline
     branch-name make-hot settles done + hot=True with the
     verification skip persisted in `record["message"]`; the offline
     semantics rest on huggingface_hub internals pinned only by the
     installed-version canary -> upgrade checklist item: run the
     canary first, then re-check the "did the check run?" heuristic).
  2. TOCTOU scan-then-upsert adjudication paragraph in
     `docs/SECURITY.md` "Accepted risks" (pre-existing, fail-closed:
     availability freeze, not destruction; now substantially shrunk
     by the containment-aware entry scans).
  3. Deferred "sha at last make-hot" schema item (enables the
     skip-when-unchanged fast path that bounds the documented
     make-hot cost; the first /update after deploy pays the full
     copy+hash cost).
- Smaller tracked items: ARM W recovery-hint wording improvement for
  pre-existing nested pairs (both members hot = unactionable until
  state.json surgery); re-POST of a hot record's CURRENT local_dir
  -> 409 (semantic no-op treated as reassignment — idempotent-client
  surprise); Architecture Major-4 (`local_dir.py` hosts
  `_remove_hot_local_dir_artifact`'s rmtree under a "pure policy leaf
  module" framing — rename public or move to `artifact_ops.py`);
  Performance P2 (destination gate: 3 full-store deep-copy scans +
  repeated realpath of process-constant roots, 24.9 ms @200 records
  — one shared snapshot + module-level realpath before the store
  grows past a few hundred records); Tests M1/M3 (gate-refusal wiring
  pins for job_make_hot/job_delete; direct `reserved_infra_collision`
  unit pin); Bugs LOW-3 (non-string `remote_sha` -> TypeError in
  `_verify_hot_local_dir`, pre-existing class); Bugs INFO (unhot
  reads `record["repo_id"]` directly — KeyError class fixed in
  start_delete).

## Subprocess-import tests (coverage note)

`api/test_oidc_auth.py::TestStartupWarning` exercises the module-level
import-time warning branches in `hf_ui/server.py` (the no-auth warning —
now gated by `if not config.auth_configured():` (Maintainability M10's
single read point) — the non-https-issuer warning, and the roots-
conflict warning (Arch Major-1, themed review round 3) — the
roots-conflict warning is the `hf_ui/server.py` MODULE-LEVEL
`log.warning` at server-app import; it moved there from
`hf_ui/workflows.py` in round 3/4, which hosts nothing of the sort)
by importing `hf_ui.server` in fresh subprocesses with a controlled
environment. Subprocess imports cannot,
by definition, contribute to the in-process coverage run, so those
lines read as "missing" in `coverage report` although they ARE
exercised (Themed review, Tests P3).