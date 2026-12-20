# Review findings: the decision index

This file exists to answer one question in one hop: **"a comment or
test says `R8-F4` / `Security LOW-1` / `Arch #4` / `round-13` — what was
decided, where is the code, and what test keeps it true?"** Finding
tags are scattered across ~360 distinct strings in `hf_ui/**`,
`tests/**` and `docs/**` (census: §6); before this index there was no
place to resolve them, which the themed project-wide review rated the
single largest onboarding cost in the repo (that finding's own id,
**Arch #9**, is resolved by this file; **Tests #10** — `tests/README.md`
stale — is resolved by its updated pin index).

Read order for an unfamiliar tag:

1. **Compound ids are self-contained.** `R12-SecL4`, `R8-ArchM2`,
   `R15-LintM2` carry their round + category + item — §1 decodes the
   shape; the decision table (§2) has the one-liner.
2. **Severity-bucket ids are round-scoped.** `Security LOW-1`,
   `Bugs MEDIUM-1`, `Arch Major-3` REPEAT across review rounds — the
   same string is DIFFERENT findings in different rounds. The code/test
   comment almost always carries the disambiguator in parentheses
   ("themed review, round 4" / "(round 7)" / "themed project-wide
   review"). §2 lists each documented instance separately.
3. **Bare letter+n ids (`F1`, `H2`, `M-1`, `P1`, `S-1`) are only
   resolvable with their parenthetical or their pin file.** Where the
   repo itself never pins a meaning down, §1 says so instead of
   guessing.
4. `tests/README.md` stays the authoritative PER-TEST-FILE index (one
   row per file, every finding id it pins); this file is the
   authoritative PER-FINDING index (one row per decision).

## 1. Tag namespaces (derived from actual usage)

| Family | Examples (verified in-repo) | Meaning AS USED | Determined? |
| --- | --- | --- | --- |
| `round-N` / `round-N` prose | `round 4`, `round-13`, `Round-14` | The sequential code-review rounds the project has undergone (2–15 observed; each produced `R<n>-*` ids and usually a `test_round<N>_pins.py`). The themed reviews ALSO say "themed review, round N" for their own internal pass numbering — do NOT assume the two "round 5"s are the same series; the parenthetical is the disambiguator. Note: rounds 13–15 mostly stopped minting prefixed ids — only `R15-LintM2` exists; their findings are cited as prose (`round-13 H-2`, `Round-14 review`, `round-15 F-6`). | yes |
| `R<n>-<Cat><sev><k>` | `R11-BugsL3`, `R12-SecL1`, `R12-SecM1`, `R11-SecL4`, `R15-LintM2`, `R8-ArchM2`, `R11-PonytailS1` | Round `n` finding: category `Cat` ∈ {Bugs, Sec/Security, Arch, Tests, Perf, Lint, Ponytail} + severity letter + per-category counter. Severity letters seen: `L` = LOW (e.g. `R12-BugsL2 (round-12 review Bugs LOW-2)`), `M` = MEDIUM/Major (e.g. `R12-SecM1 (Security M-1)`), `F` = seen only in `R8-SecF1/F3/F4` — most plausibly FATAL, **but the repo never spells it out**. | yes (F letter excepted) |
| `R<n>-<letter><k>` (no hyphen/category word) | `R8-F4`, `R10-H1`, `R6-B1`, `R6-S2`, `R6-P1`, `R8-T1`, `R8-S1` | Round `n`'s own item numbering where the letter abbreviates the category: `F` = Finding (round 8 numbered its findings F1…F10 flat), `B` = Bugs, `S` = Security, `T` = Tests, `P` = Perf (`R6-P4` comments are the perf budget), `H` = High, `L` = LOW. | yes |
| `R<n>-<Cat>-<k>` (hyphenated variant) | `R6-Sec-M1`, `R6-Arch-1`, `R6-Lint-2` | Same as the compound family, older spelling from round 6. | yes |
| `Category #N` | `Arch #1/#4/#5/#6`, `Tests #1/#2/#3/#6/#7/#8`, `Perf #2/#3/#4`, `Bugs #3` | The THEMED PROJECT-WIDE review's numbered findings, one per-category counter. The owner's copy of that report also numbers items not (yet) cited in code (`Arch #9`, `Tests #10` — both fixed this cycle). This is the namespace a new contributor most needs. | yes |
| `Security LOW-/MEDIUM-/HIGH-<k>` and `Security L-/M-/H-<k>` | `Security LOW-1`, `Security M-1`, `Security H-1` | Per-theme security bucket with a per-severity counter, scoped to the themed review round that produced it. The counter RESTARTS each round: `Security LOW-1` names at least four different findings (round 4 NUL-in-path, round 6 job-time revision guard "A2", round 7 non-string values in `util.py`, round 12). Always read the parenthetical. | yes |
| `Bugs HIGH-/MEDIUM-/LOW-<k>` | `Bugs MEDIUM-1`, `Bugs LOW-2`, `Bugs LOW-3` | Same per-round bucket pattern for correctness findings (`R12-BugsL2` == round-12 `Bugs LOW-2`). Collisions across rounds as above. | yes |
| `Arch Major-<k>` / `Arch Medium/MODERATE-<k>` / `Arch Minor-<k>` | `Arch Major-1`, `Arch Major-3`, `Arch Medium/MODERATE-1`, `Arch Minor 3/8` | Themed-review architecture findings with a severity-worded counter (distinct from `Arch #N`). | yes |
| `Tests Major/Moderate/Minor-<k>`, `Tests M-/m-<k>`, `Tests H-<k>`, `Tests P<k>`, `Tests #N` | `Tests Major-1`, `Tests Moderate-3`, `Tests M1`/`Tests m3` (letter+number, round-8 style), `Tests M-7`, `Tests H-2`, `Tests P1/P2/P3`, `Tests #6` | Test-suite findings from themed reviews: severity-worded or lettered counters; `Tests #N` belongs to the project-wide numbering; `P1/P2/P3` mark the standing-suite acceptance items in `tests/README.md` — **the letter P's expansion is never spelled out** (derived from usage: rows that name standing coverage rather than a fix). | letter meaning partially undeterminable |
| `Ponytail S/D/N<k>` | `Ponytail S1`, `Ponytail D1`, `Ponytail N1`, `Ponytail N2` | The "Ponytail" reviewer persona's simplification suggestions; letters observed: `D` = delete/dedup (D1 = single emission owner), `S` = simplify/extract (S1 = shared heal/predicate seams), `N` = nit/narrative (N1/N2 = call-site hygiene, prose trims). **The repo never spells the letters out** — meanings above are derived from the cited changes, nothing more. | letters undeterminable (as spelled-out) |
| `Security/Ponytail F<k>`, bare `F<n>` | `F1`, `F2`, `F3`, `F4`, `F10`, `R8-SecF3` | Two namespaces share the letter: round-8's flat finding numbers `F1…F10` (cited with or without the `R8-` prefix), AND themed rounds' own `F`-numbered items ("F1, themed review round 2" in `local_dir.py`). A bare `F<n>` without a parenthetical is NOT reliably resolvable. | collision — needs context |
| bare `H<n>` / `H-<n>` | `H1`, `H2`, `H-1`, `H-2` | "High" items of whichever round is in scope: `H-1` alone names round-4 make-hot error settle, round-12 poll-path TTL caches, AND round-13 fsync-outside-the-lock. Resolvable ONLY via parenthetical/pin file. | collision — needs context |
| bare `M<n>` / `M-<n>` | `M-1`, `Tests m4`, `round-13 H-2` | Medium items — same collision pattern (`M-1` = civitai downloadUrl guard AND round-4 update-path item). | collision — needs context |
| `A1`, `A2`, `C1` | `A1`, `A2` (round 6), `C1` (themed review) | Round-6/themed review's lettered security items: A1 = dest_dir/hot-clear validation chain, A2 = job-time revision re-check ("Security LOW-1, round 6" — same fix, two ids), C1 = destination-side artifact gate (`local_dir_unowned`). | yes |
| `S-<n>` | `S-1`, `S-3`, `S-5` | Wave-item ids around the SSE/perf wave (round 12 era): "S-1 / Perf F10 + M-1: poll path", "S-3 / Perf F10", "S-5: offline e2e". **No file in the repo defines the series** (the research docs use `§n` instead) — treat bare `S-<n>` as undeterminable beyond "SSE-wave item". | UNDETERMINABLE (series origin absent) |
| `L-NEW-<n>` | `L-NEW-1`, `L-NEW-2`, `L-NEW-7` | "Newly discovered hardening" ids from the round-5-era security sweep (disabled interactive docs, reserved `local_dir` sub-paths, clickjacking headers). | yes |
| `P0-<n>` / `P1-<n>` / `P2-<n>` | `P0-3`, `P0-4`, `P1-1`, `P1-4b`, `P2-3` | Round-1/P0 review priorities: priority P0/P1/P2 + counter (`P0-3 / F1 regression` cites both ids for one fix). Distinct from bare `P1` (perf item). | yes |
| `ARM W/X/Y/Z` | "ARM Y", "ARM Z" | Named arms of the local_dir refusal ladder in `hf_ui/local_dir.py` (not a review round at all — in-code vocabulary; documented at the code). | yes |
| `CRIT-<n>` / `HP-<n>` | `CRIT-1`, `HP-1` | One-off reviewer idiosyncrasies (critical/high-priority labels) seen in single rounds; resolvable only from their pin file's docstring. | one-off |
| `Maintainability <x>` | `Maintainability M10` | Themed review maintainability-bucket items. | yes |

## 2. Decision index — findings that matter

One row per decision. "Pin" = the test(s) that fail if the decision is
reverted; file names only (line numbers move). "…" marks findings whose
full per-file pins live in `tests/README.md` (the per-file index).

| Tag (scope) | Decision | Code | Pinning test(s) |
| --- | --- | --- | --- |
| Arch #1 | Job-queue admission claims the busy status at SUBMIT time (`status="pending"` under an admission lock in `_queue_model_job`, rolled back on runner refusal) — a queued job never looks idle to `unhot` / `set_local_dir` / check-updates | `hf_ui/server.py` | `tests/api/test_queue_admission.py` |
| Arch #4 | One declarative table (`hf_ui/schema.py`, 27 keys) governs `state.json`: LOAD heals wrong-typed values / keeps unknown keys verbatim, SAVE refuses unknown keys and drops wrong-typed values (operator-facing contract in README "State file") | `hf_ui/schema.py`, `hf_ui/state.py`, `hf_ui/records.py` | `tests/unit/test_state_validation.py`, `tests/unit/test_state_schema.py`, `tests/unit/test_state_concurrency.py` |
| Arch #5 | Path containment lives in the LEAF `hf_ui/paths.py` (moved out of the plugin layer); `sources.base` re-exports the same object; no function-level workaround imports; 37-path hostile corpus frozen | `hf_ui/paths.py`, `hf_ui/local_dir.py`, `hf_ui/sources/base.py` | `tests/unit/test_paths_leaf.py` (+ `test_zzz_scratch_premove_capture.py`, one-time capture kept) |
| Arch #6 | ONE shared TTL cache `hf_ui/ttlcache.py` replaces the four hand-rolled caches; invalidation goes through public seams | `hf_ui/ttlcache.py`, `hf_ui/discovery.py`, `hf_ui/sizes.py`, `hf_ui/oidc.py` | `tests/unit/test_ttlcache.py`, `tests/api/test_poll_perf.py` |
| Arch Major-3 (themed r6) | Single write-owner for the production `StateStore`: module-level singleton runner/store (`server._shared_store`), test isolation monkeypatches it | `hf_ui/server.py`, `hf_ui/jobs.py` | `tests/conftest.py`, `tests/unit/test_startup_recovery.py`, `tests/api/test_import_all.py`, … |
| Arch Major-1 (project-wide) | The app-wide auth GATE and the OIDC FLOW were split into `hf_ui/auth.py` (gate: verifies the session cookie / Basic, one-way gate→flow) and `hf_ui/oidc.py` (flow); routes never re-implement either | `hf_ui/auth.py`, `hf_ui/oidc.py`, `hf_ui/server.py` | `tests/unit/test_oidc.py`, `tests/api/test_oidc_auth.py`, `tests/api/test_security.py`, `tests/unit/test_round13_pins.py` |
| Tests #3 (round-15 review) | The frontend harness must EXECUTE every render builder in the pure-helpers block (added `destSelHtml()` — the last one no test had run; hostile records run through all ~40 interpolation sites; `srcBadge()` pins via Lint M2) | — | `tests/frontend/helpers.test.mjs` |
| Tests #6 | The delete sweep removes EVERY case variant of the record's own repo id and NOTHING ELSE — siblings (prefix-sharing dirs, other repos' lock sidecars) keep their bytes | `hf_ui/sources/huggingface.py` | `tests/unit/test_rmtree_sibling_locks.py` |
| Tests #7 | The "refused, not crashed" family's unreadable/unwalkable-directory class degrades per documented contract at its three sites (quoted in each test) — no exception escapes, no 500 envelope, library unchanged; `.locks` sweep degrades per-directory | `hf_ui/discovery.py`, `hf_ui/sources/huggingface.py` | `tests/unit/test_refused_not_crashed.py` |
| Tests #8 | `hf_ui/audit.py` module contract: append-only JSONL, thread-safe open-per-write, NEVER raises into app code, rotation keeps one generation, `snapshot()` cursor + cache semantics | `hf_ui/audit.py` | `tests/unit/test_audit.py` |
| Tests M-7 (themed) | Test infra reuses PRODUCTION regexes/validators (conftest's fake store takes `_SAFE_ID_RE` from the server module, no duplicated pattern; module-global caches wiped per test) | — | `tests/conftest.py` |
| Perf #2 (project-wide) | `POST /api/discovered/import-all` is always-202 as ONE tracked background job — the route never pre-enumerates synchronously | `hf_ui/server.py`, `hf_ui/discovery.py`, `hf_ui/workflows.py` | `tests/api/test_import_all.py` |
| Perf #4 (project-wide) | Frontend `EventSource.onerror` state machine: CLOSED is terminal (no reconnect loop), CONNECTING-without-open gets a watchdog, transient errors retry | `hf_ui/static/index.html` | `tests/frontend/helpers.test.mjs` |
| Bugs #3 (round 10 = Security I-1) | The CSRF Origin guard FAILS CLOSED behind TLS-terminating/port-translating reverse proxies (Origin host:port vs rewritten Host → UI mutations 403): refused, never allowed — documented deployment caveat, no hole | `hf_ui/server.py` (`_csrf_origin_middleware`) | `tests/api/test_security.py` (Origin matrix), `docs/SECURITY.md` |
| Tests #1 / Tests #2 (project-wide, critical) | Conftest hermeticity: a critical fixture wipes the four real-state paths and pops `HF_HOME`, and REFUSES to run any test whose paths are not hermetic (fail closed — a test that could touch a real library aborts instead) | — | `tests/conftest.py` |
| R6-B1 (round 6) | Update hot-resync: a FAILED re-copy settles `error` and KEEPS the old hot copy; a reserved-path REFUSAL settles `error` with `hot=True` (never destroys infra) | `hf_ui/workflows.py`, `hf_ui/local_dir.py` | `tests/unit/test_update_hot_resync.py`, `tests/api/test_round5_pins.py` |
| R6-Sec-M1 (round 6) | "Auth configured" means BOTH Basic vars set (the gate engages only then — half-configured auth is refused at startup) and chunked request bodies (no `Content-Length`) are answered 411 in `server.py`' `_body_size_middleware` before anything is read — updated for the OIDC wave | `hf_ui/__main__.py`, `hf_ui/server.py` | `tests/unit/test_round5_pins.py`, `tests/api/test_security.py` |
| R6-P1 / R6-P4 (round 6, Perf) | Poll-path remote reads are TTL-cached; the Civitai/HF remote metadata fetches are bounded by one shared `REMOTE_LOOKUP_SEM` (also pins Security M-3's 429 cap) | `hf_ui/discovery.py`, `hf_ui/server.py` | `tests/api/test_poll_perf.py`, `tests/unit/test_round5_pins.py` |
| R8-F4 (round 8) | A repo dir downloaded OUTSIDE hf-ui keeps the ORIGINAL case on a case-sensitive FS: import tracks it through the canonical lowercase id, discovery twin-suppresses it | `hf_ui/discovery.py`, `hf_ui/sources/huggingface.py` | `tests/api/test_followup_pins.py`, `tests/unit/test_hf_source.py`, `tests/api/test_round10_pins.py` |
| R8-SecF1/F3/F4 (round 8) | Open-mode CSRF posture (`R8-SecF1`), auth-mode UI credential flow (`R8-SecF3`: 3-prompt budget, `onUnauthorizedAction` decisions), `snapshot_download` destination safety (`R8-SecF4`) — all ratified in `docs/SECURITY.md` | `hf_ui/server.py`, `hf_ui/static/index.html`, `hf_ui/sources/huggingface.py` | `tests/frontend/helpers.test.mjs`, `tests/frontend/glue.test.mjs`, `docs/SECURITY.md` |
| R8-S1 (round 8) | One shared job error-settle tail replaced three near-duplicates (`job_download`/`job_make_hot`/`job_delete`, + the hot-resync settle): scrub + traceback-drop + `status="error"` + persist in ONE place | `hf_ui/workflows.py` | (via job settle pins) `tests/unit/test_job_success.py` … |
| R8-T1 (round 8 = Tests Major-1) | ~250 lines of frontend app logic were untested: the three PURE decision points (adaptive-poll choice, hot/not-hot/all filter predicate, delete-confirm file list) were moved into the marked helpers block and pinned against their exact pre-extraction behavior | `hf_ui/static/index.html` | `tests/frontend/helpers.test.mjs` |
| R8-L2 (round 8) | Miss-caching: a `None` from `hf_head_commit` gets a SHORT-TTL negative entry (was never cached → re-fetch every poll) | `hf_ui/discovery.py` | `tests/unit/test_check_record_fields.py`, `tests/api/test_poll_perf.py` |
| R10-H1 (round 10) | Case-variant on-disk repo dirs resolve on the WRITE/DELETE paths: make_hot / start_delete / unhot sweep EVERY case variant (lowercased-only rmtree left orphaned bytes) | `hf_ui/sources/huggingface.py`, `hf_ui/discovery.py` | `tests/unit/test_round10_pins.py`, `tests/unit/test_rmtree_sibling_locks.py`, `tests/unit/test_refused_not_crashed.py` |
| R10-H2 (round 10) | A remote Civitai file legitimately named `*.part` is NOT filtered as a partial download — the `.part` rule applies to hf-ui's own leftovers only | `hf_ui/util.py`, `hf_ui/reconcile.py`, `hf_ui/sources/civitai.py` | `tests/unit/test_round10_pins.py`, `tests/unit/test_round13_pins.py` |
| R11-SecL4 (round 11) | `AddModelRequest` field length caps (name 256 / local_dir 1024) — pydantic 422, cheaper than the 1 MB body gate | `hf_ui/server.py`, `hf_ui/static/index.html` | `tests/api/test_round11_pins.py` |
| R11-BugsL3 (round 11) | `local_dir` with a non-HuggingFace source is refused at the route (400) instead of reaching the job layer | `hf_ui/add_model.py`, `hf_ui/server.py` | `tests/api/test_round11_pins.py`, `tests/api/test_round12_pins.py`, `tests/unit/test_add_one.py` |
| R11-TestsM1 (round 11) | The OIDC gate test battery drives the REAL middleware, not a copy of its logic | — | `tests/unit/test_oidc.py`, `tests/api/test_security.py` |
| R11-PonytailS1 (round 11) | Single-write heal: `_load` computes + persists one repaired dict per file (was per-field repeated saves) | `hf_ui/state.py` | `tests/unit/test_state_validation.py`, `tests/unit/test_round11_pins.py` |
| R12-SecM1 (round 12) | `repo_info()` carries `timeout=30` (hf_hub's default is NO timeout — a wedged host held an anyio worker forever); same for other remote calls (shared remote budget) | `hf_ui/sources/huggingface.py` | `tests/unit/test_round12_pins.py` |
| R12-SecL4 (round 12) | Non-sha `HEAD` (a moved tag / branch tip recorded as revision) ⇒ `hf_repo_size` returns None and `record_size` passes the None through WITHOUT the spurious failure warning | `hf_ui/sizes.py`, `hf_ui/sources/base.py` | `tests/unit/test_round12_pins.py`, `tests/unit/test_hf_source.py` |
| R12-BugsL1 (round 12) | `include` patterns reach ONLY `HuggingFaceSource.start_download.allow_patterns` — Civitai never reads them (its downloader streams fixed files), so the API refuses include for non-HF sources | `hf_ui/server.py`, `hf_ui/sources/civitai.py` | `tests/api/test_round12_pins.py` |
| R12-BugsL2 (round 12) | `job_delete` on a source-ABSENT record still removes the record (unknown source → remove, don't crash — with F10) | `hf_ui/workflows.py` | `tests/unit/test_round12_pins.py` |
| Bugs LOW-2 (this fix cycle, frontend) | The shared SSE/poll seq cursor is deduped AT APPEND TIME: `ingestLogBatch()` + pure `takeSeqStream()` filter every row against `lastLogSeq` as it is NOW and advance it as a max — a poll in flight when the stream opened can no longer re-append painted rows (corrects research-sse §5's "impossible by construction") | `hf_ui/static/index.html` | `tests/frontend/glue.test.mjs` (interleaves), `tests/frontend/helpers.test.mjs` (`takeSeqStream` arms) |
| Bugs LOW-2 (themed, unhot) | A record with an unknown/MISSING `source`: `unhot` answers the clean scrubbed 400 envelope (`rec.get("source")` → `get_source` raises `ValueError("unknown source: None")`) — the bare `rec["source"]` raised an uncaught KeyError → 500 (same class as Review High #3) | `hf_ui/server.py` (`unhot`) | route 400-battery; see `tests/README.md` `api/test_api_paths.py` row |
| Bugs LOW-3 (round 12 = R12-BugsL3) | Load-time id-mismatch heal: a record whose `id` field disagrees with its `models` key adopts the store key at LOAD (never persists the drift) | `hf_ui/schema.py`, `hf_ui/state.py` | `tests/unit/test_round12_pins.py` |
| Bugs LOW-3 (themed) | `import-all` reports the runner's REFUSAL REASON per class (`{"queued": false, "reason": "import already running"}` vs the server-busy reason) instead of one global 409 | `hf_ui/server.py` | `tests/api/test_import_all.py` |
| Security LOW-1 (themed r4) | NUL bytes in a path string are refused at the API (400) — every downstream realpath would raise | `hf_ui/discovery.py`, `hf_ui/local_dir.py`, `hf_ui/server.py` | `tests/api/test_api_paths.py`, `tests/unit/test_local_dir_policy.py` |
| Security LOW-1 = A2 (themed r6) | JOB-TIME revision re-check before rmtree in `start_delete` / `unhot` (API-time check alone is TOCTOU) | `hf_ui/sources/huggingface.py`, `hf_ui/util.py` | `tests/unit/test_hf_source.py` |
| Security LOW-1 (themed r7) | `valid_git_ref_name` as a total function: non-string values refuse, never raise | `hf_ui/util.py` | `tests/unit/test_hf_source.py` (predicate-arms battery) |
| Security M-1 (round 5) | Chunked request bodies at the auth gate → 411 (see R6-Sec-M1 pair); plus per-round siblings — `local_dir` claimed by ANOTHER record refused (themed) | `hf_ui/__main__.py`, `hf_ui/local_dir.py` | `tests/api/test_round5_pins.py`, `tests/unit/test_local_dir_policy.py` |
| Security L-1 (themed) | Job wrappers scrub the traceback the same way the API envelope does (single scrub idiom, workers included) | `hf_ui/jobs.py`, `hf_ui/workflows.py` | `tests/unit/test_job_success.py` |
| Security M-3 (themed r5) | check-one remote calls are capped per interval — over the cap answers 429 (with `REMOTE_LOOKUP_SEM`) | `hf_ui/server.py`, `hf_ui/discovery.py` | `tests/api/test_round5_pins.py`, `tests/unit/test_round12_pins.py` |
| Security H-1 (round 5) | Non-loopback bind REFUSES startup (exit 2, `uvicorn.run` never reached) unless an explicit opt-in env says otherwise | `hf_ui/__main__.py`, `hf_ui/config.py` | `tests/unit/test_round5_pins.py` |
| Bugs MEDIUM-1 (round 7) | make-hot on a `status="error"` record is REFUSED (409) instead of overwriting the failure; status-error records don't freeze behind busy guards (schema load heals them to `error`) | `hf_ui/workflows.py`, `hf_ui/schema.py` | `tests/api/test_round9_pins.py`, `tests/unit/test_state_validation.py` |
| Bugs HIGH-1 (round 11) | SSE connect admission: cheap read-only cap pre-check route-side, the REAL slot acquire INSIDE the generator (closes the TOCTOU window) — cap filled between the two ⇒ the newcomer gets the 503 envelope, decided not raced | `hf_ui/server.py` | `tests/api/test_sse_events.py` (incl. past-MAX_SUBSCRIBERS 503 variant) |
| Bugs HIGH-2 (round 11) | Update detection rides REMOTE facts: head sha vs the recorded baseline (`remote_sha`, falling back to local refs/main); a record imported WITHOUT version metadata settles on its first successful update check — a new RELEASE is detectable, no spurious badges | `hf_ui/sources/huggingface.py`, `hf_ui/sources/civitai.py`, `hf_ui/discovery.py`, `hf_ui/server.py` | `tests/unit/test_civitai_pipeline.py`, `tests/unit/test_sizes_update_checks.py`, `tests/api/test_api_paths.py` |
| F1 (themed r2) | Ancestor-of-reserved refusal arms ("ARM Y"): deleting a record's dir must never take RESERVED infrastructure with it — the check answers before any rmtree, distinct `kind="reserved_ancestor"` | `hf_ui/local_dir.py` | `tests/unit/test_local_dir_policy.py`, `tests/unit/test_hot_artifact_destination.py` |
| F10 (round 8) | `get_source()` raises INSIDE the try: an unknown `source` in a hand-edited record settles `error` and removes the record instead of killing the job loop; measured-zero (genuinely empty model) stops future re-walks | `hf_ui/workflows.py`, `hf_ui/schema.py` | `tests/unit/test_round10_pins.py` (F10 battery) |
| F2 / Tests H-2 (round 5 era) | The `include` filter is honored by the make-hot step too; the `_SAFE_ID_RE` route family got the missing shape-validation 400s | `hf_ui/server.py`, `hf_ui/workflows.py` | `tests/api/test_include_filter.py` (…), see `tests/README.md` |
| H-1 (round 4) | A make-hot FAILURE settles the record `error` (was: stuck in busy / silent `done`) | `hf_ui/workflows.py` | `tests/unit/test_round4_pins.py` |
| H-1 (round 12) | Poll path TTL caches (`/api/models` enrichment reuses measured sizes; no per-poll re-walk) — with Perf M-2 / round-13 H-2 listing caches | `hf_ui/server.py`, `hf_ui/sizes.py`, `hf_ui/discovery.py` | `tests/unit/test_round12_pins.py` |
| H-1 (round 13) | `state.json` fsync happens OUTSIDE the store lock (a wedged disk must not hold up every other writer) | `hf_ui/state.py` | `tests/unit/test_state_schema.py` (simulated fsync failure) |
| H-2 (round 5) | 28 `_SAFE_ID_RE` routes: bad ids answer the 400 envelope (shape validation), never a 500 | `hf_ui/server.py` | `tests/api/test_api_paths.py` |
| A1 (round 6) | Destination-dir parity at the API: `POST /api/discovered/import` with `local_dir` + `POST /api/models/{id}/local-dir` assign/clear run the SAME validation as add; the clear-while-hot branch settles `hot=False` (+ `hot_size_bytes=0`) atomically | `hf_ui/server.py`, `hf_ui/local_dir.py` | `tests/api/test_dest_dir_api.py`, `tests/unit/test_local_dir_policy.py` |
| C1 (themed) | THE destination-side artifact gate: make-hot refuses to land derived artifacts inside ANOTHER record's claimed `local_dir` (`local_dir_unowned` is its inverse) | `hf_ui/local_dir.py`, `hf_ui/discovery.py`, `hf_ui/server.py` | `tests/unit/test_hot_artifact_destination.py`, `tests/api/test_dest_dir_api.py`, `tests/e2e/test_e2e_offline.py` |
| L-NEW-1 (r5 era) | Interactive API docs (`/docs`, `/redoc`) DISABLED in production (no attack-surface map) | `hf_ui/server.py` | `tests/api/test_api_paths.py` |
| L-NEW-2 (r5 era) | Reserved infrastructure paths refused as `local_dir` / `dest_dir` at the API | `hf_ui/local_dir.py`, `hf_ui/server.py` | `tests/api/test_api_paths.py`, `tests/unit/test_local_dir_policy.py`, `tests/unit/test_add_one.py` |
| R15-LintM2 (round 15) | The ESLint gate covers THREE zones: extracted inline script + `tests/frontend/*.mjs` + `scripts/*.mjs` (no `eslint-disable` anywhere) | `eslint.config.mjs`, `scripts/lint-js.mjs` | `scripts/lint-js.mjs` (fails CI) |
| Round-14 (review) | GGUF folder normalization: case-insensitive, sorted-first determinism, symlink candidates excluded, RELATIVE link targets, subdir patterns anchored at the model dir — script parity in ONE module (`hf_ui/gguf.py`) shared by download/import/reconcile | `hf_ui/gguf.py`, `hf_ui/add_model.py`, `hf_ui/workflows.py` | `tests/unit/test_gguf_normalize.py`, `tests/api/test_gguf_endpoint.py`, `tests/api/test_revision.py` |
| Round-15 F-6 (review) | import-all as one background job (always 202; runner's verdict rides the jobs poll) — with Perf #2 | `hf_ui/server.py` | `tests/api/test_import_all.py` |
| S-1 / S-3 / S-5 (SSE-wave) | Poll-path TTL caches / offline e2e — see H-1 (r12) and `tests/e2e/test_e2e_offline.py`; the S-series origin is not in the repo (§1) | `hf_ui/server.py`, `hf_ui/sizes.py` | `tests/api/test_poll_perf.py`, `tests/e2e/test_e2e_offline.py` |
| P0-3 / F1 regression | The job-SUCCESS persistence contract: a settled `done` record is written once, fully, through the shared single-owner store (the coverage gap that let F1 ship) | `hf_ui/workflows.py`, `hf_ui/state.py` | `tests/unit/test_job_success.py`, `tests/api/test_api_paths.py` |

## 3. Round-named test files (the naming cost, documented)

Thirteen test files are named after a round instead of a behavior. The
ten carrying the most hidden content (lines × topics behind the name —
the worst onboarding tax) are:

| File | What it actually pins | A name that would say so |
| --- | --- | --- |
| `tests/unit/test_round5_pins.py` | round-5 themed fixes at unit seams: chunked 411 (`_body_size_middleware`), loopback-bind refusal (H-1), credential-leak scrub, make-hot idempotency, check-one 429 (M-3) | `test_startup_and_gate_pins.py` (or split by finding) |
| `tests/unit/test_round12_pins.py` | R12-SecM1 timeout, BugsL2 source-absent delete, BugsL3 id-heal, SecL4 None-size, BugsL4 hot_size fallback, H-1/H-2 poll TTL caches | `test_remote_calls_and_sizes_pins.py` |
| `tests/unit/test_round11_pins.py` | R11-BugsL1 null-repo_id delete, SecL4 caps, Ponytail S1/D1 dedups | `test_delete_and_add_hardening.py` |
| `tests/api/test_round5_pins.py` | the same fixes through HTTP (411, middleware order, 429 cap, 400/413/411 envelopes) | `test_gate_http_pins.py` |
| `tests/unit/test_round10_pins.py` | R10-H1 case-variant write/delete, R10-H2 `.part` legit-name | `test_case_sensitivity_pins.py` |
| `tests/api/test_round11_pins.py` | R11-SecL4 422 caps, R11-BugsL3 non-HF local_dir, non-loopback gate | `test_add_request_caps.py` |
| `tests/unit/test_round4_pins.py` | stuck-in-busy recovery + job-runner worker behavior (the failure classes this project shipped twice) | `test_busy_recovery.py` |
| `tests/api/test_round9_pins.py` | Bugs MEDIUM-1 hot-on-error refusal, TTL/revalidate guards | `test_hot_on_error_and_revalidate.py` |
| `tests/unit/test_round13_pins.py` | shared `.part` predicate, concurrent job execution, middleware order, shared remote budget (arch Major-1 wiring) | `test_wiring_and_budget_pins.py` |
| `tests/api/test_round4_pins.py` | H-4 Civitai add-route happy path, M-2 hot-size poll path | `test_civitai_add_path.py` |

(The remaining three — `api/test_round7_pins.py` (log-injection filter),
`api/test_round10_pins.py` (case-variant discovery twins),
`api/test_round12_pins.py` (include-patterns-only-HF) — are single-topic
files where the round name is the whole discoverability gap:
`test_log_injection.py` / `test_case_variant_twins.py` /
`test_include_hf_only.py` would each say it. Renaming is the owner's
call; until then the round→topic mapping above plus `tests/README.md`
close the gap. No renames were made: a rename would orphan every
"see `test_round10_pins.py`"-style grep trail.)

## 4. Documentation inventory

| File | Status | Evidence |
| --- | --- | --- |
| `README.md` | CONSUMED — product spec + operator contract | cited by 3+ code/test files; "State file" section now carries the load-repair/save-refuse contract proven against `hf_ui/schema.py` + `StateStore` (this cycle) |
| `tests/README.md` | CONSUMED — per-file test index | 68 index rows, all files on disk (the 8 missing rows — `api/test_redownload.py` = Tests #10, `api/test_queue_admission.py`, `unit/test_ttlcache.py`, `unit/test_state_validation.py`, `unit/test_rmtree_sibling_locks.py`, `unit/test_refused_not_crashed.py`, `unit/test_paths_leaf.py`, `unit/test_zzz_scratch_premove_capture.py` — added this cycle; row diff is mechanical: table paths vs `find tests` ) |
| `docs/SECURITY.md` | CONSUMED — threat model + accepted limitations | cited by 7 code/test files; this cycle gained the SSE connect-only-auth limitation and the audit-file 0600 enforcement |
| `docs/research-sse.md` | FULLY CONSUMED — all 4 §s shipped (bus in `events.py`, heartbeat/backpressure, auth exemption, client §5) | cited by 8 code/test files; §5's "double-appending impossible by construction" claim corrected this cycle to the as-built Bugs LOW-2 dedupe gate |
| `docs/research-auditlog.md` | FULLY CONSUMED — `hf_ui/audit.py` + config + `GET /api/audit` + actor threading | cited by `tests/unit/test_audit.py`; the "same exposure" risk bullet corrected this cycle to the enforced 0600-at-open / tighten-on-append behavior |
| `docs/research-uiux.md` | UNREFERENCED + FULLY CONSUMED — zero files cite it by name; its proposals live in the code | 8+ of its 10 top proposals spot-verified in `hf_ui/static/index.html` as "(UI/UX pass)" comments: sortable headers (`data-sort`), zero-match empty state + "N of M" line, status chips + attention counts, sticky thead, row-action hierarchy, in-flight "checking" indicator, amber de-ambiguation, `/` focus + Escape close. Its line-number provenance (~7–217 CSS of ~1250 lines) is stale — index.html is ~1969 lines now. RECOMMENDATION: KEEP — it is the only record of the ranked 12-problem research, the 10-item do-not-do list, and the batch landing order; nothing in code reproduces that rationale. (Deletion needs an explicit owner decision, not a doc pass.) |

## 5. Adding pins for a new finding without inventing a round number

A new fix (from a bug report, a user request, a lint failure — not from a
numbered review) should cite a tag that STAYS resolvable:

1. **Name the finding after its behavior, not a round.** The test file
   goes under its topic name (`test_ttlcache.py`, `test_redownload.py`)
   and its docstring opens with the behavior + the provenance line
   ("finding `X #N` of the themed project-wide review" or
   "UI request: …") if one exists.
2. **Only a real numbered review round may mint `R<n>-…`.** The round
   numbers 2–15 each correspond to an actual review event; a fix between
   rounds has NO round to borrow — write `"<fix-cycle>: …"` in prose
   (the repo already does this: "This fix cycle", "round-15 F-6
   (review)"). Do not mint `R16-…` before a round 16 exists.
3. **Never reuse a severity-bucket id** (`Security LOW-1`, …) for a new
   finding without the round parenthetical — the counters restart every
   round, so an unscoped reuse silently points at four old findings.
4. **Register the tag where it resolves**: add the one-line decision to
   §2 here (and the namespace family to §1 if new) AND the per-file row
   to `tests/README.md`. Those two tables are the whole onboarding
   contract; an unregistered tag is how Arch #9 happened.
5. **Do not name test files after rounds.** Round-pinned tests are named
   after the behavior they pin (see the already-thematically-named
   majority — `test_paths_leaf.py`, `test_ttlcache.py`,
   `test_hot_artifact_destination.py`).

## 6. Census method + coverage numbers

Mechanical inventory, not a hand list: a single-pass regex census over
`hf_ui/**`, `tests/**`, `docs/**`, `scripts/**`, `README.md` and
`eslint.config.mjs` (`*.py`, `*.md`, `*.mjs`, `*.js`, `*.html`), longest
match per span so nested tags (`R12-BugsL2` inside "Bugs LOW-2") count
once. Re-runnable; the repo's convention is a doc line = a contract, so
these numbers carry the method:

- **363 distinct tag strings**, **3,181 occurrences** across
  `hf_ui/**`, `tests/**`, `docs/**` and the two root files.
- **73 tags appear exactly ONCE** — those live solely in the code note
  that cites them; §2 covers the ones that matter, the rest are
  resolvable via §1 family rules + the pin file that names them.
- **13 test files are named after rounds** (§3).
- §2 resolves **63 rows / decisions** explicitly (some rows bundle 2–3
  related ids under one decision) — chosen because they are cited
  in product code and/or pinned by a named test file.
- **Genuinely undeterminable namespaces** (stated, not invented, in §1):
  the Ponytail letters (never spelled out), `F`-as-severity in
  `R8-SecF*`, the `S-<n>` wave series (origin file absent), and the bare
  `F<n>` / `H<n>` / `M<n>` letters, which collide ACROSS rounds and are
  resolvable only with the parenthetical or pin file.
