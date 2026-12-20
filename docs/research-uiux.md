# Research handoff: UI/UX improvements (esp. large model lists)

Provenance: produced by a dedicated RESEARCH subagent (read-only exploration of
the full `hf_ui/static/index.html` — CSS lines ~7–217, markup ~219–341, JS
~343–1250 — plus `server.py` routes, `records.py` schema/status vocabulary,
`logbuf.py`, `update_checks.py`, `discovery.py`, `sources/{civitai,huggingface}.py`).
It produced 12 ranked usability/visual problems (each evidenced with
file:line refs), 13 proposed changes (WHAT/WHERE/WHY/effort S-M,
backend-flagged), a 10-item do-not-do list, and a suggested 3-batch landing
order. The executor must re-verify each item against the CURRENT source before
implementing (two sibling features land before this work, see below).

## Top proposals (research agent's compact ranking)

1. **Sortable column headers** — click a model-table header to sort rows
   (name / status / size / last-check / date-added).
2. **Fixed zero-match empty state + result count** — when filters match
   nothing, show an explicit "no models match" state (not an empty table) and a
   "N of M models" count line so users of large lists know the filter is doing
   something.
3. **Status filter chips + attention-count row** — the existing status filter
   row gets per-status counts (e.g. "done (14) · updating (2) · error (1)") so
   attention items (errors, updates available) are visible at a glance without
   scanning the whole list.
4. **Sticky `thead`** — column headers stay visible while scrolling a long
   model table.
5. **Row-action hierarchy (S) / kebab menu (M)** — primary actions prominent,
   secondary actions collapsed; implement the simple hierarchy if a kebab
   menu would bloat the vanilla-JS budget.
6. **In-flight "checking…" indicator** — visual state while a single-model
   update check is running (today: nothing happens until the next poll).
7. **Density + typography pass** — consistent spacing / line-height /
   font-size across table, forms, and panels; reduce cramped rows.
8. **De-ambiguate the triple amber pill + attention-row accents** — three
   different states currently share the same amber pill treatment
   (update-available vs. error vs. … — verify which three against source);
   give each a distinct color/shape treatment so a glance tells them apart.
9. **Modal Escape/focus handling + `/`-to-search** — pressing Escape closes
   open modals/overlays with focus return; `/` focuses the main
   search/filter input (the keyboard path for finding a model in a large list).
10. **`overflow-x` table containment** — wide tables (many columns / long
    names) scroll inside their container instead of blowing out the page
    layout.

## Backend

- One deferred 1-line addition flagged by research: include
  `running_jobs` in the `GET /api/models` response (supports queue visibility
  in the UI). Implement only if one of the above proposals actually uses it;
  otherwise defer.

## Sibling-feature notes (do NOT conflict; build on top)

- **(a) Persistent task/audit log** (lands before this work): adds an
  **"Activity" tab** to `index.html` (polls `GET /api/audit` with a cursor).
  Plan tab-bar placement/width so three tabs (Models / Logs / Activity) fit.
- **(b) SSE live updates** (lands before this work): adds
  `EventSource("/api/events")` glue to `index.html`, relaxes the adaptive
  models poll to a 60 s safety net while SSE is alive, gates `pollLogs()` on
  SSE state. Do not revert or restructure that glue; visual/interaction work
  should coexist with live updates (e.g. the "checking…" indicator and
  live-updating statuses are complements).

## Do-not-do (from research's list, apply plain-and-small judgment)

- No framework / build step (vanilla JS + CSS in the single index.html stays).
- No database, no new JS dependencies, no icon fonts / component libraries.
- No theme rewrite — keep the existing dark theme (CSS vars), only refine
  within it.
- Anything that turns the page into a SPA-ish multi-view app.

## Suggested landing order (research)

- Batch 1 (cheap high-impact, mostly CSS + small JS): sticky thead, density/
  typography pass, overflow-x containment, zero-match empty state + count,
  amber-pill de-ambiguation.
- Batch 2 (interaction): sortable headers, status-filter chips with counts,
  checking indicator, modal Escape/focus + `/` search.
- Batch 3 (structural, only if justified): row-action hierarchy / kebab,
  `running_jobs` backend field + queue visibility in UI.

## Executor note

The full ranked problem list with file:line evidence was in the research
agent's report (its registry is read-only, so it was returned in-message
rather than written to disk). The 10 proposals above are its top-ranked,
compact findings — treat them as the implementation checklist, verify each
against current source, and use your judgment on scope: implement as many as
reasonably fit, skip any you can justify as not worth it, and report the
final list of implemented/skipped items.
