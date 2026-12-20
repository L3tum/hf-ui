"""UI/UX pass pins (the marked pure-helper contract).

The sortable-header / status-chip helpers added by the UI/UX research
pass live in the hf-ui:begin/end-pure-helpers block of
hf_ui/static/index.html — the node --test suite (tests/frontend/
helpers.test.mjs) extracts that block verbatim and executes the
helpers there. These pins are the Python-side tripwire for the SAME
extraction contract the POLL_ACTIVE_MS pin in
test_sizes_update_checks.py guards: if a helper is ever moved OUT of
the markers (or the markers removed), the JS tests silently lose
coverage — fail here instead.
"""
import re
from pathlib import Path

_INDEX_HTML = Path(__file__).resolve().parents[2] / "hf_ui" / "static" / "index.html"


def _pure_block() -> str:
    text = _INDEX_HTML.read_text(encoding="utf-8")
    block = text.split("/* hf-ui:begin-pure-helpers */")[1]
    return block.split("/* hf-ui:end-pure-helpers */")[0]


def _function_body(name: str) -> str:
    """The source of one top-level function, up to its column-0 `}`.

    The same slicing convention tests/frontend/glue.test.mjs uses to run
    the live-update wiring, so a renamed or re-indented function fails
    here naming the function instead of silently dropping a pin.
    """
    text = _INDEX_HTML.read_text(encoding="utf-8")
    m = re.search(rf"^(?:async )?function {name}\(.*?^\}}", text, re.M | re.S)
    assert m, (
        f"{name}() not found in index.html — top-level functions must "
        "close with '}' at column 0 (the node wiring harness slices them the same way)"
    )
    return m.group(0)


# A call, not a prose mention: the comments around these sites say things
# like "the SAME ingestLogBatch() gate", and an empty-paren mention must
# not be able to satisfy a "this site calls it" pin.
_CALL = r"{}\([^)]"


def test_pure_helpers_markers_still_present():
    text = _INDEX_HTML.read_text(encoding="utf-8")
    assert "/* hf-ui:begin-pure-helpers */" in text
    assert "/* hf-ui:end-pure-helpers */" in text


def test_sort_models_lives_in_the_marked_block():
    assert "function sortModels(" in _pure_block(), (
        "sortModels must stay inside the hf-ui:begin/end-pure-helpers "
        "block so the node --test suite pins its semantics"
    )


def test_status_counts_lives_in_the_marked_block():
    assert "function statusCounts(" in _pure_block(), (
        "statusCounts must stay inside the hf-ui:begin/end-pure-helpers "
        "block so the node --test suite pins its semantics"
    )


def test_chips_html_lives_in_the_marked_block():
    assert "function chipsHtml(" in _pure_block(), (
        "chipsHtml must stay inside the hf-ui:begin/end-pure-helpers "
        "block so the node --test suite pins its semantics"
    )


def test_filter_models_carries_the_status_arg():
    block = _pure_block()
    assert re.search(r"function filterModels\(models, mode, query, status\)", block), (
        "filterModels must keep its 4th (status) argument in the marked "
        "block — the status chips depend on it and the node tests pin it"
    )


def test_sortable_headers_match_the_rendered_columns():
    """The five data-sort keys wired into the thead must be exactly the
    five SORT_KEYS the comparator knows — a header wired to a key the
    comparator does not handle would silently no-op on click (and a
    SORT_KEY with no header is dead code)."""
    text = _INDEX_HTML.read_text(encoding="utf-8")
    headers = set(re.findall(r'data-sort="([a-z]+)"', text))
    m = re.search(r"const SORT_KEYS = \[([^\]]+)\]", text)
    assert m, "SORT_KEYS literal missing from index.html"
    keys = set(re.findall(r'"([a-z]+)"', m.group(1)))
    assert headers == keys == {"name", "status", "size", "downloaded", "published"}


def test_fmt_activity_event_lives_in_the_marked_block():
    assert "function fmtActivityEvent(" in _pure_block(), (
        "fmtActivityEvent must stay inside the hf-ui:begin/end-pure-helpers "
        "block so the node --test suite pins its formatting decisions (it is "
        "pure string building; its sink, appendActivityEvents(), keeps using "
        "textContent, so no escaping is added by the move)"
    )


def test_seq_cursor_dedupe_lives_in_the_marked_block():
    assert "function takeSeqStream(" in _pure_block(), (
        "takeSeqStream (the Bugs LOW-2 seq-cursor dedupe) must stay inside "
        "the hf-ui:begin/end-pure-helpers block: it is the one decision both "
        "live-update paths make their append call on, and the node suite "
        "executes it from there"
    )


def test_every_row_delivery_path_goes_through_the_cursor_gate():
    """Bugs LOW-2 tripwire: the poll, the SSE "logs" batch and the Activity
    poll must all filter through the shared seq cursor before appending.
    A path that appends straight into the view again is the duplicate-row
    defect — the node harness cannot see the SSE arm (it is inline in
    es.onmessage), so this is the pin that keeps it honest."""
    logs_poll = _function_body("pollLogs")
    sse = _function_body("maybeStartSse")
    activity_poll = _function_body("pollActivity")
    gate = _function_body("ingestLogBatch")
    assert re.search(_CALL.format("ingestLogBatch"), logs_poll), (
        "pollLogs must append via ingestLogBatch()"
    )
    assert re.search(_CALL.format("ingestLogBatch"), sse), (
        "the SSE 'logs' arm must append via ingestLogBatch()"
    )
    assert re.search(_CALL.format("takeSeqStream"), activity_poll), (
        "pollActivity must filter through takeSeqStream() (no stream feeds "
        "this tab, but overlapping 4 s polls share one cursor)"
    )
    assert re.search(_CALL.format("appendLogEntries"), gate), "ingestLogBatch is the only appender"
    for where, body in (("pollLogs", logs_poll), ("maybeStartSse", sse)):
        assert not re.search(_CALL.format("appendLogEntries"), body), (
            f"{where} must not append rows directly — that bypasses the seq cursor"
        )


def test_first_open_catch_up_is_armed_before_it_is_called():
    """Bugs LOW-3 tripwire: pollLogs()/pollActivity() open with an idle
    guard on their own timer (`if (!logsTimer ...) return`), so the
    catch-up call in setTab() must come AFTER the setInterval assignment —
    before it, the call was rejected by its own guard on a tab's first
    open and could never run. tests/frontend/glue.test.mjs pins the same
    thing behaviourally; this is the byte-level order pin."""
    body = _function_body("setTab")
    for timer, call in (("logsTimer = setInterval", "pollLogs();"),
                        ("activityTimer = setInterval", "pollActivity();")):
        assert timer in body, f"setTab must lazily arm {timer.split(' =')[0]}"
        assert call in body, f"setTab must still catch up immediately via {call}"
        assert body.index(timer) < body.index(call), (
            f"{call} must follow the {timer} assignment — the poll's own "
            "idle guard rejects it while the timer is still null"
        )


# The dead-code sweep of the dedupe/catch-up era (TASK 4) walked every
# binding in both marked blocks mechanically: every function and every
# top-level let/const had at least one call site besides its own
# definition — nothing was provably unreachable, so nothing was
# deleted. These pins freeze that outcome.
_PURE_HELPER_SET = {
    "authHeaderState", "authNextAction", "buildBasicAuthHeader",
    "buildDeleteItems", "chipsHtml", "destSelHtml", "discItemHtml",
    "esc", "filterModels", "fmtActivityEvent", "fmtDate", "humanSize",
    "nameLink", "noteHtml", "onUnauthorizedAction", "pickPollIntervalMs",
    "pollAccepts", "rowHtml", "sortModels", "srcBadge",
    "sseErrorDecision", "statusChip", "statusCounts", "takeSeqStream",
}


def test_surviving_pure_helper_set_is_pinned():
    """Adding, removing or renaming a pure helper must be a CONSCIOUS
    edit here (update the set + the node tests together) — a silently
    orphaned helper is exactly the dead weight the sweep removed."""
    found = set(re.findall(r"^(?:async\s+)?function\s+(\w+)",
                           _pure_block(), re.M))
    assert found == _PURE_HELPER_SET, (
        f"pure-helper block changed: {sorted(found ^ _PURE_HELPER_SET)}")


def test_glue_wiring_carries_no_dead_bindings():
    """The SSE/polling glue must not accrete never-referenced helpers
    again: every function and every top-level binding in the glue
    block needs at least one mention beyond its own definition."""
    text = _INDEX_HTML.read_text(encoding="utf-8")
    glue = text.split("/* hf-ui:begin-glue */")[1].split("/* hf-ui:end-glue */")[0]
    names = re.findall(r"^(?:async\s+)?function\s+(\w+)", glue, re.M)
    names += re.findall(r"^(?:let|const|var)\s+(\w+)", glue, re.M)
    dead = sorted(n for n in set(names)
                  if len(re.findall(rf"\b{n}\b", text)) < 2)
    assert not dead, (
        f"dead glue wiring (defined, never used): {dead} — delete it or "
        "wire it, like the TASK-4 sweep did")
