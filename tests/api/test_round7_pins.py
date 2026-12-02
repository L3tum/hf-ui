"""Round-7 themed-review pins (unit-level seams).

Same convention as tests/api/test_round5_pins.py: one test per
finding, docstring citing the finding id it pins. The API-surface
round-7 pins live alongside the behavior they pin (test_error_envelope.py
for Arch m-1, test_api_paths.py for Tests M1 + Security L-NEW-2); this
file hosts the unit-level round-7 seams.

Findings pinned here: Security L-NEW-1 (CWE-117 log-injection filter).
"""
import logging

from hf_ui.server import _LogInjectionFilter

# ---------------------------------------------------------------------------
# Security L-NEW-1 (CWE-117): log-injection filter
# ---------------------------------------------------------------------------

def test_log_injection_filter_escapes_newlines_and_is_attached():
    """Security L-NEW-1 (CWE-117): a user/remote-controlled value that
    renders with an embedded newline ('a\\nERROR: forged') must come out
    of the filter with the newline escaped — otherwise it forges a fake
    'ERROR:' line in the docker logs. Also pin the ATTACHMENT: the
    filter must sit on the root logger's HANDLERS (handler-level is the
    only spot that sees records from the hf_ui.* child loggers — a
    root-LOGGER filter would be a no-op for them, which is why the
    server attaches at handler level)."""
    record = logging.LogRecord(
        name="hf_ui.test", level=logging.INFO, pathname=__file__,
        lineno=1, msg="a\nERROR: %s", args=("forged",), exc_info=None)
    assert "\n" in record.getMessage(), \
        "sanity: the unfiltered message must still carry the newline"
    _LogInjectionFilter().filter(record)
    rendered = record.getMessage()
    assert "\n" not in rendered
    assert "\r" not in rendered
    assert "ERROR: forged" in rendered, \
        "the content must survive escaping — only the CR/LF goes"

    # A plain message must pass through unchanged (the common path is
    # free: no re-formatting when nothing needs escaping).
    plain = logging.LogRecord(
        name="hf_ui.test", level=logging.INFO, pathname=__file__,
        lineno=1, msg="queued download: %s", args=("org--x",),
        exc_info=None)
    _LogInjectionFilter().filter(plain)
    assert plain.getMessage() == "queued download: org--x"
    assert plain.args == ("org--x",), \
        "a clean record must keep its msg/args pair untouched"

    # Attachment pin: at least one root-logger handler carries the
    # filter (handler-level, not root-logger-level).
    root = logging.getLogger()
    assert any(isinstance(f, _LogInjectionFilter)
               for h in root.handlers for f in h.filters), \
        "_LogInjectionFilter must be attached to a root-logger handler"
