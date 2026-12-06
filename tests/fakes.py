"""Shared offline test fakes.

R6-S2: `FakeStreamResponse` was duplicated verbatim (with behavioral
divergence) across four test files — tests/unit/test_civitai_pipeline.py,
tests/unit/test_round5_pins.py, tests/api/test_round4_pins.py,
tests/api/test_round5_pins.py. The original "no shared import path"
justification is stale: tests/ and its subpackages all have __init__.py,
so this single merged superset — plus the two exception-raising variants
that only ever lived in test_civitai_pipeline.py — is shared by all four.

R12-D2 (round-12 review): the names dropped their leading underscore —
underscore-private names imported ACROSS modules (tests.fakes -> the
four test files) are a convention violation; these are shared test
fixtures, so they get public names (FakeStreamResponse / OSErrorStream
/ EvilStream). Behavior is unchanged.
"""
import requests


class FakeStreamResponse:
    """Mimics a requests streaming response (ctx manager + iter_content).

    Superset constructor with keyword defaults, satisfying every call
    site in the four files that previously each owned a copy:
    - `history` — redirect hops; _stream_to inspects
      [h.url for h in r.history] + [r.url] for the HTTPS hop check;
    - `status_code` — HTTP status (416 = Range not satisfiable,
      206 = Partial Content on resume);
    - `url` — final destination URL (_stream_to's HTTPS check). Every
      copy defaulted to some https URL; we share one neutral https
      default (the check only requires https://, so this is safe).
    """

    def __init__(self, chunks, history=(), status_code=200,
                 url="https://cdn.example.com/resp"):
        self._chunks = list(chunks)
        self.history = list(history)
        self.status_code = status_code
        # _stream_to inspects r.url (final destination) for the HTTPS check.
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            # requests.HTTPError (what real requests raises); _stream_to
            # wraps any exception into a redacted RuntimeError, so the
            # exact class never reaches the test assertions.
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        yield from self._chunks


class OSErrorStream(FakeStreamResponse):
    """iter_content yields one chunk then raises OSError — the canonical
    ENOSPC-mid-write failure (F3's exception half + Resume)."""

    def iter_content(self, chunk_size=1):
        yield b"partial-data"
        raise OSError("No space left on device")


class EvilStream(FakeStreamResponse):
    """iter_content raises an OSError whose message embeds a secret (the
    HP-1 redaction pin). The token value is faked; scrub_secrets() turns
    it into [REDACTED] when it matches config.CIVITAI_API_KEY."""

    def iter_content(self, chunk_size=1):
        raise OSError("write failed url=https://cdn?token=sekrit-token-123")
