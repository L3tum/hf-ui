"""hf_ui.audit unit tests: the persistent task/audit log.

Pins the module contract (docs/research-auditlog.md handoff): append-only
JSONL, thread-safe open-per-write, NEVER raises into app code, before/after
change values, rotation with one generation kept on disk, and the
snapshot() cursor semantics the GET /api/audit endpoint serves, and
snapshot()'s parsed-generation cache (its (path, inode, size) key, its
expiry, and the serve-but-do-not-cache staleness guard).
"""
import json
import os
import stat
import threading

import pytest

from hf_ui import audit, config


@pytest.fixture()
def audit_file(tmp_path, monkeypatch):
    """Point the log at a throwaway file (audit.py reads config.AUDIT_FILE
    at CALL time, so the monkeypatch is honored by every record() call)."""
    path = os.path.join(str(tmp_path), "audit.jsonl")
    monkeypatch.setattr(config, "AUDIT_FILE", path)
    monkeypatch.setattr(config, "AUDIT_MAX_BYTES", 5 * 1024 * 1024)
    return path


def _lines(path):
    with open(path, encoding="utf-8") as f:
        return [line for line in f if line.strip()]


@pytest.fixture()
def permissive_umask():
    """Run the test with umask 0 — the WORST case for a file created by
    a bare ``open(path, "a")`` (0666) — and always restore the previous
    mask, so the mode pins below assert the module's own mode, never
    whatever umask the developer happens to run pytest under."""
    saved = os.umask(0)
    try:
        yield
    finally:
        os.umask(saved)


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def test_record_appends_one_json_line(audit_file):
    audit.record("api-call", "model.note.set", actor="tom",
                 model={"id": "org--m", "name": "org/m"},
                 changes={"note": (None, "hello")}, result="ok")
    lines = _lines(audit_file)
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["seq"] == 1
    assert entry["actor"] == "tom"
    assert entry["kind"] == "api-call"
    assert entry["action"] == "model.note.set"
    assert entry["result"] == "ok"
    assert entry["model"] == {"id": "org--m", "name": "org/m"}
    # Changes are rendered as strings: None -> "null", strings verbatim.
    assert entry["changes"]["note"] == {"before": "null", "after": "hello"}
    assert "ts" in entry


def test_record_omits_empty_fields(audit_file):
    audit.record("job-lifecycle", "model.download.started",
                 actor="anonymous", job="org--m")
    entry = json.loads(_lines(audit_file)[0])
    assert entry["job"] == "org--m"
    assert "model" not in entry
    assert "params" not in entry
    assert "changes" not in entry
    assert "error" not in entry


def test_record_error_is_scrubbed_and_capped(audit_file, monkeypatch):
    """The `error` field may carry URLs with token=... or the Civitai key
    — it must land in the file scrubbed + capped like every other
    surfaced error string."""
    monkeypatch.setattr(config, "CIVITAI_API_KEY", "sekrit-civitai-key")
    audit.record("job-lifecycle", "model.download.failed", actor="tom",
                 job="x", result="error",
                 error="boom token=sekrit-civitai-key " + "y" * 2000)
    entry = json.loads(_lines(audit_file)[0])
    assert "sekrit-civitai-key" not in json.dumps(entry)
    assert len(entry["error"]) <= 500   # util.ERR_RESPONSE_MAX


def test_oversized_value_is_truncated(audit_file):
    audit.record("state-change", "fields.changed", actor="anonymous",
                 model={"id": "m"},
                 changes={"files": (None, list(range(1000)))})
    entry = json.loads(_lines(audit_file)[0])
    after = entry["changes"]["files"]["after"]
    assert after.endswith("...")
    assert len(after) <= audit._VALUE_MAX


def test_oversized_model_value_is_truncated_like_params(audit_file):
    """Security LOW-2 / Bugs LOW-4: `model` used to be stored verbatim,
    bypassing the _value guard params/changes pass through — and the
    name is remote-influenced (a Civitai model name arrives from the
    network, an OIDC `sub` can be oversized), so one such value could
    bloat a single line past the generation cap. Asserted as PARITY
    with audit._value (the same bound + the same "..." marker), not
    with a restated magic number."""
    big = "m" * 5000
    audit.record("api-call", "model.add", actor="tom",
                 model={"id": "org--m", "name": big},
                 params={"name": big})
    entry = json.loads(_lines(audit_file)[0])
    assert entry["model"]["name"] == audit._value(big)   # parity
    assert entry["model"]["name"] == entry["params"]["name"]
    assert entry["model"]["name"].endswith("...")
    assert len(entry["model"]["name"]) <= audit._VALUE_MAX
    # Ordinary values pass through _value untouched, so the normal
    # entry shape is unchanged...
    assert entry["model"]["id"] == "org--m"
    # ...and the "absent when falsy" behaviour of the guard is intact.
    audit.record("api-call", "model.add", actor="tom", model={})
    assert "model" not in json.loads(_lines(audit_file)[1])


def test_model_values_follow_the_string_rule_like_params(audit_file):
    """The other half of the parity: _value's "every value becomes a
    string" rule now covers `model` too (None -> "null", an int id ->
    "7"), exactly as it already does for params values."""
    audit.record("api-call", "model.delete", actor="tom",
                 model={"id": 7, "name": None}, params={"n": None})
    entry = json.loads(_lines(audit_file)[0])
    assert entry["model"] == {"id": "7", "name": "null"}
    assert entry["params"] == {"n": "null"}


def test_new_audit_file_is_0600_under_a_permissive_umask(audit_file,
                                                         permissive_umask):
    """Security LOW-1: audit.jsonl carries the OIDC `sub` / Basic
    username of every actor plus the whole mutation history, so a fresh
    generation must get state.json's 0600 posture from the O_CREAT open
    itself — the pre-fix ``open(path, "a")`` handed the process umask
    straight to the file (0644/0666 = world-readable)."""
    audit.record("api-call", "model.add", actor="tom")
    assert _mode(audit_file) == 0o600


def test_pre_existing_world_readable_file_is_tightened_on_next_append(
        audit_file, permissive_umask):
    """Security LOW-1, existing installs: a generation written before
    the fix is 0644 (or worse). Policy: clear the WORLD bits, leave the
    GROUP bits alone (see the note at the chmod in record()) — so a
    deliberate 0640 group-readable shipping setup survives, a 0600 file
    is never touched, and the operation is idempotent."""
    with open(audit_file, "w", encoding="utf-8") as f:
        f.write("")
    os.chmod(audit_file, 0o644)
    audit.record("api-call", "model.add", actor="tom")
    assert _mode(audit_file) == 0o640
    # Idempotent: the next append has nothing left to clear and must
    # not narrow the group bit further.
    audit.record("api-call", "model.note.set", actor="tom")
    assert _mode(audit_file) == 0o640


def test_tightening_never_chmods_a_0600_file(audit_file, monkeypatch,
                                             permissive_umask):
    """The other side of the policy: an operator who set 0600 by hand
    must not be fought (and no chmod storm on the append path) — a file
    that is already not group-/other-readable is left exactly as is."""
    chmods = []
    monkeypatch.setattr(audit.os, "chmod", lambda *a, **k: chmods.append(a))
    audit.record("api-call", "model.add", actor="tom")
    assert _mode(audit_file) == 0o600        # created 0600 (fix 1)
    audit.record("api-call", "model.note.set", actor="tom")
    assert chmods == []


def test_record_never_raises_when_log_path_is_unusable(tmp_path,
                                                      monkeypatch, caplog):
    """A DIRECTORY at the log path makes open(path, "a") raise
    IsADirectoryError — record() must swallow it (the command it
    describes still happens; the audit is best-effort)."""
    d = tmp_path / "audit.jsonl"
    d.mkdir()
    monkeypatch.setattr(config, "AUDIT_FILE", str(d))
    audit.record("api-call", "model.add", actor="x")   # must not raise
    assert d.is_dir()


def test_snapshot_cursor_semantics(audit_file):
    for i in range(1, 4):
        audit.record("api-call", f"a{i}", actor="tom")
    entries, last = audit.snapshot(0)
    assert [e["seq"] for e in entries] == [1, 2, 3]
    assert last == 3
    entries, last = audit.snapshot(2)   # cursor: only seq > 2
    assert [e["seq"] for e in entries] == [3]
    assert last == 3
    entries, last = audit.snapshot(3)   # up to date -> empty + high-water
    assert entries == []
    assert last == 3


def test_snapshot_missing_file(audit_file):
    entries, last = audit.snapshot(0)
    assert entries == []
    assert last == 0


def test_snapshot_skips_unparsable_line(audit_file):
    audit.record("api-call", "a1", actor="tom")
    with open(audit_file, "a", encoding="utf-8") as f:
        f.write("not-json\n")   # e.g. a torn last line from a crash
    audit.record("api-call", "a2", actor="tom")
    entries, last = audit.snapshot(0)
    assert [e["action"] for e in entries] == ["a1", "a2"]
    assert last == 3            # the junk line counts toward high-water


def test_rotation_renames_and_restarts_seq(tmp_path, monkeypatch):
    path = os.path.join(str(tmp_path), "audit.jsonl")
    monkeypatch.setattr(config, "AUDIT_FILE", path)
    monkeypatch.setattr(config, "AUDIT_MAX_BYTES", 300)   # tiny cap
    for i in range(5):
        audit.record("api-call", f"a{i}", actor="tom",
                     params={"filler": "x" * 80})
    rotated = path + ".1"
    assert os.path.exists(rotated), "old generation must be kept on disk"
    # The current generation restarted at seq 1 after the rotation.
    entries, last = audit.snapshot(0)
    assert entries[0]["seq"] == 1
    assert last == len(entries)
    # The rotated generation is served by nobody; the two generations
    # are disjoint. Data OLDER than the retained generation may be
    # gone — a later rotation overwrote it (the documented one-
    # generation contract), so the union covers only the newest
    # generations, never duplicates, and always includes the newest
    # events.
    with open(rotated, encoding="utf-8") as f:
        rotated_actions = {json.loads(line)["action"] for line in f if line.strip()}
    current_actions = {e["action"] for e in entries}
    assert not (rotated_actions & current_actions)
    assert (rotated_actions | current_actions) <= {f"a{i}" for i in range(5)}
    assert "a4" in current_actions


def test_concurrent_appends_are_line_intact(audit_file):
    """The open-per-write append (no shared fd) must not interleave
    partial lines across the JobRunner worker threads + route threads,
    and every append must get its OWN seq (review item Tests Minor-5 b:
    a lost/overwritten counter increment would surface as duplicate
    seqs — assert uniqueness across ALL appended lines)."""
    n_threads, per = 8, 25

    def worker(t):
        for i in range(per):
            audit.record("api-call", f"m{t}.{i}", actor=f"user{t}")

    threads = [threading.Thread(target=worker, args=(t,))
               for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = _lines(audit_file)
    assert len(lines) == n_threads * per
    parsed = [json.loads(line) for line in lines]   # intact JSON
    seqs = [e["seq"] for e in parsed]
    # No two events share a seq, and the generation is the contiguous
    # 1..N range (a gap would mean a seq was skipped under contention).
    assert len(set(seqs)) == len(seqs), "duplicate seqs under contention"
    assert sorted(seqs) == list(range(1, n_threads * per + 1))


def test_value_falls_back_to_str_when_json_fails(audit_file):
    """_value's JSON-encode branch: an object json.dumps() cannot
    serialize (a bare object()) falls back to str(v) instead of
    raising out of record()."""
    audit.record("api-call", "model.weird", changes={"blob": (None, object())})
    entry = json.loads(_lines(audit_file)[0])
    after = entry["changes"]["blob"]["after"]
    assert after.startswith("<object object at 0x")   # str(object())


def test_snapshot_counts_no_empty_lines(audit_file):
    """A blank line in the file (a torn write can leave one) is not
    counted in the high-water and produces no entry."""
    audit.record("api-call", "a1")
    with open(audit_file, "a", encoding="utf-8") as f:
        f.write("\n")
    audit.record("api-call", "a2")
    entries, total = audit.snapshot(0)
    assert [e["action"] for e in entries] == ["a1", "a2"]
    assert total == 2      # the blank line is invisible to the cursor


def test_snapshot_returns_empty_when_path_is_a_directory(tmp_path, monkeypatch):
    """snapshot()'s OSError backstop: AUDIT_FILE pointing at an existing
    DIRECTORY (open(dir, 'r') -> IsADirectoryError) yields ([], 0),
    never an exception."""
    monkeypatch.setattr(config, "AUDIT_FILE", str(tmp_path))
    assert audit.snapshot(0) == ([], 0)


def test_emit_changed_noop_when_before_is_none(audit_file):
    """_emit_changed's defensive branch: a None pre-update copy emits
    nothing (the caller had no `before` side to report)."""
    from hf_ui import workflows
    workflows._emit_changed("org--x", None, {"note": "y"})
    # No emission at all -> the audit file is never even created.
    assert not os.path.exists(audit_file)


def test_env_int_parses_and_falls_back(monkeypatch):
    """config._env_int (the HF_UI_AUDIT_MAX_BYTES reader): a valid int
    parses, a malformed value falls back to the default (an audit-log
    knob must never crash the app at import), an unset var returns the
    default."""
    monkeypatch.setenv("HF_UI_AUDIT_MAX_BYTES", "1234")
    assert config._env_int("HF_UI_AUDIT_MAX_BYTES", 7) == 1234
    monkeypatch.setenv("HF_UI_AUDIT_MAX_BYTES", "not-an-int")
    assert config._env_int("HF_UI_AUDIT_MAX_BYTES", 7) == 7
    monkeypatch.delenv("HF_UI_AUDIT_MAX_BYTES")
    assert config._env_int("HF_UI_AUDIT_MAX_BYTES", 7) == 7


# ------------------------------------- Tests #8: snapshot()'s generation cache

def _plant_cache(path, entries, total, *, ino=None, size=None):
    """Install a _gen_cache tuple (the shape snapshot() writes) and return it.

    The cache is module state (`audit._gen_cache`), so these pins set the
    exact key they mean to test instead of reverse-engineering it from
    write timing — the documented key is (path, inode, size)."""
    st = os.stat(path)
    planted = (path, st.st_ino if ino is None else ino,
               st.st_size if size is None else size, total, entries)
    audit._gen_cache = planted
    return planted


def test_snapshot_serves_the_cached_generation_from_memory(audit_file,
                                                           monkeypatch):
    """Decision note (Tests #8): an unchanged generation is served from the
    cache, not re-parsed — the documented contract (hf_ui/audit.py:323-324,
    verbatim):

        "The parsed generation is CACHED keyed by (path, inode, size) and
         served from memory until the file changes — any append grows the
         size, a rotation swaps the inode (finding 2b: the pre-fix code
         re-read + re-parsed the whole generation on every poll)."

    No test had ever OBSERVED the fast path: every existing snapshot pin
    made a single call, so replacing the whole cache with `return [], 0`
    (or re-reading on every poll, which is what the cache exists to
    prevent) stayed green. The planted canary is what makes the fast path
    observable: total 99 and the canary actions cannot come from the file,
    which holds two different events.
    """
    audit.record("api-call", "on-disk-1")
    audit.record("api-call", "on-disk-2")
    assert [e["action"] for e in audit.snapshot(0)[0]] == ["on-disk-1",
                                                           "on-disk-2"]
    live = os.stat(audit_file)
    canary = [{"seq": 98, "action": "cached-canary"},
              {"seq": 99, "action": "cached-canary-2"}]
    monkeypatch.setattr(audit, "_gen_cache", None)
    _plant_cache(audit_file, canary, 99, ino=live.st_ino, size=live.st_size)

    entries, total = audit.snapshot(0)

    assert [e["action"] for e in entries] == ["cached-canary",
                                              "cached-canary-2"]
    assert total == 99, "the cached high-water is served, not recounted"
    # The `after` cursor filters the CACHED objects on this path too.
    assert [e["action"] for e in audit.snapshot(98)[0]] == ["cached-canary-2"]
    assert audit.snapshot(99)[0] == []
    # ...and the file's own contents never reached the caller.
    assert any("on-disk-1" in ln for ln in _lines(audit_file)), (
        "the file still holds the event the cache hid")


def test_snapshot_reparses_an_expired_cached_generation(audit_file,
                                                        monkeypatch):
    """Decision note (Tests #8): the cache key must expire. A truncator (or
    any out-of-band rewrite) leaves the SAME inode with a DIFFERENT size —
    the key has to notice and re-read, per the same sentence
    ("served from memory until the file changes", hf_ui/audit.py:324).
    Pinned against the canary: an expired key returning the cached objects
    would be an invisible stale-audit bug in GET /api/audit, which the UI
    polls on a cursor.
    """
    audit.record("api-call", "on-disk-1")
    audit.record("api-call", "on-disk-2")
    on_disk = [e["action"] for e in audit.snapshot(0)[0]]
    assert on_disk == ["on-disk-1", "on-disk-2"]

    live = os.stat(audit_file)
    monkeypatch.setattr(audit, "_gen_cache", None)
    _plant_cache(audit_file, [{"seq": 98, "action": "planted-canary"}], 99,
                 ino=live.st_ino, size=live.st_size - 1)   # expired size

    entries, total = audit.snapshot(0)

    assert [e["action"] for e in entries] == on_disk, \
        "a stale size must not serve the cached generation"
    assert total == 2
    assert audit._gen_cache is not None
    assert audit._gen_cache[2] == live.st_size, \
        "the re-read re-seeds the cache with the file's real state"


def test_snapshot_reparses_a_same_size_generation_swap(audit_file,
                                                       monkeypatch):
    """Decision note (Tests #8): INODE is in the key for a reason — a
    rotation writes a new file and renames it into place, and a replacement
    of the SAME byte length must still be re-read (hf_ui/audit.py:324-325,
    verbatim: "any append grows the size, a rotation swaps the inode").
    A cache keyed on size alone would serve the previous generation's
    entries forever after an equal-length rotation; this is the only shape
    that separates the two keys.
    """
    os.makedirs(os.path.dirname(audit_file), exist_ok=True)
    gen_a = json.dumps({"seq": 1, "action": "gen-aaaa"},
                       separators=(",", ":")) + "\n"
    gen_b = json.dumps({"seq": 1, "action": "gen-bbbb"},
                       separators=(",", ":")) + "\n"
    assert len(gen_a) == len(gen_b), "the two generations must be equal size"
    with open(audit_file, "w", encoding="utf-8") as f:
        f.write(gen_a)
    monkeypatch.setattr(audit, "_gen_cache", None)

    assert [e["action"] for e in audit.snapshot(0)[0]] == ["gen-aaaa"]
    cached_ino, cached_size = audit._gen_cache[1], audit._gen_cache[2]

    staged = audit_file + ".staged"
    with open(staged, "w", encoding="utf-8") as f:
        f.write(gen_b)
    os.replace(staged, audit_file)          # new inode, IDENTICAL size
    swapped = os.stat(audit_file)
    assert swapped.st_ino != cached_ino, "the swap must really change inodes"
    assert swapped.st_size == cached_size, "and keep the size identical"

    entries, total = audit.snapshot(0)

    assert [e["action"] for e in entries] == ["gen-bbbb"], \
        "a same-size generation swap must re-parse, not serve the old one"
    assert total == 1
    assert audit._gen_cache[1] == swapped.st_ino


def test_snapshot_does_not_cache_a_generation_that_changed_mid_read(
        audit_file, monkeypatch):
    """Decision note (Tests #8): the staleness guard — serve this call, do
    NOT cache (hf_ui/audit.py:326-332, verbatim):

        "If the file changes DURING a read (a concurrent append grew the
         size, a rotation swapped the inode), the just-parsed result is
         served for this call (complete lines only — a torn last line
         fails the json parse and is skipped, the same read-under-append
         behavior the uncached code had) but NOT cached, so the next call
         re-reads: callers never observe a torn generation."

    The branch had never run: no test ever moved the file between
    snapshot()'s first and second stat, so deleting the guard (`if True:
    _gen_cache = ...`) — which would pin a half-read generation into memory
    and serve it to every later poll — passed. The append is injected at
    the second stat, which is the window the guard exists for; the
    injection is deterministic (a counted wrapper), not a thread.
    """
    audit.record("api-call", "before-the-race")
    monkeypatch.setattr(audit, "_gen_cache", None)

    real_stat = os.stat
    hits = [0]

    def racing_stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        if str(path) == audit_file:
            hits[0] += 1
            if hits[0] == 2:
                # The concurrent append lands between st1 and st2.
                with open(audit_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"seq": 42, "action": "racing-append"},
                                       separators=(",", ":")) + "\n")
                st = real_stat(path, *args, **kwargs)
        return st

    monkeypatch.setattr(os, "stat", racing_stat)
    entries, total = audit.snapshot(0)

    monkeypatch.setattr(os, "stat", real_stat)
    assert [e["action"] for e in entries] == ["before-the-race"], \
        "the read in flight serves what it parsed (complete lines only)"
    assert total == 1
    assert audit._gen_cache is None, \
        "a generation that changed mid-read must NOT be cached"

    entries, total = audit.snapshot(0)
    assert [e["action"] for e in entries] == ["before-the-race",
                                              "racing-append"], \
        "the next call re-reads and sees the appended event"
    assert total == 2
    assert audit._gen_cache is not None, "the settled read is cached again"
