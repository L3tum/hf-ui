"""Tests #11 (themed review): the OFFLINE Docker probe — Lint M1 hazard.

CI here has NO docker daemon (`command -v docker` is empty on this
box), so a docker-dependent probe would `pytest.skip` and pin nothing.
This probe is therefore STRUCTURAL by design — it never shells to
docker and never skips silently. That is deliberate: the shipped
failure mode is exactly what no daemon check would catch. Lint M1:
`* text=auto eol=lf` sits in a .gitattributes that is NOT TRACKED, so
a fresh clone inherits NO eol rule; under core.autocrlf=true a
checked-out entrypoint.sh carries CRLF, the shebang becomes
`#!/bin/sh\r`, and the container dies before Python starts — while
every docker-based check on the commit-less clone would agree nothing
is wrong.

Pinned (all offline):
  1. entrypoint.sh is mode 100755 IN THE INDEX — the exec bit a clone
     gets, which `docker build`'s COPY carries into the image;
  2. the INDEX BLOB (byte-identical to what clones receive) contains
     ZERO CR bytes — CRLF-safety at the source, any client config;
  3. the working copy: first line is exactly the POSIX shebang, no CR
     anywhere, and `sh -n` parses it (visible skip ONLY if the host
     has no sh at all — documented, never silent);
  4. every ${VAR} the entrypoint code reads is guarded (`${VAR:-...}`
     / explicit assignment) inside the script or ENV-set in the
     Dockerfile — no silent empty-expansion footguns;
  5. Dockerfile instruction order & shape: digest-pinned FROM, USER
     before EXPOSE before ENTRYPOINT (server never runs as root),
     exec-form ENTRYPOINT with no stray top-level CMD, HEALTHCHECK
     present, chmod 755 on the COPYed entrypoint path;
  6. the (untracked — see the report!) .gitattributes, if present,
     actually carries the text=auto/eol=lf rules this probe relies on.
"""
import json
import os
import re
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
ENTRYPOINT = os.path.join(REPO, "entrypoint.sh")
DOCKERFILE = os.path.join(REPO, "Dockerfile")


def _git(*args):
    """Read-only git plumbing (ls-files / cat-file) — this suite NEVER
    mutates git state, so only these verbs are reachable."""
    assert args[0] in ("ls-files", "cat-file", "check-attr"), args[0]
    r = subprocess.run(["git", *args], cwd=REPO,
                       capture_output=True, check=True)
    return r.stdout


def _git_text(*args):
    return _git(*args).decode()


# ------------------------------------------------- 1: exec bit in the index
def test_entrypoint_is_executable_in_the_index():
    """git ls-files -s prints `<mode> <sha> <stage>\t<path>`. 100755 is
    what a fresh clone materialises AND what COPY carries into
    /usr/local/bin/hf-ui-server; 100644 here means every clone (and
    every image build) inherits a non-executable entrypoint."""
    out = _git_text("ls-files", "-s", "entrypoint.sh").strip()
    assert out, "entrypoint.sh must be TRACKED for the probe to mean anything"
    mode = out.split()[0]
    assert mode == "100755", (
        f"entrypoint.sh index mode is {mode}, not 100755: the exec bit "
        "is lost in every clone (and in the image COPY unless chmod "
        "rescues it) — chmod +x and git add entrypoint.sh")


# ------------------------------------------------- 2: zero CR in the CLONED blob
def test_entrypoint_blob_in_index_has_no_cr():
    """THE Lint M1 pin. The blob is byte-identical to what every clone
    receives BEFORE any client-side autocrlf smudge — with
    .gitattributes untracked there is NO eol rule travelling with the
    repo, so an `core.autocrlf=true` clone CRLFs this file at checkout
    and the shebang breaks. A CR inside the COMMITTED blob means even
    plain clones (and the docker COPY) ship the broken shebang."""
    blob = _git("cat-file", "blob", ":entrypoint.sh")
    assert b"\r" not in blob, (
        "Tests #11/Lint M1: entrypoint.sh carries CR bytes IN THE INDEX "
        "— the shebang becomes '#!/bin/sh\\r' for every consumer "
        "(container, docker COPY, sh). Re-save the file with LF endings "
        "and re-commit; consider finally tracking .gitattributes "
        "(* text=auto eol=lf) so the rule travels with the repo.")


# ------------------------------------------------- 3: working copy + sh -n
def test_entrypoint_working_copy_is_posix_and_cr_free():
    with open(ENTRYPOINT, "rb") as fh:
        raw = fh.read()
    assert b"\r" not in raw, "entrypoint.sh has CR bytes in the working copy"
    first = raw.split(b"\n", 1)[0]
    assert first == b"#!/bin/sh", (
        f"entrypoint shebang must be exactly '#!/bin/sh', got {first!r}")


def test_entrypoint_parses_as_posix_sh():
    """`sh -n` = full syntax check, zero execution, zero daemon. This
    is the closest offline equivalent to 'the container would start'."""
    sh = shutil.which("sh")
    if sh is None:  # visible, reason-carrying skip (documented above)
        pytest.skip("this host provides no /bin/sh to syntax-check "
                    "the entrypoint against — probe is structural "
                    "otherwise, this check is the only sh-dependent one")
    r = subprocess.run([sh, "-n", ENTRYPOINT], capture_output=True)
    assert r.returncode == 0, (
        "entrypoint.sh is not valid POSIX sh: "
        + r.stderr.decode(errors="replace"))


# ------------------------------------------------- 4: ENV the entrypoint reads
def _entrypoint_code():
    """Script body without comment lines — prose naming MODEL_ROOT &
    friends is documentation, not an expansion the script performs."""
    with open(ENTRYPOINT, encoding="utf-8") as fh:
        return "\n".join(line for line in fh.read().splitlines()
                         if not line.lstrip().startswith("#"))


def test_every_env_the_entrypoint_reads_has_a_source():
    """An unguarded ${VAR} in an entrypoint expands to the empty string
    in the container unless SOMEBODY set it — every read must carry a
    `:-` fallback / explicit assignment inside the script, or be
    ENV/ARG-set in the Dockerfile. This is the offline half of
    'every ENV the entrypoint reads is actually set somewhere'."""
    code = _entrypoint_code()
    with open(DOCKERFILE, encoding="utf-8") as fh:
        dockerfile = fh.read()
    docker_set = set()
    for m in re.finditer(r"^(?:ENV|ARG)\s+(\w+)", dockerfile, re.M):
        docker_set.add(m.group(1))
    read = set(re.findall(r"\$\{?([A-Z][A-Z0-9_]*)", code))
    unexplained = []
    for var in sorted(read):
        guarded = (f"{{{var}:-" in code                      # fallback
                   or re.search(rf"^{var}=", code, re.M)      # assignment
                   or var in docker_set)
        if not guarded:
            unexplained.append(var)
    assert not unexplained, (
        f"entrypoint reads {unexplained} with no :- fallback, no "
        "in-script assignment, and no ENV/ARG in the Dockerfile")


# ------------------------------------------------- 5: Dockerfile shape/order
def _dockerfile_instructions():
    """Top-level instruction lines only, with backslash continuations
    joined into their instruction (the HEALTHCHECK's embedded CMD line
    is part of the HEALTHCHECK, NOT a top-level CMD)."""
    out = []
    with open(DOCKERFILE, encoding="utf-8") as fh:
        for line in fh.read().splitlines():
            m = re.match(r"^([A-Z]+)\s+(.*)$", line)
            if m:
                out.append([m.group(1), m.group(2)])
            elif out and out[-1][1].endswith("\\"):
                out[-1][1] = out[-1][1][:-1] + " " + line.strip()
    return [(op, arg) for op, arg in out]


def test_from_is_digest_pinned():
    ins = _dockerfile_instructions()
    froms = [arg for op, arg in ins if op == "FROM"]
    assert froms, "Dockerfile must have a FROM"
    for arg in froms:
        assert "@sha256:" in arg, (
            f"FROM {arg!r} is tag-pinned only — the Dockerfile header "
            "documents the registry digest lookup; pin it, or a "
            "re-tagged upstream silently changes this image")


def test_instruction_order_privileges_and_exposure():
    ops = [op for op, _ in _dockerfile_instructions()]
    assert "USER" in ops and "ENTRYPOINT" in ops
    assert ops.index("USER") < ops.index("ENTRYPOINT"), \
        "USER must come BEFORE ENTRYPOINT — the server never runs root"
    assert ops.index("USER") > min(ops.index(op) for op in
                                   ("COPY", "RUN") if op in ops), \
        "the chown/chmod RUNs must run as root BEFORE dropping USER"
    assert ops.index("EXPOSE") > ops.index("USER"), \
        "documented order: USER then EXPOSE then HEALTHCHECK/ENTRYPOINT"


def test_entrypoint_is_exec_form_and_cmd_free():
    ins = _dockerfile_instructions()
    ep = [arg for op, arg in ins if op == "ENTRYPOINT"]
    assert len(ep) == 1, "exactly one ENTRYPOINT"
    assert ep[0].lstrip().startswith("["), \
        "ENTRYPOINT must be JSON/exec form (shell form breaks signal " \
        "forwarding to uvicorn)"
    assert "CMD" not in [op for op, _ in ins], \
        "no top-level CMD: the entrypoint exec's uvicorn directly " \
        "(HEALTHCHECK's own CMD is a HEALTHCHECK line, not a CMD)"


def test_entrypoint_destination_is_copied_and_made_executable():
    ins = _dockerfile_instructions()
    ep_path = json.loads([a for o, a in ins if o == "ENTRYPOINT"][0])[0]
    copies = [a.split() for o, a in ins if o == "COPY"]
    assert any(len(p) >= 2 and p[-1] == ep_path for p in copies), \
        f"ENTRYPOINT {ep_path!r} must be COPYed (from entrypoint.sh)"
    with open(DOCKERFILE, encoding="utf-8") as fh:
        raw = fh.read()
    assert re.search(rf"chmod\s+755\s+{re.escape(ep_path)}", raw), \
        "the image chmods the entrypoint to 755 — belt for the index " \
        "mode's suspenders (see test_entrypoint_is_executable_in_the_index)"


def test_healthcheck_present_and_credentialess():
    """HEALTHCHECK must exist and hit /api/health (the deliberately
    auth-exempt route) — a credentialed probe would report a healthy
    but locked app as DOWN."""
    ins = _dockerfile_instructions()
    hc = [a for o, a in ins if o == "HEALTHCHECK"]
    assert hc, "no HEALTHCHECK: an unresponsive uvicorn stays 'healthy'"
    assert "/api/health" in hc[0], \
        "HEALTHCHECK must probe the auth-exempt /api/health"


# ------------------------------------------------- 6: the rule that must travel
def test_gitattributes_carries_the_eol_rule_it_claims():
    """.gitattributes holds `* text=auto eol=lf` — the rule that would
    make CRs impossible repo-wide. It is currently UNTRACKED (see the
    round report): the rule protects this working tree but NOT fresh
    clones, which is why the blob-level CR pin above exists. If the
    file is ever deleted, or edited to drop the eol rule while the
    docker probe still relies on it, this pin fails and forces the
    conversation instead of silently loosening the hazard."""
    path = os.path.join(REPO, ".gitattributes")
    if not os.path.exists(path):
        pytest.skip(".gitattributes absent from the working tree — the "
                    "blob-level CR pin (test #2) remains the guard; "
                    "tracked status is reported, not silently accepted")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    assert re.search(r"text=auto", text), \
        ".gitattributes no longer normalizes text for all files"
    assert re.search(r"eol=lf", text), \
        ".gitattributes lost eol=lf — the exact CRLF-shebang hazard " \
        "this probe exists to pin"
