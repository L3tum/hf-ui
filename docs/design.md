# Design notes

Long-form rationale and internals moved out of README.md so the README
stays an operator quick start. Review-tracker IDs live in
`docs/reviews.md`; security design in `docs/SECURITY.md`; SSE research
in `docs/research-sse.md`.

## Module layout: auth gate vs OIDC flow

The app-wide auth gate — the middleware that guards every
non-exempt request in every auth mode (open / Basic / OIDC /
OIDC+Basic escape hatch) — lives in `hf_ui/auth.py`; the OIDC flow (issuer
metadata/JWKS discovery, token verification, the state store, the
`/api/auth` router) lives in `hf_ui/oidc.py`. The gate imports from
the flow, never the reverse (acyclic).

## Update-check / make-hot internals

- **HF update check**: `GET https://huggingface.co/api/models/{id}`
  (`HfApi.repo_info(repo_id).sha`) → remote head commit vs the commit
  recorded at download time (`remote_sha`; recorded from local `refs/main` in
  cache mode and from the API in `local_dir` mode, where `refs/main` does not
  exist). Different → "new version" badge; *Update* re-runs
  `snapshot_download` (only changed files are fetched).
- **HF make-hot**:
  - **Cache-mode records** — the repo's files are physically **copied** to the hot HF cache
    (`$HF_HOME_HOT/hub/models--org--repo`, `copytree(..., symlinks=True)` with shared-blob
    symlinks whose target escapes the repo dir fixed by copying the file from the cold hub
    root), then verified by re-running `snapshot_download` against the record's tracked
    revision (branch/tag) when the record has one — a revision-less record runs the
    pre-revision call shape (the library's default-branch behavior). Nothing is moved —
    the cold cache stays intact.
  - **`local_dir` records** — the destination dir's model files are **copied** to a plain
    model dir at `$HOT_MODEL_ROOT/<destination's path under $MODEL_ROOT>` (NOT the HF cache
    layout — nothing lands under the hot cache's `snapshots/`), and the cold repo cache's
    `refs/` + `trees/` subtrees are **mirrored** into the hot HF home — in the pinned
    huggingface_hub 1.31.0 the `refs/` mirror is what offline branch-name resolution reads
    (`refs/<branch>` from the hot repo dir), while the repo-dir `trees/` mirror is
    defense-in-depth: local_dir mode reads its tree listing from the HOT COPY'S OWN
    `.cache/huggingface/trees/` (carried by the model-dir copy above), never from the repo
    dir. The derived artifact destination is validated before every merge/removal
    (make-hot refuses — loudly, at the job/route layer — when it would destroy reserved
    hf-ui infrastructure or overwrite another record's claimed `local_dir`; unhot answers
    409). In a custom layout where a record's DERIVED hot artifact would
    destroy reserved infrastructure but the `local_dir` itself is not reserved (nor
    an ancestor of a reserved path), make-hot/unhot/delete for that record are
    refused at job time until the user clears `local_dir` (set-local-dir with
    `null`). The per-file download metadata
    (`.cache/huggingface/download/*.metadata`) is stripped from the copy, so hf's zero-work
    fast path (which requires intact per-file download metadata) is impossible and the
    check always does real work.
  - **Verification** — runs `snapshot_download` **in local_dir mode against the hot copy**,
    pinned to the record's commit sha (a sha-less record verifies at the tracked branch /
    default branch): the mode whose per-file check has teeth — HEAD per file, LFS files
    content-hashed locally and compared against the remote etag, missing files downloaded;
    offline it is an explicit presence check instead of the cache-mode pass's silent no-op.
    A record whose `local_dir` is already under `$HOT_MODEL_ROOT` serves from its own dir —
    make-hot makes **no copy** (no duplicate anywhere) and the verification runs in place.
    The user's original `local_dir` always survives make-hot (**copy, never move**); unhot
    removes only the hot-side artifacts (the hot model dir + the mirrored hot cache repo
    dir).
  - **Failure policy (standing design decision)** — the two verify passes treat failure
    differently by design: the cache-mode pass settles **done** when the network fails
    mid-check, with the failure said out loud in the record message (the local copy is
    trusted — the cache-mode check is a pointer-existence short-circuit that would pass
    corrupt files anyway); the local_dir-mode pass settles `status=error` / `hot=False`
    on **any** failure (including transient Hub 401/5xx), because there the check IS the
    verification. Consequence: a local_dir make-hot is network-sensitive in a way a
    cache-mode make-hot is not. A sha-less record verified by branch name **offline** can
    only resolve its commit when the mirrored `refs/<branch>` (or `refs/main` for a
    revision-less record) carries the commit sha AND that commit's tree listing is
    cached in the hot copy's own `.cache/huggingface/trees/` — otherwise the library's
    presence check never runs at all, and the record says so in its message instead of
    claiming a completed check (the "the check ran" claim is made only when the app can
    verify the library's actual resolution inputs: the raw ref file content and the
    listing filename the library would use).
  - **Costs** — local_dir make-hot content-hashes (full read) every LFS file of the hot
    copy, and updating an already-hot record re-runs make-hot, so each update pays the
    full re-copy + full re-hash (not incremental); a sha-less record additionally pays
    one HEAD request **per file** per verification pass; `unhot` of a local_dir record is
    synchronous on the request path — a `rmtree` of a real model file tree (see
    docs/SECURITY.md, "Synchronous `unhot` rmtree"); the seed step mirrors only the
    cold repo cache's `refs/` + `trees/`, never its blob store. A hot local_dir
    model's /update or /redownload re-syncs the hot copy UNCONDITIONALLY — a full
    artifact re-copy plus full sha256 content hashing even when the remote head has
    not moved (hours-scale for TB-scale models). A skip-when-remote_sha-unchanged
    fast path was considered and deferred: it needs a persisted 'sha at last
    make-hot' field (a schema change).
- **Updating a HOT model**: the update re-downloads into the cold root,
  then re-syncs the hot copy (make-hot runs again) so the hot copy serves
  the new version instead of silently keeping the old one. If the hot
  re-sync fails, the record settles to `status=error` with `hot=True` —
  the old-version hot copy is kept intact (it is still the last working
  copy) — and you recover by re-running update (or delete +
  re-make-hot).
- **Make-hot refuses `status="error"` records with 409:**
  this prevents serving a partial Civitai download, but also refuses the
  "download finished, make-hot failed" case where re-making-hot would be
  safe, and the UI shows no Update button when `update_available` is
  false. Recovery: run *Update* first (it re-runs the download; for HF
  models that is a cheap cache-hit re-run that resets the record to
  `status="done"`, after which make-hot works) — or delete + re-add the
  model.
- **Civitai update check**: `GET {base}/api/v1/models/{modelId}` → pick the
  LATEST version (newest `createdAt`) and compare its version id with the
  recorded one — a new release fires the badge; when the version id is
  unchanged, each file's SHA256/size (matched by raw API file name) and
  the version `updatedAt` are still diffed against the recorded values.
  Records imported without version metadata settle on their first
  successful update check (the latest version becomes their baseline).
- civitai.com and civitai.red expose the identical API v1 with the same
  model IDs; only the `downloadUrl` host differs, so a model downloaded from
  one domain is tracked under the other equally well.

## State-file heal policy (load / save edges)

Hand-edits are expected, so both edges of the file are governed by ONE
declarative table — `hf_ui/schema.py` (`FIELDS`, 27 persisted keys): the
**load** edge repairs, the **save** edge refuses. On **load**: a file that
is not valid JSON (or whose envelope is not `{"version": …, "models": {…}}`)
is moved aside to `state.json.corrupt-<timestamp>.bak` and the app starts
with an empty library — the damaged file is kept under the backup name for
you to fix by hand. Inside a readable file, a `models` entry that is not an
object is dropped, that ONE entry only — sibling records are untouched. A
key the schema does not name is **kept verbatim** (hand-edits and a newer
build's fields are your data, and the app never reads a key it does not
name): it is reported once per load by a warning naming it, survives every
future write, and alone never rewrites the file. A known field with a
wrong-typed value is **repaired** to its declared default and the healed
file is persisted: a non-bool `hot` — even `1`, never coerced — becomes
`false`; a wrong-typed or NUL-containing path string (`local_dir`,
`civitai_dir`, `revision`) is cleared to unset (treated as "no destination
dir"); a non-int `size_bytes` becomes "not yet measured" (a live re-walk,
never a fake 0); in `include` / `files` only the unusable ELEMENTS are
dropped, the good ones are kept. `id` is forced to equal its key under
`models` (the key is canonical); a missing or unknown `status` becomes
`"error"` with the explanation in `error` — never `"pending"`, which would
freeze the record behind the busy guards forever; a null `added_at` heals to
`""` rather than an invented timestamp (which would silently re-sort your
list). Absent optional keys stay absent and a clean minimal record is never
rewritten, so a hand-written file keeps its shape. A `version` this build
does not know still loads AS-IS, with one warning line. On the **save**
side the rules are stricter, and they police the app rather than you: an
unknown key raises before anything mutates (a typo'd field name can never
be persisted), and a wrong-typed VALUE arriving from a remote payload is
logged at ERROR and dropped — that one key only, the rest of the write
applies — so the file never stores a value the app cannot vouch for.

## Smaller notes

- **Normalize-GGUF matching rules** (parity with the download script
  this tool replaced): matches case-insensitively, first match in
  sorted order, relative symlink targets, symlinks never selected as
  targets; a destination that exists as a real file is skipped, never
  clobbered; re-runs are idempotent. Embedding GGUFs are a FALLBACK
  for `model.gguf` (only when no main-quant pattern matched) — not an
  overwrite.
- **Loose destination dirs**: their repo id is not recoverable from
  the files, so import shows an `org/repo` prompt and records them as
  HF `local_dir` models; a best-effort remote sha capture gives the
  record its update baseline — without it, the first successful
  update check adopts one.
- **Revisions are per-repo, not per-revision**: the HF cache dir is
  keyed by repo, not revision, so two revisions of one repo would
  share a cache dir — that is why re-adding a repo at another
  revision 409s.
