#!/usr/bin/env bash
# End-to-end smoke test for hf-ui.
#
# Uses TEMP roots (MODEL_ROOT=/tmp/hf-ui-test/models,
# HOT_MODEL_ROOT=/tmp/hf-ui-test/hot_models) + live network to
# huggingface.co and civitai.red. Idempotent: cleans the test root at start
# and kills any server it started on the way out.
#
# Run:  bash scripts/smoke_test.sh
#
# Acceptance steps covered:
#   1. health + UI page
#   2. download a small real HF repo (usedStorage verified < ~50MB first)
#   3. make hot + verify hot repo dir fully self-contained (symlinks resolve)
#   4. update check -> update_available=false
#   5. civitai.red: tiny LORA download + make hot
#   6. delete both -> dirs + records gone
#   7. torrent source -> 400 unknown source
#   8. fresh server start -> GET /api/models works

set -u

TEST_ROOT=/tmp/hf-ui-test
MODEL_ROOT="$TEST_ROOT/models"
HOT_MODEL_ROOT="$TEST_ROOT/hot_models"
PORT="${SMOKE_PORT:-8123}"
BASE_URL="http://127.0.0.1:$PORT"
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# Exported so the server process pins this cold-cache root: HF_HOME_COLD
# wins over any inherited HF_HOME env var, which would otherwise steer
# the test's downloads away from $TEST_ROOT.
export HF_HOME_COLD="$MODEL_ROOT/huggingface/.cache"

PASS=0; FAIL=0; SKIP=0
pass() { echo "PASS: $1"; PASS=$((PASS+1)); }
fail() { echo "FAIL: $1"; FAIL=$((FAIL+1)); }
# Test m4 (round-13 review): SKIP is for KNOWN environmental conditions
# (civitai.red's anonymous search is region/WAF-blocked in some
# networks) — an environmental block must not masquerade as a
# regression, and a skip must not fail the run. Only the civitai
# search-block case below is skip-eligible; download/delete failures
# are still hard failures (they can be real regressions).
skip() { echo "SKIP: $1"; SKIP=$((SKIP+1)); }

# jget <python-expr on d>  : parse JSON on stdin
jget() { python3 -c "import json,sys; d=json.load(sys.stdin); $1" 2>/dev/null; }

echo "=== cleaning $TEST_ROOT ==="
rm -rf "$TEST_ROOT"
mkdir -p "$MODEL_ROOT" "$HOT_MODEL_ROOT"

export MODEL_ROOT HOT_MODEL_ROOT
export STATE_FILE="$MODEL_ROOT/.hf-ui/state.json"
export HF_TOKEN="" CIVITAI_API_KEY=""

# ---------------- pre-checks ----------------
echo "=== pre-checks ==="
if (cd "$APP_DIR" && python3 -c "import hf_ui.server" >/dev/null 2>&1); then
  pass "import hf_ui.server"
else
  fail "import hf_ui.server"
fi

start_server() {
  (cd "$APP_DIR" && exec python3 -m uvicorn hf_ui.server:app --host 127.0.0.1 --port "$PORT") \
    > "$TEST_ROOT/server.log" 2>&1 &
  SERVER_PID=$!
  local i
  for i in $(seq 1 30); do
    curl -sf "$BASE_URL/api/health" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "server did not come up; log tail:"; tail -20 "$TEST_ROOT/server.log"
  exit 1
}

stop_server() {
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  SERVER_PID=""
}
trap 'stop_server' EXIT

wait_status() { # $1=model id, $2=expected status, $3=timeout seconds
  local id="$1" want="$2" t="${3:-900}" st=""
  local end=$(( $(date +%s) + t ))
  while [ "$(date +%s)" -lt "$end" ]; do
    st=$(curl -s "$BASE_URL/api/models/$id" | jget "print(d.get('status',''))" || echo "")
    [ "$st" = "$want" ] && return 0
    [ "$st" = "error" ] && return 1
    sleep 5
  done
  return 1
}

wait_gone() { # $1=model id (expect 404)
  local id="$1" end=$(( $(date +%s) + 300 )) code=""
  while [ "$(date +%s)" -lt "$end" ]; do
    code=$(curl -s -o /dev/null -w "%{http_code}" "$BASE_URL/api/models/$id")
    [ "$code" = "404" ] && return 0
    sleep 3
  done
  return 1
}

# ---------------- step 1: health + page ----------------
echo "=== starting server on :$PORT ==="
start_server
pass "server is up (health probe)"

resp=$(curl -s "$BASE_URL/api/health")
echo "$resp" | grep -q '"ok"' && pass "1. GET /api/health -> ok" || fail "1. GET /api/health -> ok"

page=$(curl -s "$BASE_URL/")
echo "$page" | grep -qi '<table' && pass "1. GET / -> HTML with model table" || fail "1. GET / -> HTML with model table"

# ---------------- step 2: small HF repo ----------------
HF_REPO=""
for cand in "hf-internal-testing/tiny-random-BertModel" "hf-internal-testing/tiny-random-gpt2"; do
  used=$(curl -s "https://huggingface.co/api/models/$cand" | jget "print(d.get('usedStorage') or 0)")
  used=${used:-0}
  echo "candidate $cand usedStorage=$used bytes"
  if [ "$used" -gt 0 ] && [ "$used" -lt 52428800 ]; then HF_REPO="$cand"; break; fi
done
if [ -z "$HF_REPO" ]; then
  fail "2. found a small HF repo (<50MB)"
  echo "ABORT: no small HF repo found"; exit 1
fi
pass "2. found small HF repo: $HF_REPO ($(curl -s "https://huggingface.co/api/models/$HF_REPO" | jget "print(d.get('usedStorage'))") bytes)"

HF_ID=$(curl -s -X POST "$BASE_URL/api/models" -H 'Content-Type: application/json' \
  -d "{\"source\":\"huggingface\",\"name\":\"$HF_REPO\"}" | jget "print(d.get('id',''))")
echo "HF record id: $HF_ID"
[ -n "$HF_ID" ] && [ "$HF_ID" != "None" ] || { fail "2. POST /api/models (HF)"; exit 1; }

if wait_status "$HF_ID" "done" 900; then
  pass "2. HF download reached status=done"
else
  st=$(curl -s "$BASE_URL/api/models/$HF_ID" | jget "print(d.get('status'), d.get('error'))")
  fail "2. HF download reached status=done (last: $st)"
fi

# R6-B5: the add route lowercases repo_id, so the on-disk cache dir
# (models--<repo-id>) is lowercase even when the remote repo id is not.
HF_REPO_LC="${HF_REPO,,}"
CACHE_DIR="$HF_HOME_COLD/hub/models--${HF_REPO_LC//\//--}"
[ -d "$CACHE_DIR/refs" ] && [ -d "$CACHE_DIR/blobs" ] && [ -d "$CACHE_DIR/snapshots" ] \
  && pass "2. cache dir exists with refs/blobs/snapshots: $CACHE_DIR" \
  || fail "2. cache dir exists with refs/blobs/snapshots: $CACHE_DIR"

rec=$(curl -s "$BASE_URL/api/models/$HF_ID")
sz=$(echo "$rec" | jget "print(d.get('size_bytes',0))")
echo "$rec" | jget "exit(0 if (d.get('size_bytes',0) and d.get('downloaded_at') and d.get('publish_date') and d.get('remote_sha')) else 1)" \
  && pass "2. record has size_bytes>0 ($sz), downloaded_at, publish_date, remote_sha" \
  || fail "2. record has size_bytes>0, downloaded_at, publish_date, remote_sha"

# ---------------- step 3: make hot ----------------
curl -s -X POST "$BASE_URL/api/models/$HF_ID/hot" >/dev/null
if wait_status "$HF_ID" "done" 1200; then
  pass "3. make-hot reached status=done"
else
  st=$(curl -s "$BASE_URL/api/models/$HF_ID" | jget "print(d.get('status'), d.get('error'))")
  fail "3. make-hot reached status=done (last: $st)"
fi

HOT_REPO_DIR="$HOT_MODEL_ROOT/huggingface/.cache/hub/models--${HF_REPO_LC//\//--}"
[ -d "$HOT_REPO_DIR" ] && pass "3. hot repo dir exists: $HOT_REPO_DIR" || fail "3. hot repo dir exists"

curl -s "$BASE_URL/api/models/$HF_ID" | jget "exit(0 if d.get('hot') else 1)" \
  && pass "3. record hot=true" || fail "3. record hot=true"

python3 - "$HOT_REPO_DIR" <<'EOF' && pass "3. every symlink in hot repo dir resolves to an existing file" || fail "3. every symlink in hot repo dir resolves"
import os, sys
d = sys.argv[1]
bad = 0
n = 0
for root, dirs, files in os.walk(d):
    for f in list(files) + list(dirs):
        p = os.path.join(root, f)
        if os.path.islink(p):
            n += 1
            if not os.path.exists(p):
                bad += 1
                print("  broken:", p)
print(f"  ({n} symlinks checked, {bad} broken)")
sys.exit(1 if bad else 0)
EOF

grep -q "verifying hot cache" "$TEST_ROOT/server.log" \
  && pass "3. hot-cache verify step ran (log evidence)" \
  || fail "3. hot-cache verify step ran (log evidence)"

# ---------------- step 4: update check ----------------
curl -s -X POST "$BASE_URL/api/models/$HF_ID/check-updates" >/dev/null
sleep 2
upd=$(curl -s "$BASE_URL/api/models/$HF_ID" | jget "print(d.get('update_available'))")
[ "$upd" = "False" ] && pass "4. check-updates -> update_available=false" \
  || fail "4. check-updates -> update_available=false (got: $upd)"

# ---------------- step 5: civitai.red tiny LORA ----------------
# NOTE: use curl here, not python urllib — Civitai's WAF returns 403 for
# urllib's default User-Agent.
CIV_ID=$(curl -s "https://civitai.red/api/v1/models?query=lora&limit=20" | python3 -c "
import json, sys
d = json.load(sys.stdin)
for m in d.get('items', []):
    for v in m.get('modelVersions', []):
        for f in v.get('files', []):
            if (f.get('primary') or f.get('type') == 'Model') and f.get('sizeKB') and f['sizeKB'] < 20000:
                print(m['id'])
                sys.exit(0)
" 2>/dev/null || echo "")
if [ -n "$CIV_ID" ]; then
  pass "5. picked tiny civitai.red LORA model id=$CIV_ID"
else
  # Anonymous download may be blocked by network/region: document that
  # the API/search path works up to the download step and skip the
  # civitai download asserts (Test m4, round-13 review: this is a
  # known environmental condition — SKIP, not FAIL).
  skip "5. civitai.red LORA step (anonymous search returned no tiny model — network/region block, not a regression)"
  CIV_ID=""
fi

CIV_RECORD_ID=""
if [ -n "$CIV_ID" ]; then
  CIV_RECORD_ID=$(curl -s -X POST "$BASE_URL/api/models" -H 'Content-Type: application/json' \
    -d "{\"source\":\"civitai.red\",\"name\":\"$CIV_ID\"}" | jget "print(d.get('id',''))")
  echo "Civitai record id: $CIV_RECORD_ID"
  if [ -n "$CIV_RECORD_ID" ] && [ "$CIV_RECORD_ID" != "None" ]; then
    if wait_status "$CIV_RECORD_ID" "done" 1200; then
      pass "5. Civitai download reached status=done"
    else
      st=$(curl -s "$BASE_URL/api/models/$CIV_RECORD_ID" | jget "print(d.get('status'), d.get('error'))")
      fail "5. Civitai download reached status=done (last: $st) -- if this is a network/region block on anonymous downloads, document in README"
    fi
    CIV_FILE_COUNT=$(find "$MODEL_ROOT/civitai" -type f -name "*.safetensors" -o -type f -name "*.ckpt" -o -type f -name "*.pt" 2>/dev/null | wc -l | tr -d ' ')
    [ "$CIV_FILE_COUNT" -ge 1 ] && [ -s "$(find "$MODEL_ROOT/civitai" -type f | head -1)" ] \
      && pass "5. file exists under $MODEL_ROOT/civitai with size>0" \
      || fail "5. file exists under $MODEL_ROOT/civitai with size>0"
    curl -s -X POST "$BASE_URL/api/models/$CIV_RECORD_ID/hot" >/dev/null
    if wait_status "$CIV_RECORD_ID" "done" 600; then
      pass "5. Civitai make-hot reached status=done"
    else
      st=$(curl -s "$BASE_URL/api/models/$CIV_RECORD_ID" | jget "print(d.get('status'), d.get('error'))")
      fail "5. Civitai make-hot reached status=done (last: $st)"
    fi
    [ -d "$HOT_MODEL_ROOT/civitai" ] && [ -n "$(find "$HOT_MODEL_ROOT/civitai" -type f 2>/dev/null)" ] \
      && pass "5. hot copy exists under $HOT_MODEL_ROOT/civitai" \
      || fail "5. hot copy exists under $HOT_MODEL_ROOT/civitai"
  else
    fail "5. POST /api/models (civitai.red) returned id"
  fi
fi

# ---------------- step 6: delete both ----------------
for id in "$HF_ID" "$CIV_RECORD_ID"; do
  [ -z "$id" ] && continue
  curl -s -X DELETE "$BASE_URL/api/models/$id" >/dev/null
  if wait_gone "$id"; then
    pass "6. $id deleted (record gone)"
  else
    fail "6. $id deleted (record gone)"
  fi
done

[ ! -d "$HF_HOME_COLD/hub/models--${HF_REPO_LC//\//--}" ] && pass "6. HF cold cache dir gone" || fail "6. HF cold cache dir gone"
[ ! -d "$HOT_MODEL_ROOT/huggingface/.cache/hub/models--${HF_REPO_LC//\//--}" ] && pass "6. HF hot cache dir gone" || fail "6. HF hot cache dir gone"
[ ! -d "$MODEL_ROOT/civitai" ] || [ -z "$(find "$MODEL_ROOT/civitai" -type f 2>/dev/null)" ] \
  && pass "6. civitai cold files gone" || fail "6. civitai cold files gone"
[ ! -d "$HOT_MODEL_ROOT/civitai" ] || [ -z "$(find "$HOT_MODEL_ROOT/civitai" -type f 2>/dev/null)" ] \
  && pass "6. civitai hot files gone" || fail "6. civitai hot files gone"
nrec=$(curl -s "$BASE_URL/api/models" | jget "print(len(d.get('models',[])))")
[ "$nrec" = "0" ] && pass "6. state.json has 0 records" || fail "6. state.json has 0 records (got $nrec)"

# ---------------- step 7: torrent -> 400 unknown source ----------------
# R12-Smoke1 (round-12 review, Priority #1): step 7 grepped for "planned" —
# the pre-R11-PonytailD4 special-case body. That case is gone; the server
# now answers the GENERIC unknown-source 400 (pinned at
# tests/api/test_api_paths.py::test_add_model_torrent_is_generic_unknown_source_400),
# so the old grep always FAILed on a healthy app and could mask a real one.
tcode=$(curl -s -o "$TEST_ROOT/torrent_resp.json" -w "%{http_code}" -X POST "$BASE_URL/api/models" \
  -H 'Content-Type: application/json' -d '{"source":"torrent","name":"anything.torrent"}')
grep -q "unknown source: torrent" "$TEST_ROOT/torrent_resp.json" && [ "$tcode" = "400" ] \
  && pass "7. torrent source -> 400 'unknown source'" \
  || fail "7. torrent source -> 400 'unknown source' (got $tcode: $(cat "$TEST_ROOT/torrent_resp.json"))"

# ---------------- step 8: fresh server start ----------------
stop_server
sleep 2
echo "=== restarting server fresh ==="
start_server
mcode=$(curl -s -o "$TEST_ROOT/models_resp.json" -w "%{http_code}" "$BASE_URL/api/models")
[ "$mcode" = "200" ] && python3 -c "import json; json.load(open('$TEST_ROOT/models_resp.json'))" 2>/dev/null \
  && pass "8. fresh server: GET /api/models -> 200 valid JSON" \
  || fail "8. fresh server: GET /api/models -> 200 valid JSON (got $mcode)"

echo
echo "=== SUMMARY: $PASS passed, $FAIL failed, $SKIP skipped ==="
[ "$FAIL" -eq 0 ] || { echo "(leaving $TEST_ROOT for debugging)"; exit 1; }
rm -rf "$TEST_ROOT"   # N7: no /tmp leak on success
echo "ALL PASS"
