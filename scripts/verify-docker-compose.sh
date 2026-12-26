#!/usr/bin/env bash
set -euo pipefail

# Verify infra/docker-compose.yml end-to-end locally:
# - Postgres migrations / API readiness
# - worker scan processing
# - web -> API routing through Caddy
#
# Usage:
#   ./scripts/verify-docker-compose.sh
#   PORT=8080 ./scripts/verify-docker-compose.sh
#   KEEP=1 ./scripts/verify-docker-compose.sh      # leave stack running
#   CLEAN=1 ./scripts/verify-docker-compose.sh     # docker compose down -v --rmi local after run
#   NO_BUILD=1 ./scripts/verify-docker-compose.sh  # skip image build
#
# Notes:
# - Uses a dedicated compose project name (pbs-verify by default) to avoid
#   clobbering your normal local stack.
# - Sets PBS_OCR_BACKEND=none by default for a fast, deterministic e2e run.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

COMPOSE_FILE="${COMPOSE_FILE:-infra/docker-compose.yml}"
ENV_FILE="${ENV_FILE:-infra/.env}"
PROJECT_NAME="${COMPOSE_PROJECT_NAME:-pbs-verify}"
PORT="${PORT:-8080}"
PBS_OCR_BACKEND="${PBS_OCR_BACKEND:-none}"
PBS_AUTH_PASSWORD="${PBS_AUTH_PASSWORD:-}"
KEEP="${KEEP:-0}"
CLEAN="${CLEAN:-1}"
NO_BUILD="${NO_BUILD:-0}"
TIMEOUT_SECS="${TIMEOUT_SECS:-120}"

BASE_URL="http://localhost:${PORT}"
TMP_DIR="$(mktemp -d)"
COOKIE_JAR="${TMP_DIR}/cookies.txt"
TEST_IMAGE="${TMP_DIR}/e2e-scan.png"
COMPOSE=(docker compose --project-name "$PROJECT_NAME" -f "$COMPOSE_FILE")
if [[ -f "$ENV_FILE" ]]; then
  COMPOSE+=(--env-file "$ENV_FILE")
fi

log() { printf '\n[verify-compose] %s\n' "$*"; }
ok() { printf '[verify-compose] OK: %s\n' "$*"; }
err() { printf '\n[verify-compose][error] %s\n' "$*" >&2; }

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || { err "Required command not found: $1"; exit 1; }
}

cleanup() {
  local code=$?
  trap - EXIT INT TERM
  if [[ "$code" -ne 0 ]]; then
    err "Verification failed (exit $code). Recent logs:"
    "${COMPOSE[@]}" logs --no-color --tail=120 api worker web caddy postgres 2>/dev/null || true
  fi
  if [[ "$CLEAN" == "1" ]]; then
    log "Cleaning up stack (down -v, removing locally built images)..."
    "${COMPOSE[@]}" down -v --remove-orphans --rmi local >/dev/null 2>&1 || true
  elif [[ "$KEEP" == "1" ]]; then
    log "Keeping stack running (project=$PROJECT_NAME, port=$PORT)."
  else
    log "Stopping stack (containers kept, volumes kept). Use CLEAN=1 to remove volumes."
    "${COMPOSE[@]}" down --remove-orphans >/dev/null 2>&1 || true
  fi
  rm -rf "$TMP_DIR"
  exit "$code"
}
trap cleanup EXIT INT TERM

need_cmd docker
need_cmd curl
need_cmd python3
docker compose version >/dev/null 2>&1 || { err "docker compose is not available"; exit 1; }

export PORT PBS_OCR_BACKEND PBS_AUTH_PASSWORD

log "Config: project=$PROJECT_NAME port=$PORT ocr_backend=$PBS_OCR_BACKEND auth=$([[ -n "$PBS_AUTH_PASSWORD" ]] && echo enabled || echo disabled)"

log "Starting docker compose stack..."
if [[ "$NO_BUILD" == "1" ]]; then
  "${COMPOSE[@]}" up -d
else
  "${COMPOSE[@]}" up -d --build
fi

log "Waiting for Postgres health..."
deadline=$((SECONDS + TIMEOUT_SECS))
while (( SECONDS < deadline )); do
  status="$("${COMPOSE[@]}" ps --format json postgres 2>/dev/null | python3 -c '
import sys, json
raw=sys.stdin.read().strip()
if not raw:
    print("")
    raise SystemExit
# docker compose may output one JSON object per line
for line in raw.splitlines():
    line=line.strip()
    if not line: 
        continue
    try:
        obj=json.loads(line)
    except Exception:
        continue
    if isinstance(obj, dict):
        print(obj.get("Health") or obj.get("State") or "")
        raise SystemExit
print("")
' 2>/dev/null || true)"
  if [[ "$status" == "healthy" ]]; then
    ok "Postgres is healthy"
    break
  fi
  sleep 2
done
if [[ "${status:-}" != "healthy" ]]; then
  err "Postgres did not become healthy in time (last status: ${status:-unknown})"
  exit 1
fi

log "Checking API readiness (migrations + DB) inside API container..."
deadline=$((SECONDS + TIMEOUT_SECS))
ready_json=""
while (( SECONDS < deadline )); do
  if ready_json="$("${COMPOSE[@]}" exec -T api python -c '
import json, urllib.request
try:
    r = urllib.request.urlopen("http://localhost:8000/readyz", timeout=3)
    print(r.read().decode())
except Exception as e:
    print("")
' 2>/dev/null)"; then
    if [[ -n "$ready_json" ]] && python3 -c '
import json, sys
d=json.loads(sys.argv[1])
checks=d.get("checks",{})
mig=checks.get("migrations",{})
db=checks.get("db",{})
ok = bool(d.get("ok")) and bool(db.get("ok")) and bool(mig.get("ok"))
# Accept either explicit at_head or ok+migrations check; require ok true.
raise SystemExit(0 if ok else 1)
' "$ready_json" >/dev/null 2>&1; then
      ok "API /readyz reports ready (DB + migrations)"
      printf '%s\n' "$ready_json" | python3 -m json.tool || printf '%s\n' "$ready_json"
      break
    fi
  fi
  ready_json=""
  sleep 2
done
if [[ -z "$ready_json" ]]; then
  err "API readiness check failed (readyz did not report DB+migrations ok)"
  "${COMPOSE[@]}" exec -T api python -c '
import json, urllib.request
try:
    r = urllib.request.urlopen("http://localhost:8000/readyz", timeout=3)
    print(r.read().decode())
except Exception as e:
    print(e)
' 2>/dev/null || true
  exit 1
fi

log "Checking web/API routing through Caddy (${BASE_URL})..."
# Caddy/web may take a moment after containers start.
deadline=$((SECONDS + TIMEOUT_SECS))
until curl -fsS "${BASE_URL}/healthz" >/dev/null 2>&1; do
  if (( SECONDS >= deadline )); then
    err "Caddy/API route did not become ready at ${BASE_URL}/healthz"
    exit 1
  fi
  sleep 2
done
ok "Caddy -> API /healthz"

# Readiness through Caddy. /metrics is intentionally not public (Caddy returns 403);
# Prometheus scrapes it internally at api:8000, so verify it from inside the API container.
curl -fsS "${BASE_URL}/readyz" >/dev/null
ok "Caddy -> API /readyz"
public_metrics_status="$(curl -s -o /dev/null -w '%{http_code}' "${BASE_URL}/metrics")"
[[ "$public_metrics_status" == "403" ]] || { err "Expected 403 for public /metrics, got ${public_metrics_status}"; exit 1; }
ok "Caddy blocks public /metrics (403)"
metrics_text="$("${COMPOSE[@]}" exec -T api python -c '
import urllib.request
print(urllib.request.urlopen("http://localhost:8000/metrics", timeout=5).read().decode())
')"
printf '%s' "$metrics_text" | grep -q "pbs_http_requests_total" || { err "/metrics missing pbs_http_requests_total"; exit 1; }
ok "API -> /metrics (internal api:8000)"

# Auth status through Caddy (also proves /v1 routing)
auth_status="$(curl -fsS "${BASE_URL}/v1/auth/status")"
printf '%s\n' "$auth_status" | python3 -m json.tool >/dev/null
ok "Caddy -> API /v1/auth/status"

# Login if auth enabled
if [[ -n "$PBS_AUTH_PASSWORD" ]]; then
  log "Auth enabled; logging in through Caddy..."
  curl -fsS -c "$COOKIE_JAR" -X POST "${BASE_URL}/v1/auth/login" \
    -H 'Content-Type: application/json' \
    -d "{\"password\":\"${PBS_AUTH_PASSWORD}\"}" >/dev/null
  ok "Login through Caddy"
fi

# Web root through Caddy
home_html="$(curl -fsS "${BASE_URL}/")"
if ! printf '%s' "$home_html" | grep -qi "picture by numbers"; then
  err "Caddy web root did not look like the Next.js app"
  printf '%s\n' "$home_html" | head -c 400 >&2 || true
  exit 1
fi
ok "Caddy -> web / (Next.js HTML)"

# API route through Caddy (authenticated if needed)
if [[ -n "$PBS_AUTH_PASSWORD" ]]; then
  palettes_json="$(curl -fsS -b "$COOKIE_JAR" "${BASE_URL}/v1/palettes")"
else
  palettes_json="$(curl -fsS "${BASE_URL}/v1/palettes")"
fi
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert isinstance(d,list) and len(d)>0; print(f"palettes={len(d)}")' "$palettes_json" >/dev/null
ok "Caddy -> API /v1/palettes"

log "Creating synthetic test image inside API container..."
"${COMPOSE[@]}" exec -T api python - <<'PY'
import cv2, numpy as np
img = np.full((900, 700, 3), 245, dtype=np.uint8)
# Outer canvas border
cv2.rectangle(img, (50, 50), (650, 850), (20, 20, 20), 6)
# Distinct regions (simple paint-by-numbers-like areas)
regions = [
    ((90, 100, 320, 320), (210, 210, 210)),
    ((360, 100, 610, 320), (150, 150, 150)),
    ((90, 360, 320, 560), (190, 190, 190)),
    ((360, 360, 610, 560), (110, 110, 110)),
    ((90, 600, 610, 810), (170, 170, 170)),
]
for (x1,y1,x2,y2), color in regions:
    cv2.rectangle(img, (x1,y1), (x2,y2), color, -1)
    cv2.rectangle(img, (x1,y1), (x2,y2), (30,30,30), 2)
cv2.imwrite('/tmp/e2e-scan.png', img)
print('ok')
PY
"${COMPOSE[@]}" cp api:/tmp/e2e-scan.png "$TEST_IMAGE" >/dev/null
ok "Test image generated"

log "Creating project through Caddy..."
if [[ -n "$PBS_AUTH_PASSWORD" ]]; then
  project_json="$(curl -fsS -b "$COOKIE_JAR" -X POST "${BASE_URL}/v1/projects" \
    -H 'Content-Type: application/json' \
    -d '{"title":"E2E Verify Project"}')"
else
  project_json="$(curl -fsS -X POST "${BASE_URL}/v1/projects" \
    -H 'Content-Type: application/json' \
    -d '{"title":"E2E Verify Project"}')"
fi
project_id="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["id"])' "$project_json")"
ok "Project created (id=$project_id)"

log "Uploading scan through Caddy (worker processing check)..."
# Explicit quad avoids depending on auto-detection for this synthetic image.
quad='[[50,50],[650,50],[650,850],[50,850]]'
if [[ -n "$PBS_AUTH_PASSWORD" ]]; then
  scan_json="$(curl -fsS -b "$COOKIE_JAR" -X POST "${BASE_URL}/v1/projects/${project_id}/scans" \
    -F "file=@${TEST_IMAGE};type=image/png" \
    -F "quad=${quad}")"
else
  scan_json="$(curl -fsS -X POST "${BASE_URL}/v1/projects/${project_id}/scans" \
    -F "file=@${TEST_IMAGE};type=image/png" \
    -F "quad=${quad}")"
fi
scan_id="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["id"])' "$scan_json")"
ok "Scan uploaded (id=$scan_id)"

log "Waiting for worker to process scan..."
deadline=$((SECONDS + TIMEOUT_SECS))
final_scan=""
while (( SECONDS < deadline )); do
  if [[ -n "$PBS_AUTH_PASSWORD" ]]; then
    scan_json="$(curl -fsS -b "$COOKIE_JAR" "${BASE_URL}/v1/scans/${scan_id}")"
  else
    scan_json="$(curl -fsS "${BASE_URL}/v1/scans/${scan_id}")"
  fi
  status="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d.get("status",""))' "$scan_json")"
  printf '[verify-compose] scan status: %s\n' "$status"
  if [[ "$status" == "ready" ]]; then
    final_scan="$scan_json"
    break
  fi
  if [[ "$status" == "failed" ]]; then
    err "Scan failed:"
    printf '%s\n' "$scan_json" | python3 -m json.tool >&2 || printf '%s\n' "$scan_json" >&2
    exit 1
  fi
  sleep 2
done
if [[ -z "$final_scan" ]]; then
  err "Scan did not become ready within ${TIMEOUT_SECS}s"
  exit 1
fi

python3 - <<'PY' "$final_scan"
import json, sys
s = json.loads(sys.argv[1])
# Basic sanity checks on processed scan.
assert s.get('status') == 'ready'
assert s.get('width') and s.get('height')
urls = s.get('urls') or {}
for k in ('rectified','label','outline'):
    assert urls.get(k), k
print('scan_ready=1')
print(f"regions_total={s.get('regions_total')}")
print(f"regions_needs_review={s.get('regions_needs_review')}")
PY
ok "Worker processed scan to ready"

# Verify artifact routes through Caddy
if [[ -n "$PBS_AUTH_PASSWORD" ]]; then
  curl -fsS -b "$COOKIE_JAR" -o "${TMP_DIR}/rectified.png" "${BASE_URL}/v1/scans/${scan_id}/rectified.png"
  curl -fsS -b "$COOKIE_JAR" -o "${TMP_DIR}/outline.png" "${BASE_URL}/v1/scans/${scan_id}/outline.png"
else
  curl -fsS -o "${TMP_DIR}/rectified.png" "${BASE_URL}/v1/scans/${scan_id}/rectified.png"
  curl -fsS -o "${TMP_DIR}/outline.png" "${BASE_URL}/v1/scans/${scan_id}/outline.png"
fi
test -s "${TMP_DIR}/rectified.png"
test -s "${TMP_DIR}/outline.png"
ok "Caddy -> API artifact endpoints (rectified/outline PNG)"

log "Verification summary"
cat <<SUMMARY
PASS
- Postgres: healthy
- API: /readyz OK (DB + migrations)
- Caddy routing: /healthz, /v1/*, and web / served through Caddy
- Worker: scan #${scan_id} processed to ready
- Artifacts: rectified/outline downloadable through Caddy

Project: ${PROJECT_NAME}
Base URL: ${BASE_URL}
Project ID: ${project_id}
Scan ID: ${scan_id}
SUMMARY
