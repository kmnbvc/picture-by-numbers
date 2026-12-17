#!/usr/bin/env bash
set -euo pipefail

# Local dev runner for Picture by Numbers (API + worker + Next.js web).
# Usage:
#   ./run-local.sh
#   PBS_OCR_BACKEND=none ./run-local.sh
#   API_PORT=8001 WEB_PORT=3001 ./run-local.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-3000}"
PBS_OCR_BACKEND="${PBS_OCR_BACKEND:-auto}"
PBS_DATA_DIR="${PBS_DATA_DIR:-$ROOT_DIR/var}"
PBS_DATABASE_URL="${PBS_DATABASE_URL:-postgresql+psycopg://pbs:pbs@127.0.0.1:5432/pbs}"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"

log() { printf '\n[run-local] %s\n' "$*"; }
warn() { printf '\n[run-local][warn] %s\n' "$*" >&2; }
err() { printf '\n[run-local][error] %s\n' "$*" >&2; }

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    err "Required command not found: $1"
    return 1
  fi
}

version_ge() {
  # version_ge <have> <need>
  local have="$1" need="$2"
  [ "$(printf '%s\n%s\n' "$need" "$have" | sort -V | head -n1)" = "$need" ]
}

check_port_free() {
  local port="$1" name="$2"
  if command -v ss >/dev/null 2>&1; then
    if ss -ltn "( sport = :$port )" | grep -q ":$port"; then
      err "Port $port ($name) is already in use."
      return 1
    fi
  elif command -v lsof >/dev/null 2>&1; then
    if lsof -iTCP:"$port" -sTCP:LISTEN -t >/dev/null 2>&1; then
      err "Port $port ($name) is already in use."
      return 1
    fi
  else
    warn "Neither ss nor lsof found; skipping port availability check for $name ($port)."
  fi
}

cleanup() {
  local code=$?
  trap - EXIT INT TERM
  if [[ -n "${API_PID:-}" ]] && kill -0 "$API_PID" >/dev/null 2>&1; then
    kill "$API_PID" >/dev/null 2>&1 || true
  fi
  if [[ -n "${WEB_PID:-}" ]] && kill -0 "$WEB_PID" >/dev/null 2>&1; then
    kill "$WEB_PID" >/dev/null 2>&1 || true
  fi
  # Give children a moment, then force-kill leftovers.
  sleep 0.2
  if [[ -n "${API_PID:-}" ]] && kill -0 "$API_PID" >/dev/null 2>&1; then kill -9 "$API_PID" >/dev/null 2>&1 || true; fi
  if [[ -n "${WEB_PID:-}" ]] && kill -0 "$WEB_PID" >/dev/null 2>&1; then kill -9 "$WEB_PID" >/dev/null 2>&1 || true; fi
  exit "$code"
}
trap cleanup EXIT INT TERM

log "Checking requirements..."

# Python (strict: require 3.12.x)
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  err "Python 3.12 not found ($PYTHON_BIN). Install Python 3.12.x and/or set PYTHON_BIN=python3.12."
  exit 1
fi
need_cmd "$PYTHON_BIN"

PY_VER="$($PYTHON_BIN -c 'import sys; print("%d.%d.%d"%sys.version_info[:3])')"
PY_MM="$($PYTHON_BIN -c 'import sys; print("%d.%d"%sys.version_info[:2])')"
if [[ "$PY_MM" != "3.12" ]]; then
  err "Detected Python $PY_VER, but Python 3.12.x is required. Use python3.12 (or set PYTHON_BIN to a Python 3.12 executable)."
  exit 1
fi

# Node/npm
need_cmd node
need_cmd npm
NODE_VER="$(node -v | sed 's/^v//')"
NODE_MAJOR="${NODE_VER%%.*}"
if [[ "${NODE_MAJOR:-0}" -lt 20 ]]; then
  err "Node.js $NODE_VER detected, but Node 20+ is required (Next.js 15)."
  exit 1
fi

# Basic files
[[ -f "$ROOT_DIR/services/api/pyproject.toml" ]] || { err "Missing services/api/pyproject.toml (run from repo root)."; exit 1; }
[[ -f "$ROOT_DIR/apps/web/package.json" ]] || { err "Missing apps/web/package.json."; exit 1; }

check_port_free "$API_PORT" "API"
check_port_free "$WEB_PORT" "web"

log "Requirements OK (python=$PY_VER, node=$NODE_VER)." 
log "Mode: dev (FastAPI --reload + Next.js dev server)."
log "Database: $PBS_DATABASE_URL (Postgres required; start one e.g. via 'docker compose -f infra/docker-compose.yml up -d postgres')"
if [[ -n "${PBS_AUTH_PASSWORD:-}" ]]; then
  log "Auth enabled (PBS_AUTH_PASSWORD is set). Web UI will prompt for login."
else
  log "Auth disabled (PBS_AUTH_PASSWORD not set)."
fi

# Python venv + deps (require existing .venv)
VENV_PY="$ROOT_DIR/.venv/bin/python"
VENV_PIP="$ROOT_DIR/.venv/bin/pip"
if [[ ! -x "$VENV_PY" ]]; then
  err "Missing .venv at $ROOT_DIR/.venv. Create it with Python 3.12 first: python3.12 -m venv .venv"
  exit 1
fi

VENV_VER="$($VENV_PY -c 'import sys; print("%d.%d.%d"%sys.version_info[:3])')"
VENV_MM="$($VENV_PY -c 'import sys; print("%d.%d"%sys.version_info[:2])')"
if [[ "$VENV_MM" != "3.12" ]]; then
  err ".venv uses Python $VENV_VER, but Python 3.12.x is required. Recreate .venv with python3.12."
  exit 1
fi

log "Installing/updating Python dependencies in existing .venv (editable, dev mode)..."
"$VENV_PIP" install --upgrade pip >/dev/null
"$VENV_PIP" install -e "$ROOT_DIR/services/worker" -e "$ROOT_DIR/services/api[dev]"

# Web deps
log "Installing web dependencies (apps/web)..."
if [[ -f "$ROOT_DIR/apps/web/package-lock.json" ]]; then
  (cd "$ROOT_DIR/apps/web" && npm ci)
else
  (cd "$ROOT_DIR/apps/web" && npm install)
fi

mkdir -p "$PBS_DATA_DIR"

export PBS_DATA_DIR
export PBS_DATABASE_URL
export PBS_OCR_BACKEND
export PBS_HOST="$API_HOST"
export PBS_PORT="$API_PORT"
# Dev mode: API serves local dev UI/API usage from Next dev server.
export PBS_CORS_ORIGINS="${PBS_CORS_ORIGINS:-http://localhost:${WEB_PORT},http://127.0.0.1:${WEB_PORT}}"
# Default to same-origin API calls via Next.js rewrites so auth cookies work
# consistently across localhost/127.0.0.1. Set NEXT_PUBLIC_API_BASE explicitly
# if you want direct browser->API calls.
export API_PROXY_TARGET="${API_PROXY_TARGET:-http://${API_HOST}:${API_PORT}}"
export NEXT_PUBLIC_API_BASE="${NEXT_PUBLIC_API_BASE:-}"
export NODE_ENV="${NODE_ENV:-development}"

log "Starting API in dev mode (reload) on http://${API_HOST}:${API_PORT} with PBS_OCR_BACKEND=${PBS_OCR_BACKEND} ..."
(
  cd "$ROOT_DIR"
  exec "$VENV_PY" -m uvicorn pbs_api.app:create_app --factory --host "$API_HOST" --port "$API_PORT" --reload
) >"$ROOT_DIR/var/api.log" 2>&1 &
API_PID=$!

# Wait for API readiness (best effort)
log "Waiting for API readiness..."
READY=0
for i in $(seq 1 60); do
  if ! kill -0 "$API_PID" >/dev/null 2>&1; then
    err "API process exited early. See $ROOT_DIR/var/api.log"
    tail -n 80 "$ROOT_DIR/var/api.log" >&2 || true
    exit 1
  fi
  if command -v curl >/dev/null 2>&1; then
    if curl -fsS "http://${API_HOST}:${API_PORT}/healthz" >/dev/null 2>&1; then
      READY=1
      break
    fi
  else
    # No curl: assume ready after short delay.
    sleep 1
    READY=1
    break
  fi
  sleep 1
done
if [[ "$READY" != "1" ]]; then
  warn "API did not report /healthz ready yet; continuing (check $ROOT_DIR/var/api.log)."
fi

log "Starting web in dev mode (http://localhost:${WEB_PORT}) ..."
(
  cd "$ROOT_DIR/apps/web"
  exec npm run dev -- --port "$WEB_PORT"
) >"$ROOT_DIR/var/web.log" 2>&1 &
WEB_PID=$!

log "App is starting."
printf '\n  Web:  http://localhost:%s\n  API:  http://%s:%s\n  Docs: http://%s:%s/docs\n  Logs: %s/var/api.log, %s/var/web.log\n\n' \
  "$WEB_PORT" "$API_HOST" "$API_PORT" "$API_HOST" "$API_PORT" "$ROOT_DIR" "$ROOT_DIR"
printf 'Press Ctrl+C to stop both processes.\n\n'

# Wait for either process to exit, then fail with logs.
while true; do
  if ! kill -0 "$API_PID" >/dev/null 2>&1; then
    err "API process stopped. Last log lines:"
    tail -n 80 "$ROOT_DIR/var/api.log" >&2 || true
    exit 1
  fi
  if ! kill -0 "$WEB_PID" >/dev/null 2>&1; then
    err "Web process stopped. Last log lines:"
    tail -n 80 "$ROOT_DIR/var/web.log" >&2 || true
    exit 1
  fi
  sleep 1
done
