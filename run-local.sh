#!/usr/bin/env bash
set -euo pipefail

# Local dev runner for Picture by Numbers (API + worker + Next.js web).
# Usage:
#   ./run-local.sh
#   PBS_OCR_BACKEND=none ./run-local.sh
#   API_PORT=8001 WEB_PORT=3001 ./run-local.sh
#   PBS_KEEP_POSTGRES_ON_EXIT=1 ./run-local.sh  # leave auto-started Postgres running

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-3000}"
PBS_OCR_BACKEND="${PBS_OCR_BACKEND:-auto}"
PBS_DATA_DIR="${PBS_DATA_DIR:-$ROOT_DIR/var}"
PBS_DATABASE_URL="${PBS_DATABASE_URL:-postgresql+psycopg://pbs:pbs@127.0.0.1:5432/pbs}"
export PBS_DATABASE_URL
PYTHON_BIN="${PYTHON_BIN:-python3.12}"

log() { printf '\n[run-local] %s\n' "$*"; }
warn() { printf '\n[run-local][warn] %s\n' "$*" >&2; }
err() { printf '\n[run-local][error] %s\n' "$*" >&2; }

# Local Postgres lifecycle. Only the Compose project started (or adopted) by
# this script is stopped on exit; a user-managed Postgres is never touched.
KEEP_POSTGRES_ON_EXIT="${PBS_KEEP_POSTGRES_ON_EXIT:-0}"
COMPOSE_CMD=()
POSTGRES_COMPOSE_ARGS=()
POSTGRES_PROJECT=""
POSTGRES_OWNED=0
POSTGRES_MARKER="$ROOT_DIR/var/.local-postgres-compose"

detect_compose_cmd() {
  [[ ${#COMPOSE_CMD[@]} -gt 0 ]] && return 0
  if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
    COMPOSE_CMD=(docker compose)
  elif command -v docker-compose >/dev/null 2>&1; then
    COMPOSE_CMD=(docker-compose)
  else
    return 1
  fi
}

set_postgres_compose_args() {
  POSTGRES_PROJECT="$1"
  POSTGRES_COMPOSE_ARGS=(-p "$POSTGRES_PROJECT" -f "$ROOT_DIR/infra/docker-compose.yml")
}

stop_local_postgres() {
  [[ "$POSTGRES_OWNED" == "1" ]] || return 0
  if [[ "$KEEP_POSTGRES_ON_EXIT" == "1" ]]; then
    log "Leaving local Postgres running (PBS_KEEP_POSTGRES_ON_EXIT=1)."
    return 0
  fi
  [[ ${#POSTGRES_COMPOSE_ARGS[@]} -gt 0 ]] || return 0
  detect_compose_cmd || return 0

  # Target just the postgres container; no --volumes, so postgres_data is kept.
  "${COMPOSE_CMD[@]}" "${POSTGRES_COMPOSE_ARGS[@]}" rm -sf postgres >/dev/null 2>&1 || true
  rm -f "$POSTGRES_MARKER" >/dev/null 2>&1 || true
  POSTGRES_OWNED=0
  POSTGRES_PROJECT=""
  POSTGRES_COMPOSE_ARGS=()
}

adopt_local_postgres() {
  # A previous run may have been interrupted before its EXIT trap ran. Adopt
  # that container so this run cleans it up instead of leaking it.
  [[ -f "$POSTGRES_MARKER" ]] || return 0
  local project cid
  project="$(tr -d '\r\n' < "$POSTGRES_MARKER" 2>/dev/null || true)"
  if [[ -z "$project" ]]; then
    rm -f "$POSTGRES_MARKER" >/dev/null 2>&1 || true
    return 0
  fi
  detect_compose_cmd || return 0
  set_postgres_compose_args "$project"
  cid="$("${COMPOSE_CMD[@]}" "${POSTGRES_COMPOSE_ARGS[@]}" ps -q postgres 2>/dev/null || true)"
  if [[ -n "$cid" ]]; then
    POSTGRES_OWNED=1
    log "Found local Postgres from an earlier run (project $project); will stop it on exit."
  else
    rm -f "$POSTGRES_MARKER" >/dev/null 2>&1 || true
    POSTGRES_PROJECT=""
    POSTGRES_COMPOSE_ARGS=()
  fi
}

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
  stop_local_postgres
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

db_url_info() {
  local u="${PBS_DATABASE_URL:-}"
  local rest="$u"
  if [[ "$u" == *"://"* ]]; then
    rest="${u#*://}"
  fi
  # rest = [user[:pass]@]host[:port][/db][?...]
  local creds_host="${rest%%/*}"
  local dbpart="${rest#*/}"
  if [[ "$dbpart" == "$rest" ]]; then
    dbpart=""
  fi
  dbpart="${dbpart%%\?*}"

  local user=""
  local hostport="$creds_host"
  if [[ "$creds_host" == *"@"* ]]; then
    local creds="${creds_host%@*}"
    user="${creds%%:*}"
    hostport="${creds_host##*@}"
  fi

  local host="$hostport"
  local port="5432"
  if [[ "$hostport" == \[*\]:* ]]; then
    host="${hostport%%]:*}"
    host="${host#[}"
    port="${hostport##*:}"
  elif [[ "$hostport" == \[*\] ]]; then
    host="${hostport#[}"
    host="${host%]}"
  elif [[ "$hostport" == *:* ]]; then
    host="${hostport%:*}"
    port="${hostport##*:}"
  fi

  printf '%s\n' "$host" "$port" "$user" "$dbpart"
}

pg_is_ready() {
  local host="$1" port="$2"
  "$VENV_PY" -c 'import socket,sys
host,port=sys.argv[1],int(sys.argv[2])
s=socket.socket()
s.settimeout(1)
try:
    s.connect((host,port))
except Exception:
    sys.exit(1)
finally:
    try: s.close()
    except Exception: pass
sys.exit(0)' "$host" "$port" >/dev/null 2>&1
}

db_login_ok() {
  local url="$1"
  "$VENV_PY" -c 'import sys
url=sys.argv[1]
# psycopg accepts postgresql://, normalize SQLAlchemy-style DSN.
if "://" in url:
    scheme, rest = url.split("://", 1)
    if scheme.startswith("postgresql+"):
        url = "postgresql://" + rest
try:
    import psycopg
except Exception:
    # If psycopg is not installed for some reason, do not block startup here.
    sys.exit(0)
try:
    with psycopg.connect(url, connect_timeout=2) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
    sys.exit(0)
except Exception:
    sys.exit(1)' "$url" >/dev/null 2>&1
}

ensure_local_postgres() {
  local info host port user db password
  adopt_local_postgres
  info="$(db_url_info)"
  host="$(printf '%s\n' "$info" | sed -n '1p')"
  port="$(printf '%s\n' "$info" | sed -n '2p')"
  user="$(printf '%s\n' "$info" | sed -n '3p')"
  db="$(printf '%s\n' "$info" | sed -n '4p')"
  password="$(printf '%s\n' "$info" | sed -n '5p')"
  port="${port:-5432}"
  user="${user:-pbs}"
  db="${db:-pbs}"
  password="${password:-pbs}"

  if [[ -z "$host" ]]; then
    warn "Could not parse PBS_DATABASE_URL (${PBS_DATABASE_URL}); skipping local Postgres auto-start."
    return 0
  fi

  if [[ "$host" != "127.0.0.1" && "$host" != "localhost" && "$host" != "::1" ]]; then
    log "Database host is $host (not local); skipping Docker Postgres auto-start."
    return 0
  fi

  if pg_is_ready "$host" "$port"; then
    if db_login_ok "$PBS_DATABASE_URL"; then
      log "Postgres is reachable at ${host}:${port}."
      return 0
    fi
    warn "Postgres is reachable at ${host}:${port}, but login with PBS_DATABASE_URL failed (wrong credentials or DB name)."
  fi

  log "Ensuring local Postgres is running via Docker Compose..."
  if ! detect_compose_cmd; then
    err "Docker Compose is required to auto-start local Postgres (install Docker or start Postgres manually)."
    exit 1
  fi

  if [[ ! -f "$ROOT_DIR/infra/docker-compose.yml" ]]; then
    err "Missing infra/docker-compose.yml; cannot auto-start Postgres."
    exit 1
  fi

  # If something else is already listening on the port, prefer a dedicated local
  # compose Postgres on an alternate port to avoid credential conflicts.
  local db_port="${PBS_DB_PORT:-}"
  if [[ -z "$db_port" ]]; then
    db_port="$port"
  fi
  if pg_is_ready "$host" "$db_port" && ! db_login_ok "$PBS_DATABASE_URL"; then
    # Common case: local Postgres already occupies 5432 with different creds.
    if [[ "$db_port" == "$port" ]]; then
      db_port="55432"
    fi
    log "Using dedicated Docker Postgres on port ${db_port} (avoids local port/credential conflict)."
  fi
  export POSTGRES_PORT="$db_port"
  PBS_DATABASE_URL="postgresql+psycopg://${user}:${password}@${host}:${db_port}/${db}"
  export PBS_DATABASE_URL

  # Pass credentials from PBS_DATABASE_URL so the compose Postgres matches.
  # Use a dedicated compose project for local dev to avoid clashing with an
  # existing stack/volume that may have been initialized with different creds.
  local compose_project="${PBS_COMPOSE_PROJECT_NAME:-pbs-local}"
  # If an earlier run left a different dedicated project running, retire it
  # before starting the requested one so nothing is leaked.
  if [[ "$POSTGRES_OWNED" == "1" && -n "$POSTGRES_PROJECT" && "$POSTGRES_PROJECT" != "$compose_project" ]]; then
    stop_local_postgres
  fi
  set_postgres_compose_args "$compose_project"
  export POSTGRES_USER="$user"
  export POSTGRES_PASSWORD="$password"
  export POSTGRES_DB="$db"

  "${COMPOSE_CMD[@]}" "${POSTGRES_COMPOSE_ARGS[@]}" up -d postgres
  # Claim ownership as soon as compose accepted the start, so the EXIT trap
  # cleans up even if a later step (e.g. writing the marker) fails.
  POSTGRES_OWNED=1
  mkdir -p "$(dirname "$POSTGRES_MARKER")" >/dev/null 2>&1 || true
  printf '%s\n' "$compose_project" > "$POSTGRES_MARKER" 2>/dev/null || true

  log "Waiting for Postgres container to become ready..."
  local cid=""
  cid="$("${COMPOSE_CMD[@]}" "${POSTGRES_COMPOSE_ARGS[@]}" ps -q postgres 2>/dev/null || true)"
  for i in $(seq 1 60); do
    if [[ -n "$cid" ]] && command -v docker >/dev/null 2>&1; then
      if docker exec "$cid" pg_isready -U "$user" -d "$db" >/dev/null 2>&1; then
        if db_login_ok "$PBS_DATABASE_URL"; then
          log "Postgres is ready."
          return 0
        fi
      fi
    fi
    if pg_is_ready "$host" "$db_port" && db_login_ok "$PBS_DATABASE_URL"; then
      log "Postgres is ready on ${host}:${db_port}."
      return 0
    fi
    sleep 1
    cid="$("${COMPOSE_CMD[@]}" "${POSTGRES_COMPOSE_ARGS[@]}" ps -q postgres 2>/dev/null || true)"
  done

  err "Postgres did not become ready for PBS_DATABASE_URL."
  err "Check logs: ${COMPOSE_CMD[*]} ${POSTGRES_COMPOSE_ARGS[*]} logs postgres"
  err "If this uses an existing Docker volume initialized with different credentials, reset it:"
  err "  ${COMPOSE_CMD[*]} ${POSTGRES_COMPOSE_ARGS[*]} down -v"
  err "Or run on a fresh port/project: PBS_DB_PORT=55432 PBS_COMPOSE_PROJECT_NAME=pbs-local-2 ./run-local.sh"
  exit 1
}

VENV_VER="$($VENV_PY -c 'import sys; print("%d.%d.%d"%sys.version_info[:3])')"
VENV_MM="$($VENV_PY -c 'import sys; print("%d.%d"%sys.version_info[:2])')"
if [[ "$VENV_MM" != "3.12" ]]; then
  err ".venv uses Python $VENV_VER, but Python 3.12.x is required. Recreate .venv with python3.12."
  exit 1
fi

log "Installing/updating Python dependencies in existing .venv (editable, dev mode)..."
"$VENV_PIP" install --upgrade pip >/dev/null
"$VENV_PIP" install -e "$ROOT_DIR/services/worker" -e "$ROOT_DIR/services/api[dev]"

ensure_local_postgres
log "Database: $PBS_DATABASE_URL"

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

# Wait for API readiness (DB reachable + migrations applied).
log "Waiting for API readiness (/readyz)..."
READY=0
LAST_READY=""
for i in $(seq 1 60); do
  if ! kill -0 "$API_PID" >/dev/null 2>&1; then
    err "API process exited early. See $ROOT_DIR/var/api.log"
    tail -n 80 "$ROOT_DIR/var/api.log" >&2 || true
    exit 1
  fi

  BODY_FILE="$(mktemp)"
  if command -v curl >/dev/null 2>&1; then
    HTTP_CODE="$(curl -sS --max-time 2 -o "$BODY_FILE" -w "%{http_code}" "http://${API_HOST}:${API_PORT}/readyz" 2>/dev/null || true)"
  else
    HTTP_CODE="$("$VENV_PY" -c 'import sys,urllib.request,urllib.error
host,port,out=sys.argv[1],sys.argv[2],sys.argv[3]
url=f"http://{host}:{port}/readyz"
try:
    r=urllib.request.urlopen(url, timeout=2)
    body=r.read().decode("utf-8","replace")
    open(out,"w",encoding="utf-8").write(body)
    print(r.status)
except urllib.error.HTTPError as e:
    body=e.read().decode("utf-8","replace")
    open(out,"w",encoding="utf-8").write(body)
    print(e.code)
except Exception:
    open(out,"w",encoding="utf-8").write("")
    print("000")' "$API_HOST" "$API_PORT" "$BODY_FILE" 2>/dev/null || echo 000)"
  fi
  BODY="$(tr '\n' ' ' < "$BODY_FILE" 2>/dev/null | head -c 400 || true)"
  rm -f "$BODY_FILE"

  if [[ "$HTTP_CODE" == "200" ]]; then
    READY=1
    break
  fi
  if [[ -n "$HTTP_CODE" && "$HTTP_CODE" != "000" ]]; then
    LAST_READY="HTTP ${HTTP_CODE}: ${BODY}"
  fi
  sleep 1
done

if [[ "$READY" != "1" ]]; then
  err "API did not become ready (GET /readyz on http://${API_HOST}:${API_PORT})."
  if [[ -n "$LAST_READY" ]]; then
    err "Last readiness response: $LAST_READY"
  fi
  err "Check logs: $ROOT_DIR/var/api.log"
  tail -n 80 "$ROOT_DIR/var/api.log" >&2 || true
  exit 1
fi
log "API is ready."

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
