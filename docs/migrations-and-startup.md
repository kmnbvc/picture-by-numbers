# Migrations and startup

This project uses **PostgreSQL** for persistence and **Alembic** for schema migrations.
The API and worker perform startup checks so DB/migration problems are visible early.

## Configuration

Required:

- `PBS_DATABASE_URL` — PostgreSQL DSN (e.g. `postgresql+psycopg://pbs:pbs@127.0.0.1:5432/pbs`)

Common runtime settings (`services/api/src/pbs_api/config.py`):

- `PBS_DATA_DIR` (default: `<repo>/var`) — file storage root (`var/storage/...`)
- `PBS_OCR_BACKEND` (`auto`|`paddleocr`|`rapidocr`|`none`, default: `auto`)
- `PBS_WORKER` (`1`/`0`, default: `1`) — run scan worker thread inside the API process
- `PBS_POLL_INTERVAL` (default: `0.5`)
- `PBS_MAX_UPLOAD_BYTES` (default: `26214400`, 25 MB) — API upload size cap; requests above this return `413`
- `PBS_AUTH_PASSWORD` (optional) — enables single-password auth gate
- `PBS_AUTH_COOKIE_SECURE` (`1`/`0`, default: `0`) — mark auth cookie `Secure` for HTTPS deployments
- `PBS_CORS_ORIGINS` (comma-separated) — browser CORS allowlist when the API is called cross-origin
- `PBS_LOG_LEVEL` (default: `INFO`), `PBS_LOG_FORMAT` (`json`|`plain`)
- `PBS_SENTRY_DSN` (+ optional `PBS_SENTRY_ENVIRONMENT`, `PBS_SENTRY_RELEASE`) — enables Sentry error reporting when SDK is installed

## Schema migrations (Alembic)

- Alembic config: `services/api/alembic.ini`
- Env: `services/api/alembic/env.py` (reads `PBS_DATABASE_URL`)
- Versions: `services/api/alembic/versions/`
- ORM metadata: `services/api/src/pbs_api/models.py`

Current migration chain:

1. `0001_initial_schema`
2. `0002_scan_requested_quad`
3. `0003_token_label_manual`

### Automatic migrations on startup

`Database(..., auto_migrate=True)` runs `alembic upgrade head`.

This is used by:

- API app startup (`pbs_api.app:create_app` / `pbs-api`)
- standalone worker startup (`pbs_api.worker:main` / `pbs-worker`)

So a normal service start applies pending migrations before serving work.

### Manual migration commands

Run from `services/api` (or pass the config path):

```bash
export PBS_DATABASE_URL=postgresql+psycopg://pbs:pbs@127.0.0.1:5432/pbs
alembic -c alembic.ini upgrade head
alembic -c alembic.ini current
alembic -c alembic.ini heads
```

Notes:

- `alembic.ini` contains a local default URL, but runtime/env uses `PBS_DATABASE_URL`.
- The initial migration is written to be safe for existing DBs (creates missing tables).

## Startup behavior

### API (`pbs-api`)

On startup the API:

1. Loads settings from environment.
2. Initializes `Database` and applies migrations to head.
3. Starts the in-process scan worker thread when `PBS_WORKER=1` (default).
4. If DB init/migration fails, the app still starts but stores the DB error;
   DB-backed endpoints return `503 Database unavailable: ...`.

The worker thread itself also logs job/scan failures and retries jobs (up to 3 attempts).

### Worker (`pbs-worker`)

The standalone worker:

1. Loads settings.
2. Initializes DB with `auto_migrate=True` (applies migrations).
3. Runs a readiness check (`db.readiness_status()`).
4. Exits non-zero if DB is unavailable or migrations are not at head.

This prevents job processing against an uninitialized/mismatched schema.

## Health and readiness checks

API endpoints:

- `GET /healthz` — liveness (process is up)
- `GET /readyz` — readiness: DB reachable **and** Alembic migrations at head (`200` / `503`)
- `GET /v1/health` — operator status summary (`db` + `migrations` details)
- `GET /metrics` — Prometheus-style operational metrics (request/job/upload counters + DB gauges)

Examples:

```bash
curl -sS http://127.0.0.1:8000/healthz
curl -sS http://127.0.0.1:8000/readyz
curl -sS http://127.0.0.1:8000/v1/health
```

Use `/readyz` for startup/readiness gating.

## Local development

### `run-local.sh` (recommended)

`./run-local.sh`:

- requires Python 3.12 and Node 20+
- requires an existing `.venv` (Python 3.12)
- installs/updates Python and web deps
- ensures local Postgres is running (Docker Compose, `infra/docker-compose.yml`)
- stops the Postgres container it started when the script exits (the `postgres_data` volume is kept), or adopts and cleans one left by an interrupted earlier run
- exports `PBS_DATABASE_URL` / `PBS_DATA_DIR` / API proxy vars
- starts API with `uvicorn --reload`
- waits for `GET /readyz` before starting the Next.js dev server

Logs: `var/api.log`, `var/web.log`.

Set `PBS_KEEP_POSTGRES_ON_EXIT=1` if you want the auto-started Postgres to keep running after `run-local.sh` exits (e.g. to query it between runs). 
Only containers for the dedicated Compose project (`pbs-local` by default) that this script started or adopted from an interrupted earlier run are removed; a Postgres you started yourself is never stopped.

### Manual (two terminals)

See `services/api/README.md` for the API/worker commands. Typical local DB URL:

```bash
export PBS_DATABASE_URL=postgresql+psycopg://pbs:pbs@127.0.0.1:5432/pbs
```

## Docker Compose

`infra/docker-compose.yml` runs:

- `postgres` (healthchecked with `pg_isready`)
- `api` (FastAPI; runs migrations on startup; healthcheck probes `/readyz`)
- `worker` (`pbs-worker`; depends on healthy Postgres + healthy API)
- `web` (Next.js)
- `caddy` (public entrypoint, default `http://localhost:8080`)

Caddy routes:

- `/v1/*`, `/healthz`, `/docs*`, `/openapi.json` -> `api:8000`
- everything else -> `web:3000`

(`/readyz` and `/metrics` are also proxied by Caddy for convenience; restrict `/metrics` at the proxy if exposing publicly.)

Useful commands:

```bash
cd infra
cp .env.example .env   # first time
docker compose up --build

docker compose ps
curl -sS http://localhost:8080/healthz
# readiness (API container/internal):
docker compose exec api python -c "import urllib.request; print(urllib.request.urlopen('http://localhost:8000/readyz').read().decode())"
```

For an end-to-end local verification (including migrations/readiness, scan processing, and Caddy routing), use:

```bash
./scripts/verify-docker-compose.sh
```
