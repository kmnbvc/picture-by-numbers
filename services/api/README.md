# Picture by Numbers API

FastAPI service for the scan and coloring flow: **upload → async worker →
cluster/token/region review → random color assignment on finalize → template creation → fills**.
It reuses the M0 CV pipeline (`pbs_spike.scan.run_scan`) and adds persistence, a
job queue, and the API used by the Next.js web app (`apps/web`).

The API uses **PostgreSQL** for persistence (configured via `PBS_DATABASE_URL`).


## Setup

From the repository root, with Python 3.12:

```bash
python3.12 -m pip install -e services/worker -e 'services/api[dev]'
```

## Run

Start a Postgres (for example the one from `infra/docker-compose.yml`), then:

```bash
export PBS_DATABASE_URL=postgresql+psycopg://pbs:pbs@127.0.0.1:5432/pbs

# API + in-process worker (default OCR backend: PaddleOCR via pbs_spike)
pbs-api

# Fast demo with no OCR (all tokens go to the review bucket)
PBS_OCR_BACKEND=none pbs-api

# Or run the worker separately from the API
PBS_WORKER=0 pbs-api
pbs-worker
```

The API listens on <http://127.0.0.1:8000> (`/docs` for OpenAPI). Use the Next.js
web app in `apps/web` as the UI (or the Docker Compose stack in `infra/`).

Environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `PBS_DATABASE_URL` | *(required)* | PostgreSQL connection URL (`postgresql+psycopg://...`) |
| `PBS_DATA_DIR` | `<repo>/var` | Uploaded/derived files (storage) |
| `PBS_OCR_BACKEND` | `auto` | `auto` (Paddle → fallback), `paddleocr`, `rapidocr`, or `none` |
| `PBS_WORKER` | `1` | Start the worker thread inside the API process |
| `PBS_POLL_INTERVAL` | `0.5` | Worker queue poll interval in seconds |
| `PBS_MAX_UPLOAD_BYTES` | `26214400` | Upload cap (25 MB) |
| `PBS_AUTH_PASSWORD` | *(empty)* | Optional single-password gate (empty disables auth) |
| `PBS_AUTH_COOKIE_SECURE` | `0` | Set to `1` when served over HTTPS so the auth cookie is marked `Secure` |
| `PBS_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | CORS allowlist (needed only for direct cross-origin browser API calls) |
| `PBS_HOST` / `PBS_PORT` | `127.0.0.1` / `8000` | `pbs-api` bind address |
| `PBS_LOG_LEVEL` | `INFO` | Log level for API/worker |
| `PBS_LOG_FORMAT` | `json` | `json` (structured) or `plain` |
| `PBS_SENTRY_DSN` | *(empty)* | Optional Sentry DSN (enables error/trace/log reporting with the installed SDK) |
| `PBS_SENTRY_ENVIRONMENT` | *(empty)* | Sentry environment tag (`local`/`dev` uses 100% traces; other values use 10%) |
| `PBS_SENTRY_RELEASE` | *(empty)* | Sentry release tag |

All file state lives under `PBS_DATA_DIR`:

```
var/storage/scans/<id>/source.jpg, rectified.png, label.png, outline.png, tokens/*.png
var/storage/templates/<id>/label.png, outline.png, export.png
```

## Observability

- **Structured logs**: API and worker emit JSON logs by default (`PBS_LOG_FORMAT=json`) with request/job fields (`request_id`, `scan_id`, `job_id`, status, duration).
- **Sentry (optional)**: set `PBS_SENTRY_DSN` to enable errors, request/job traces, and structured logs in Sentry. PII and request bodies are excluded via `data_collection`.
- **Metrics**: `GET /metrics` exposes Prometheus-style counters/gauges (HTTP request totals/latency, upload bytes/rejections, scan job outcomes, and DB-derived scan/job/template gauges). Optional Prometheus + Grafana overlay: see `docs/monitoring.md`.
- **Request IDs**: API responses include `X-Request-ID` (or use the incoming `X-Request-ID` header) to correlate logs.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | Liveness |
| `GET` | `/readyz` | Readiness (DB + migrations) |
| `GET` | `/metrics` | Prometheus-style operational metrics |
| `GET` | `/v1/palettes` | Fixed acrylic presets (legacy) |
| `POST` | `/v1/projects` | Create a project |
| `GET` | `/v1/projects/{id}` | Project and its scans |
| `POST` | `/v1/projects/{id}/scans` | Multipart upload (optional `quad` JSON query or form field) → `202` with a queued scan |
| `GET` | `/v1/scans/{id}` | Status, advisory quality (`quad_source`), region/review counts |
| `DELETE` | `/v1/scans/{id}` | Delete scan, its template/fills, and stored artifacts |
| `GET` | `/v1/scans/{id}/rectified.png` | Rectified canvas |
| `GET` | `/v1/scans/{id}/clusters` | Suggested numbers + review bucket |
| `PATCH` | `/v1/scans/{id}/clusters/{cid}` | `{label}` — label every token in the group |
| `GET` | `/v1/scans/{id}/tokens` | Token crops and labels |
| `PATCH` | `/v1/scans/{id}/tokens/{tid}` | `{label}` — fix one token |
| `GET` | `/v1/scans/{id}/regions` | Polygons, numbers, review flags, counts per number |
| `PATCH` | `/v1/scans/{id}/regions/{rid}` | `{label}` — manual region override |
| `GET/POST` | `/v1/scans/{id}/palette` | Legacy palette read/save (not used by finalize) |
| `POST` | `/v1/scans/{id}/finalize` | Create a template with random colors → `201` |
| `GET` | `/v1/templates/{id}` | Template metadata, generated colors, fills, progress and artifact URLs |
| `GET` | `/v1/templates/{id}/fills` | Current fills and progress |
| `PUT` | `/v1/templates/{id}/fills` | Batch deltas (`{fills:[{region_id,color_hex}]}`); `color_hex: null` clears a region's fill |
| `DELETE` | `/v1/templates/{id}/fills` | Clear all fills for a template |
| `GET` | `/v1/templates/{id}/{label,outline,export}.png` | Template artifacts |

Interactive OpenAPI docs are at `/docs`.

### Conventions

- **Upload quality is advisory.** The web client checks resolution, blur, and glare
  before upload and warns on low quality, but never blocks upload; the worker records
  rectification/quality metrics on the scan.
- **Manual quad override.** `POST /v1/projects/{id}/scans` accepts an optional `quad`
  JSON array of four `[x, y]` (or `{x, y}`) source-image points, in either the query
  string (`?quad=<json>`, takes precedence) or multipart form field `quad`. The worker
  skips auto-detection, warps from those corners, and records
  `quality.quad_source = "manual"` (`"auto"` otherwise).
- A **cluster id equals its current number**; `0` is the “needs review” bucket
  of tokens without a label. Applying a number to a cluster updates all of its
  tokens, then region numbers are recomputed by majority vote per region.
- Regions with no labelled token are flagged `needs_review`. A manual region
  correction is sticky: later cluster edits never overwrite it, and the old
  value is kept in `corrections`.
- Finalizing requires every region to have a number; colors are then generated
  randomly (distinct, hue-spaced) and stored in `number_to_color`. The template's
  `label.png` keeps the RGB encoding `id = R | G<<8 | B<<16`; `export.png` is a
  colored preview built from that raster and the generated colors.

### Job queue

`POST` inserts a scan and a `jobs` row. The worker claims the oldest due job
using Postgres row locking (`FOR UPDATE SKIP LOCKED`), runs `run_scan`, persists
tokens/regions/artifacts and marks the job done. A failed job is retried up to
three attempts with exponential backoff before the scan is marked `failed`; the
error is surfaced by `GET /v1/scans/{id}`.

## Tests

```bash
cd services/api && ../../.venv/bin/pytest -q
# or from the repo root:
.venv/bin/python -m pytest services/worker/tests services/api/tests -q
```

Tests use [testcontainers](https://testcontainers-python.readthedocs.io/) to
start a real PostgreSQL container automatically (Docker must be available). The
smoke test uses a small synthetic canvas and `PBS_OCR_BACKEND=none`, so it does
not download OCR models.

## Limitations

- Fills are persisted by the M2 endpoints documented above; the interactive coloring UI lives in `apps/web`.
- Token crops are 32×32 normalized images upscaled for display. The scan review canvas
  supports 50%–400% zoom and manual quad adjustment, but ambiguous labels from dense
  or low-resolution templates still need manual review.
- Whole-image plus batched crop OCR is CPU-heavy; avoid running concurrent scans on
  small hosts.
