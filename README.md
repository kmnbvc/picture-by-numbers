# Picture by Numbers

Digitize a printed paint-by-numbers canvas into an interactive web coloring page.

> **Status:** M0 spike, the M1 scan slice, the M1 production port, and the M2 coloring canvas are implemented. See
> `services/worker/README.md` for the CV spike, `services/api/README.md` for the
> runnable upload → canvas review/color → template → fills flow,
> `docs/migrations-and-startup.md`
> for the Compose/deployment runbook, and `artifacts/m0_report.md` for the latest M0 metrics.

## Overview

The app takes a photo of a blank printed paint-by-numbers canvas (A4/A3, 1–99 colors),
recognizes the number printed in every region, assigns a random color to each number
automatically, and turns the result into an interactive canvas where the user selects
a number and toggles its color on all matching regions.

### Flow

1. **Capture** — phone camera with live blur/glare/coverage checks and a manual 4-corner fallback.
2. **Rectify & segment** — perspective-correct the canvas, separate outlines from digits,
   extract region polygons and a region-ID raster.
3. **Recognize** — cluster digit crops by shape and read labels with OCR; regions needing
   manual correction are highlighted on the Scan status canvas for direct editing.
4. **Color** — switch the same canvas to coloring mode; select a region/number, apply its
   generated color to that number, fill or clear the canvas, and track progress.

### Non-goals (v1)

- Generating paint-by-numbers templates from arbitrary photos
- Automatically scanning kit legends
- Partially painted canvases
- Multi-photo stitching
- Print/PDF export
- Multi-user collaboration

## Decisions

| Area | Decision |
|---|---|
| Core flow | Scan / recognize only |
| Output | Interactive coloring web app |
| Colors | Generated randomly per number on finalize (distinct, spread across hues) |
| Canvas | A4/A3, 1–99 colors, blank printed canvas |
| Platform | Next.js web app, self-hosted, low volume |

## Architecture

```
┌─────────────────────────────────────┐
│ Next.js web app                     │
│ camera + quality gate + 4-corner    │
│ needs-review highlighting on canvas │
│ one canvas: number review ↔ coloring│
│ random colors on finalize           │
│ native canvas + label raster        │
└───────────────┬─────────────────────┘
                │ multipart upload / poll 1s
┌───────────────▼─────────────────────┐
│ FastAPI                             │
│ projects, scans, clusters, fills    │
│ Postgres job queue (SKIP LOCKED)    │
└───────┬─────────────────────┬───────┘
        │                     │
┌───────▼────────┐   ┌────────▼──────────────┐
│ PostgreSQL     │   │ Worker (Python)       │
│ scans, tokens, │   │ rectify → segment →   │
│ clusters,      │   │ cluster tokens → OCR  │
│ regions, fills │   │ → label raster        │
└────────────────┘   └────────┬──────────────┘
                              │
                     ┌────────▼────────┐
                     │ Local volume /  │
                     │ S3 (photos,     │
                     │ crops, rasters) │
                     └─────────────────┘
```

### Why these choices

- **Async worker:** segmentation + OCR takes 5–15 s on CPU — too long for an HTTP request.
- **Postgres job queue:** `SELECT … FOR UPDATE SKIP LOCKED` gives a reliable single worker
  with retries and no Redis.
- **Cluster-first recognition:** OCR suggests labels for ≤99 shape clusters; only regions
  flagged for manual correction are edited on the canvas.
- **RGB-encoded region-ID PNG:** O(1) tap hit-testing in the browser via `getImageData`.
- **Local disk for MVP:** fewer moving parts; swap in S3/R2 when scaling.

The implemented slice follows the same flow with PostgreSQL-backed jobs
(`FOR UPDATE SKIP LOCKED` claims), local files for the volume/S3 layer and the
Next.js web app as the primary UI.

## Tech stack

| Layer | Choice |
|---|---|
| Frontend | Next.js 15 + TypeScript, native Canvas API, `getUserMedia` |
| API | FastAPI + Pydantic v2 + SQLAlchemy 2 + Alembic |
| Worker | Python 3.12.x (pinned), OpenCV headless, scikit-image, NumPy, Shapely, scikit-learn, PaddleOCR, ONNX Runtime |
| Database | PostgreSQL 16 (`SKIP LOCKED` job queue) |
| Storage | Docker volume for MVP → S3/R2 later |
| Infra | Docker Compose (Caddy + web + api + worker + postgres) on 2 vCPU / 4 GB |
| Observability | Optional Sentry, structured JSON logs, Prometheus-style metrics |

## Scan pipeline

### 1. Capture gate (client)

Client-side quality check before upload (advisory; upload is still allowed): flags low
resolution (< 1600 px on the short/long source dimensions as captured), blur (low Laplacian
variance), and possible glare (high saturated-pixel ratio). Auto-detect is used on upload;
the UI also supports a manual 4-corner quad fallback/adjustment.

### 2. Rectification (worker)

Largest quadrilateral contour → `getPerspectiveTransform` + `warpPerspective` to a
canonical raster (A4 ≈ 2480×3508, A3 ≈ 3508×4961). Normalize illumination with a
large-kernel background estimate followed by CLAHE.

### 3. Segmentation

1. Sauvola / adaptive threshold → dark mask.
2. Classify components: long/thin/large → outlines; compact/small → digit candidates.
3. Remove digit components from the line mask; close small gaps.
4. Invert and label free space with `connectedComponents`; fill digit holes.
5. Watershed on the distance transform if outlines are broken.
6. Discard regions below a minimum area.
7. Vectorize with `findContours` + `approxPolyDP`.
8. Write an RGB-encoded region-ID PNG (`id = R | G<<8 | B<<16`) for hit-testing.

### 4. Recognition — cluster-first

A kit uses one font, so individual OCR is unnecessary:

1. Group digit components into number tokens by proximity.
2. Normalize each crop (32×32, deskewed, contrast-normalized) and cluster by shape.
3. OCR each cluster's medoid with PaddleOCR (digit whitelist) to suggest a label.
4. Suggest a label for each of the ≤ 99 clusters with PaddleOCR (digit whitelist).
5. Flag low-purity clusters (e.g., merged 6/9, 3/8) and unlabelled regions for correction
   on the canvas (the API also supports cluster/token/region label patches).

Expected auto-purity on clean scans: > 95%, reaching effectively 100% after a short
review. Corrections are persisted as training data.

### 5. Assign to regions

Point-in-polygon on the token centroid → region. Regions with no labelled token are marked
`needs_review` and highlighted in red on the Scan status canvas so the user can enter the
correct number directly.

### 6. Random color assignment

When the user finalizes a template, each distinct number gets a random, visually distinct
color (hue-spaced, randomized saturation/value) with no manual palette step.

### 7. Interactive coloring

- The Scan status canvas toggles between number review and coloring; in coloring mode a
  static outline/background layer plus colored polygons are drawn on a native canvas overlay.
- Hit-test by sampling the RGB-encoded label PNG at the clicked point.
- Render number labels on sufficiently large regions.
- Select a region to highlight every region with the same number.
- Toggle the selected number group between its generated color and clear, fill the whole
  canvas, or clear all fills.
- Track overall and per-number progress; fills are saved through the API and restored when
  the template is reopened.

## Data model

```
projects(id, title, created_at)
scans(id, project_id, source_key, source_name, status, quad_json,
      requested_quad_json, rectified_key, label_key, outline_key,
      width, height, quality_json, error, created_at, updated_at)
tokens(id, scan_id, token_no, bbox_json, crop_key, raster_id,
       suggestion, confidence, label_source, label, label_manual)
regions(id, scan_id, raster_id, number, polygon_json, centroid_json,
        bbox_json, area_px, needs_review, manual)
palettes(id, scan_id, name, entries_json, created_at)  -- number → {hex, name}
templates(id, scan_id, palette_id, label_key, outline_key, export_key,
          width, height, number_to_color_json, created_at)
fills(id, template_id, region_id, color_hex, updated_at)
corrections(id, region_id, old_number, new_number, created_at)
jobs(id, kind, ref_id, status, attempts, run_at, error,
     created_at, updated_at)
```

Clusters are derived from current token labels; there is no separate `clusters` table.

## API

```
GET    /v1/palettes                     fixed acrylic presets (legacy)
POST   /v1/projects
GET    /v1/projects
GET    /v1/projects/{id}                project and its scans
POST   /v1/projects/{id}/scans          multipart → 202
GET    /v1/scans/{id}                   status, quality, counts
GET    /v1/scans/{id}/{rectified,label,outline}.png
GET    /v1/scans/{id}/clusters          crops, counts, suggested labels
PATCH  /v1/scans/{id}/clusters/{cid}    { label }
GET    /v1/scans/{id}/tokens
PATCH  /v1/scans/{id}/tokens/{tid}      { label }
GET    /v1/scans/{id}/regions           polygons + numbers + flags
PATCH  /v1/scans/{id}/regions/{rid}     { number }
GET    /v1/scans/{id}/region-at?x=&y=   hit-test
GET/POST /v1/scans/{id}/palette         legacy palette (not used by finalize)
POST   /v1/scans/{id}/finalize          → template
GET    /v1/scans/{id}/template
GET    /v1/templates/{id}               regions, palette, fills, progress, URLs
GET    /v1/templates/{id}/fills
PUT    /v1/templates/{id}/fills         batch deltas (null color clears a fill)
DELETE /v1/templates/{id}/fills         clear all fills
GET    /v1/templates/{id}/{label,outline,export}.png
```

## Performance targets

| Metric | Target |
|---|---|
| Rectify + segment | < 2 s |
| Cluster + OCR | < 6 s |
| Scan end-to-end (p95) | < 10 s on CPU |
| Region fill | < 50 ms |
| Cluster purity (planned golden set) | > 95% |

## Deployment

- Docker Compose on one 2 vCPU / 4 GB VPS: `caddy`, `web`, `api`, `worker`, `postgres`.
- Uploads go through the API (multipart, ~25 MB cap); store on a mounted volume.
- Backups: `pg_dump` + volume snapshot.
- Auth: single-user password gate for MVP; Auth.js OAuth if multi-user is added.
- Optional Sentry for errors; structured JSON logs.
- Planned: golden set of 30 labeled canvas photos for regression testing.

## Roadmap

| Milestone | Scope |
|---|---|
| **M0 spike (done)** | Rectification + segmentation + token clustering on 10 synthetic canvases; 10/10 quads, 88/88 regions, 100% cluster purity on labelled tokens. PaddleOCR 3.7 is now the default backend on the pinned Python 3.12 runtime; RapidOCR is retained as an optional A/B backend. |
| **M1 slice (done)** | Python vertical slice: multipart upload, Postgres-backed async worker, cluster/token/region review, automatic random color assignment, template creation. The Next.js web app (`apps/web`) is the primary UI; see `services/api/README.md`. |
| **M1 production (done)** | Next.js web app + FastAPI/SQLAlchemy + Postgres/Alembic + Docker Compose; advisory capture gate, single-password auth, optional HTTPS cookie (`PBS_AUTH_COOKIE_SECURE`) |
| **M2 (weeks 2–3, done)** | Coloring canvas: select-by-number, apply color, fill canvas, clear, progress, persisted fills |
| **M3 (week 3–4)** | Golden-set tuning, capture guidance, UI polish, error handling |
| **Post-MVP** | Legend auto-scan, partially painted canvases, multi-photo stitching, export/share |

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Cluster impurity (6/9, 3/8) | Confidence/review flags + token-level correction fallback |
| Broken outlines | Adaptive threshold, gap closing, watershed; affected regions flagged for review |
| Tiny digits at A3 | Capture gate warns on low-resolution images; token crops are upscaled before OCR |
| Glare / wrinkles | Illumination normalization; optional TPS dewarp later |
| Raster memory | RGB-encoded label PNG for O(1) hit-testing; fills/numbers drawn as canvas overlays |
| Kit licensing | Personal-digitization terms; do not redistribute scanned kits |

## Repository layout

```
apps/web/              Next.js web app
services/api/          FastAPI + Alembic migrations
services/worker/       CV + OCR worker
packages/shared/       Shared API DTOs
infra/                 Compose + Caddy
```

## Development

### Local dev (API + web)

You can use the [`run-local.sh` script](run-local.sh) as an alternative to the manual setup below — it starts the API with the in-process worker, waits for readiness, and then starts the Next.js dev server.

If you prefer the manual approach:

```bash
# terminal 1: API (+ in-process worker)
python3.12 -m pip install -e services/worker -e 'services/api[dev]'
.venv/bin/pbs-api   # http://127.0.0.1:8000
```

`PBS_OCR_BACKEND=auto` (default) enables automatic digit parsing (PaddleOCR).
Use `PBS_OCR_BACKEND=none` for a fast demo where tokens go to manual review.
Run the worker separately with `PBS_WORKER=0 pbs-api` + `pbs-worker`.

```bash
# terminal 2: Next.js web (primary UI)
cd apps/web
NEXT_PUBLIC_API_BASE=http://127.0.0.1:8000 npm install
NEXT_PUBLIC_API_BASE=http://127.0.0.1:8000 npm run dev
```

Open <http://localhost:3000>. (The API also serves OpenAPI docs at `/docs`.)

### M1 production port (Docker Compose)

```bash
cd infra
cp .env.example .env
docker compose up --build
# open http://localhost:8080
```

This starts Caddy + Next.js web + FastAPI + worker + Postgres. The API uses
Postgres via `PBS_DATABASE_URL` (required). Set `PBS_AUTH_PASSWORD` to enable the
single-password gate; for HTTPS deployments also set `PBS_AUTH_COOKIE_SECURE=1` so
the auth cookie is marked `Secure` (see `infra/.env.example`).

Operational details (migrations, startup order, health/readiness checks, local/Compose runbook): see
[`docs/migrations-and-startup.md`](docs/migrations-and-startup.md).



### Tests

```bash
.venv/bin/python -m pytest services/worker/tests services/api/tests -q
```
