# Picture by Numbers

Digitize a printed paint-by-numbers canvas into an interactive web coloring page.

> **Status:** M0 spike, the M1 scan slice, the M1 production port, and the M2 coloring canvas are implemented. See
> `services/worker/README.md` for the CV spike, `services/api/README.md` for the
> runnable upload → review → palette → template flow, `docs/migrations-and-startup.md`
> for the Compose/deployment runbook, and `artifacts/m0_report.md` for the latest M0 metrics.

## Overview

The app takes a photo of a blank printed paint-by-numbers canvas (A4/A3, 1–24 colors),
recognizes the number printed in every region, lets the user map each number to a fixed
acrylic paint color, and turns the result into an interactive canvas where regions are
filled by tapping.

### Flow

1. **Capture** — phone camera with live blur/glare/coverage checks and a manual 4-corner fallback.
2. **Rectify & segment** — perspective-correct the canvas, separate outlines from digits,
   extract region polygons and a region-ID raster.
3. **Recognize** — cluster digit crops by shape; the user confirms up to 24 clusters
   instead of hundreds of regions.
4. **Map palette** — assign a color from a fixed 24/36/48 acrylic preset to each number.
5. **Color** — tap regions to fill, "fill all with N", track progress, autosave.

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
| Palette | Fixed purchasable acrylic preset, manually mapped after scan |
| Canvas | A4/A3, 1–24 colors, blank printed canvas |
| Platform | Next.js web app, self-hosted, low volume |

## Architecture

```
┌─────────────────────────────────────┐
│ Next.js web app                     │
│ camera + quality gate + 4-corner    │
│ cluster review (≤24 labels)         │
│ palette mapping                     │
│ coloring canvas (Konva + raster)    │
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
- **Cluster-first recognition:** the user reviews ≤24 shape clusters rather than hundreds
  of individual regions.
- **RGB-encoded region-ID PNG:** O(1) tap hit-testing in the browser via `getImageData`.
- **Local disk for MVP:** fewer moving parts; swap in S3/R2 when scaling.

The implemented slice follows the same flow with PostgreSQL-backed jobs
(`FOR UPDATE SKIP LOCKED` claims), local files for the volume/S3 layer and the
Next.js web app as the primary UI.

## Tech stack

| Layer | Choice |
|---|---|
| Frontend | Next.js 15 + TypeScript, Tailwind + shadcn/ui, Konva, TanStack Query, `getUserMedia` |
| API | FastAPI + Pydantic v2 + SQLAlchemy 2 + Alembic |
| Worker | Python 3.12.x (pinned), OpenCV headless, scikit-image, NumPy, Shapely, scikit-learn, PaddleOCR, ONNX Runtime |
| Database | PostgreSQL 16 (JSONB, `SKIP LOCKED` job queue) |
| Storage | Docker volume for MVP → S3/R2 later |
| Infra | Docker Compose (Caddy + web + api + worker + postgres) on 2 vCPU / 4 GB |
| Observability | Sentry, structured JSON logs, golden-set regression script |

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
4. The user confirms ≤ 24 clusters; each confirmation labels every occurrence at once.
5. Flag low-purity clusters (e.g., merged 6/9, 3/8) for token-level review.

Expected auto-purity on clean scans: > 95%, reaching effectively 100% after a short
review. Corrections are persisted as training data.

### 5. Assign to regions

Point-in-polygon on the token centroid → region. Regions with no token or a
low-confidence cluster are marked `needs_review`.

### 6. Palette mapping

Show distinct numbers with counts and a representative crop; the user assigns a color
from a fixed acrylic preset (or a custom hex). Persist as a reusable palette ("my kit").
With K ≤ 24, this takes under a minute.

### 7. Interactive coloring

- Static outline/background layer plus a fill raster drawn with `Path2D` per region.
- Hit-test by sampling the downscaled label PNG at the tapped point.
- Render number labels only for unpainted, viewport-visible regions.
- Features: tap-fill, "fill all with N", per-color progress, undo/redo, pinch-zoom,
  debounced autosave.

## Data model

```
users(id, email, ...)
projects(id, user_id, title, created_at)
scans(id, project_id, source_key, status, quad, rectified_key,
      width, height, quality, error, created_at)
tokens(id, scan_id, bbox, crop_key, cluster_id, ocr_text, ocr_conf)
clusters(id, scan_id, label, size, medoid_key, purity)
regions(id, scan_id, number, confidence, polygon, area_px,
        centroid, raster_id, needs_review)
palettes(id, user_id, name, entries JSONB)       -- number → {hex, name}
templates(id, scan_id, palette_id, label_raster_key,
          outline_key, width, height, number_to_color JSONB)
fills(id, template_id, region_id, color_hex, updated_at)
corrections(id, region_id, old_number, new_number, created_at)
jobs(id, kind, ref_id, status, attempts, run_at, error)
```

## API

```
POST   /v1/projects
POST   /v1/projects/{id}/scans          multipart → 202
GET    /v1/scans/{id}                   status, quality, progress
GET    /v1/scans/{id}/clusters          crops, counts, suggested labels
PATCH  /v1/scans/{id}/clusters/{cid}    { label }
GET    /v1/scans/{id}/regions           polygons + numbers + flags
PATCH  /v1/scans/{id}/regions/{rid}     { number }
POST   /v1/scans/{id}/palette           { paletteId | entries }
POST   /v1/scans/{id}/finalize          → template
GET    /v1/templates/{id}               regions, palette, raster URLs
GET    /v1/templates/{id}/label.png     RGB-encoded region IDs
PUT    /v1/templates/{id}/fills         batch upsert deltas
GET    /v1/templates/{id}/export.png
```

## Performance targets

| Metric | Target |
|---|---|
| Rectify + segment | < 2 s |
| Cluster + OCR | < 6 s |
| Scan end-to-end (p95) | < 10 s on CPU |
| Coloring pan/zoom | 60 fps up to ~5k regions |
| Region fill | < 50 ms |
| Cluster purity (golden set) | > 95% |

## Deployment

- Docker Compose on one 2 vCPU / 4 GB VPS: `caddy`, `web`, `api`, `worker`, `postgres`.
- Uploads go through the API (multipart, ~25 MB cap); store on a mounted volume.
- Backups: `pg_dump` + volume snapshot.
- Auth: single-user password gate for MVP; Auth.js OAuth if multi-user is added.
- Sentry for errors; structured JSON logs.
- Golden set of 30 labeled canvas photos for regression testing.

## Roadmap

| Milestone | Scope |
|---|---|
| **M0 spike (done)** | Rectification + segmentation + token clustering on 10 synthetic canvases; 10/10 quads, 88/88 regions, 100% cluster purity on labelled tokens. PaddleOCR 3.7 is now the default backend on the pinned Python 3.12 runtime; RapidOCR is retained as an optional A/B backend. |
| **M1 slice (done)** | Python vertical slice: multipart upload, Postgres-backed async worker, cluster/token/region review, palette mapping, template creation. The Next.js web app (`apps/web`) is the primary UI; see `services/api/README.md`. |
| **M1 production (done)** | Next.js web app + FastAPI/SQLAlchemy + Postgres/Alembic + Docker Compose; advisory capture gate, single-password auth, optional HTTPS cookie (`PBS_AUTH_COOKIE_SECURE`) |
| **M2 (weeks 2–3, done)** | Coloring canvas: select-by-number, apply color, clear, progress, autosave |
| **M3 (week 3–4)** | Golden-set tuning, capture guidance, UI polish, error handling |
| **Post-MVP** | Legend auto-scan, partially painted canvases, multi-photo stitching, export/share |

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Cluster impurity (6/9, 3/8) | Purity warnings + token-level correction fallback |
| Broken outlines | Adaptive threshold, gap closing, watershed, manual split/merge |
| Tiny digits at A3 | Capture gate warns on low-resolution images; token crops are upscaled before OCR |
| Glare / wrinkles | Illumination normalization; optional TPS dewarp later |
| Raster memory | Downscaled RGB label PNG for hit-testing; full-res only for segmentation |
| Kit licensing | Personal-digitization terms; do not redistribute scanned kits |

## Planned repository layout

```
apps/web/          Next.js web app
services/api/      FastAPI
services/worker/   CV + OCR worker
packages/shared/   Generated API types
infra/             Compose, Caddy, migrations
```

## Development

### Local dev (API + web)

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
export PATH="/usr/lib/Qwen Code Desktop/runtime/qwen-code/node/bin:$PATH"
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
