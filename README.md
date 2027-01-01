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

1. **Capture** — phone camera or digital-template upload with advisory live/upload quality
   checks, an optional manual 4-corner quad override, and a zoomable review canvas.
2. **Rectify & segment** — perspective-correct the canvas (or use the manual quad),
   separate outlines from digits with dual-threshold Sauvola plus OCR label hints, and
   extract region polygons and a region-ID raster.
3. **Recognize** — group digits into number tokens, run whole-image OCR, shape clusters and
   batched crop OCR, and recover residual dark-core labels; regions needing manual
   correction are highlighted on the Scan status canvas for direct editing.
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
- **Hybrid OCR + shape clustering:** whole-image and batched crop OCR label tokens,
  residual dark-core labels are recovered, and shape clustering remains diagnostic only;
  ambiguous tokens and unlabelled regions are flagged for manual correction on the canvas.
- **RGB-encoded region-ID PNG:** O(1) tap hit-testing in the browser via `getImageData`.
- **Local disk for MVP:** fewer moving parts; swap in S3/R2 when scaling.

The implemented slice follows the same flow with PostgreSQL-backed jobs
(`FOR UPDATE SKIP LOCKED` claims), local files for the volume/S3 layer and the
Next.js web app as the primary UI.

## Tech stack

| Layer | Choice |
|---|---|
| Frontend | Next.js 16 + TypeScript, native Canvas API, `getUserMedia` |
| API | FastAPI + Pydantic v2 + SQLAlchemy 2 + Alembic |
| Worker | Python 3.12.x (pinned), OpenCV headless, scikit-image, NumPy, Shapely, scikit-learn, PaddleOCR, ONNX Runtime |
| Database | PostgreSQL 16 (`SKIP LOCKED` job queue) |
| Storage | Docker volume for MVP → S3/R2 later |
| Infra | Docker Compose (Caddy + web + api + worker + postgres) on 2 vCPU / 4 GB |
| Observability | Optional Sentry, structured JSON logs, Prometheus-style metrics |

## Scan pipeline

### 1. Capture gate (client)

Client-side quality check before upload (advisory; upload is still allowed): flags low
resolution (< 1600 px on the short/long source dimensions as captured), blur (low
edge-gradient variance), and possible glare (high bright-pixel ratio). A failed check shows
a warning and never blocks upload, so low-resolution digital templates remain usable. The
worker separately records Laplacian blur variance, glare fraction, and quad coverage in
`quality`.

Auto-detect handles camera photos and digital templates (preview-gutter crop, border-to-border
template, or validated photo quad). The UI's manual 4-corner editor is passed as a `quad` JSON
parameter; the worker honors it directly instead of falling back to auto-detection and records
`quality.quad_source = "manual"`. The Scan status review canvas includes zoom controls
(50%–400%, 25% steps, click the percentage to reset).

### 2. Rectification (worker)

Auto-detected quads try, in order: a product-preview gutter crop (canvas left of a legend),
a border-to-border full-frame template, then validated multi-threshold Canny contours for
camera photos. Flat templates fall back to the full frame. A supplied manual quad bypasses
detection. `getPerspectiveTransform` + `warpPerspective` produce a canonical raster (A4
1131×1600; A3 1600×2262 when the quad's top edge is at least 2600 px wide). Normalize
illumination with a local background divide followed by CLAHE.

### 3. Segmentation

Whole-image OCR runs first on the rectified canvas; high-confidence detections are passed as
optional label hints while segmenting.

1. Dual Sauvola thresholds (permissive weak mask + strong-ink mask) detect faint thin outlines.
2. Classify components topologically: compact, isolated, strong-ink components are digit
   candidates; glyph counters inside a candidate are ignored, while components bounding real
   cells, touching the outer frame, or spanning multiple regions stay outlines.
3. Re-classify with the border band cleared to recover labels touching the canvas edge.
4. Remove digit components from the line mask; close small gaps at outline endpoints only
   (not bright paper channels between nearby outlines).
5. For OCR hint boxes with no extracted digit component, erase the glyph core and re-segment
   only if the baseline free-space topology says erasing cannot merge two significant regions.
6. Filter digit candidates against the template's median glyph size and drop enclosed artifacts.
7. Invert and label free space with `connectedComponents`; discard regions below 24 px area or
   5 px in either dimension.
8. Vectorize with `findContours` + `approxPolyDP`.
9. Write an RGB-encoded region-ID PNG (`id = R | G<<8 | B<<16`) for hit-testing.

### 4. Recognition — hybrid OCR + shape clustering

1. Group digit components into 1–2 digit tokens by geometric pairing (comparable height,
   vertical alignment, bounded gap, and no outline crossing the pairing).
2. Match whole-image OCR detections to tokens by IoU; unmatched high-confidence detections
   become recovered tokens where they fall inside a region.
3. Normalize each crop (32×32, deskewed, contrast-normalized) and cluster by shape.
4. Run recognizer-only batched crop OCR (PaddleOCR) on tokens still unlabelled. Preprocessing
   is selected per box by glyph height: boxes ≤ 12 px use tight 1–2 px padding and Lanczos
   upscaling; taller labels use 4 px padding and cubic resampling.
5. Recover residual labels that never became isolated digit components: find dark-core glyph
   candidates, pair/merge adjacent single-digit tokens, OCR batched probes at high confidence,
   and dedupe to one label per region. Tokens carry `label_source` (`image_ocr`, `crop_ocr`,
   or `core_ocr`).
6. Leave unread tokens in the `0` review cluster; flag unlabelled regions with
   `needs_review`. The canvas supports direct token/region edits (the API also supports
   cluster/token/region label patches).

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
POST   /v1/projects/{id}/scans          multipart (+ optional quad query/form) → 202
GET    /v1/scans/{id}                   status, quality, counts
DELETE /v1/scans/{id}                   delete scan, template, and artifacts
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
| **M0 spike (done)** | Rectification + segmentation + token clustering on 10 synthetic canvases; 10/10 quads, 88/88 regions, 100% cluster purity on labelled tokens. PaddleOCR 3.7 is the OCR backend on the pinned Python 3.12 runtime. |
| **M1 slice (done)** | Python vertical slice: multipart upload, Postgres-backed async worker, cluster/token/region review, automatic random color assignment, template creation. The Next.js web app (`apps/web`) is the primary UI; see `services/api/README.md`. |
| **M1 production (done)** | Next.js web app + FastAPI/SQLAlchemy + Postgres/Alembic + Docker Compose; advisory capture gate, single-password auth, optional HTTPS cookie (`PBS_AUTH_COOKIE_SECURE`) |
| **M2 (weeks 2–3, done)** | Coloring canvas: select-by-number, apply color, fill canvas, clear, progress, persisted fills |
| **M3 (week 3–4)** | Golden-set tuning, capture guidance, UI polish, error handling |
| **Post-MVP** | Legend auto-scan, partially painted canvases, multi-photo stitching, export/share |

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Ambiguous digits / label errors (6/9, 3/8) | High-confidence OCR + review flags + token/region correction fallback |
| Broken outlines | Dual-threshold Sauvola, OCR hint cleanup with topology guard, gap closing; affected regions flagged for review |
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

You can use the [`scripts/run-local.sh`](scripts/run-local.sh) script as an alternative to the manual setup below — it starts the API with the in-process worker, waits for readiness, and then starts the Next.js dev server.

If you prefer the manual approach:

```bash
# terminal 1: API (+ in-process worker)
python3.12 -m pip install -e services/worker -e 'services/api[dev]'
.venv/bin/pbs-api   # http://127.0.0.1:8000
```

Digit parsing runs automatically with PaddleOCR; ambiguous or unreadable tokens go to manual review.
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
./scripts/run-tests.sh
# or: .venv/bin/python -m pytest services/worker/tests services/api/tests -q
```

The real PaddleOCR integration test is opt-in and skipped by default. Run it
with cached ONNX models via:

```bash
./scripts/run-tests.sh --integration
# equivalently: PBS_RUN_REAL_OCR_TESTS=1 pytest services/worker/tests -q -m integration
```
