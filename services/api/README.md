# M1 spike — scan vertical slice

A runnable end-to-end slice of the M1 roadmap: **upload → async worker → cluster
review → palette mapping → template creation**. It reuses the M0 CV pipeline
(`pbs_spike.scan.run_scan`) and adds persistence, a job queue and a small
no-build web UI.

The production stack in the root README (Next.js, Postgres, Konva) is *not* part
of this spike. SQLite and plain HTML/JS keep it runnable on one Python 3.12 host.

## Setup

From the repository root, with Python 3.12:

```bash
python3.12 -m pip install -e services/worker -e 'services/api[dev]'
```

## Run

```bash
# Web app + in-process worker (default OCR backend: PaddleOCR via pbs_spike)
pbs-api

# Fast demo with no OCR (all tokens go to the review bucket)
PBS_OCR_BACKEND=none pbs-api

# Or run the worker separately from the API
PBS_WORKER=0 pbs-api
pbs-worker
```

Open <http://127.0.0.1:8000>. The UI walks through five steps: upload, scan
status, cluster/token/region review, palette mapping and template preview.
Region review handles the cases where no labelled token lands inside a region.

Environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `PBS_DATA_DIR` | `<repo>/var` | SQLite database and uploaded/derived files |
| `PBS_OCR_BACKEND` | `auto` | `auto` (Paddle → fallback), `paddleocr`, `rapidocr`, or `none` |
| `PBS_WORKER` | `1` | Start the worker thread inside the API process |
| `PBS_POLL_INTERVAL` | `0.5` | Worker queue poll interval in seconds |
| `PBS_MAX_UPLOAD_BYTES` | `26214400` | Upload cap (25 MB) |
| `PBS_HOST` / `PBS_PORT` | `127.0.0.1` / `8000` | `pbs-api` bind address |

All state lives under `PBS_DATA_DIR`:

```
var/pbs.sqlite3
var/storage/scans/<id>/source.jpg, rectified.png, label.png, outline.png, tokens/*.png
var/storage/templates/<id>/label.png, outline.png, export.png
```

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | Liveness |
| `GET` | `/v1/palettes` | Fixed acrylic presets |
| `POST` | `/v1/projects` | Create a project |
| `GET` | `/v1/projects/{id}` | Project and its scans |
| `POST` | `/v1/projects/{id}/scans` | Multipart upload → `202` with a queued scan |
| `GET` | `/v1/scans/{id}` | Status, quality, region/review counts |
| `GET` | `/v1/scans/{id}/rectified.png` | Rectified canvas |
| `GET` | `/v1/scans/{id}/clusters` | Suggested numbers + review bucket |
| `PATCH` | `/v1/scans/{id}/clusters/{cid}` | `{label}` — label every token in the group |
| `GET` | `/v1/scans/{id}/tokens` | Token crops and labels |
| `PATCH` | `/v1/scans/{id}/tokens/{tid}` | `{label}` — fix one token |
| `GET` | `/v1/scans/{id}/regions` | Polygons, numbers, review flags, counts per number |
| `PATCH` | `/v1/scans/{id}/regions/{rid}` | `{label}` — manual region override |
| `GET/POST` | `/v1/scans/{id}/palette` | Current palette / save `paletteId` or custom `entries` |
| `POST` | `/v1/scans/{id}/finalize` | Create a template → `201` |
| `GET` | `/v1/templates/{id}` | Template metadata, palette and artifact URLs |
| `GET` | `/v1/templates/{id}/{label,outline,export}.png` | Template artifacts |

Interactive OpenAPI docs are at `/docs`.

### Conventions

- A **cluster id equals its current number**; `0` is the “needs review” bucket
  of tokens without a label. Applying a number to a cluster updates all of its
  tokens, then region numbers are recomputed by majority vote per region.
- Regions with no labelled token are flagged `needs_review`. A manual region
  correction is sticky: later cluster edits never overwrite it, and the old
  value is kept in `corrections`.
- Finalizing requires a saved palette covering every numbered region. The
  template's `label.png` keeps the RGB encoding `id = R | G<<8 | B<<16`;
  `export.png` is a colored preview built from that raster and the palette.

### Job queue

`POST` inserts a scan and a `jobs` row. The worker claims the oldest due job in a
`BEGIN IMMEDIATE` transaction (the SQLite stand-in for Postgres `SKIP LOCKED`),
runs `run_scan`, persists tokens/regions/artifacts and marks the job done. A
failed job is retried up to three attempts with exponential backoff before the
scan is marked `failed`; the error is surfaced by `GET /v1/scans/{id}`.

## Tests

```bash
cd services/api && ../../.venv/bin/pytest -q
# or from the repo root:
.venv/bin/python -m pytest services/worker/tests services/api/tests -q
```

The smoke test uses a small synthetic canvas and `PBS_OCR_BACKEND=none`, so it
does not download OCR models.

## Limitations

- No capture gate/corner dragging UI yet (M3); quad detection is the M0 detector.
- No Konva coloring canvas, fills, undo/redo or autosave (M2). The `fills` table
  exists but is unused.
- One worker thread (or one separate process) backed by SQLite; not the
  Postgres deployment described in the root README.
- Token crops are 32×32 normalized images upscaled for display; the review UI
  focuses on the unlabelled bucket rather than shape-cluster purity.
