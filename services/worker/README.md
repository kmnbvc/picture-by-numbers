# M0 spike — canvas scan feasibility

This package contains the runnable M0 spike described in the root `README.md`:
photo → rectify → segment regions → find digit tokens → recognize numbers →
measure accuracy against synthetic ground truth.

## Setup

Python 3.12.x is required (pinned by `.python-version` and `requires-python`).
Use a 3.12 interpreter to install into a virtualenv or user site:

```bash
python3.12 -m pip install -e '.[dev]'
```

The default backend is PaddleOCR 3.7 running on ONNX Runtime. `opencv-contrib-python`
is pinned to `4.10.0.84` because `paddlex[ocr-core]` requires that exact version, and
NumPy is capped at `<2.4` for the same reason. For RapidOCR A/B comparisons, install
the optional extra:

```bash
python3.12 -m pip install -e '.[dev,ab]'
```

## Run

```bash
# 1. generate 10 degraded synthetic canvases with ground truth
pbs-spike synth --out data/synthetic --count 10 --seed 42

# or pick exact region and color counts (--grid sets the seed layout instead of --regions)
pbs-spike synth --out data/custom --count 2 --regions 40 --colors 30

# 2. run the full pipeline and write artifacts/m0_report.md
pbs-spike run --data data/synthetic --out artifacts --ocr auto

# 3. unit tests
pytest -q
```

Without installation, prefix commands with `PYTHONPATH=src`.

Outputs:

- `data/synthetic/canvas_*.jpg` — photographed canvases (perspective, lighting, noise, JPEG)
- `data/synthetic/canvas_*.json` — ground-truth regions, token boxes and numbers
- `artifacts/m0_report.md` / `.json` — aggregate and per-sample metrics
- `artifacts/viz/canvas_*.png` — detected regions (coloured), tokens (cyan),
  recognized numbers (yellow) and ground truth (green)

## Modules

| Module | Role |
|---|---|
| `synth.py` | Voronoi region layout, printed numbers, photo degradation, ground truth |
| `rectify.py` | multi-threshold canvas corner detection, perspective warp, illumination normalization |
| `segment.py` | Sauvola binarization, line/digit component split, region polygons, RGB-encoded label raster |
| `recognize.py` | token grouping, 32×32 crop normalization, shape clustering, OCR label assignment |
| `ocr.py` | pluggable OCR backend (PaddleOCR default; optional RapidOCR for A/B) |
| `evaluate.py` | geometry, segmentation, token, cluster and region-number metrics |
| `visualize.py` | annotated overlays for eyeballing failures |
| `pipeline.py` / `cli.py` | end-to-end runner and command line |

## Findings from the 10-canvas synthetic run

| Metric | Result |
|---|---:|
| Quads detected | 10/10 |
| Quad IoU / corner error | 0.997 / 1.4 px |
| Regions detected / matched | 88/88 / 88/88 |
| Region mean IoU | 0.914 |
| Token precision / recall | 0.994 / 0.927 |
| Labelled-token purity / ARI | 1.000 / 1.000 |
| OCR accuracy on labelled clusters | 1.000 |
| Auto label coverage | 0.563 |
| Region number accuracy (labelled regions) | 1.000 |

### PaddleOCR A/B check

A scratch A/B run with PaddleOCR 3.7 on the ONNX engine and crop fallback disabled
raised auto label coverage from 0.563 to 0.990 while keeping OCR cluster accuracy at
1.000. It took ~407 s for 10 canvases versus ~161 s for RapidOCR, so latency remains
the main tuning target.

Key takeaways:

1. **Whole-image OCR is the workhorse.** Running OCR once on the rectified canvas
   and matching detections to token boxes gave 100% correct labels on every token
   it labelled. OCR on isolated 32×32 crops was unreliable.
2. **Shape clustering is diagnostic only.** Pure shape clusters had 0.66 purity on
   two-digit numbers (e.g. 11/12/13 merged), so labels must not be propagated from
   a cluster majority. Unread tokens are left for human review instead.
3. **Coverage, not accuracy, is the current bottleneck.** Only ~56% of tokens were
   auto-labelled; the review UI in M1 must handle the rest. The product assumption
   ("confirm ≤24 clusters") still holds, but the interaction should be framed as
   "confirm the suggested numbers, fix the blanks".
4. **Segmentation is solid on clean line art.** 88/88 regions with 0.91 mean IoU;
   min-area filtering and component classification need no further spike work.

## Limitations

- Canvases are synthetic and rendered with the same PIL/font pipeline. Real kits
  (different fonts, ink, canvas texture, glare, wrinkles, partially painted areas)
  are not covered — this spike answers "is the approach viable?", not "is it done?".
- M0 originally ran on Python 3.14, where PaddleOCR wheels were unavailable, so
  `rapidocr_onnxruntime` was used behind the same `DigitOCR` interface. The worker
  now pins Python 3.12 and uses PaddleOCR with the ONNX Runtime engine; the
  `paddle_static` engine is avoided because PaddlePaddle wheels require AVX support
  this host does not have. RapidOCR remains available via the `ab` extra.
- Token grouping uses a fixed DBSCAN epsilon tuned for the synthetic font size.
- `--quad-mode gt` exists only for diagnosis; the reported run uses detected quads.

## Implemented API flow

The M1/M2 slice is implemented in `services/api/README.md`: `run_scan` (this
package's API-friendly pipeline entry point) runs behind a FastAPI job queue,
with cluster/token/region review, random color assignment on finalize, template
creation and persistent coloring fills.

Remaining validation work:

1. Collect 30 real blank A4/A3 canvas photos across a few kits and lighting conditions.
2. Re-run with real ground truth; tune thresholds and OCR confidence cut-offs.
3. Verify the review UI on real scans; refine crop thumbnails and confidence cut-offs.
