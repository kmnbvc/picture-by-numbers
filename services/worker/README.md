# M0 spike — canvas scan feasibility

This package contains the runnable M0 spike described in the root `README.md`:
photo → rectify → segment regions → find digit tokens → recognize numbers →
measure accuracy against synthetic ground truth.

## Setup

Python 3.11+ (tested on 3.14). Install into a virtualenv or user site:

```bash
python3 -m pip install -e '.[dev]'
```

## Run

```bash
# 1. generate 10 degraded synthetic canvases with ground truth
pbs-spike synth --out data/synthetic --count 10 --seed 42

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
| `ocr.py` | pluggable OCR backend (RapidOCR here; PaddleOCR-compatible interface) |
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
- PaddleOCR has no Python 3.14 wheel in this environment, so `rapidocr_onnxruntime`
  is used behind the same `DigitOCR` interface. Swap the backend in M1.
- Token grouping uses a fixed DBSCAN epsilon tuned for the synthetic font size.
- `--quad-mode gt` exists only for diagnosis; the reported run uses detected quads.

## Next steps (M1)

1. Collect 30 real blank A4/A3 canvas photos across a few kits and lighting conditions.
2. Re-run with real ground truth; tune thresholds and OCR confidence cut-offs.
3. Build the review UI around low-confidence/unlabelled tokens rather than cluster labels.
4. Move `run_sample` behind the FastAPI job queue; persist regions, tokens and fills.
