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
| `rectify.py` | preview-gutter / full-frame template / validated Canny quad detection, perspective warp, illumination normalization |
| `segment.py` | dual-threshold Sauvola binarization, topology-aware line/digit split, border-digit recovery, OCR-hint cleanup, region polygons, RGB-encoded label raster |
| `recognize.py` | geometric 1–2 digit token grouping, 32×32 crop normalization, shape clustering, whole-image / batched-crop / residual-core OCR assignment |
| `ocr.py` | pluggable OCR backend (PaddleOCR default; optional RapidOCR for A/B) with batched recognizer-only crop OCR and adaptive dense padding |
| `scan.py` | API-friendly scan runner: auto/manual quad, OCR-before-segment hints, artifact writing and serializable result |
| `evaluate.py` | geometry, segmentation, token, cluster and region-number metrics |
| `visualize.py` | annotated overlays for eyeballing failures |
| `pipeline.py` / `cli.py` | end-to-end runner and command line (passes whole-image OCR detections as segmentation hints) |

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

Key takeaways (M0 baseline):

1. **Whole-image OCR is the workhorse.** Running OCR once on the rectified canvas
   and matching detections to token boxes gave 100% correct labels on every token
   it labelled. OCR on isolated 32×32 crops was unreliable; the current pipeline
   instead runs recognizer-only OCR on original-grayscale label crops in batches.
2. **Shape clustering is diagnostic only.** Pure shape clusters had 0.66 purity on
   two-digit numbers (e.g. 11/12/13 merged), so labels are not propagated from a
   cluster majority. Unread tokens are left for human review instead.
3. **Coverage was the M0 bottleneck.** Only ~56% of synthetic tokens were
   auto-labelled at M0. The API pipeline now adds unmatched high-confidence
   whole-image detections, batched crop OCR, and residual dark-core label recovery;
   difficult or dense templates still route ambiguous tokens to review.
4. **Real templates required more than clean-line segmentation.** Faint/thin
   outlines, labels touching the frame, glyph counters, and dense low-resolution
   glyphs needed dual-threshold Sauvola, topology-aware label-hint cleanup, border
   digit recovery, adaptive glyph-size filtering, and dense crop preprocessing.

### Post-M0 real-template hardening

- **Quads:** preview-gutter crop (canvas left of a legend), border-to-border
  full-frame template, validated multi-threshold Canny photo quad, and flat-template
  full-frame fallback. A manual 4-corner quad is honored directly by `run_scan`.
- **Segmentation:** dual Sauvola masks (weak/strong), topology-based component
  classification, border-band digit recovery, median glyph-size filtering, and
  OCR-hinted glyph-core erase + re-segment only when the erase does not merge
  significant regions. Minimum region area is 24 px (minimum dimension 5 px); the
  synthetic benchmark keeps its own 2500 px filter for ground-truth matching.
- **Recognition:** whole-image OCR detections drive segmentation hints and token
  matching; unmatched high-confidence boxes recover missed labels; unread tokens
  use batched crop OCR (tight 1–2 px padding + Lanczos for dense glyphs whose batch
  median height is ≤12 px, otherwise 4 px padding + cubic resampling); residual
  dark-core candidates are paired/grouped, OCR'd in batches at high confidence, and
  deduped per region.
- **Provenance and review:** tokens record `label_source` (`image_ocr`, `crop_ocr`,
  or `core_ocr`); unread tokens stay unlabelled (`cluster = -1` in the worker, and
  grouped into the API's `0` review cluster).
- **Real-template previews:** validated on cached sample templates (girl with a
  pearl, impression sunrise, starry night, 101288172) covering dense low-resolution
  labels and border-touching regions; most residual-core labels were visually
  valid, with a few suspicious reads intentionally left for human review rather
  than tightening thresholds without ground truth.

The API worker records `quality.quad_source` (`"manual"` when a quad was supplied,
otherwise `"auto"`) alongside rectification blur/glare/coverage metrics.

## Limitations

- The 10-canvas synthetic benchmark is still the only dataset with ground truth.
  Real-template hardening was validated on a small set of preview images, not a
  labeled 30-photo golden set; different fonts, ink, glare, and wrinkles can still
  produce missed or misread labels.
- M0 originally ran on Python 3.14, where PaddleOCR wheels were unavailable, so
  `rapidocr_onnxruntime` was used behind the same `DigitOCR` interface. The worker
  now pins Python 3.12 and uses PaddleOCR with the ONNX Runtime engine; the
  `paddle_static` engine is avoided because PaddlePaddle wheels require AVX support
  this host does not have. RapidOCR remains available via the `ab` extra.
- Geometric 1–2 digit token grouping assumes labels of roughly uniform height;
  very dense or irregular labels may need region/token review.
- PaddleOCR whole-image plus batched crop recognition is CPU-heavy; full-suite
  real-template runs are slow and should not be launched concurrently on small hosts.
- `--quad-mode gt` exists only for diagnosis; the reported M0 run uses detected quads.

## Implemented API flow

The M1/M2 slice is implemented in `services/api/README.md`: `run_scan` (this
package's API-friendly pipeline entry point) runs behind a FastAPI job queue,
with cluster/token/region review, random color assignment on finalize, template
creation and persistent coloring fills. Uploads may include an optional manual
quad; otherwise auto-detection runs.

Remaining validation work:

1. Collect 30 real blank A4/A3 canvas photos across a few kits and lighting conditions.
2. Re-run with real ground truth; tune thresholds and OCR confidence cut-offs.
3. Verify the review UI on real scans; refine crop thumbnails and confidence cut-offs.
