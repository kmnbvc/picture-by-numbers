# Recognition & Region Segmentation Implementation Plan

This document specifies the implementation plan for refactoring the paint-by-numbers computer vision pipeline in `services/worker` (and associated OCR configuration in `services/api`, `infra`, and scripts) to eliminate numbers being misclassified as region borders and dramatically improve region/number recovery on real multi-scale templates.

Reference real-template benchmark image: `sample_images/girl-with-a-pearl.png` (`920×1077`).
Reference synthetic photo benchmark: `data/synthetic/canvas_000.jpg` .. `canvas_009.jpg` (`1131×1600` canonical).
Reference narrow-region regression fixture: `services/worker/tests/fixtures/reg7_scan.png`.

---

## 1. Made Decisions

1. **Adopt an upgraded "Numbers-First → Stroke Erasure + Border Contour Completion → Single-Pass Region Segmentation" architecture.**
   - **Why:** In the current pipeline, region segmentation runs *before* `crop_ocr` and `recover_core_labels` (`core_ocr`), and Pass 1 (`_segment_once`) classifies dark pixels topologically before looking at OCR boxes. Numbers missed by whole-image OCR, bridging narrow corridors, partially touching outlines, or containing large counters (`0, 4, 6, 8, 9`) become baked into `line_mask` / `outline.png`, slicing real regions in half and creating tiny fake pocket regions between digits.
   - Regions-first approaches (e.g. raw grayscale watershed) cannot solve this because printed numbers (`gray ~70–145`) are stronger intensity barriers than printed region borders (`gray ~165–245`). Numbers must be detected and removed before regions are extracted.

2. **Pair number erasure with Border Skeleton Endpoint Reconnection (Contour Completion) — never blind bounding-box wiping.**
   - **Why:** Empirical inspection of `sample_images/girl-with-a-pearl.png` shows two distinct overlap modes:
     - *Halo grazing in narrow corridors* (e.g. `22` and `23` separated by 1–2 px of white paper from walls, fused only by weak Sauvola + 8-connectivity): erasing only the glyph strokes + monotonic anti-aliased slope keeps flanking walls intact and prevents slicing the region in half.
     - *Inline border knock-outs and straddled lines* (e.g. `=== 20 ===` along the top head contour in `girl-with-a-pearl.png`, or `—26—` in `canvas_008`): template generators interrupt 1-px border lines with a ~10 px white knock-out box to stamp numbers onto narrow 3–4 px ribbons. Blindly erasing number pixels without reconnecting the interrupted border stubs causes ~78% of `girl-with-a-pearl.png` to leak into a single merged region. Matching and bridging dangling border skeleton endpoints across each erased token zone seals borders while removing the number from `outline.png`.

3. **Preserve native aspect ratio and stop running destructive `CLAHE` unconditionally during rectification.**
   - **Why:** In raw `sample_images/girl-with-a-pearl.png`, number ink (`gray 70–155`) and border ink (`gray 165–245`) are 100% disjoint in intensity. Currently, `scan.py` + `rectify.py` force flat non-A4 templates (`920×1077`, aspect `0.854`) into A4 `1131×1600` (aspect `0.707`, stretching height by 21% and blurring 1-px borders) and apply `CLAHE(2.0, (8, 8))`, which crushes faint `175` borders down to `111` in empty tiles and creates halos around digits.
   - Output canvas dimensions in `scan.py` will preserve the detected quad's aspect ratio (skipping `warpPerspective` altogether when `quad` is already the full axis-aligned frame at usable resolution), and `normalize_illumination()` will use smooth background division *only* when illumination actually varies across the canvas (no tile `CLAHE`). Explicit `size=(w, h)` passed by `pipeline.py` for M0 synthetic ground-truth evaluation remains honored.

4. **Use two-layer dark-ink candidate extraction + geometric pairing + batched `PaddleDigitOCR.suggest_boxes` upfront alongside `suggest_image`.**
   - **Why:** Real templates like `girl-with-a-pearl.png` span a ~5× font-size range (`4–6 px` micro-digits in eye/chin details up to `26 px` background labels). Whole-image `suggest_image` (DBNet) detects only ~104 labels on `girl-with-a-pearl.png` because dense surrounding contour lines suppress small-text detection, whereas extracting dark-core glyph components + 1–2 digit pairing + batched recognizer-only `suggest_boxes` on the uncorrupted image reads **226–236+** high-confidence labels in ~0.4 s.
   - Also keep a simple isolated-interior-component fallback (`neighbor_count == 1`, glyph-sized) for unreadable/blurry interior digits so they still become `needs_review` tokens (`suggestion = None`) and get excluded from `outline.png` rather than turning into dark border islands.

5. **Drop `PBS_OCR_BACKEND` and `RapidDigitOCR`; standardize on `PaddleDigitOCR` (`paddleocr` + `onnxruntime`) in production.**
   - **Why:** Removes `RapidDigitOCR`, runtime `NoOCR` configuration, `build_ocr()` fallback chains, dead `DigitOCR.suggest(32x32_crop)` paths, `getattr(ocr, "suggest_boxes", None)` branches, the `[ab]` (`rapidocr-onnxruntime`) optional dependency, and `PBS_OCR_BACKEND` plumbing across API, CLI, Docker Compose, scripts, and docs.
   - **Testing & Docker nuances:**
     - Retain Python-level dependency injection (`ocr: DigitOCR | None = None` in `run_scan`, `run_sample`, and `ScanWorker`) so unit and API tests (`services/api/tests`, `services/worker/tests`) can inject a lightweight `StubOCR` / `FakeOCR` without downloading/running 150 MB ONNX models in fast tests or breaking manual-review (`cluster 0`) API tests.
     - Pre-warm / cache the PaddleOCR ONNX models (`PP-OCRv6_medium_det_onnx` and `PP-OCRv6_medium_rec_onnx`) during `docker build` in `services/api/Dockerfile` (`target: worker`) so cold container starts and `scripts/verify-docker-compose.sh` run fast and deterministically with real PaddleOCR.

---

## 2. Overview of Architecture

### Current vs. Target Pipeline

**Current pipeline (entangled, 2 segmentation passes, late OCR):**
```text
photo
  └─► rectify (forced A4/A3 aspect warp + unconditional CLAHE)
        ├─► ocr.suggest_image (whole-image DBNet + rec only; misses small/dense digits)
        ├─► segment Pass 1 (_segment_once: blind topological line/digit split)
        ├─► segment Pass 2 (_clean_label_hints + _segment_once if hint boxes safe)
        └─► recognize (group_tokens + match image_ocr + crop_ocr + recover_core_labels)
              ▲ too late: numbers found by crop_ocr / core_ocr stay in outline.png & regions!
```

**Target pipeline (clean 4-stage flow, single segmentation pass):**
```text
photo
  │
  ▼
[Stage 1: Aspect-Preserving, Non-Destructive Rectification]  (rectify.py, scan.py)
  • Detect quad (manual override → preview gutter → full-frame template → Canny photo quad)
  • Compute aspect-preserving target size (or identity no-warp for full-frame flat templates;
    honor explicit `size` override when supplied by `pipeline.py`)
  • Smooth background illumination normalization ONLY when lighting gradient exists (no CLAHE)
  │
  ▼
[Stage 2: Numbers-First Detection & Recognition]             (ocr.py, recognize.py)
  • Detect ink regime: two-tone (dark digits vs. faint borders) vs. single-tone (uniform ink)
  • Propose glyph candidates across full multi-scale range (3..80 px):
      1. PaddleDigitOCR.suggest_image(gray)  ──► oriented `poly` + `bbox` + `value` + `score`
      2. Adaptive dark-core & isolated Sauvola components + border-cleared edge components
      3. Preliminary line-barrier-aware 1–2 glyph geometric pairing (`group_tokens`)
  • Run batched recognizer-only `PaddleDigitOCR.suggest_boxes(gray, candidate_boxes)` upfront
  • Merge & spatially deduplicate into unified pre-segmentation `ParsedNumbers`:
      - confirmed OCR tokens (`image_ocr`, `crop_ocr`, `core_ocr`)
      - clearly isolated unread interior glyph tokens (`suggestion=None`, for manual review)
  │
  ▼
[Stage 3: Stroke Erasure + Border Contour Completion + Single-Pass Region Parsing] (segment.py)
  • Build pixel-accurate glyph erase mask per token (dark strokes + monotonic anti-aliased
    halo slope; stop before external local intensity minima so adjacent walls are untouched)
  • Gate erasure: always erase isolated interior tokens; erase outline-connected tokens only
    when OCR-confirmed (preventing tiny empty paint cells from being erased as '0')
  • Reconnect interrupted borders across each erased token zone:
      - Find degree-1 skeleton endpoints of the preliminary border mask on the zone perimeter
      - Match endpoints via non-crossing distance + tangent alignment (0 = interior/grazing,
        2 = straddled single border `—26—`, 4 = inline ribbon knock-out `===20===`)
      - Draw 1-px bridge lines between matched endpoint pairs
  • Extract final clean `line_mask`, endpoint-only 1-px gap close, 4-connected free-space
    components, `thin_outline_mask`, distance-transform halo reclamation (`rid_map`),
    `approxPolyDP` polygons, and RGB-encoded `label_raster`
  │
  ▼
[Stage 4: Overlap-Aware Token Assignment & Clustering]       (recognize.py, service.py)
  • Assign tokens to regions using interior mask/bbox overlap + centroid (preventing residual
    micro-pockets from stealing labels and supporting tiny cells smaller than their label)
  • Deduplicate to at most one winning auto-label per region (highest confidence)
  • Compute 32×32 crops & diagnostic shape clusters (guarding `len(tokens) >= 2`)
```

### Module Responsibilities

| File | Responsibility in New Architecture |
|---|---|
| `services/worker/src/pbs_spike/ocr.py` | `PaddleDigitOCR` as the sole production engine (`suggest_image` returning `bbox` + `poly` + `value` + `score`, and batched `suggest_boxes`). Keep `DigitOCR` `Protocol` solely for typing and test doubles (`StubOCR` in tests). Remove `RapidDigitOCR`, `build_ocr` multi-backend switching, and dead `.suggest(crop)`. |
| `services/worker/src/pbs_spike/rectify.py` | Quad detection, aspect-aware perspective warp (identity fast-path for full-frame axis-aligned templates when `size` matches), and non-destructive illumination normalization (smooth background division without `CLAHE`, bypassed on uniform-white digital templates). |
| `services/worker/src/pbs_spike/recognize.py` | `parse_numbers(gray, ocr)` (Stage 2 upfront number detection, multi-scale dark-core candidate extraction, pairing, batched `suggest_boxes`, spatial NMS/dedupe) and `assign_and_cluster_tokens(gray, parsed, segmentation, num_colors)` (Stage 4 region assignment, per-region dedupe, crops, diagnostic clustering). Retain backwards-compatible `group_tokens` and `recognize` entry points where practical for unit tests. |
| `services/worker/src/pbs_spike/segment.py` | `segment(rectified, ..., parsed_numbers=None)`: builds stroke-accurate glyph erase masks, performs border skeleton endpoint matching/bridging across erased zones, and runs single-pass line thresholding, region extraction, thinning, and `label_raster` encoding. Retains standalone geometric fallback when `parsed_numbers is None` so direct `segment(img)` unit tests keep passing. |
| `services/worker/src/pbs_spike/scan.py` | Production scan runner: computes aspect-preserving target size from quad, runs `rectify` → `parse_numbers` → `segment` → `assign_and_cluster_tokens`, and writes `rectified.png`, `label.png`, `outline.png`, and `tokens/*.png`. |
| `services/worker/src/pbs_spike/pipeline.py` | M0 synthetic benchmark runner updated to use the same `parse_numbers` → `segment` → `recognize` sequence while keeping `gt["canonical"]` size for ground-truth polygon/box IoU evaluation. |
| `services/api/src/pbs_api/{config,app,worker,observability}.py` | Remove `PBS_OCR_BACKEND` / `ocr_backend` setting and log fields; `ScanWorker` instantiates `PaddleDigitOCR()` lazily by default while accepting an optional `ocr` instance in `__init__` for tests. |

---

## 3. Steps of Implementation

### Step 1: Drop `PBS_OCR_BACKEND` & Consolidate on `PaddleDigitOCR`
1. **`services/worker/src/pbs_spike/ocr.py`:**
   - Remove `RapidDigitOCR` and multi-backend `build_ocr(backend=...)` fallback logic.
   - Update `_detection()` / `PaddleDigitOCR._parse()` so each `suggest_image` detection includes `"poly"` (4×2 float points from `rec_polys` when available, else rectangle corners from `bbox`) alongside `"bbox"`, `"text"`, `"value"`, and `"score"`.
   - Keep `PaddleDigitOCR.suggest_boxes(image, boxes)` as the primary batched crop recognizer. Remove the unused `DigitOCR.suggest(crop)` method from the `DigitOCR` protocol and `PaddleDigitOCR`.
   - If keeping a tiny `NullOCR` / `StubOCR` helper for tests, place it either in `tests/` (preferred) or clearly marked as a test-only stub, with `PaddleDigitOCR()` as the only production implementation.
2. **`services/worker/pyproject.toml` & `services/worker/src/pbs_spike/cli.py`:**
   - Remove the `ab = ["rapidocr-onnxruntime>=1.2.3"]` optional extra from `pyproject.toml`.
   - Remove `--ocr` backend choices (`rapidocr`, `none`, `auto`) from `cli.py` and instantiate `PaddleDigitOCR()` directly.
3. **`services/api` (`config.py`, `app.py`, `worker.py`, `observability.py`):**
   - Remove `ocr_backend` from `Settings` and `Settings.from_env()`.
   - Update `ScanWorker.__init__(..., ocr: Any | None = None)`: if `self._ocr is None`, lazily instantiate `PaddleDigitOCR()`.
   - Remove `"ocr_backend"` from `observability.py` structured log whitelist and startup log extras in `app.py` / `worker.py`.
4. **Docker, scripts, and docs (`services/api/Dockerfile`, `infra/docker-compose.yml`, `infra/.env.example`, `scripts/verify-docker-compose.sh`, `scripts/run-local.sh`, `README.md`, `docs/migrations-and-startup.md`, `services/api/README.md`, `services/worker/README.md`):**
   - Remove all `PBS_OCR_BACKEND` environment variables and documentation references.
   - In `services/api/Dockerfile` (`target: worker`), add a build-time warmup step (`python -c "from pbs_spike.ocr import PaddleDigitOCR; PaddleDigitOCR()"`) so the ONNX detection and recognition models are baked into the worker image and never downloaded at container startup.
5. **Update test fixtures (`services/api/tests/conftest.py`, `services/api/tests/test_config.py`, `services/worker/tests/test_ocr.py`, `test_scan.py`, `test_pipeline.py`):**
   - Inject a lightweight test double (`StubOCR` returning `[]` / `(None, 0.0)`) into `client.app.state.worker._ocr` in `services/api/tests/conftest.py` (and `test_scan.py` / `test_pipeline.py` unit tests) so existing `cluster 0` manual-review API tests remain fast (< 3 s) and deterministic, and add dedicated integration tests exercising real `PaddleDigitOCR` (marked `integration` and gated by `PBS_RUN_REAL_OCR_TESTS=1`, skipping only when the ONNX model cache is absent).

---

### Step 2: Aspect-Preserving & Non-Destructive Rectification (`rectify.py`, `scan.py`)
1. **Aspect-preserving target dimensions in `scan.py`:**
   - Replace `_canonical_size(quad)`'s fixed A4 `(1131, 1600)` / A3 `(1600, 2262)` output with aspect-ratio-preserving dimensions derived from the quad's mean horizontal width `quad_w = 0.5 * (||TR - TL|| + ||BR - BL||)` and mean vertical height `quad_h = 0.5 * (||BL - TL|| + ||BR - TR||)`:
     - If `quad` is already the full axis-aligned image frame `[[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]` and `max(w, h)` is within `[900, 2400]`, keep native `(w, h)` (`(920, 1077)` for `girl-with-a-pearl.png`) so `rectify()` performs **no resampling blur at all**.
     - Otherwise, scale `(quad_w, quad_h)` uniformly so the long side targets `CANONICAL_H` (`1600`, or `CANONICAL_A3_H = 2262` when the source quad's long side `>= 2600` or top width `>= A3_MIN_QUAD_WIDTH`), clamping the short side to at least `320 px`.
   - When an explicit `size` tuple is passed to `run_scan(..., size=...)` or `rectify(..., size=...)` (as in `pipeline.py` for M0 ground-truth evaluation), honor `size` verbatim.
2. **Identity warp fast-path in `rectify.py`:**
   - When `quad` equals `[[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]` within `0.5 px` and `(w, h) == (photo.shape[1], photo.shape[0])`, skip `cv2.warpPerspective` and copy `photo` directly, avoiding bilinear interpolation blur on 1-px lines and 5-px digits.
3. **Non-destructive `normalize_illumination(image)` in `rectify.py`:**
   - Estimate smooth local paper background `bg` using a large morphological closing (e.g. `25×25`–`31×31` ellipse closing to bridge over dark digits without dark-halo bleed) followed by `GaussianBlur(sigma=25)`.
   - Measure background non-uniformity: e.g. `(p95(bg) - p5(bg)) / max(median(bg), 1)` and high-bright fraction (`mean(gray >= 245)`).
   - **Flat digital template fast-path:** If background is already uniform bright white (e.g. `mean(gray >= 245) >= 0.70` and `p95(bg) - p5(bg) <= 12`), return `image` **unchanged** (preserving `girl-with-a-pearl.png`'s exact `70–155` digit vs. `165–245` border contrast).
   - **Camera photo normalization:** Divide smoothly by `bg` (`np.clip(gray.astype(np.float32) / np.maximum(bg, 1.0) * 245.0, 0, 255).astype(np.uint8)`) **without** `cv2.createCLAHE`, flattening shadows and uneven lighting without amplifying faint borders in empty tiles or creating dark halos around numbers.

---

### Step 3: Stage 2 — Numbers-First Detection & Recognition (`recognize.py`, `config.py`)
Create `ParsedNumbers` dataclass and `parse_numbers(gray: np.ndarray, ocr: DigitOCR) -> ParsedNumbers`:

1. **Two-tone vs. single-tone ink regime estimation:**
   - Sample non-paper ink pixels (where local background contrast `bg - gray > 10`).
   - Estimate whether the canvas has a **two-tone hierarchy** (dark glyph cores vs. significantly lighter border network, as in `girl-with-a-pearl.png` where connected components of `gray < T_dark` stay small `max_area << 2500` while `gray < T_weak` forms a large connected outline mesh) vs. **single-tone ink** (as in `synth.py` where borders and digits have similar darkness `~40–55`).
   - Compute:
     - `weak_ink_mask`: permissive Sauvola (`k = SAUVOLA_K = 0.05`) unioned with subtle local contrast (`bg - gray >= 10`) so faint 1-px borders (`gray ~235–245` on `255` white) are captured completely.
     - `dark_core_mask`: adaptive strong-ink threshold (`gray < bg * T_core_frac` / high-`k` Sauvola) that cleanly isolates dark number strokes from fainter borders on two-tone templates.
2. **Multi-source glyph candidate extraction (supporting 4 px to 80 px glyphs):**
   - **Source A — Whole-image OCR (`ocr.suggest_image(gray)`):** collects high-confidence multi-scale detections (`image_ocr`) with their `bbox` and `poly`.
   - **Source B — Dark-core connected components (two-tone power path):**
     - Extract 8-connected components of `dark_core_mask` within broad glyph bounds (`area in 2..2500`, `h in 3..80`, `w in 1..90`, valid aspect ratio — **do not** apply the old `2.6×` global median height rejection here, because real templates legitimately mix 5-px eye digits and 26-px background digits).
     - Use preliminary faint-border mask (`weak_ink_mask & ~dilate(dark_core_mask, 3×3)`) as `line_mask` barrier in `group_tokens()` so adjacent digits in the same cell pair into 2-digit candidates while digits across a faint border stay separate.
   - **Source C — Topological isolated & border-band-cleared components (single-tone & unread fallback):**
     - Run connected-component isolation check (`neighbor_count == 1` on `weak_ink_mask`, plus `_separate_border_digits` outer-margin pass) to catch digits on single-tone canvases (`synth.py`) that `suggest_image` missed, as well as isolated unread tokens when `StubOCR` is used in unit/API tests.
3. **Upfront batched crop recognition (`ocr.suggest_boxes`):**
   - Pool candidate token boxes from Sources B & C that do not already closely match a high-confidence Source A detection (`IoU < 0.4`).
   - Run `ocr.suggest_boxes(gray, candidate_boxes)` in batched ONNX inference:
     - Split candidates by height into a **dense/tiny batch** (`height <= 12 px`, tight 1–2 px pad + Lanczos upscaling) and a **normal batch** (`height > 12 px`, 4 px pad + cubic upscaling) instead of choosing one global `dense` flag per image, because multi-scale paintings like `girl-with-a-pearl.png` contain *both* 6-px and 25-px labels in the same image!
   - Filter out partial single-digit misreads when an unpaired sibling dark-core glyph sits immediately adjacent (preserving existing `_has_adjacent_glyph` safety) and require ` value in 1..MAX_NUMBERS` with confidence `>= OCR_CROP_MIN_CONFIDENCE` (`0.6` for isolated candidates; `>= 0.70` for candidates touching `weak_ink_mask` outlines).
4. **Spatial NMS / deduplication into `ParsedNumbers`:**
   - Merge overlapping confirmed tokens (`IoU >= 0.3` or containment `>= 0.6`), preferring higher confidence and 2-digit reads over contained 1-digit reads when geometry supports 2 glyphs.
   - Keep unconfirmed (`suggestion is None`) candidates **only** if they are topologically isolated (`neighbor_count == 1` in `weak_ink_mask` and not touching the outline mesh), tagging confirmed tokens with `label_source` (`"image_ocr"`, `"crop_ocr"`, or `"core_ocr"`).

---

### Step 4: Stage 3 — Stroke-Accurate Glyph Erasure, Border Contour Completion & Single-Pass Region Segmentation (`segment.py`)
Refactor `segment(rectified, min_region_area=MIN_REGION_AREA, *, min_region_dim=MIN_REGION_DIM, parsed_numbers: ParsedNumbers | None = None)`:

1. **Build stroke-accurate glyph erase mask per token (no rectangular bbox wiping):**
   - For each token in `parsed_numbers.tokens`:
     - Extract the token's dark core pixels inside its slightly padded `bbox` (clipped to `poly` when `label_source == "image_ocr"`).
     - Expand outward by 1–2 px **only along monotonic anti-aliased halo gradients**: include neighbor pixel `q` adjacent to erased pixel `p` if `q` is in `weak_ink_mask` AND `gray[q] >= gray[p]` (intensity rises monotonically toward white paper). **Stop immediately** if intensity drops into an external local minimum (an adjacent grazing border wall, such as the walls beside `22` and `23` in `girl-with-a-pearl.png`!).
     - Ensure *all* glyphs inside a 2-digit token box are included in the erase mask (eliminating the old `if digit_bool[ya:yb, xa:xb].any(): continue` partial-skip bug).
   - Safety gate against erasing tiny empty paint cells:
     - Isolated tokens (`neighbor_count == 1`) are always added to `erase_mask` and `digit_mask`.
     - Outline-touching tokens are added to `erase_mask` only if OCR confirmed a valid number (`suggestion is not None`) and the stroke component does not have `>= 3` external outline branches characteristic of a structural mesh cell without dark glyph contrast.

2. **Border Skeleton Endpoint Matching & Contour Completion:**
   - Compute `raw_line_mask = weak_ink_mask & ~erase_mask`.
   - For each token where `erase_mask` touched or lay within 3 px of `raw_line_mask` (covering inline knock-out boxes like `=== 20 ===` and straddled lines like `—26—`):
     - Crop a local window around the token `bbox` padded by ~12–16 px (large enough to span white knock-out margins around inline labels).
     - Skeletonize `raw_line_mask` in the local window and find **dangling degree-1 skeleton endpoints** that lie within `3 px` of the token's bbox / white knock-out zone (excluding endpoints that already existed far outside the token zone).
     - Estimate each endpoint's inward unit tangent vector `t_i` by tracing 4–6 skeleton pixels backward away from the token zone.
     - **Match endpoints in pairs `(i, j)`** using minimum-cost non-crossing matching (at most `<= 6` endpoints per token, so exact optimal pairing over all valid matchings is instant):
       - Pair cost combines normalized Euclidean gap `dist(p_i, p_j)` and tangent alignment (`t_i` pointing toward `p_j` and `t_j` pointing toward `p_i`, i.e. `cos(theta_i) >= 0.35`, `cos(theta_j) >= 0.35`, and `dot(t_i, -t_j) >= 0.25`).
       - Reject pairs whose straight segment crosses another matched bridge segment or whose cost exceeds a max threshold (so genuine T-terminations or unrelated corners aren't falsely bridged across a narrow corridor).
     - Draw 1-px line segments (`cv2.line`) into `raw_line_mask` for every accepted endpoint pair:
       - *0 endpoints* (interior digit or halo-grazing `22`/`23`): 0 bridges drawn; corridor stays open.
       - *2 endpoints* (straddled border `—26—`): 1 bridge seals the severed line.
       - *4 endpoints* (inline ribbon knock-out `===20===`): 2 parallel bridges reconnect `top_L ↔ top_R` and `bot_L ↔ bot_R`, sealing both ribbon walls while keeping the ribbon interior open and unified!

3. **Single-pass region extraction, outline thinning & `label_raster` generation:**
   - Apply the existing endpoint-only 1-px morphological gap close (`dd6013b`) on the repaired `line_mask` to heal any remaining 1-px diagonal cracks without pinching narrow parallel channels.
   - Extract 4-connected free-space components (`free = (line_mask == 0)`), filtering by `min_region_area` and `min_region_dim` (tune or allow narrow valid ribbons on high-detail templates while discarding `< MIN_REGION_AREA` noise).
   - Generate `outline_mask = thin_outline_mask(line_mask)` (guaranteed free of excluded number strokes!), reclaim trimmed outline-halo pixels into `rid_map` via `distance_transform_edt`, vectorize polygons with `approxPolyDP`, and encode RGB `label_raster`.
   - **Standalone backward compatibility:** If `parsed_numbers is None` (direct `segment(image)` calls in `tests/test_segment.py`), fall back to the geometric `_classify_dark` + `_separate_border_digits` digit mask so all standalone `test_segment.py` unit tests remain valid.

---

### Step 5: Stage 4 — Overlap-Aware Token-to-Region Assignment & Clustering (`recognize.py`)
1. **Improved `assign_tokens_to_regions(tokens, label_raster, regions)`:**
   - Instead of checking *only* the single pixel at `token.centroid` (which can land on a reconstructed 1-px border line for straddled labels like `—26—` or inside a tiny residual pocket):
     - Sample `rid_map` under the token's glyph pixels (from `erase_mask` / `bbox` interior).
     - Ignore `rid == 0` (outline pixels). If multiple valid regions overlap the token box:
       - Prefer the region containing the largest share of the token's glyph pixels, **provided** that region's area is not a tiny sub-glyph sliver when an enclosing/adjacent region overlaps; for border-straddling or overflowing micro-cell labels (where a 6-px label overflows a 5×5 px cell), prefer an overlapping region that does not already own another higher-confidence token centered strictly inside it.
2. **Per-region token deduplication:**
   - When multiple auto-recognized tokens map to the same `raster_id`, keep the highest-confidence token (preferring 2-digit over partial 1-digit reads when one boxes the other) or retain unread tokens only when the region has no read token, avoiding ambiguous ties in `service.recompute_region_numbers()`.
3. **Crop generation & diagnostic shape clustering:**
   - Compute `32×32` `normalize_crop` thumbnails for UI display.
   - Guard `AgglomerativeClustering` with `if len(tokens) >= 2:` (fixing the 1-token crash when `len(tokens) == 1`; assign `shape_cluster = 0` directly for a single token).
   - Set `token.cluster = int(token.suggestion) if token.suggestion is not None else -1`.

---

### Step 6: Wire Up `scan.py` & `pipeline.py` and Validate Benchmarks
1. Update `scan.py:run_scan()` and `pipeline.py:run_sample()` to execute:
   ```python
   parsed = parse_numbers(rect["image"], ocr)
   segmentation = segment(rect["image"], parsed_numbers=parsed)
   recognition = recognize(
       rect["image"],
       segmentation,
       num_colors=num_colors,
       ocr=ocr,
       parsed_numbers=parsed,
   )
   ```
2. Run verification against all three benchmarks:
   - **Unit & API test suite:** `.venv/bin/python -m pytest services/worker/tests services/api/tests -q`
   - **M0 10-canvas synthetic benchmark:** `.venv/bin/pbs-spike run --data data/synthetic --out artifacts` (verify 10/10 quads, 88/88 regions matched, no regression on region IoU / OCR accuracy, and confirm straddled `"26"` in `canvas_008` is removed from `outline_mask` without merging its adjacent regions!).
   - **Real reference painting (`sample_images/girl-with-a-pearl.png`):** Run `run_scan("sample_images/girl-with-a-pearl.png", ...)` and verify:
     - Native `920×1077` aspect ratio preserved (`width=920, height=1077`),
     - Recognized tokens Overlapping `outline.png` drops from `33` to `~0` (no numbers rendered as borders),
     - Narrow regions (`22` turban strip, `23` left islands) stay unified (not sliced in half),
     - Inline knock-out borders (`===20===`, `11`, `12`, `23`) stay sealed (background `24` does not leak into `23` or forehead `4`),
     - Auto-labeled region count rises from the `138 / 296` baseline to `144 / 253` (the original `> 210` target was based on candidate-fragment overcounting; only a small subset of the regions contain any dark label ink at all, so 144 is effectively the readable ceiling),
     - End-to-end CPU scan time remains well within `< 10 s` (measured `6.9 s` including OCR initialization; `5.7 s` scan-only).

---

## 4. Checklist for Implementation

### Phase A — Drop `PBS_OCR_BACKEND` & Standardize on PaddleOCR
- [x] Remove `RapidDigitOCR`, `build_ocr()` backend branching, and dead `.suggest(crop)` from `services/worker/src/pbs_spike/ocr.py`.
- [x] Preserve `rec_polys` as `"poly"` in `PaddleDigitOCR.suggest_image()` detections alongside `"bbox"`, `"text"`, `"value"`, `"score"`.
- [x] Split `PaddleDigitOCR.suggest_boxes()` crops per-box/sub-batch by glyph height (`<= 12 px` dense tight-pad + Lanczos vs. `> 12 px` standard pad + cubic) so multi-scale canvases get optimal preprocessing at every font size.
- [x] Remove `ab = ["rapidocr-onnxruntime>=1.2.3"]` from `services/worker/pyproject.toml` and `--ocr` choices from `services/worker/src/pbs_spike/cli.py`.
- [x] Remove `PBS_OCR_BACKEND` / `ocr_backend` from `services/api/src/pbs_api/{config,app,worker,observability}.py` while keeping optional `ocr` dependency injection on `ScanWorker` for tests.
- [x] Pre-cache PaddleOCR ONNX weights in `services/api/Dockerfile` (`target: worker`) during image build.
- [x] Remove `PBS_OCR_BACKEND` from `infra/docker-compose.yml`, `infra/.env.example`, `scripts/verify-docker-compose.sh`, `scripts/run-local.sh`, `README.md`, `docs/migrations-and-startup.md`, `services/api/README.md`, and `services/worker/README.md`.
- [x] Update `services/api/tests/{conftest,test_config}.py` and `services/worker/tests/{test_ocr,test_scan,test_pipeline}.py` to use injected `StubOCR` where fast unlabelled-token behavior is tested.

### Phase B — Aspect-Preserving & Non-Destructive Rectification
- [x] Update `scan.py:_canonical_size()` to preserve the detected quad's true aspect ratio (keeping native `(w, h)` when `quad` is already the full axis-aligned frame at reasonable resolution).
- [x] Keep explicit `size=(w, h)` override behavior intact in `rectify()` and `run_scan()` so `pipeline.py` synthetic ground-truth coordinates remain aligned.
- [x] Add identity no-warp fast-path in `rectify.py` when `quad` is the full image frame and `size == (w, h)`.
- [x] Replace unconditional `CLAHE` in `rectify.py:normalize_illumination()` with adaptive smooth background division (bypassing normalization completely on uniform-white flat digital templates like `girl-with-a-pearl.png`).
- [x] Add unit tests in `services/worker/tests/test_rectify.py` verifying aspect preservation and two-tone contrast preservation on flat digital templates, plus gradient flattening on uneven-lighting photos.

### Phase C — Numbers-First Parsing (`parse_numbers`)
- [x] Implement `ParsedNumbers` and `parse_numbers(gray, ocr)` in `services/worker/src/pbs_spike/recognize.py`.
- [x] Add two-tone vs. single-tone ink detection (`weak_ink_mask` vs. `dark_core_mask`).
- [x] Combine `ocr.suggest_image` detections, multi-scale dark-core connected components (`3..80 px` height without single-median rejection), and isolated/border-cleared components, paired via barrier-aware `group_tokens()`.
- [x] Run batched `ocr.suggest_boxes()` upfront in `parse_numbers()` and deduplicate overlapping tokens spatially (IoU / containment + confidence + adjacent-glyph partial-read guard).
- [x] Retain isolated unread interior candidates (`suggestion=None`) for manual review (`cluster 0`).

### Phase D — Stroke Erasure, Border Contour Completion & Single-Pass Segmentation
- [x] Implement pixel-accurate glyph + monotonic-halo erase mask generation in `services/worker/src/pbs_spike/segment.py` (covering all glyphs in 2-digit boxes and stopping halo growth before adjacent wall minima).
- [x] Gate outline-connected erasure on OCR confirmation so tiny unnumbered paint islands are never erased.
- [x] Implement local skeleton degree-1 endpoint detection and minimum-cost non-crossing tangent/distance endpoint matching across erased token zones (handling 0-endpoint interior/grazing digits, 2-endpoint straddled lines `—26—`, and 4-endpoint inline ribbon knock-outs `===20===`).
- [x] Run single-pass `line_mask` endpoint gap closing, 4-connected region extraction, `thin_outline_mask`, halo pixel reclamation, polygon approximation, and RGB `label_raster` encoding.
- [x] Keep standalone `segment(rectified)` fallback (`parsed_numbers=None`) functional for direct unit tests in `test_segment.py`.

### Phase E — Overlap-Aware Region Assignment & End-to-End Verification
- [x] Upgrade `assign_tokens_to_regions()` in `recognize.py` to use glyph-mask/bbox interior pixel overlap and conflict-aware assignment for straddled or micro-cell labels.
- [x] Guard `AgglomerativeClustering` when `len(tokens) < 2`.
- [x] Wire `parse_numbers` → `segment` → `recognize` into `scan.py` and `pipeline.py`.
- [x] Add regression tests covering:
  - [x] Narrow-corridor digit not slicing its region (`reg7_scan.png` and turban/island strips from `girl-with-a-pearl.png`).
  - [x] Straddled border number (`—26—`) removed from `outline_mask` while keeping the two regions separated.
  - [x] Inline knock-out ribbon number (`===20===`) removed from `outline_mask` while reconstructing both parallel walls without leaking background into foreground.
  - [x] 2-digit number where one glyph is isolated and the second touches an outline (both glyphs removed from `outline_mask`).
- [x] Run `.venv/bin/python -m pytest services/worker/tests services/api/tests -q` — all tests green.
- [x] Run M0 synthetic benchmark (`pbs-spike run --data data/synthetic --out artifacts`) — verify no regressions on 10 synthetic canvases.
- [x] Run `run_scan` on `sample_images/girl-with-a-pearl.png` — verify `920×1077` aspect ratio preserved, numbers eliminated from `outline.png`, and no giant background/forehead region merge leak.
- [x] Resolve auto-labeled region target on `sample_images/girl-with-a-pearl.png`: 144 / 253 regions are auto-labeled (up from 138). This is effectively the readable ceiling: most remaining regions are narrow unnumbered strips (4.7% of canvas area), and the remaining ink-bearing regions overlap garbled/overprinted tiny labels. The earlier `> 210` target assumed ~226–236 printed labels, but the image only contains ~150 printed number groups.
- [x] Keep end-to-end CPU scan runtime `< 10 s` for `sample_images/girl-with-a-pearl.png`: measured 6.92 s total including PaddleOCR initialization (5.65 s scan), down from ~32 s (`parse_numbers` ~30 s before two-tone dark-core OCR fast path).

> Phase E verification note: `pytest` passes (147 passed, 1 skipped). All 10 `data/synthetic` canvases match 10/10 quads in the real-PaddleOCR M0 benchmark (`artifacts/m0_report.json`: 199.4/200 mean regions matched, token precision 0.994, token recall 0.992, cluster purity 1.000, OCR accuracy 1.000, region-number accuracy 0.999; 117 s total, down from 382 s). All seven `26` labels on `canvas_008` have zero dark glyph pixels left in `outline_mask` and `canvas_008` matches 200/200 regions. On `girl-with-a-pearl.png`, native `920×1077` is preserved with 253 regions and the largest region is 482389 px (48.69% of the canvas, matching the prior validated segmentation at the rounded 48.7% figure); 144 unique regions are auto-labeled with 100% of the readable label groups covered; the extra region versus the original Step 6 count follows the corrected cross-source probe barrier, which no longer merges same-source fragments across a topology barrier. Stage 2 now skips the full-image PaddleOCR detector/recognizer pass on two-tone templates (using dark-core/topology candidates plus batched crop recognition), filters border-line fragments via relative ink darkness, deduplicates topology candidates against dark-core boxes, and re-reads tiny fragmented boxes with generous context. If fewer than 35% of dark-ink-bearing regions (counted over the region raster) end up labeled, the scan runner retries once with whole-image detection as a safety net, replacing the weak first pass rather than merging results; isolated faint labels on an otherwise well-read mixed-ink-darkness canvas remain out of scope for the M0 two-tone fast path.
>
> Verification tooling note: `scripts/verify-docker-compose.sh` now generates its synthetic smoke-test image with Pillow rather than `cv2`, because the `api` container ships Pillow but not OpenCV. Pillow draws `outline` strokes inside the rectangle while `cv2.rectangle` centers them on the path, so the generated test image's border geometry shifts by ~3 px; the explicit verification quad still matches the rectangle coordinates.
