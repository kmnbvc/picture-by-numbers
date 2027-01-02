"""Tunable defaults for the M0 spike."""

# Canonical rectified canvas size for synthetic defaults and direct rectification.
CANONICAL_W = 1131
CANONICAL_H = 1600

# The scan runner preserves aspect ratio and scales the long side to
# CANONICAL_A3_H for high-resolution captures instead of the default height.
CANONICAL_A3_H = 2262
A3_MIN_QUAD_WIDTH = 2600

# Maximum number of distinct numbers a kit can use (1-2 digit labels, 1..99).
MAX_NUMBERS = 99

# Spike dataset defaults.
DEFAULT_COUNT = 10
DEFAULT_COLORS = 24
DEFAULT_GRID = (8, 11)
DEFAULT_SEED = 42

# Segmentation defaults.
# Sauvola K is intentionally small: faint, thin outline strokes in printed and
# downscaled templates have little local contrast and are missed at larger K.
SAUVOLA_WINDOW = 31
SAUVOLA_K = 0.05
SAUVOLA_STRONG_K = 0.15
MIN_REGION_AREA = 24
MIN_REGION_DIM = 5
DIGIT_MIN_AREA = 6
DIGIT_MAX_AREA = 2500
DIGIT_MIN_H = 3
DIGIT_MAX_H = 80
DIGIT_MIN_W = 2
DIGIT_MAX_W = 90
DIGIT_MIN_EXTENT = 0.12
DIGIT_MIN_ASPECT = 0.1
DIGIT_MAX_ASPECT = 8.0
DIGIT_MIN_STRONG_FRAC = 0.1
# Printed labels share roughly the same type size across a template. Candidates
# far outside the median glyph size are outline loops/islands, not digits.
DIGIT_MAX_HEIGHT_MEDIAN_RATIO = 2.6
DIGIT_MAX_WIDTH_MEDIAN_RATIO = 3.0
# Labels on the canvas edge can touch the outer frame line in the permissive
# weak mask. Re-classify with the border cleared to split them off the frame.
BORDER_CLEAR_RATIO = 0.006
BORDER_CLEAR_MIN = 5
BORDER_CLEAR_DILATE = 3
# Enclosed free components up to this fraction of a candidate's bounding box
# are glyph counters (the holes in 0/6/8/9), not separate paint regions.
GLYPH_HOLE_MAX_FRAC = 0.35
# Region polygon simplification. The Douglas-Peucker tolerance scales with the
# contour perimeter for small shapes, but is clamped to a pixel range so large
# regions keep their detailed, concave borders instead of being flattened by a
# perimeter-proportional tolerance.
POLYGON_APPROX_EPS = 0.0025
POLYGON_APPROX_MIN_EPS = 0.5
POLYGON_APPROX_MAX_EPS = 1.5
OUTLINE_MIN_LENGTH = 60
TOKEN_EPS = 30
TOKEN_MAX_DIGITS = 2
TOKEN_MAX_GAP_RATIO = 0.65
TOKEN_MAX_DY_RATIO = 0.6

# The synthetic generator drops Voronoi slivers below this area (legacy
# dataset contract; independent from the smaller segmentation threshold).
SYNTH_MIN_REGION_AREA = 2500

# Digit crop normalization.
CROP_SIZE = 32
CROP_PAD = 3

# Batched label-crop recognition. The recognizer expects ~48px-high text
# lines; labels are cropped straight from the rectified grayscale image and
# padded to a common fixed width so one batch maps to one recognizer call.
OCR_CROP_HEIGHT = 48
OCR_CROP_WIDTH = 64
OCR_CROP_PAD = 4
OCR_CROP_BATCH = 32
OCR_CROP_MIN_CONFIDENCE = 0.6
# Dense low-resolution labels can have ~6-12 px glyphs. A 4px pad then makes
# the crop mostly blank margin and shrinks the glyph below the OCR recognizer's
# sweet spot, so boxes at or below this height use tight padding + Lanczos
# upscaling while taller labels keep standard padding + cubic resampling.
OCR_CROP_DENSE_HEIGHT = 12
OCR_CROP_DENSE_PAD = 1
OCR_CROP_DENSE_MAX_PAD = 2
# Tiny fragmented boxes (often one stroke of a faint multi-digit label) have
# almost no surrounding context at the normal padding. Re-read them with a
# generous white margin so the recognizer sees the full adjacent digits.
OCR_CROP_TINY_AREA = 14
OCR_CROP_TINY_PAD = 8
OCR_CROP_TINY_MIN_CONFIDENCE = 0.85
# Tiny-box re-reads replace the base read only when the alternative is
# meaningfully more confident (or rescues a missing/partial single digit).
OCR_CROP_TINY_CONFIDENCE_MARGIN = 0.02
OCR_HINT_MIN_SCORE = 0.6

# Numbers-first parsing (Stage 2). Ink pixels are separated into a permissive
# weak mask (captures faint 1-px borders and glyph halos) and a strong dark-core
# mask (isolates printed numbers on two-tone templates). Border ink is measured
# relative to the smoothly estimated local paper background.
INK_LOCAL_CONTRAST = 10
TWO_TONE_PROBE_FRAC = 0.65
TWO_TONE_DARK_CORE_FRAC = 0.615
TWO_TONE_DARK_MAX_AREA = 600
TWO_TONE_MIN_MESH_AREA = 500
TWO_TONE_MAX_INK_RATIO = 0.25
# Two-tone scans skip whole-image OCR for speed. If the resulting labeled
# share of dark-ink-bearing regions falls below this ratio (e.g. a systematic
# dark-core filter miss on a mixed-ink-darkness template), the pipeline
# retries once with the whole-image detector as a safety net.
TWO_TONE_FALLBACK_MIN_LABELED_RATIO = 0.35
TWO_TONE_FALLBACK_MIN_INK_PIXELS = 3

# Broad glyph bounds for multi-scale labels (real templates mix ~4 px eye
# digits with ~26-80 px background labels). These intentionally avoid the old
# image-wide median-height rejection.
GLYPH_CANDIDATE_MIN_AREA = 2
GLYPH_CANDIDATE_MAX_AREA = 2500
GLYPH_CANDIDATE_MIN_H = 3
GLYPH_CANDIDATE_MAX_H = 80
GLYPH_CANDIDATE_MIN_W = 1
GLYPH_CANDIDATE_MAX_W = 90
GLYPH_CANDIDATE_MIN_EXTENT = 0.12
# Minimum darkness of a glyph candidate's ink relative to the local paper
# background. Border-line antialias fragments pass the permissive two-tone
# dark-core mask at ~0.57-0.62 of background, while printed digits stay darker
# (<= ~0.56 even for tiny faint labels).
GLYPH_CANDIDATE_MIN_INK_BG_FRAC = 0.57
# Cross-source probe tuning: adjacent single-glyph probes from different
# extraction sources may merge into a label (rejecting merged boxes wider
# than the aspect limit), a topology box only replaces a smaller dark-core
# box when it is substantially larger and contains it, and a contained
# candidate tightens a padded whole-image box only when it covers most of the
# detection's dark glyph ink and spans its full glyph geometry.
PROBE_TOKEN_MAX_MERGED_ASPECT = 2.6
PROBE_TOKEN_PROMOTE_AREA_RATIO = 1.3
PROBE_TOKEN_TIGHT_INK_COVERAGE = 0.6
# A tight candidate must span every known glyph region of a detection; using
# fractional overlap tolerates threshold-derived box jitter while still
# rejecting a single-glyph candidate that would leave its sibling behind.
PROBE_TOKEN_TIGHT_GLYPH_OVERLAP = 0.4
# When a detection's glyph boxes are incomplete (e.g. two fused digits in one
# component), a single-piece candidate may only tighten it if it still spans
# most of the detection box's width.
PROBE_TOKEN_TIGHT_MIN_WIDTH_RATIO = 0.55
# Tiny horizontal border fragments can be captured inside a detection's
# glyph_boxes; ignore boxes far shorter than the label's main glyph height
# when checking whether a tight candidate spans the detection geometry.
PROBE_TOKEN_GLYPH_BOX_MIN_HEIGHT_RATIO = 0.4
# The aspect floor rejects elongated border-line fragments, but minimum-
# width components (sparse ``1`` stems) are exempt from it: 1-px cores can
# legitimately be much taller than the floor allows.
GLYPH_CANDIDATE_MIN_ASPECT = 0.1
GLYPH_CANDIDATE_MAX_ASPECT = 8.0
# Solid compact marks (filled squares/blobs, extent >= 0.78 at near-square
# aspect) are only treated as frame specks below this ink area. Extent alone
# cannot separate them from real labels: a filled disk sits at pi/4 ~= 0.785
# while measured frame-fused digits on the M0 canvases reach 0.79-0.83, so
# the speck exclusion must stay size-bound (those digits carry 341-843 px of
# core ink; the regression-test speck has 42).
GLYPH_BLOB_SPECK_MAX_AREA = 200

# Spatial matching/deduplication thresholds between whole-image OCR detections
# and parsed candidate tokens.
OCR_CANDIDATE_MATCH_IOU = 0.4
# A whole-image detection only suppresses crop-reading a matching candidate
# when the candidate's horizontal span is at most this ratio of the
# detection's span. A per-glyph detection nested inside a wider 2-glyph
# candidate box read only one digit of a two-digit label and must not stop
# the full candidate box from being read.
OCR_PARTIAL_SPAN_RATIO = 1.25
OCR_TOKEN_MERGE_IOU = 0.3
OCR_TOKEN_MERGE_CONTAINMENT = 0.6
OCR_OUTLINE_MIN_CONFIDENCE = 0.70

# OCR hint boxes let segmentation remove label glyphs that touched an outline
# in the permissive Sauvola mask. Only glyphs that have no extracted digit
# component are considered, and only when removing them does not merge two
# distinct paint regions.
DARK_CORE_BG_FRAC = 0.58
LABEL_HINT_DETACH_DILATE = 2
LABEL_HINT_MIN_COMPONENT_AREA = 3
LABEL_HINT_MAX_COMPONENT_AREA = 2500
LABEL_HINT_BOX_PAD = 2
LABEL_HINT_TOPOLOGY_PAD = 16
LABEL_HINT_MERGE_MIN_AREA = 500

# Numbers-first segmentation (Stage 3). Glyph strokes are removed with a
# stroke-accurate erase mask that may expand a couple of pixels along the
# monotonic anti-aliased halo, then border skeleton endpoints are bridged
# across the erased token zones.
ERASE_BOX_PAD = 2
ERASE_HALO_STEPS = 2
COMPLETION_WINDOW_PAD = 16
# Endpoint candidates must lie within this distance of the token bbox /
# white knock-out zone (the bbox padded by COMPLETION_KNOCKOUT_PAD) or of the
# erased glyph pixels.
COMPLETION_KNOCKOUT_PAD = 8
COMPLETION_ENDPOINT_DIST = 3.0
COMPLETION_TANGENT_STEPS = 5
COMPLETION_MIN_COS = 0.35
COMPLETION_MIN_DOT = 0.25
COMPLETION_MAX_ENDPOINTS = 6
COMPLETION_MAX_PAIR_COST = 2.0
# Outline-connected tokens with this many external shadow/mesh branches are
# structural cells rather than printed glyphs and are left untouched.
COMPLETION_BRANCH_REJECT = 3
COMPLETION_BRANCH_PAD = 4

# Residual dark-core label recovery for numbers that never became isolated
# digit components. Candidate components are grouped into 1-2 glyph boxes and
# read with batched recognition-only OCR; confidence and region deduping reject
# outline fragments.
CORE_CANDIDATE_MIN_AREA = 3
CORE_CANDIDATE_MAX_AREA = 1500
CORE_CANDIDATE_MIN_H_RATIO = 0.3
CORE_CANDIDATE_MAX_H_RATIO = 1.8
CORE_CANDIDATE_MIN_W = 2
CORE_CANDIDATE_MAX_W_RATIO = 2.5
CORE_CANDIDATE_MAX_ASPECT = 2.5
CORE_CANDIDATE_MAX_TALL_ASPECT = 7.0
CORE_CANDIDATE_INK_BG_FRAC = 0.45
CORE_CANDIDATE_MIN_INK_PIXELS = 3
CORE_TOKEN_MIN_H_RATIO = 0.3
CORE_TOKEN_MAX_H_RATIO = 2.0
CORE_TOKEN_MAX_W_RATIO = 2.6
CORE_TOKEN_MAX_GAP_RATIO = 0.7
CORE_TOKEN_MAX_DY_RATIO = 0.6
CORE_TOKEN_MIN_Y_OVERLAP = 0.45
CORE_PARTNER_MAX_GAP_RATIO = 0.45
CORE_PARTNER_MAX_DY_RATIO = 0.4
CORE_CANDIDATE_MIN_CONFIDENCE = 0.7
