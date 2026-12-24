"""Tunable defaults for the M0 spike."""

# Canonical rectified canvas (A4 aspect ratio, 0.707).
CANONICAL_W = 1131
CANONICAL_H = 1600

# A3 uses the same aspect ratio at a larger raster size. The scan runner picks
# between the two from the detected quad's pixel width.
CANONICAL_A3_W = 1600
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
SAUVOLA_WINDOW = 31
SAUVOLA_K = 0.15
MIN_REGION_AREA = 2500
DIGIT_MIN_AREA = 20
DIGIT_MAX_AREA = 1800
DIGIT_MIN_H = 10
DIGIT_MAX_H = 70
DIGIT_MIN_W = 6
DIGIT_MAX_W = 70
OUTLINE_MIN_LENGTH = 60
TOKEN_EPS = 30

# Digit crop normalization.
CROP_SIZE = 32
CROP_PAD = 3

OCR_UPSCALE = 4
