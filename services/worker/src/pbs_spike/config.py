"""Tunable defaults for the M0 spike."""

# Canonical rectified canvas (A4 aspect ratio, 0.707).
CANONICAL_W = 1131
CANONICAL_H = 1600

# Spike dataset defaults.
DEFAULT_COUNT = 10
DEFAULT_K = 24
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
