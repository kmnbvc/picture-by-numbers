"""Shared low-level ink-mask helpers for recognition and segmentation."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from .config import (
    INK_LOCAL_CONTRAST,
    SAUVOLA_K,
    SAUVOLA_STRONG_K,
    SAUVOLA_WINDOW,
    TWO_TONE_DARK_CORE_FRAC,
    TWO_TONE_DARK_MAX_AREA,
    TWO_TONE_MAX_INK_RATIO,
    TWO_TONE_MIN_MESH_AREA,
    TWO_TONE_PROBE_FRAC,
)


def sauvola_window(shape: tuple[int, ...]) -> int:
    """Return an odd Sauvola window that fits inside the image."""
    limit = min(shape[:2])
    if limit <= 1:
        return 3
    window = SAUVOLA_WINDOW
    if window > limit:
        window = limit if limit % 2 == 1 else limit - 1
    return max(3, window)


def weak_ink_mask(gray: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Permissive ink mask: Sauvola union subtle local paper contrast."""
    window = sauvola_window(gray.shape)
    threshold = threshold_sauvola(gray, window_size=window, k=SAUVOLA_K)
    contrast = bg - gray.astype(np.float32)
    return (gray < threshold) | (contrast >= INK_LOCAL_CONTRAST)


def detect_two_tone(gray: np.ndarray, bg: np.ndarray, weak: np.ndarray) -> bool:
    """Detect dark glyph cores over a lighter border network."""
    # ``weak`` already contains every pixel with local background contrast,
    # so it is the complete ink population for the ratio tests below.
    ink_pixels = int(np.count_nonzero(weak))
    if ink_pixels < 16:
        return False

    probe = (gray.astype(np.float32) < bg * TWO_TONE_PROBE_FRAC) & weak
    n_dark, _, dark_stats, _ = cv2.connectedComponentsWithStats(
        probe.astype(np.uint8), connectivity=8
    )
    if n_dark <= 1:
        return False
    dark_areas = dark_stats[1:, cv2.CC_STAT_AREA]
    if dark_areas.size == 0:
        return False
    dark_max = int(dark_areas.max())
    dark_pixels = int(dark_areas.sum())

    n_weak, _, weak_stats, _ = cv2.connectedComponentsWithStats(
        weak.astype(np.uint8), connectivity=8
    )
    if n_weak <= 1:
        return False
    weak_max = int(weak_stats[1:, cv2.CC_STAT_AREA].max())
    return bool(
        dark_max <= TWO_TONE_DARK_MAX_AREA
        and weak_max >= TWO_TONE_MIN_MESH_AREA
        and dark_pixels <= TWO_TONE_MAX_INK_RATIO * ink_pixels
    )


def dark_core_mask(
    gray: np.ndarray, bg: np.ndarray, weak: np.ndarray, two_tone: bool
) -> np.ndarray:
    """Isolate strong glyph cores from the permissive ink mask."""
    gray_f = gray.astype(np.float32)
    if two_tone:
        core = (gray_f < bg * TWO_TONE_DARK_CORE_FRAC) & weak
        return core

    window = sauvola_window(gray.shape)
    strong_k = max(SAUVOLA_STRONG_K, SAUVOLA_K * 2.5)
    strong_threshold = threshold_sauvola(gray, window_size=window, k=strong_k)
    core = ((gray < strong_threshold) | (gray_f < bg * 0.82)) & weak
    if not core.any():
        # Extremely faint single-tone ink: fall back to the weak mask so
        # isolated-component detection still has a strong-ink layer to test.
        core = weak.copy()
    return core