"""Line/digit separation, region extraction and raster label map generation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.filters import threshold_sauvola

from .config import (
    DIGIT_MAX_AREA,
    DIGIT_MAX_H,
    DIGIT_MAX_W,
    DIGIT_MIN_AREA,
    DIGIT_MIN_H,
    DIGIT_MIN_W,
    MIN_REGION_AREA,
    OUTLINE_MIN_LENGTH,
    SAUVOLA_K,
    SAUVOLA_WINDOW,
)


@dataclass
class Region:
    raster_id: int
    component_label: int
    polygon: np.ndarray
    centroid: np.ndarray
    label_point: np.ndarray
    area: float
    bbox: list[int]


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def split_dark_components(dark: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Classify black components into outline pixels and digit candidates."""
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(dark, connectivity=8)
    line_mask = np.zeros_like(dark)
    digit_mask = np.zeros_like(dark)
    digits: list[dict] = []

    for i in range(1, n):
        x, y, w, h, area = stats[i]
        extent = area / max(w * h, 1)
        aspect = w / max(h, 1)
        is_digit = (
            DIGIT_MIN_AREA <= area <= DIGIT_MAX_AREA
            and DIGIT_MIN_H <= h <= DIGIT_MAX_H
            and DIGIT_MIN_W <= w <= DIGIT_MAX_W
            and extent >= 0.22
            and 0.28 <= aspect <= 4.0
        )
        if is_digit:
            digit_mask[labels == i] = 255
            digits.append(
                {
                    "bbox": [int(x), int(y), int(x + w), int(y + h)],
                    "centroid": centroids[i].astype(np.float32),
                    "area": int(area),
                }
            )
        elif area >= 15 and (max(w, h) >= OUTLINE_MIN_LENGTH or extent < 0.2):
            line_mask[labels == i] = 255

    return line_mask, digit_mask, digits


def segment(
    rectified: np.ndarray,
    min_region_area: int = MIN_REGION_AREA,
) -> dict:
    gray = _gray(rectified)
    threshold = threshold_sauvola(gray, window_size=SAUVOLA_WINDOW, k=SAUVOLA_K)
    dark = (gray < threshold).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)

    line_mask, digit_mask, digits = split_dark_components(dark)
    free = (line_mask == 0).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(free, connectivity=4)

    regions: list[Region] = []
    keep: list[tuple[int, Region]] = []
    for label in range(1, n):
        x, y, w, h, area = stats[label]
        if area < min_region_area or w < 20 or h < 20:
            continue
        mask = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.004 * peri, True).reshape(-1, 2).astype(np.float32)
        if len(approx) < 3:
            continue
        dist = distance_transform_edt(mask)
        iy, ix = np.unravel_index(int(np.argmax(dist)), dist.shape)
        region = Region(
            raster_id=len(keep) + 1,
            component_label=label,
            polygon=approx.astype(np.float32),
            centroid=centroids[label].astype(np.float32),
            label_point=np.array([ix, iy], dtype=np.float32),
            area=float(area),
            bbox=[int(x), int(y), int(x + w), int(y + h)],
        )
        keep.append((label, region))

    for _, region in keep:
        regions.append(region)

    h, w = gray.shape
    label_raster = np.zeros((h, w, 3), dtype=np.uint8)
    for label, region in keep:
        rid = region.raster_id
        pixel = labels == label
        label_raster[pixel, 0] = rid & 0xFF
        label_raster[pixel, 1] = (rid >> 8) & 0xFF
        label_raster[pixel, 2] = (rid >> 16) & 0xFF

    return {
        "regions": regions,
        "label_raster": label_raster,
        "line_mask": line_mask,
        "digit_mask": digit_mask,
        "digits": digits,
        "dark": dark,
    }
