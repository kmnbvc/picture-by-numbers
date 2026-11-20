"""Canvas corner detection, perspective warp and illumination normalization."""

from __future__ import annotations

import cv2
import numpy as np

from .config import CANONICAL_H, CANONICAL_W
from .geometry import order_points, quad_area


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def detect_canvas_quad(photo: np.ndarray, min_area_frac: float = 0.04) -> np.ndarray | None:
    """Find the outer canvas quad in a phone photo. Returns TL, TR, BR, BL."""
    h, w = photo.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = _gray(small)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    min_area = min_area_frac * small.shape[0] * small.shape[1]
    best: tuple[float, np.ndarray] | None = None

    # Lighting varies between photos; try several edge thresholds and keep the
    # largest valid quad from whichever one succeeds.
    for low, high in [(40, 120), (20, 80), (60, 160), (10, 50)]:
        edges = cv2.Canny(gray, low, high)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = abs(cv2.contourArea(contour))
            if area < min_area:
                continue
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            if best is None or area > best[0]:
                best = (area, approx.reshape(4, 2).astype(np.float32))
        if best is not None:
            break

    if best is None:
        return None
    quad = order_points(best[1])
    if scale < 1.0:
        quad = quad / scale
    return quad.astype(np.float32)


def normalize_illumination(image: np.ndarray) -> np.ndarray:
    """Flatten smooth lighting gradients with a LAB/L divide plus CLAHE."""
    if image.ndim == 2:
        gray = image.astype(np.float32)
        bg = cv2.GaussianBlur(gray, (0, 0), 30)
        norm = np.clip(gray / np.maximum(bg, 1) * 200, 0, 255).astype(np.uint8)
        return cv2.createCLAHE(2.0, (8, 8)).apply(norm)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    lf = l.astype(np.float32)
    bg = cv2.GaussianBlur(lf, (0, 0), 30)
    norm = np.clip(lf / np.maximum(bg, 1) * 200, 0, 255).astype(np.uint8)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(norm)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def rectify(
    photo: np.ndarray,
    size: tuple[int, int] = (CANONICAL_W, CANONICAL_H),
    quad: np.ndarray | None = None,
) -> dict:
    detected = quad is None
    if detected:
        quad = detect_canvas_quad(photo)
    if quad is None:
        raise ValueError("canvas quad not detected")

    quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    w, h = size
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(quad, src)
    warped = cv2.warpPerspective(photo, H, (w, h), borderValue=255)
    warped = normalize_illumination(warped)

    gray = _gray(warped)
    quality = {
        "blur_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "glare_fraction": float(np.mean(gray > 250)),
        "coverage": float(quad_area(quad) / (photo.shape[0] * photo.shape[1])),
        "quad_detected": detected,
    }
    return {"image": warped, "quad": quad, "homography": H, "quality": quality}
