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


def _ink_mask(gray: np.ndarray, threshold: int = 20) -> np.ndarray:
    """Detect thin dark line art locally, independent of lighting gradients."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel) > threshold


def _column_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _find_preview_crop_quad(gray: np.ndarray) -> np.ndarray | None:
    """Crop product previews that put the canvas left of a blank gutter/legend."""
    h, w = gray.shape
    ink = _ink_mask(gray)
    if not ink.any():
        return None
    runs = _column_runs(ink.any(axis=0))
    if len(runs) < 2:
        return None
    min_gap = max(6, int(round(0.005 * w)))
    min_right_ink = max(3, int(round(0.01 * w)))
    for idx in range(len(runs) - 1):
        left_start, left_end = runs[idx]
        right_start, right_end = runs[idx + 1]
        gap = right_start - left_end
        if left_start > 0.05 * w:
            continue
        if left_end < 0.60 * w or left_end - left_start < 0.50 * w:
            continue
        if gap < min_gap:
            continue
        if right_start < 0.60 * w or w - right_start > 0.35 * w:
            continue
        if int(ink[:, right_start:].any(axis=0).sum()) < min_right_ink:
            continue
        # Right-hand side is the narrow legend; the left canvas ends at left_end.
        return np.array(
            [
                [0, 0],
                [left_end - 1, 0],
                [left_end - 1, h - 1],
                [0, h - 1],
            ],
            dtype=np.float32,
        )
    return None


def _find_full_frame_template_quad(gray: np.ndarray) -> np.ndarray | None:
    """Return the frame quad for border-to-border digital templates."""
    h, w = gray.shape
    ink = _ink_mask(gray)
    if not ink.any():
        return None
    ink_frac = float(ink.mean())
    if ink_frac < 0.002 or ink_frac > 0.5:
        return None
    ys, xs = np.where(ink)
    tol = max(2.0, 0.01 * min(h, w))
    margins = (
        float(xs.min()),
        float(ys.min()),
        float(w - 1 - xs.max()),
        float(h - 1 - ys.max()),
    )
    if max(margins) > tol:
        return None
    return np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
    )


def detect_canvas_quad(photo: np.ndarray, min_area_frac: float = 0.04) -> np.ndarray | None:
    """Find the outer canvas quad in a photo or digital template.

    Product previews with a narrow legend on the right are cropped at their
    blank vertical gutter. Border-to-border templates use the full frame.
    Camera photos use validated edge contours so an inner outline loop can no
    longer be mistaken for the canvas boundary. Returns TL, TR, BR, BL.
    """
    full_gray = _gray(photo)
    preview = _find_preview_crop_quad(full_gray)
    if preview is not None:
        return preview
    template = _find_full_frame_template_quad(full_gray)
    if template is not None:
        return template

    h, w = photo.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_gray = _gray(small)
    blur = cv2.GaussianBlur(small_gray, (5, 5), 0)
    ink_small = _ink_mask(small_gray)
    ink_pixels = int(ink_small.sum())
    if ink_pixels:
        ys, xs = np.where(ink_small)
        ink_bbox_area = float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
    else:
        ink_bbox_area = 0.0
    sh, sw = blur.shape
    min_area = min_area_frac * sh * sw
    best: tuple[float, np.ndarray] | None = None

    # Lighting varies between photos; try several edge thresholds and keep the
    # largest valid quad from whichever one succeeds.
    for low, high in [(40, 120), (20, 80), (60, 160), (10, 50)]:
        edges = cv2.Canny(blur, low, high)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        edge_mask = edges > 0
        edge_total = int(edge_mask.sum())
        for contour in contours:
            area = abs(cv2.contourArea(contour))
            if area < min_area:
                continue
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            quad = order_points(approx.reshape(4, 2).astype(np.float32))
            quad_area_px = abs(float(cv2.contourArea(quad)))
            if quad_area_px < min_area:
                continue
            if best is not None and quad_area_px <= best[0]:
                continue

            fill = np.zeros((sh, sw), dtype=np.uint8)
            cv2.fillConvexPoly(fill, np.round(quad).astype(np.int32), 1)
            inside = fill > 0
            edge_containment = (
                float((edge_mask & inside).sum()) / edge_total if edge_total else 0.0
            )
            if edge_containment < 0.80:
                continue
            ink_containment = (
                float((ink_small & inside).sum()) / ink_pixels if ink_pixels else 0.0
            )
            if ink_containment < 0.80:
                continue
            if ink_bbox_area and quad_area_px < 0.5 * ink_bbox_area:
                continue
            best = (quad_area_px, quad)

    if best is not None:
        quad = best[1]
        if scale < 1.0:
            quad = quad / scale
        quad = quad.copy()
        quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
        quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
        return quad.astype(np.float32)

    # Fallback for a flat digital template with a small white margin around the
    # artwork: no perspective correction is needed, use the full frame.
    if float((full_gray > 245).mean()) >= 0.75 and ink_small.any():
        ys, xs = np.where(ink_small)
        ink_bbox_fraction = (
            float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) / (sh * sw)
        )
        if ink_bbox_fraction >= 0.80:
            return np.array(
                [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
            )
    return None


def _estimate_background(gray: np.ndarray) -> np.ndarray:
    """Estimate the local paper brightness beneath dark ink strokes.

    A wide morphological closing bridges over digits and line art, and a large
    Gaussian blur removes the closing's blocky edges without pulling dark ink
    into the background estimate.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cv2.GaussianBlur(closed.astype(np.float32), (0, 0), 25)


def normalize_illumination(image: np.ndarray) -> np.ndarray:
    """Flatten smooth lighting gradients without crushing ink contrast.

    Flat, bright-white digital templates are returned unchanged. Photo-like
    images are divided by a smooth local background estimate; no CLAHE is
    applied so faint borders and anti-aliased digit halos keep their original
    contrast relationships.
    """
    gray = _gray(image)
    high_bright = float(np.mean(gray >= 245))
    if image.ndim == 2:
        bg = _estimate_background(gray)
        p5, p95 = np.percentile(bg, [5, 95])
        if high_bright >= 0.70 and (p95 - p5) <= 12:
            return image
        return np.clip(
            gray.astype(np.float32) / np.maximum(bg, 1.0) * 245.0, 0, 255
        ).astype(np.uint8)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, _, _ = cv2.split(lab)
    l_bg = _estimate_background(l)
    p5, p95 = np.percentile(l_bg, [5, 95])
    if high_bright >= 0.70 and (p95 - p5) <= 12:
        return image
    lab[:, :, 0] = np.clip(
        l.astype(np.float32) / np.maximum(l_bg, 1.0) * 245.0, 0, 255
    ).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _is_full_frame(quad: np.ndarray, width: int, height: int) -> bool:
    frame = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    return bool(np.allclose(quad, frame, atol=0.5, rtol=0.0))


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
    photo_h, photo_w = photo.shape[:2]
    if (w, h) == (photo_w, photo_h) and _is_full_frame(quad, photo_w, photo_h):
        # Full-frame flat templates need no resampling: copying keeps 1-px
        # borders and small glyphs crisp.
        warped = photo.copy()
    else:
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
