"""Small geometry helpers shared by synthesis and evaluation."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

Point = tuple[float, float]
Quad = list[Point]


def order_points(points: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(d)]
    ordered[3] = pts[np.argmax(d)]
    return ordered


def quad_area(quad: Quad) -> float:
    return abs(float(Polygon(quad).area))


def quad_iou(a: Quad, b: Quad) -> float:
    pa, pb = Polygon(a), Polygon(b)
    if not pa.is_valid or not pb.is_valid:
        return 0.0
    inter = pa.intersection(pb).area
    union = pa.union(pb).area
    return float(inter / union) if union else 0.0


def transform_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to an (N, 2) array."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2_perspective(pts, homography)
    return out.reshape(-1, 2)


def cv2_perspective(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.perspectiveTransform(points, homography)


def polygon_area(poly: np.ndarray) -> float:
    return abs(float(Polygon(poly).area))


def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = Polygon(a), Polygon(b)
    if not pa.is_valid or not pb.is_valid or pa.is_empty or pb.is_empty:
        return 0.0
    union = pa.union(pb).area
    return float(pa.intersection(pb).area / union) if union else 0.0


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU for axis-aligned boxes [x0, y0, x1, y1]."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(ax1 - ax0, 0) * max(ay1 - ay0, 0)
    area_b = max(bx1 - bx0, 0) * max(by1 - by0, 0)
    union = area_a + area_b - inter
    return float(inter / union) if union else 0.0
