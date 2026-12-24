"""Reusable scan runner for the M1 API.

Unlike :mod:`pbs_spike.pipeline`, this entry point needs no ground-truth file:
it takes an uploaded photo, writes its artifacts to a scan directory and returns
plain JSON-serializable data that can be persisted by the API.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import (
    A3_MIN_QUAD_WIDTH,
    CANONICAL_A3_H,
    CANONICAL_A3_W,
    CANONICAL_H,
    CANONICAL_W,
    MAX_NUMBERS,
)
from .ocr import DigitOCR
from .rectify import detect_canvas_quad, rectify
from .recognize import recognize
from .segment import segment
from .geometry import order_points


class ScanError(ValueError):
    """The uploaded photo cannot be processed."""


def _canonical_size(quad: np.ndarray) -> tuple[int, int]:
    """Pick A3 only for high-resolution captures of a large canvas."""
    width = float(np.linalg.norm(quad[1] - quad[0]))
    if width >= A3_MIN_QUAD_WIDTH:
        return CANONICAL_A3_W, CANONICAL_A3_H
    return CANONICAL_W, CANONICAL_H


def _write_crop(path: Path, crop: np.ndarray) -> None:
    # Normalized crops use 1 = ink; OCR/UI images need dark ink on white paper.
    img = ((1.0 - crop) * 255).astype(np.uint8)
    img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(path), img)


def _normalize_requested_quad(quad: Any) -> np.ndarray:
    pts = np.array(quad, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ScanError("requested quad must contain 4 [x, y] points")
    if not np.all(np.isfinite(pts)):
        raise ScanError("requested quad contains invalid coordinates")
    if abs(float(cv2.contourArea(pts))) < 100:
        raise ScanError("requested quad is too small")
    return order_points(pts)


def run_scan(
    source: str | Path,
    out_dir: str | Path,
    ocr: DigitOCR,
    *,
    num_colors: int = MAX_NUMBERS,
    size: tuple[int, int] | None = None,
    quad: Any | None = None,
) -> dict[str, Any]:
    """Rectify, segment and recognize one uploaded canvas.

    ``out_dir`` receives ``rectified.png``, ``label.png`` (RGB-encoded region
    IDs), ``outline.png`` and ``tokens/<id>.png``. Relative artifact keys in the
    result are meant to be resolved against ``out_dir`` by the caller.

    Pass ``quad`` (4 source-image points) to bypass auto-detection (manual
    4-corner adjustment fallback).
    """
    source = Path(source)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    photo = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    if photo is None:
        raise ScanError(f"cannot read image: {source.name}")

    requested_quad = quad is not None
    if requested_quad:
        quad_pts = _normalize_requested_quad(quad)
    else:
        quad_pts = detect_canvas_quad(photo)
        if quad_pts is None:
            raise ScanError("canvas quad not detected")
    chosen_size = size or _canonical_size(quad_pts)

    rect = rectify(photo, size=chosen_size, quad=quad_pts)
    quality = dict(rect["quality"])
    quality["quad_detected"] = True
    quality["quad_source"] = "manual" if requested_quad else "auto"
    segmentation = segment(rect["image"])
    recognition = recognize(rect["image"], segmentation, num_colors=num_colors, ocr=ocr)

    cv2.imwrite(str(out_dir / "rectified.png"), rect["image"])

    # cv2 writes BGR, so use PIL to keep the RGB-encoded region-ID contract:
    # id = R | G << 8 | B << 16 (channel 0 is the low byte).
    Image.fromarray(segmentation["label_raster"], mode="RGB").save(out_dir / "label.png")

    outline = np.full(segmentation["line_mask"].shape, 255, dtype=np.uint8)
    outline[segmentation["line_mask"] > 0] = 40
    cv2.imwrite(str(out_dir / "outline.png"), outline)

    tokens_dir = out_dir / "tokens"
    tokens_dir.mkdir(exist_ok=True)
    tokens: list[dict[str, Any]] = []
    for idx, token in enumerate(recognition["tokens"], start=1):
        crop_key = f"tokens/{idx:04d}.png"
        _write_crop(tokens_dir / f"{idx:04d}.png", token.crop)
        tokens.append(
            {
                "token_id": idx,
                "bbox": [int(v) for v in token.bbox],
                "raster_id": int(token.raster_id),
                "crop_key": crop_key,
                "suggestion": token.suggestion,
                "confidence": round(float(token.suggestion_confidence), 4),
                "label_source": token.label_source,
            }
        )

    regions = [
        {
            "raster_id": int(region.raster_id),
            "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in region.polygon],
            "centroid": [round(float(v), 2) for v in region.centroid],
            "area_px": round(float(region.area), 2),
            "bbox": [int(v) for v in region.bbox],
        }
        for region in segmentation["regions"]
    ]

    return {
        "width": chosen_size[0],
        "height": chosen_size[1],
        "quality": quality,
        "quad": [[round(float(v), 2) for v in point] for point in quad_pts],
        "artifacts": {
            "rectified": "rectified.png",
            "label": "label.png",
            "outline": "outline.png",
        },
        "regions": regions,
        "tokens": tokens,
    }
