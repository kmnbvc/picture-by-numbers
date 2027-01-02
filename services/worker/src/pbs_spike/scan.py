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
    CANONICAL_H,
    CANONICAL_W,
    MAX_NUMBERS,
)
from .ocr import DigitOCR
from .rectify import detect_canvas_quad, rectify
from .recognize import (
    needs_whole_image_fallback,
    parse_numbers,
    recognize,
)
from .segment import segment
from .geometry import order_points


class ScanError(ValueError):
    """The uploaded photo cannot be processed."""


def _read_gray_image(path: Path) -> np.ndarray | None:
    """Read a photo/template as grayscale, compositing transparency on white."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if raw.dtype != np.uint8:
        raw = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if raw.ndim == 2:
        return raw
    channels = raw.shape[2]
    if channels == 4:
        alpha = raw[:, :, 3].astype(np.float32) / 255.0
        bgr = raw[:, :, :3].astype(np.float32)
        composite = bgr * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None])
        raw = composite.astype(np.uint8)
        channels = 3
    if channels == 1:
        return raw[:, :, 0]
    if channels == 2:
        alpha = raw[:, :, 1].astype(np.float32) / 255.0
        gray = raw[:, :, 0].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        return gray.astype(np.uint8)
    return cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)


def _canonical_size(quad: np.ndarray) -> tuple[int, int]:
    """Pick an output size preserving the detected quad's true aspect ratio.

    Full-frame axis-aligned templates at usable resolution keep their native
    dimensions so rectification performs no resampling at all. Other quads are
    scaled uniformly so their long side matches the canonical target height.
    """
    quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    tl, tr, br, bl = quad
    top_w = float(np.linalg.norm(tr - tl))
    bottom_w = float(np.linalg.norm(br - bl))
    left_h = float(np.linalg.norm(bl - tl))
    right_h = float(np.linalg.norm(br - tr))
    quad_w = 0.5 * (top_w + bottom_w)
    quad_h = 0.5 * (left_h + right_h)

    native_w = int(round(float(quad[:, 0].max()))) + 1
    native_h = int(round(float(quad[:, 1].max()))) + 1
    frame = np.array(
        [
            [0, 0],
            [native_w - 1, 0],
            [native_w - 1, native_h - 1],
            [0, native_h - 1],
        ],
        dtype=np.float32,
    )
    if (
        np.allclose(quad, frame, atol=0.5, rtol=0.0)
        and 900 <= max(native_w, native_h) <= 2400
    ):
        return native_w, native_h

    if quad_w <= 0 or quad_h <= 0:
        return CANONICAL_W, CANONICAL_H
    long_side = max(quad_w, quad_h)
    use_a3 = long_side >= 2600 or top_w >= A3_MIN_QUAD_WIDTH
    target_long = CANONICAL_A3_H if use_a3 else CANONICAL_H
    scale = target_long / long_side
    short_side = min(quad_w, quad_h) * scale
    if short_side < 320:
        scale *= 320.0 / short_side
    return max(1, int(round(quad_w * scale))), max(1, int(round(quad_h * scale)))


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

    photo = _read_gray_image(source)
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
    parsed = parse_numbers(rect["image"], ocr)
    segmentation = segment(rect["image"], parsed_numbers=parsed)
    recognition = recognize(
        rect["image"],
        segmentation,
        num_colors=num_colors,
        ocr=ocr,
        parsed_numbers=parsed,
    )
    if (
        getattr(ocr, "skip_whole_image_on_two_tone", False)
        and needs_whole_image_fallback(parsed, segmentation, recognition)
    ):
        # Rare safety net: the two-tone fast path labeled <35% of ink-bearing
        # regions, so the first pass is near-useless. The retry intentionally
        # replaces the first result instead of merging (the retry runs the
        # same heuristics plus whole-image detections); a best-of merge would
        # add complexity for no practical benefit.
        parsed = parse_numbers(
            rect["image"], ocr, force_whole_image=True
        )
        segmentation = segment(rect["image"], parsed_numbers=parsed)
        recognition = recognize(
            rect["image"],
            segmentation,
            num_colors=num_colors,
            ocr=ocr,
            parsed_numbers=parsed,
        )

    cv2.imwrite(str(out_dir / "rectified.png"), rect["image"])

    # cv2 writes BGR, so use PIL to keep the RGB-encoded region-ID contract:
    # id = R | G << 8 | B << 16 (channel 0 is the low byte).
    Image.fromarray(segmentation["label_raster"], mode="RGB").save(out_dir / "label.png")

    outline_mask = segmentation.get("outline_mask", segmentation["line_mask"])
    outline = np.full(outline_mask.shape, 255, dtype=np.uint8)
    outline[outline_mask > 0] = 40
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
