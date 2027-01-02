"""End-to-end spike pipeline for one sample."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import DEFAULT_COLORS
from .ocr import DigitOCR
from .rectify import detect_canvas_quad, rectify
from .recognize import (
    needs_whole_image_fallback,
    parse_numbers,
    recognize,
)
from .segment import segment


def run_sample(
    gt_path: str | Path,
    ocr: DigitOCR,
    quad_mode: str = "auto",
) -> dict[str, Any]:
    gt_path = Path(gt_path)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    photo = cv2.imread(str(gt_path.with_suffix(".jpg")), cv2.IMREAD_GRAYSCALE)
    if photo is None:
        raise FileNotFoundError(gt_path.with_suffix(".jpg"))

    detected_quad = detect_canvas_quad(photo)
    gt_quad = np.asarray(gt["photo_quad"], dtype=np.float32)
    if quad_mode == "gt":
        chosen = gt_quad
    elif quad_mode == "detect":
        if detected_quad is None:
            raise ValueError(f"no quad detected for {gt['id']}")
        chosen = detected_quad
    else:
        chosen = detected_quad if detected_quad is not None else gt_quad

    canonical = gt["canonical"]
    size = (int(canonical["width"]), int(canonical["height"]))
    rect = rectify(photo, size=size, quad=chosen)
    rect["detected_quad"] = detected_quad
    rect["quad_detected"] = detected_quad is not None
    rect["used_quad"] = chosen

    parsed = parse_numbers(rect["image"], ocr)
    segmentation = segment(rect["image"], parsed_numbers=parsed)
    # Accept legacy ground-truth files that used the "k" field.
    num_colors = int(gt.get("num_colors", gt.get("k", DEFAULT_COLORS)))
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
        # The trigger means the first pass labeled <35% of ink-bearing regions
        # (near-useless). Intentionally replace rather than merge with the
        # first result: the retry repeats the same heuristics plus whole-image
        # detections, so a best-of merge adds complexity for no benefit.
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
    return {"gt": gt, "rectification": rect, "segmentation": segmentation, "recognition": recognition}
