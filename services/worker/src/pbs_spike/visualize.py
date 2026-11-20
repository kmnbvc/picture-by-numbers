"""Annotated overlays for eyeballing spike outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .segment import Region
from .recognize import Token


def _font(size: int) -> ImageFont.FreeTypeFont:
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def visualize(gt: dict[str, Any], result: dict[str, Any], out_path: str | Path) -> Path:
    rectified = result["rectification"]["image"]
    regions: list[Region] = result["segmentation"]["regions"]
    tokens: list[Token] = result["recognition"]["tokens"]

    image = Image.fromarray(cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB)).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    rng = np.random.default_rng(7)
    for region in regions:
        color = tuple(int(v) for v in rng.integers(40, 220, size=3))
        draw.line([tuple(p) for p in region.polygon] + [tuple(region.polygon[0])], fill=color + (150,), width=2)
        cx, cy = region.label_point
        draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=color + (255,))

    font = _font(22)
    for token in tokens:
        x0, y0, x1, y1 = token.bbox
        draw.rectangle([x0, y0, x1, y1], outline=(0, 180, 255, 255), width=2)
        label = str(token.suggestion) if token.suggestion else "?"
        x, y = token.centroid
        draw.text((x + 6, y - 6), label, font=font, fill=(255, 210, 0, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))

    small_font = _font(16)
    for region in gt["regions"]:
        x, y = region["label_point"]
        draw.text((x + 8, y + 10), str(region["number"]), font=small_font, fill=(0, 255, 90, 220))

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path
