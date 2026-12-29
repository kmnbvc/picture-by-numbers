"""Synthetic blank paint-by-numbers canvases with ground truth.

The generated images are deliberately degraded (perspective, illumination,
noise, JPEG) so the spike measures the same failure modes as a phone photo.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt
from shapely.geometry import MultiPoint, Polygon, box
from shapely.ops import voronoi_diagram

from .config import (
    CANONICAL_H,
    CANONICAL_W,
    DEFAULT_COLORS,
    DEFAULT_GRID,
    SYNTH_MIN_REGION_AREA,
)


def find_fonts() -> list[str]:
    candidates = sorted(Path("/usr/share/fonts/truetype").glob("**/*Bold*.ttf"))
    preferred = [p for p in candidates if "dejavu" in str(p).lower()]
    other = [p for p in candidates if p not in preferred]
    return [str(p) for p in preferred[:2] + other[:4]] or [str(p) for p in candidates[:1]]


def _label_point_and_radius(poly: np.ndarray) -> tuple[np.ndarray, float]:
    """Largest inscribed circle centre of a rasterized polygon."""
    xs, ys = poly[:, 0], poly[:, 1]
    x0, y0 = int(np.floor(xs.min())), int(np.floor(ys.min()))
    x1, y1 = int(np.ceil(xs.max())), int(np.ceil(ys.max()))
    w, h = max(x1 - x0 + 1, 1), max(y1 - y0 + 1, 1)
    mask = np.zeros((h, w), dtype=np.uint8)
    shifted = np.round(np.column_stack([xs - x0, ys - y0])).astype(np.int32)
    cv2.fillPoly(mask, [shifted], 1)
    if not mask.any():
        return poly.mean(axis=0), 1.0
    dist = distance_transform_edt(mask)
    iy, ix = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return np.array([x0 + ix, y0 + iy], dtype=np.float32), float(dist[iy, ix])


def _seed_points(
    width: int,
    height: int,
    grid: tuple[int, int],
    count: int | None,
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    """Stratified jittered Voronoi seeds covering the canvas.

    With ``count`` given, spread exactly that many seeds over an aspect-matched
    grid; otherwise use every cell of ``grid`` (legacy mode).
    """
    nx, ny = grid
    if count is not None:
        nx = max(1, int(round(math.sqrt(count * width / height))))
        ny = max(1, math.ceil(count / nx))
        total = nx * ny
        chosen = (
            np.linspace(0, total - 1, count, dtype=int)
            if count <= total
            else np.arange(total)
        )
        cells = [(int(idx % nx), int(idx // nx)) for idx in chosen]
    else:
        cells = [(ix, iy) for iy in range(ny) for ix in range(nx)]

    pts: list[tuple[float, float]] = []
    for ix, iy in cells:
        cx = (ix + 0.5) * width / nx
        cy = (iy + 0.5) * height / ny
        jx = rng.uniform(-0.32, 0.32) * width / nx
        jy = rng.uniform(-0.32, 0.32) * height / ny
        pts.append((float(cx + jx), float(cy + jy)))
    return pts


def generate_regions(
    width: int,
    height: int,
    grid: tuple[int, int] = DEFAULT_GRID,
    num_colors: int | None = None,
    seed: int = 0,
    num_regions: int | None = None,
) -> list[dict[str, Any]]:
    """Generate regions with up to ``num_colors`` distinct color numbers.

    ``num_regions`` requests an exact region count; when omitted, regions come
    from ``grid`` (small cells dropped, as in the original spike). ``num_colors``
    defaults to ``DEFAULT_COLORS`` (capped at the region count when
    ``num_regions`` is set). Every color in ``1..num_colors`` is used at least
    once, so ``num_colors`` may be any positive integer up to the number of
    regions.
    """
    if num_colors is not None and num_colors < 1:
        raise ValueError("num_colors must be >= 1")
    if num_regions is not None and num_regions < 1:
        raise ValueError("num_regions must be >= 1")
    if grid[0] < 1 or grid[1] < 1:
        raise ValueError("grid dimensions must be >= 1")

    canvas_box = box(0, 0, width, height)
    for attempt in range(10):
        rng = np.random.default_rng(seed + attempt * 7919)
        pts = _seed_points(width, height, grid, num_regions, rng)
        diagram = voronoi_diagram(MultiPoint(pts), envelope=canvas_box)
        polys: list[np.ndarray] = []
        for cell in diagram.geoms:
            # GEOS expands the requested envelope, so clip each cell ourselves.
            clipped = cell.intersection(canvas_box)
            if clipped.is_empty or clipped.geom_type != "Polygon":
                continue
            poly = np.asarray(clipped.exterior.coords[:-1], dtype=np.float32)
            if num_regions is None and abs(float(Polygon(poly).area)) <= SYNTH_MIN_REGION_AREA:
                continue
            if len(poly) >= 3 and abs(float(Polygon(poly).area)) > 0:
                polys.append(poly)
        if num_regions is None or len(polys) == num_regions:
            break
    else:
        raise RuntimeError(
            f"could not generate exactly {num_regions} regions in {width}x{height}"
        )

    n = len(polys)
    effective_colors = (
        num_colors
        if num_colors is not None
        else min(DEFAULT_COLORS, n) if num_regions is not None else DEFAULT_COLORS
    )
    if effective_colors > n:
        raise ValueError(
            f"num_colors={effective_colors} exceeds the number of regions ({n}); "
            "reduce num_colors or increase num_regions/grid"
        )
    numbers = np.tile(
        np.arange(1, effective_colors + 1), math.ceil(n / effective_colors)
    )[:n]
    rng.shuffle(numbers)

    regions: list[dict[str, Any]] = []
    for i, (poly, number) in enumerate(zip(polys, numbers), start=1):
        point, radius = _label_point_and_radius(poly)
        regions.append(
            {
                "id": i,
                "number": int(number),
                "polygon": poly.tolist(),
                "label_point": point.tolist(),
                "inscribed_radius": radius,
            }
        )
    return regions


def _fit_font(text: str, radius: float, fonts: list[str], rng: np.random.Generator) -> tuple[ImageFont.FreeTypeFont, tuple[int, int, int, int]]:
    size = int(np.clip(radius * 1.05, 15, 34))
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    while size >= 10:
        font = ImageFont.truetype(fonts[rng.integers(0, len(fonts))], size=size)
        bbox = probe.textbbox((0, 0), text, font=font)
        if bbox[2] - bbox[0] <= radius * 1.8:
            return font, bbox
        size -= 1
    font = ImageFont.truetype(fonts[0], size=10)
    return font, probe.textbbox((0, 0), text, font=font)


def draw_canonical(
    regions: list[dict[str, Any]],
    width: int,
    height: int,
    fonts: list[str],
    seed: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed + 991)
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)
    tokens: list[dict[str, Any]] = []

    for region in regions:
        poly = np.asarray(region["polygon"], dtype=np.float32)
        draw.line([tuple(p) for p in poly] + [tuple(poly[0])], fill=55, width=3, joint="curve")

        text = str(region["number"])
        font, bbox = _fit_font(text, region["inscribed_radius"], fonts, rng)
        x, y = region["label_point"]
        pad = 4
        b = draw.textbbox((float(x), float(y)), text, font=font, anchor="mm")
        dx = pad - b[0] if b[0] < pad else min(0, width - pad - b[2])
        dy = pad - b[1] if b[1] < pad else min(0, height - pad - b[3])
        if dx or dy:
            x, y = x + dx, y + dy
            region["label_point"] = [float(x), float(y)]
            b = draw.textbbox((float(x), float(y)), text, font=font, anchor="mm")
        draw.text((float(x), float(y)), text, font=font, fill=40, anchor="mm")
        tokens.append(
            {
                "region_id": region["id"],
                "text": text,
                "canonical_bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
            }
        )

    return np.asarray(img), tokens


def simulate_photo(
    canvas: np.ndarray,
    seed: int = 0,
    out_size: tuple[int, int] = (1400, 1100),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 271)
    h, w = canvas.shape
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    ow, oh = out_size
    margin_x, margin_y = ow * 0.07, oh * 0.09
    jitter = min(margin_x, margin_y) * 0.45
    dst = np.array(
        [
            [margin_x, margin_y],
            [ow - margin_x, margin_y],
            [ow - margin_x, oh - margin_y],
            [margin_x, oh - margin_y],
        ],
        dtype=np.float32,
    ) + rng.uniform(-jitter, jitter, size=(4, 2)).astype(np.float32)

    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(canvas, H, (ow, oh), borderValue=255)

    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    gradient = 0.88 + 0.12 * (xx / ow) - 0.08 * (yy / oh)
    vignette = 1.0 - 0.10 * (((xx - ow / 2) / (ow / 2)) ** 2 + ((yy - oh / 2) / (oh / 2)) ** 2) / 2
    illum = np.clip(gradient * vignette, 0.6, 1.1)
    noisy = warped.astype(np.float32) * illum
    noisy += rng.normal(0, 3.5, size=noisy.shape)
    photo = np.clip(noisy, 0, 255).astype(np.uint8)
    photo = cv2.GaussianBlur(photo, (0, 0), 0.6)

    ok, encoded = cv2.imencode(".jpg", photo, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if ok:
        photo = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return photo, H, dst


def generate_sample(
    sample_id: str,
    width: int = CANONICAL_W,
    height: int = CANONICAL_H,
    grid: tuple[int, int] = DEFAULT_GRID,
    num_colors: int | None = None,
    seed: int = 0,
    num_regions: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    fonts = find_fonts()
    regions = generate_regions(
        width, height, grid=grid, num_colors=num_colors, seed=seed, num_regions=num_regions
    )
    canvas, tokens = draw_canonical(regions, width, height, fonts, seed=seed)
    photo, H, dst = simulate_photo(canvas, seed=seed)

    gt: dict[str, Any] = {
        "id": sample_id,
        "canonical": {"width": width, "height": height},
        "photo_size": [int(photo.shape[1]), int(photo.shape[0])],
        "num_colors": len({int(region["number"]) for region in regions}),
        "source_quad": [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        "photo_quad": dst.tolist(),
        "regions": regions,
        "tokens": [],
    }
    for token in tokens:
        b = np.asarray(token["canonical_bbox"], dtype=np.float32).reshape(2, 2)
        pb = cv2.perspectiveTransform(b.reshape(-1, 1, 2), H).reshape(-1, 2)
        gt["tokens"].append(
            {
                "region_id": token["region_id"],
                "text": token["text"],
                "canonical_bbox": token["canonical_bbox"],
                "photo_bbox": [float(v) for v in pb.flatten()],
            }
        )
    return photo, gt


def write_dataset(
    out_dir: str | Path,
    count: int,
    seed: int = 0,
    width: int = CANONICAL_W,
    height: int = CANONICAL_H,
    grid: tuple[int, int] = DEFAULT_GRID,
    num_colors: int | None = None,
    num_regions: int | None = None,
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(count):
        sample_id = f"canvas_{i:03d}"
        photo, gt = generate_sample(
            sample_id=sample_id,
            width=width,
            height=height,
            grid=grid,
            num_colors=num_colors,
            seed=seed + i * 101,
            num_regions=num_regions,
        )
        img_path = out / f"{sample_id}.jpg"
        gt_path = out / f"{sample_id}.json"
        cv2.imwrite(str(img_path), photo)
        gt_path.write_text(json.dumps(gt, indent=2), encoding="utf-8")
        paths.append(gt_path)
    return paths
