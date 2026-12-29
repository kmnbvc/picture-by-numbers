import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pbs_spike.geometry import polygon_iou
from pbs_spike.rectify import rectify
from pbs_spike.segment import segment
from pbs_spike.synth import (
    draw_canonical,
    find_fonts,
    generate_regions,
    generate_sample,
)


def test_segment_recovers_generated_regions():
    w, h = 900, 1200
    regions = generate_regions(w, h, grid=(4, 5), num_colors=12, seed=11)
    canvas, _ = draw_canonical(regions, w, h, find_fonts(), seed=11)

    result = segment(canvas, min_region_area=1500)
    detected = result["regions"]
    assert len(detected) == len(regions)

    ious = []
    for region in detected:
        ious.append(max(polygon_iou(region.polygon, np.asarray(r["polygon"])) for r in regions))
    assert float(np.mean(ious)) > 0.85

    raster = result["label_raster"]
    assert set(np.unique(raster[:, :, 0]).tolist()) == set(range(len(regions) + 1))


def test_segment_detects_faint_thin_lines():
    image = np.full((300, 400), 255, dtype=np.uint8)
    for x in range(0, 400, 100):
        cv2.line(image, (x, 0), (x, 299), 225, 1)
    for y in range(0, 300, 100):
        cv2.line(image, (0, y), (399, y), 225, 1)

    result = segment(image)
    assert len(result["regions"]) == 12
    assert len(result["digits"]) == 0


def test_segment_treats_glyph_counters_as_digits_not_regions():
    image = Image.new("L", (360, 120), 255)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(find_fonts()[0], size=48)
    draw.text((20, 20), "8069", font=font, fill=35)

    result = segment(np.asarray(image))
    assert len(result["regions"]) == 1
    assert len(result["digits"]) == 4


def test_segment_splits_edge_touching_digits():
    for seed in (2, 6):
        photo, gt = generate_sample(
            "edge", width=900, height=1200, grid=(4, 5), num_colors=12, seed=seed
        )
        rectified = rectify(
            photo, size=(900, 1200), quad=np.asarray(gt["photo_quad"], dtype=np.float32)
        )["image"]
        result = segment(rectified)
        assert len(result["regions"]) == 20
        assert len(result["digits"]) == 23


def test_clean_label_hints_erases_isolated_glyph_core():
    from pbs_spike.segment import _clean_label_hints

    gray = np.full((80, 80), 220, dtype=np.uint8)
    gray[30:36, 30:36] = 50
    base = {
        "line_mask": np.zeros((80, 80), dtype=np.uint8),
        "digit_mask": np.zeros((80, 80), dtype=np.uint8),
    }

    cleaned = _clean_label_hints(
        gray, base, [[28, 28, 38, 38]], min_region_area=24, min_region_dim=5
    )

    assert cleaned is not None
    assert int(cleaned[32, 32]) >= 200
    assert int(cleaned[0, 0]) == 220
    assert _clean_label_hints(gray, base, [], 24, 5) is None

    base["digit_mask"][32, 32] = 255
    assert _clean_label_hints(gray, base, [[28, 28, 38, 38]], 24, 5) is None


def test_erase_merges_regions_rejects_candidate_that_bridges_outline():
    from pbs_spike.segment import _erase_merges_regions

    h = w = 100
    line_bool = np.zeros((h, w), dtype=bool)
    line_bool[:, 50] = True
    free_u8 = (~line_bool).astype(np.uint8)
    _, free_labels, _, _ = cv2.connectedComponentsWithStats(free_u8, connectivity=4)
    significant = {1, 2}
    xa, ya, xb, yb = 45, 40, 56, 60
    bridge = np.ones((yb - ya, xb - xa), dtype=bool)

    assert _erase_merges_regions(
        line_bool, free_labels, significant, bridge, xa, ya, xb, yb, h, w
    )
    empty = np.zeros((yb - ya, xb - xa), dtype=bool)
    assert not _erase_merges_regions(
        line_bool, free_labels, significant, empty, xa, ya, xb, yb, h, w
    )
