import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pbs_spike.geometry import polygon_iou
from pbs_spike.recognize import Token, parse_numbers
from pbs_spike.rectify import rectify
from pbs_spike.segment import segment, thin_outline_mask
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


def test_thin_outline_mask_slims_strokes_but_keeps_thin_lines():
    mask = np.zeros((60, 60), dtype=np.uint8)
    cv2.line(mask, (10, 10), (10, 50), 255, 5)
    cv2.line(mask, (30, 10), (30, 50), 255, 1)

    thinned = thin_outline_mask(mask)
    thinned_bool = thinned > 0
    mask_bool = mask > 0

    assert thinned_bool.sum() < mask_bool.sum() * 0.7
    assert not np.any(thinned_bool & ~mask_bool)
    assert np.all(thinned_bool[10:51, 30])


def test_segment_keeps_detailed_polygon_for_large_region():
    h = w = 1200
    image = np.full((h, w), 255, dtype=np.uint8)
    cx = cy = 600
    teeth = 72
    points = []
    for i in range(teeth * 4):
        theta = 2 * np.pi * i / (teeth * 4)
        radius = 480 if (i // 4) % 2 == 0 else 410
        points.append([int(round(cx + radius * np.cos(theta))), int(round(cy + radius * np.sin(theta)))])
    cv2.polylines(image, [np.asarray(points, np.int32)], True, 40, 2)

    result = segment(image)
    raster = result["label_raster"]
    rid = (
        raster[:, :, 0].astype(np.int32)
        | (raster[:, :, 1].astype(np.int32) << 8)
        | (raster[:, :, 2].astype(np.int32) << 16)
    )
    target = int(rid[cy, cx])
    region = next(r for r in result["regions"] if r.raster_id == target)
    mask = (rid == target).astype(np.uint8)
    polygon_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(polygon_mask, [np.round(region.polygon).astype(np.int32)], 1)
    inter = int(np.count_nonzero((polygon_mask > 0) & (mask > 0)))
    union = int(np.count_nonzero((polygon_mask > 0) | (mask > 0)))
    assert inter / union > 0.995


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


def test_segment_keeps_narrow_number_7_region_whole():
    fixture = Path(__file__).parent / "fixtures" / "reg7_scan.png"
    gray = cv2.imread(str(fixture), cv2.IMREAD_GRAYSCALE)
    assert gray is not None

    result = segment(gray)
    raster = result["label_raster"]
    ids = (
        raster[:, :, 0].astype(np.int32)
        | (raster[:, :, 1].astype(np.int32) << 8)
        | (raster[:, :, 2].astype(np.int32) << 16)
    )
    # Upper leaf and lower body of the region labeled 7 must stay connected.
    upper = int(ids[34, 19])
    lower = int(ids[82, 34])
    assert upper > 0
    assert upper == lower
    region = next(r for r in result["regions"] if r.raster_id == upper)
    assert region.area > 500


def test_segment_reports_unmatched_border_endpoints_beyond_reach(caplog):
    class _Stub:
        name = "stub"

        def suggest_image(self, image):
            return []

        def suggest_boxes(self, image, boxes):
            return [(None, 0.0)] * len(boxes)

    image = np.full((120, 240), 255, dtype=np.uint8)
    # Knock-out edges sit 12 px from the 8x8 token bbox, beyond the 11 px
    # admitted reach, so no bridge can be drawn.
    for y in (72, 88):
        cv2.line(image, (0, y), (103, y), 205, 1)
        cv2.line(image, (136, y), (239, y), 205, 1)
    image[76:84, 116:124] = 35
    parsed = parse_numbers(image, _Stub())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[116, 76, 124, 84],
            centroid=np.array([120.0, 80.0], dtype=np.float32),
            suggestion=26,
            suggestion_confidence=0.99,
            label_source="core_ocr",
            neighbor_count=2,
            touches_outline=True,
            glyph_count=2,
        )
    ]

    with caplog.at_level(logging.WARNING, logger="pbs_spike.segment"):
        result = segment(image, parsed_numbers=parsed)

    completion = result["border_completion"]
    assert completion["bridges_drawn"] == 0
    assert completion["unmatched_endpoint_count"] == 4
    assert len(completion["unmatched_border_zones"]) == 1
    assert completion["unmatched_border_zones"][0]["token_id"] == 0
    assert "unmatched border endpoints" in caplog.text


def test_segment_reports_leak_for_large_label_knockout_beyond_fixed_window():
    class _Stub:
        name = "stub"

        def suggest_image(self, image):
            return []

        def suggest_boxes(self, image, boxes):
            return [(None, 0.0)] * len(boxes)

    # A 40 px wide label whose knock-out edges sit 19 px from its bbox: beyond
    # the fixed 15 px diagnostic window, but inside the size-scaled one.
    image = np.full((140, 260), 255, dtype=np.uint8)
    for y in (50, 90):
        cv2.line(image, (0, y), (61, y), 45, 1)
        cv2.line(image, (138, y), (259, y), 45, 1)
    image[60:80, 84:116] = 35  # large glyph block inside the knock-out
    parsed = parse_numbers(image, _Stub())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[80, 56, 120, 84],
            centroid=np.array([100.0, 70.0], dtype=np.float32),
            suggestion=20,
            suggestion_confidence=0.99,
            label_source="core_ocr",
            neighbor_count=2,
            touches_outline=True,
            glyph_count=2,
        )
    ]

    result = segment(image, parsed_numbers=parsed)

    completion = result["border_completion"]
    assert completion["bridges_drawn"] == 0
    assert completion["unmatched_endpoint_count"] == 4
    assert len(completion["unmatched_border_zones"]) == 1
    # The walls stayed open, so the strip between them is not its own region.
    assert len(result["regions"]) == 1


def test_segment_heals_preexisting_facing_stubs_and_ignores_perpendicular_spurs():
    class _Stub:
        name = "stub"

        def suggest_image(self, image):
            return []

        def suggest_boxes(self, image, boxes):
            return [(None, 0.0)] * len(boxes)

    # A wall that was already broken before erasure has facing stub ends near
    # the label zone; the geometric cost ceiling admits them and they heal.
    # Two free-floating perpendicular spurs near the zone must stay unbridged.
    image = np.full((160, 260), 255, dtype=np.uint8)
    cv2.line(image, (0, 50), (96, 50), 45, 1)
    cv2.line(image, (120, 50), (259, 50), 45, 1)
    image[70:78, 98] = 45   # spur perpendicular to any stub-to-stub bridge
    image[70:78, 118] = 45
    image[62:74, 102:114] = 35  # label glyph
    parsed = parse_numbers(image, _Stub())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[100, 60, 116, 76],
            centroid=np.array([108.0, 68.0], dtype=np.float32),
            suggestion=20,
            suggestion_confidence=0.99,
            label_source="core_ocr",
            neighbor_count=2,
            touches_outline=True,
            glyph_count=2,
        )
    ]

    result = segment(image, parsed_numbers=parsed)

    line = result["line_mask"] > 0
    # The pre-existing wall break heals end to end.
    assert np.all(line[50, :] > 0)
    assert result["border_completion"]["bridges_drawn"] == 1
    # The perpendicular spurs are not bridged to each other or the wall.
    assert not np.any(line[77, 99:118])
    assert not np.any(line[78:100, 100:117])
    # Healing the wall split nothing that erasing opened, and the spurs do not
    # face each other, so no zone is reported.
    assert result["border_completion"]["unmatched_border_zones"] == []


def test_segment_dismisses_facing_ends_that_seal_no_region():
    class _Stub:
        name = "stub"

        def suggest_image(self, image):
            return []

        def suggest_boxes(self, image, boxes):
            return [(None, 0.0)] * len(boxes)

    # A decorative stroke severed over open canvas: its facing ends dangle
    # near the label zone beyond bridging reach, but sealing them only
    # completes a free-floating line and divides no free space. The zone is
    # benign and must not reach verification reports.
    image = np.full((120, 220), 255, dtype=np.uint8)
    cv2.line(image, (70, 64), (86, 64), 45, 1)
    cv2.line(image, (128, 64), (144, 64), 45, 1)
    image[62:74, 102:114] = 35  # label glyph between the stroke halves
    parsed = parse_numbers(image, _Stub())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[100, 60, 116, 76],
            centroid=np.array([108.0, 68.0], dtype=np.float32),
            suggestion=20,
            suggestion_confidence=0.99,
            label_source="core_ocr",
            neighbor_count=2,
            touches_outline=True,
            glyph_count=2,
        )
    ]

    result = segment(image, parsed_numbers=parsed)

    completion = result["border_completion"]
    assert completion["bridges_drawn"] == 0
    assert completion["unmatched_endpoint_count"] == 0
    assert completion["unmatched_border_zones"] == []
    # The severed decorative stroke is left exactly as the template drew it.
    line = result["line_mask"] > 0
    assert np.all(line[64, 70:87] > 0)
    assert np.all(line[64, 128:145] > 0)
    assert not np.any(line[64, 87:128])


def test_segment_bridges_small_token_far_knockout_walls():
    class _Stub:
        name = "stub"

        def suggest_image(self, image):
            return []

        def suggest_boxes(self, image, boxes):
            return [(None, 0.0)] * len(boxes)

    image = np.full((120, 200), 255, dtype=np.uint8)
    for y in (40, 60):
        cv2.line(image, (0, y), (80, y), 205, 1)
        cv2.line(image, (98, y), (199, y), 205, 1)
    image[46:54, 85:93] = 35  # 8x8 token inside a 17-18px white knock-out gap
    parsed = parse_numbers(image, _Stub())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[85, 46, 93, 54],
            centroid=np.array([89.0, 50.0], dtype=np.float32),
            suggestion=26,
            suggestion_confidence=0.99,
            label_source="core_ocr",
            neighbor_count=2,
            touches_outline=True,
            glyph_count=2,
        )
    ]

    result = segment(image, parsed_numbers=parsed)

    assert len(result["regions"]) == 3
    assert np.all(result["line_mask"][40, :] > 0)
    assert np.all(result["line_mask"][60, :] > 0)


def test_segment_erases_glyph_crumbs_outside_glyph_boxes_and_poly():
    class _Stub:
        name = "stub"

        def suggest_image(self, image):
            return []

        def suggest_boxes(self, image, boxes):
            return [(None, 0.0)] * len(boxes)

    image = np.full((100, 100), 255, dtype=np.uint8)
    image[30:38, 30:36] = 45  # main glyph block
    image[39:41, 30:36] = 45  # detached bottom stroke fragment
    parsed = parse_numbers(image, _Stub())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[30, 30, 36, 41],
            centroid=np.array([33.0, 35.5], dtype=np.float32),
            suggestion=17,
            suggestion_confidence=0.99,
            label_source="image_ocr",
            poly=[[31, 30], [36, 30], [36, 38], [31, 38]],
            glyph_boxes=[[30, 30, 36, 38]],
            neighbor_count=1,
            touches_outline=False,
            glyph_count=2,
        )
    ]

    result = segment(image, parsed_numbers=parsed)

    assert np.any(result["digit_mask"][39:41, 30:36] > 0)
    assert np.any(result["digit_mask"][30:38, 30:31] > 0)
    assert not np.any((result["line_mask"][30:41, 30:36] > 0) & (image[30:41, 30:36] < 160))


def test_segment_erases_unread_halo_fused_two_glyph_label():
    class _Stub:
        name = "stub"

        def suggest_image(self, image):
            return []

        def suggest_boxes(self, image, boxes):
            return [(None, 0.0)] * len(boxes)

    height, width = 260, 320
    image = np.full((height, width), 255, dtype=np.uint8)
    for x in range(0, width, 80):
        cv2.line(image, (min(x, width - 1), 0), (min(x, width - 1), height - 1), 215, 1)
    for y in range(0, height, 65):
        cv2.line(image, (0, min(y, height - 1)), (width - 1, min(y, height - 1)), 215, 1)
    image[27:47, 18:26] = 45
    image[27:47, 28:36] = 45
    image[28:46, 26:28] = 220  # fused anti-aliased halo between the two glyphs
    image[28:46, 17:18] = 220
    image[28:46, 36:37] = 220

    parsed = parse_numbers(image, _Stub())
    token = next(t for t in parsed.tokens if t.bbox[0] <= 36 and t.bbox[2] >= 18)
    assert token.suggestion is None
    assert token.touches_outline is False

    result = segment(image, parsed_numbers=parsed)

    assert len(result["digits"]) == 1
    assert not np.any((result["line_mask"] > 0) & (image < 160))


def test_segment_erases_glyph_without_swallowing_adjacent_single_tone_wall():
    class _Stub:
        name = "stub"

        def suggest_image(self, image):
            return []

        def suggest_boxes(self, image, boxes):
            return [(None, 0.0)] * len(boxes)

    image = np.full((160, 120), 255, dtype=np.uint8)
    cv2.line(image, (32, 0), (32, 159), 45, 1)  # wall 1 px outside glyph bbox
    image[46:74, 34:42] = 45  # isolated single-tone glyph
    parsed = parse_numbers(image, _Stub())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[34, 46, 42, 74],
            centroid=np.array([38.0, 60.0], dtype=np.float32),
            neighbor_count=1,
            touches_outline=False,
        )
    ]

    result = segment(image, parsed_numbers=parsed)

    assert not np.any(result["digit_mask"][:, 32])
    assert np.all(result["line_mask"][:, 32] > 0)
    assert np.any(result["digit_mask"][46:74, 34:42] > 0)
    assert len(result["regions"]) == 2


def test_segment_single_tone_border_inside_detection_box_erased_and_resealed():
    class _Stub:
        name = "stub"

        def suggest_image(self, image):
            return []

        def suggest_boxes(self, image, boxes):
            return [(None, 0.0)] * len(boxes)

    # Single-tone template: wall and glyph share one ink intensity. The
    # detection box is larger than the glyph, so the border stub tips inside
    # the box (but outside the text) are seeded with the glyph and erased;
    # bridging must reseal the interrupted wall afterwards.
    image = np.full((120, 200), 255, dtype=np.uint8)
    cv2.line(image, (0, 60), (85, 60), 45, 1)
    cv2.line(image, (115, 60), (199, 60), 45, 1)
    image[52:68, 88:112] = 45  # glyph inside the white knock-out
    parsed = parse_numbers(image, _Stub())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[82, 50, 118, 70],
            centroid=np.array([100.0, 60.0], dtype=np.float32),
            suggestion=20,
            suggestion_confidence=0.99,
            label_source="image_ocr",
            neighbor_count=2,
            touches_outline=True,
            glyph_count=2,
        )
    ]

    result = segment(image, parsed_numbers=parsed)

    digit = result["digit_mask"] > 0
    line = result["line_mask"] > 0
    # Border ink inside the oversized detection box is erased with the glyph.
    assert np.any(digit[60, 82:86])
    assert np.any(digit[60, 115:119])
    # The glyph itself is erased; only the 1-px resealing bridge crosses the
    # former glyph area along the wall row (y=60, local row 8 of 52:68).
    ink = image[52:68, 88:112] < 160
    residual = line[52:68, 88:112] & ink
    assert not np.any(residual[:8, :])
    assert not np.any(residual[9:, :])
    assert np.all(digit[52:68, 88:112])
    # The interrupted wall is resealed end to end, so the canvas keeps two
    # separate regions instead of leaking into one.
    assert np.all(line[60, :] > 0)
    assert len(result["regions"]) == 2
    assert result["border_completion"]["bridges_drawn"] >= 1


def test_segment_parsed_fallback_uses_shared_masks_and_drops_dust():
    from pbs_spike.imaging import (
        dark_core_mask,
        detect_two_tone,
        weak_ink_mask,
    )
    from pbs_spike.recognize import ParsedNumbers
    from pbs_spike.rectify import _estimate_background

    image = np.full((80, 100), 255, dtype=np.uint8)
    cv2.line(image, (0, 40), (99, 40), 215, 1)
    image[20, 20] = 220  # isolated single-pixel speck

    result = segment(image, parsed_numbers=ParsedNumbers(tokens=[]))

    bg = _estimate_background(image)
    expected_weak = weak_ink_mask(image, bg)
    expected_core = dark_core_mask(
        image, bg, expected_weak, detect_two_tone(image, bg, expected_weak)
    )
    assert expected_core.dtype == bool
    assert np.array_equal(result["dark"].astype(bool), expected_weak)
    assert not np.any(result["line_mask"][20, 20])


def test_endpoint_tangent_rejects_invalid_endpoints_and_traces_stub():
    from pbs_spike.segment import _endpoint_tangent

    isolated = np.zeros((21, 21), dtype=bool)
    isolated[10, 10] = True
    assert _endpoint_tangent(isolated, 10, 10) is None

    junction = np.zeros((21, 21), dtype=bool)
    junction[10, 9:12] = True
    assert _endpoint_tangent(junction, 10, 10) is None

    stub = np.zeros((21, 21), dtype=bool)
    stub[10, 10:15] = True
    tangent = _endpoint_tangent(stub, 10, 10)
    assert tangent is not None
    assert np.allclose(tangent, [-1.0, 0.0])


class _SegmentStubOCR:
    name = "stub"

    def suggest_image(self, image):
        return []

    def suggest_boxes(self, image, boxes):
        return [(None, 0.0)] * len(boxes)


def test_segment_removes_straddled_26_and_keeps_regions_separated():
    image = np.full((120, 240), 255, dtype=np.uint8)
    cv2.line(image, (0, 60), (99, 60), 205, 1)
    cv2.line(image, (129, 60), (239, 60), 205, 1)
    image[54:67, 106:122] = 35  # two-glyph label sitting across the line
    parsed = parse_numbers(image, _SegmentStubOCR())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[106, 54, 122, 67],
            centroid=np.array([114.0, 60.5], dtype=np.float32),
            suggestion=26,
            suggestion_confidence=0.99,
            label_source="core_ocr",
            neighbor_count=2,
            touches_outline=True,
            glyph_count=2,
        )
    ]

    result = segment(image, parsed_numbers=parsed)

    assert len(result["regions"]) == 2
    assert np.all(result["line_mask"][60, :] > 0)
    outline = result["outline_mask"][54:67, 106:122] > 0
    glyph = image[54:67, 106:122] < 160
    # Only the 1-px resealed bridge on row y=60 may cross the erased glyph.
    glyph[6, :] = False
    assert not np.any(outline & glyph)


def test_segment_reconstructs_inline_ribbon_walls_around_20():
    image = np.full((120, 200), 255, dtype=np.uint8)
    for y in (40, 60):
        cv2.line(image, (0, y), (80, y), 205, 1)
        cv2.line(image, (98, y), (199, y), 205, 1)
    image[46:55, 85:94] = 35
    parsed = parse_numbers(image, _SegmentStubOCR())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[85, 46, 94, 55],
            centroid=np.array([89.5, 50.5], dtype=np.float32),
            suggestion=20,
            suggestion_confidence=0.99,
            label_source="core_ocr",
            neighbor_count=2,
            touches_outline=True,
            glyph_count=2,
        )
    ]

    result = segment(image, parsed_numbers=parsed)

    assert len(result["regions"]) == 3
    assert np.all(result["line_mask"][40, :] > 0)
    assert np.all(result["line_mask"][60, :] > 0)
    glyph_area = result["outline_mask"][46:55, 85:94] > 0
    assert not np.any(glyph_area)
    assert not np.any(result["line_mask"][46:55, 85:94] > 0)


def test_segment_erases_both_glyphs_when_one_touches_outline():
    image = np.full((120, 120), 255, dtype=np.uint8)
    cv2.line(image, (60, 0), (60, 119), 205, 1)
    image[40:58, 30:38] = 35  # isolated glyph
    image[40:58, 52:60] = 35  # adjacent glyph touching the line halo
    parsed = parse_numbers(image, _SegmentStubOCR())
    parsed.tokens = [
        Token(
            token_id=0,
            bbox=[30, 40, 60, 58],
            centroid=np.array([45.0, 49.0], dtype=np.float32),
            suggestion=23,
            suggestion_confidence=0.99,
            label_source="core_ocr",
            neighbor_count=2,
            touches_outline=True,
            glyph_count=2,
            glyph_boxes=[[30, 40, 38, 58], [52, 40, 60, 58]],
        )
    ]

    result = segment(image, parsed_numbers=parsed)

    digit = result["digit_mask"] > 0
    assert np.all(digit[40:58, 30:38])
    assert np.all(digit[40:58, 52:60])
    assert not np.any((result["line_mask"] > 0) & (image < 160))
    assert np.all(result["line_mask"][:, 60] > 0)
    assert len(result["regions"]) == 2


def test_parsed_pipeline_keeps_narrow_number_7_region_whole():
    fixture = Path(__file__).parent / "fixtures" / "reg7_scan.png"
    gray = cv2.imread(str(fixture), cv2.IMREAD_GRAYSCALE)
    assert gray is not None

    parsed = parse_numbers(gray, _SegmentStubOCR())
    assert parsed.tokens
    result = segment(gray, parsed_numbers=parsed)
    raster = result["label_raster"]
    ids = (
        raster[:, :, 0].astype(np.int32)
        | (raster[:, :, 1].astype(np.int32) << 8)
        | (raster[:, :, 2].astype(np.int32) << 16)
    )
    upper = int(ids[34, 19])
    lower = int(ids[82, 34])
    assert upper > 0
    assert upper == lower
    region = next(r for r in result["regions"] if r.raster_id == upper)
    assert region.area > 500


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


def test_match_endpoints_bails_when_endpoint_count_exceeds_cap():
    from pbs_spike.config import COMPLETION_MAX_ENDPOINTS
    from pbs_spike.segment import _match_endpoints

    def endpoint(x, y, tx, ty):
        return {
            "pos": np.array([x, y], dtype=np.float64),
            "tangent": np.array([tx, ty], dtype=np.float64),
        }

    pairs = []
    for y in (10, 80, 150):
        pairs.append(endpoint(10, y, 1, 0))
        pairs.append(endpoint(20, y, -1, 0))

    assert len(pairs) == COMPLETION_MAX_ENDPOINTS
    matched = _match_endpoints(pairs, scale=10.0)
    assert {tuple(sorted(pair)) for pair in matched} == {(0, 1), (2, 3), (4, 5)}

    over_cap = pairs + [endpoint(100, 200, 1, 0)]
    assert len(over_cap) > COMPLETION_MAX_ENDPOINTS
    assert _match_endpoints(over_cap, scale=10.0) == []
