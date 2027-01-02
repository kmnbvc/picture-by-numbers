import cv2
import numpy as np

from pbs_spike.recognize import ParsedNumbers, parse_numbers


class _StubOCR:
    name = "stub"

    def __init__(self, suggestions=None, detections=None):
        self.suggestions = suggestions
        self.detections = detections or []
        self.boxes: list[list[int]] = []
        self.image_calls = 0

    def suggest_image(self, image):
        self.image_calls += 1
        return list(self.detections)

    def suggest_boxes(self, image, boxes):
        self.boxes.extend([list(map(int, box)) for box in boxes])
        if self.suggestions is None:
            return [(None, 0.0)] * len(boxes)
        if callable(self.suggestions):
            return [self.suggestions(box) for box in boxes]
        return [self.suggestions] * len(boxes)


def _grid_image(two_tone: bool, *, with_digit: bool = True) -> np.ndarray:
    height, width = 260, 320
    image = np.full((height, width), 255, dtype=np.uint8)
    line_value = 215 if two_tone else 45
    for x in range(0, width, 80):
        cv2.line(image, (min(x, width - 1), 0), (min(x, width - 1), height - 1), line_value, 1)
    for y in range(0, height, 65):
        cv2.line(image, (0, min(y, height - 1)), (width - 1, min(y, height - 1)), line_value, 1)
    if with_digit:
        # Two separate glyphs forming a 2-digit label and a solo glyph.
        image[27:47, 18:27] = 45
        image[27:47, 32:41] = 45
        image[27:45, 98:108] = 45
    return image


def test_parse_numbers_detects_two_tone_and_single_tone_regimes():
    two_tone = _grid_image(two_tone=True)
    parsed = parse_numbers(two_tone, _StubOCR())
    assert isinstance(parsed, ParsedNumbers)
    assert parsed.two_tone is True
    assert parsed.weak_ink_mask.dtype == bool
    assert parsed.dark_core_mask.dtype == bool
    # Faint border lines are in the weak mask but not in the dark glyph core.
    assert parsed.weak_ink_mask[0, 100]
    assert not parsed.dark_core_mask[0, 100]
    # Dark digit strokes stay in the dark core.
    assert parsed.dark_core_mask[30:45, 20:50].any()

    single_tone = _grid_image(two_tone=False)
    parsed_single = parse_numbers(single_tone, _StubOCR())
    assert parsed_single.two_tone is False
    assert parsed_single.weak_ink_mask[0, 100]
    assert parsed_single.dark_core_mask[0, 100]


def test_parse_numbers_keeps_isolated_unread_tokens_for_review():
    image = _grid_image(two_tone=False)
    ocr = _StubOCR()
    parsed = parse_numbers(image, ocr)

    assert ocr.image_calls == 1
    assert parsed.tokens
    assert all(token.suggestion is None for token in parsed.tokens)
    assert all(token.label_source == "" for token in parsed.tokens)
    assert all(token.isolated for token in parsed.tokens)
    # Both the 2-digit label and the single 7 are found from the single-tone
    # topology path and sent to batched crop recognition.
    assert len(ocr.boxes) >= 2
    assert any(token.glyph_count >= 2 for token in parsed.tokens)


def test_parse_numbers_recognizes_isolated_crop_candidates():
    image = _grid_image(two_tone=False)
    ocr = _StubOCR(suggestions=(17, 0.91))
    parsed = parse_numbers(image, ocr)

    assert parsed.tokens
    assert {token.suggestion for token in parsed.tokens} == {17}
    assert {token.label_source for token in parsed.tokens} == {"crop_ocr"}
    assert all(token.suggestion_confidence == 0.91 for token in parsed.tokens)


def test_parse_numbers_uses_dark_core_path_for_two_tone_template():
    image = _grid_image(two_tone=True)
    ocr = _StubOCR(suggestions=(23, 0.95))
    parsed = parse_numbers(image, ocr)

    assert parsed.tokens
    assert any(token.label_source == "core_ocr" for token in parsed.tokens)
    assert all(token.suggestion == 23 for token in parsed.tokens)


def test_parse_numbers_skips_crop_ocr_for_whole_image_matches():
    image = _grid_image(two_tone=False)
    ys, xs = np.where(image[20:50, 10:60] < 130)
    bbox = [
        int(xs.min() + 10),
        int(ys.min() + 20),
        int(xs.max() + 11),
        int(ys.max() + 21),
    ]
    detection = {
        "bbox": bbox,
        "poly": [
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
        ],
        "text": "17",
        "value": 17,
        "score": 0.97,
    }
    ocr = _StubOCR(suggestions=(44, 0.99), detections=[detection])
    parsed = parse_numbers(image, ocr)

    matched = [
        token
        for token in parsed.tokens
        if token.label_source == "image_ocr" and token.suggestion == 17
    ]
    assert matched
    assert matched[0].poly is not None
    # The whole-image detection matched this candidate box closely, so it was
    # not re-run through crop OCR.
    assert not any(
        abs(box[0] - bbox[0]) <= 2
        and abs(box[1] - bbox[1]) <= 2
        and abs(box[2] - bbox[2]) <= 2
        and abs(box[3] - bbox[3]) <= 2
        for box in ocr.boxes
    )


def _touching_glyph_image() -> np.ndarray:
    image = _grid_image(two_tone=True, with_digit=False)
    # The dark glyph touches the faint vertical grid line at x=80 in the weak
    # mask, so it is an outline-touching token requiring >= 0.70 confidence.
    image[26:46, 72:80] = 45
    return image


def _adjacent_pair_image() -> np.ndarray:
    image = _grid_image(two_tone=False, with_digit=False)
    # Two adjacent glyphs one pixel apart form a 2-digit label whose pair box
    # is much wider than either per-glyph detection whole-image OCR returns.
    image[27:47, 18:26] = 45
    image[27:47, 27:37] = 45
    return image


def test_parse_numbers_keeps_unread_halo_fused_two_glyph_label():
    image = _grid_image(two_tone=True, with_digit=False)
    # Two dark glyph cores whose anti-aliased weak halos fuse across a 2 px gap.
    image[27:47, 18:26] = 45
    image[27:47, 28:36] = 45
    image[28:46, 26:28] = 220
    image[28:46, 17:18] = 220
    image[28:46, 36:37] = 220

    parsed = parse_numbers(image, _StubOCR())

    near = [
        token
        for token in parsed.tokens
        if token.bbox[0] <= 36 and token.bbox[2] >= 18
    ]
    assert len(near) == 1
    token = near[0]
    assert token.suggestion is None
    assert token.glyph_count == 2
    assert token.neighbor_count == 1
    assert token.touches_outline is False


def test_parse_numbers_requires_higher_confidence_for_outline_touching_tokens():
    image = _touching_glyph_image()
    low = parse_numbers(image, _StubOCR(suggestions=(5, 0.65)))
    assert not any(token.suggestion == 5 for token in low.tokens)
    assert not low.tokens  # unconfirmed outline-touching candidates are dropped

    high = parse_numbers(image, _StubOCR(suggestions=(5, 0.75)))
    assert len(high.tokens) == 1
    token = high.tokens[0]
    assert token.touches_outline is True
    assert token.suggestion == 5
    assert token.label_source == "core_ocr"


def test_parse_numbers_rejects_single_digit_read_of_two_glyph_candidate():
    image = np.full((160, 200), 255, dtype=np.uint8)
    # Faint border mesh keeps this a two-tone template.
    cv2.line(image, (0, 100), (199, 100), 215, 1)
    cv2.line(image, (0, 160), (199, 160), 215, 1)
    for x in range(0, 200, 50):
        cv2.line(image, (x, 0), (x, 159), 215, 1)
    # Two tall dark glyph-like bars inside one cell.
    image[30:50, 20:28] = 45
    image[30:50, 33:41] = 45

    parsed = parse_numbers(image, _StubOCR(suggestions=(2, 0.99)))
    assert not any(token.suggestion == 2 for token in parsed.tokens)


def test_parse_numbers_drops_unpaired_solo_glyph_with_adjacent_sibling():
    image = np.full((180, 220), 255, dtype=np.uint8)
    cv2.line(image, (0, 100), (219, 100), 215, 1)
    cv2.line(image, (0, 180), (219, 180), 215, 1)
    for x in range(0, 220, 55):
        cv2.line(image, (x, 0), (x, 179), 215, 1)
    # Heights differ just enough that geometric pairing rejects the pair
    # (20 > 1.8 * 11) while the sibling still sits immediately adjacent.
    image[30:50, 20:27] = 45
    image[34:45, 29:36] = 45

    parsed = parse_numbers(image, _StubOCR(suggestions=(12, 0.99)))
    assert not any(token.suggestion == 12 for token in parsed.tokens)


def test_parse_numbers_merges_overlaps_and_prefers_two_digit_geometry():
    image = _grid_image(two_tone=False)
    # Whole-image OCR sees only a 1-digit read on a 2-glyph token.
    ys, xs = np.where(image[20:55, 10:30] < 130)
    one_box = [
        int(xs.min() + 10),
        int(ys.min() + 20),
        int(xs.max() + 11),
        int(ys.max() + 21),
    ]
    detection = {
        "bbox": one_box,
        "value": 2,
        "score": 0.99,
        "poly": [
            [one_box[0], one_box[1]],
            [one_box[2], one_box[1]],
            [one_box[2], one_box[3]],
            [one_box[0], one_box[3]],
        ],
    }

    def suggestions(box):
        if box[2] - box[0] > 12:
            return 23, 0.82
        return None, 0.0

    ocr = _StubOCR(suggestions=suggestions, detections=[detection])
    parsed = parse_numbers(image, ocr)
    near = [
        token
        for token in parsed.tokens
        if token.bbox[0] <= one_box[2] and token.bbox[2] >= one_box[0]
    ]
    assert any(token.suggestion == 23 for token in near)
    assert not any(token.suggestion == 2 for token in parsed.tokens)
    assert len([t for t in near if t.suggestion == 23]) == 1


def test_parse_numbers_reads_full_pair_when_image_ocr_saw_left_glyph_only():
    image = _adjacent_pair_image()
    # Whole-image OCR returns a per-glyph detection covering only the left
    # glyph of the 2-digit label.
    detection = {
        "bbox": [18.0, 27.0, 26.0, 47.0],
        "poly": [[18, 27], [26, 27], [26, 47], [18, 47]],
        "text": "2",
        "value": 2,
        "score": 0.99,
    }

    def read(box):
        # The recognizer reads the full pair box correctly.
        if box[2] - box[0] > 12:
            return 23, 0.95
        return 2, 0.90

    ocr = _StubOCR(suggestions=read, detections=[detection])
    parsed = parse_numbers(image, ocr)

    # The pair box was probed even though it overlaps the detection.
    assert any(box[2] - box[0] > 12 for box in ocr.boxes)
    near = [t for t in parsed.tokens if t.bbox[2] > 18 and t.bbox[0] < 37]
    assert len(near) == 1
    token = near[0]
    assert token.suggestion == 23
    assert token.glyph_count == 2
    assert token.label_source == "crop_ocr"
    assert not any(t.suggestion == 2 for t in parsed.tokens)


def test_parse_numbers_reads_full_pair_when_image_ocr_saw_right_glyph_only():
    image = _adjacent_pair_image()
    detection = {
        "bbox": [27.0, 27.0, 37.0, 47.0],
        "poly": [[27, 27], [37, 27], [37, 47], [27, 47]],
        "text": "3",
        "value": 3,
        "score": 0.99,
    }

    def read(box):
        if box[2] - box[0] > 12:
            return 23, 0.95
        return 3, 0.90

    ocr = _StubOCR(suggestions=read, detections=[detection])
    parsed = parse_numbers(image, ocr)

    assert any(box[2] - box[0] > 12 for box in ocr.boxes)
    near = [t for t in parsed.tokens if t.bbox[2] > 18 and t.bbox[0] < 37]
    assert len(near) == 1
    assert near[0].suggestion == 23
    assert not any(t.suggestion == 3 for t in parsed.tokens)


def test_parse_numbers_skips_crop_ocr_when_detection_spans_the_pair():
    image = _adjacent_pair_image()
    # A tight rec-box hugs the glyph text yet still spans both glyphs, so the
    # pair candidate is already covered and no crop read is spent on it.
    detection = {
        "bbox": [19.0, 28.0, 36.0, 46.0],
        "poly": [[19, 28], [36, 28], [36, 46], [19, 46]],
        "text": "23",
        "value": 23,
        "score": 0.99,
    }
    ocr = _StubOCR(suggestions=(44, 0.99), detections=[detection])
    parsed = parse_numbers(image, ocr)

    assert not ocr.boxes
    near = [t for t in parsed.tokens if t.bbox[2] > 18 and t.bbox[0] < 37]
    assert len(near) == 1
    token = near[0]
    assert token.suggestion == 23
    assert token.label_source == "image_ocr"


def test_parse_numbers_line_mask_carries_borders_in_both_ink_regimes():
    single_tone = parse_numbers(_grid_image(two_tone=False), _StubOCR())
    assert single_tone.line_mask is not None
    # Single-tone border lines sit inside the strong dark-core mask, so only
    # the union with the classified line mask keeps the border network
    # complete instead of a near-empty halo ring.
    assert single_tone.line_mask[100, 80]
    assert single_tone.line_mask[65, 40]
    # Digit glyphs stay out of the border network.
    assert not single_tone.line_mask[35, 22]

    two_tone = parse_numbers(_grid_image(two_tone=True), _StubOCR())
    assert two_tone.line_mask is not None
    assert two_tone.line_mask[100, 80]


def test_parse_numbers_admits_minimum_width_stems_but_keeps_the_aspect_floor():
    image = _grid_image(two_tone=True, with_digit=False)
    # A sparse ``1`` core: minimum width and far taller than the aspect floor
    # allows for wider components.
    image[27:47, 100:101] = 45
    # A 2-px-wide bar of similar elongation is still rejected: above the
    # minimum width that shape reads as a border-line fragment.
    image[27:57, 120:122] = 45

    parsed = parse_numbers(image, _StubOCR())
    assert [t.bbox for t in parsed.tokens] == [[100, 27, 101, 47]]


def test_parse_numbers_keeps_unconfirmed_solid_border_mark_out_of_digits():
    from pbs_spike.segment import segment

    image = np.full((150, 150), 255, dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (149, 149), 200, 1)
    # A solid compact mark fused to the outer frame; border clearing detaches
    # it as a glyph-shaped candidate, but it has none of the stroke structure
    # of a printed digit and must stay behind the OCR-confirmation gate.
    image[0:12, 20:26] = 35

    parsed = parse_numbers(image, _StubOCR())
    assert not parsed.tokens

    result = segment(image, parsed_numbers=parsed)
    assert not np.any(result["digit_mask"][0:12, 20:26] > 0)
    assert np.any(result["line_mask"][0:12, 20:26] > 0)


def test_parse_numbers_keeps_thick_frame_fused_digit_as_review_token():
    from pbs_spike.segment import segment

    image = np.full((150, 150), 255, dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (149, 149), 200, 1)
    # A thick-stroked label fused to the outer frame whose dark core is
    # nearly solid. Real M0 canvases produce exactly this geometry (the
    # frame-fused digits carry 341-843 px of core ink at extent 0.79-0.83),
    # and extent alone cannot separate it from a filled disk (pi/4 ~= 0.785):
    # only the speck-size cap keeps it on the isolated/review-token path.
    image[0:27, 20:40] = 35
    image[8:26, 26:30] = 255  # small counters keep the core digit-like

    parsed = parse_numbers(image, _StubOCR())
    assert len(parsed.tokens) == 1
    token = parsed.tokens[0]
    assert token.suggestion is None
    assert token.neighbor_count == 1
    assert not token.touches_outline
    assert token.bbox == [20, 5, 40, 27]

    result = segment(image, parsed_numbers=parsed)
    assert np.any(result["digit_mask"][0:27, 20:40] > 0)
    assert not np.any(result["line_mask"][5:27, 20:40] > 0)


def test_parse_numbers_does_not_shrink_read_box_to_threshold_fragment():
    class _ImageOCR:
        name = "image-ocr"

        def suggest_image(self, image):
            return [
                {
                    "bbox": [38.0, 38.0, 62.0, 82.0],
                    "poly": [[38, 38], [62, 38], [62, 82], [38, 82]],
                    "text": "8",
                    "value": 8,
                    "score": 0.99,
                }
            ]

        def suggest_boxes(self, image, boxes):
            return [(None, 0.0)] * len(boxes)

    image = np.full((140, 140), 255, dtype=np.uint8)
    # One digit fragmented into two vertically separated dark components by
    # thresholding; the whole-image read still covers the full glyph.
    image[40:58, 40:60] = 45
    image[62:80, 40:60] = 45

    parsed = parse_numbers(image, _ImageOCR())

    assert len(parsed.tokens) == 1
    token = parsed.tokens[0]
    assert token.suggestion == 8
    assert token.label_source == "image_ocr"
    assert token.bbox == [38, 38, 62, 82]


def test_parse_numbers_force_whole_image_bypasses_two_tone_skip():
    class _SkippingStub(_StubOCR):
        skip_whole_image_on_two_tone = True

    image = _grid_image(two_tone=True)
    ocr = _SkippingStub()

    parse_numbers(image, ocr)
    assert ocr.image_calls == 0

    parse_numbers(image, ocr, force_whole_image=True)
    assert ocr.image_calls == 1


def _encode_region_raster(ids: np.ndarray) -> np.ndarray:
    raster = np.zeros((*ids.shape, 3), dtype=np.uint8)
    raster[:, :, 0] = (ids & 0xFF).astype(np.uint8)
    raster[:, :, 1] = ((ids >> 8) & 0xFF).astype(np.uint8)
    raster[:, :, 2] = ((ids >> 16) & 0xFF).astype(np.uint8)
    return raster


def test_needs_whole_image_fallback_checks_labeled_share_of_ink_regions():
    from pbs_spike.recognize import Token, needs_whole_image_fallback

    dark_core = np.zeros((60, 120), dtype=bool)
    dark_core[5:15, 5:15] = True
    dark_core[5:15, 45:55] = True
    dark_core[5:15, 85:95] = True
    ids = np.zeros((60, 120), dtype=np.int32)
    ids[0:20, 0:20] = 1
    ids[0:20, 40:60] = 2
    ids[0:20, 80:100] = 3
    regions = [
        type("R", (), {"raster_id": 1, "bbox": [0, 0, 20, 20]})(),
        type("R", (), {"raster_id": 2, "bbox": [40, 0, 60, 20]})(),
        type("R", (), {"raster_id": 3, "bbox": [80, 0, 100, 20]})(),
    ]
    segmentation = {
        "regions": regions,
        "label_raster": _encode_region_raster(ids),
    }

    def token(raster_id, suggestion):
        return Token(
            token_id=0,
            bbox=[0, 0, 1, 1],
            centroid=np.zeros(2, dtype=np.float32),
            raster_id=raster_id,
            suggestion=suggestion,
        )

    parsed = ParsedNumbers(two_tone=True, dark_core_mask=dark_core)
    assert needs_whole_image_fallback(parsed, segmentation, {"tokens": []})
    assert needs_whole_image_fallback(
        parsed,
        segmentation,
        {"tokens": [token(1, 23), token(2, None)]},
    )
    assert not needs_whole_image_fallback(
        parsed,
        segmentation,
        {"tokens": [token(1, 23), token(2, 24)]},
    )
    assert not needs_whole_image_fallback(
        ParsedNumbers(two_tone=False, dark_core_mask=dark_core),
        segmentation,
        {"tokens": []},
    )
    assert not needs_whole_image_fallback(
        ParsedNumbers(two_tone=True, dark_core_mask=np.zeros_like(dark_core)),
        segmentation,
        {"tokens": []},
    )


def _glyph_entry(box):
    x0, y0, x1, y1 = box
    return {
        "bbox": list(box),
        "centroid": np.array(
            [(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=np.float32
        ),
        "area": (x1 - x0) * (y1 - y0),
        "neighbor_count": 1,
        "touches_outline": False,
        "weak_label": 0,
    }


def test_parse_numbers_promoted_topology_token_keeps_crop_ocr_source(
    monkeypatch,
):
    import pbs_spike.recognize as rec_mod

    image = _grid_image(two_tone=True)
    small = _glyph_entry([120, 20, 130, 40])
    large = _glyph_entry([118, 18, 134, 42])
    line_mask = np.zeros_like(image, dtype=np.uint8)
    monkeypatch.setattr(rec_mod, "_source_b_glyphs", lambda *a, **k: [small])
    monkeypatch.setattr(
        rec_mod, "_source_c_glyphs", lambda *a, **k: ([large], line_mask)
    )
    ocr = _StubOCR(suggestions=(23, 0.95))

    parsed = rec_mod.parse_numbers(image, ocr)

    matches = [token for token in parsed.tokens if token.suggestion == 23]
    assert len(matches) == 1
    token = matches[0]
    assert token.bbox == [118, 18, 134, 42]
    assert token.label_source == "crop_ocr"


def test_parse_numbers_probe_merge_uses_full_pairing_barrier(monkeypatch):
    import pbs_spike.recognize as rec_mod

    image = _grid_image(two_tone=True)
    left = _glyph_entry([120, 30, 128, 50])
    right = _glyph_entry([130, 30, 138, 50])
    line_mask = np.zeros_like(image, dtype=np.uint8)
    line_mask[30:50, 129] = 1
    monkeypatch.setattr(rec_mod, "_source_b_glyphs", lambda *a, **k: [left])
    monkeypatch.setattr(
        rec_mod, "_source_c_glyphs", lambda *a, **k: ([right], line_mask)
    )
    ocr = _StubOCR()

    rec_mod.parse_numbers(image, ocr)

    # The synthetic source-C barrier is absent from border_mask; using the
    # full pairing barrier (border_network) must still prevent the merge.
    assert len(ocr.boxes) == 2
    assert [box for box in ocr.boxes if box == [120, 30, 138, 50]] == []


def test_needs_whole_image_fallback_ignores_ink_outside_region_raster_mask():
    from pbs_spike.recognize import Token, needs_whole_image_fallback

    dark_core = np.zeros((40, 40), dtype=bool)
    dark_core[2:4, 2:4] = True  # ink inside region 1's raster mask only
    ids = np.zeros((40, 40), dtype=np.int32)
    ids[0:10, 0:10] = 1
    ids[20:30, 20:30] = 2
    ids[30:35, 30:35] = 3
    # Regions 2 and 3 have bboxes that also cover region 1's ink pixels; only
    # the raster mask should decide which regions are ink-bearing.
    regions = [
        type("R", (), {"raster_id": 1, "bbox": [0, 0, 10, 10]})(),
        type("R", (), {"raster_id": 2, "bbox": [0, 0, 39, 39]})(),
        type("R", (), {"raster_id": 3, "bbox": [0, 0, 39, 39]})(),
    ]
    segmentation = {
        "regions": regions,
        "label_raster": _encode_region_raster(ids),
    }
    token = Token(
        token_id=0,
        bbox=[0, 0, 1, 1],
        centroid=np.zeros(2, dtype=np.float32),
        raster_id=1,
        suggestion=23,
    )

    assert not needs_whole_image_fallback(
        ParsedNumbers(two_tone=True, dark_core_mask=dark_core),
        segmentation,
        {"tokens": [token]},
    )
