import numpy as np

from pbs_spike.geometry import box_iou
from pbs_spike.recognize import group_tokens
from pbs_spike.rectify import rectify
from pbs_spike.segment import segment
from pbs_spike.synth import generate_sample


def _digit(x0, x1, y0=0, y1=30):
    return {
        "bbox": [x0, y0, x1, y1],
        "centroid": np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=np.float32),
        "area": (x1 - x0) * (y1 - y0),
    }


def test_group_tokens_pairs_two_digit_labels_geometrically():
    digits = [
        _digit(10, 16),
        _digit(20, 26),
        _digit(100, 106),
        _digit(110, 116),
        _digit(200, 206),
    ]
    tokens = group_tokens(digits)
    assert len(tokens) == 3
    assert [t.components for t in tokens] == [[0, 1], [2, 3], [4]]
    assert tokens[0].bbox == [10, 0, 26, 30]
    assert tokens[1].bbox == [100, 0, 116, 30]


def test_group_tokens_never_merges_more_than_two_digits():
    digits = [_digit(300, 306), _digit(310, 316), _digit(320, 326)]
    tokens = group_tokens(digits)
    assert len(tokens) == 2
    assert max(len(t.components) for t in tokens) == 2
    assert sum(len(t.components) for t in tokens) == 3


def test_group_tokens_respects_outline_barrier():
    digits = [_digit(10, 16), _digit(20, 26)]
    line_mask = np.zeros((30, 40), dtype=np.uint8)
    line_mask[:, 18] = 255
    tokens = group_tokens(digits, line_mask=line_mask)
    assert len(tokens) == 2
    assert all(len(t.components) == 1 for t in tokens)


def test_group_tokens_recovers_synthetic_gt_tokens():
    photo, gt = generate_sample(
        "tokens", width=900, height=1200, grid=(4, 5), num_colors=12, seed=11
    )
    rectified = rectify(
        photo, size=(900, 1200), quad=np.asarray(gt["photo_quad"], dtype=np.float32)
    )["image"]
    segmentation = segment(rectified)
    tokens = group_tokens(
        segmentation["digits"], line_mask=segmentation["line_mask"]
    )
    gt_boxes = [np.asarray(token["canonical_bbox"], dtype=float) for token in gt["tokens"]]
    assert len(tokens) == len(gt_boxes) == 20
    for token in tokens:
        best = max(box_iou(np.asarray(token.bbox, dtype=float), gt_box) for gt_box in gt_boxes)
        assert best > 0.5


class _FakeCoreOCR:
    name = "fake"

    def __init__(self, result=(21, 0.99)):
        self.result = result
        self.boxes = []

    def suggest(self, crop):
        return None, 0.0

    def suggest_image(self, image):
        return []

    def suggest_boxes(self, image, boxes):
        self.boxes.extend([list(map(int, box)) for box in boxes])
        return [self.result for _ in boxes]


def _core_segmentation(h=140, w=120, digit_boxes=None, region_id=1):
    raster = np.zeros((h, w, 3), dtype=np.uint8)
    raster[:, :, 0] = region_id
    regions = [
        type("R", (), {"raster_id": region_id})(),
    ]
    return {
        "digits": digit_boxes
        if digit_boxes is not None
        else [{"bbox": [2, 2, 10, 20]}],
        "label_raster": raster,
        "regions": regions,
        "line_mask": np.zeros((h, w), dtype=np.uint8),
        "digit_mask": np.zeros((h, w), dtype=np.uint8),
    }


def _draw_glyph(gray, x0, y0, x1, y1, value=35):
    gray[y0:y1, x0:x1] = value


def test_core_recovery_pairs_and_replaces_single_digit_partner():
    from pbs_spike.recognize import Token, recover_core_labels

    gray = np.full((140, 120), 220, dtype=np.uint8)
    _draw_glyph(gray, 50, 30, 57, 48)
    seg = _core_segmentation()
    partner = Token(
        token_id=0,
        bbox=[61, 30, 66, 48],
        centroid=np.array([63.5, 39.0], dtype=np.float32),
        components=[4],
        raster_id=1,
        suggestion=2,
        suggestion_confidence=0.8,
        label_source="crop_ocr",
    )
    ocr = _FakeCoreOCR((21, 0.99))

    tokens = recover_core_labels(gray, seg, [], [partner], ocr)

    assert ocr.boxes == [[50, 30, 66, 48]]
    assert len(tokens) == 1
    assert tokens[0].suggestion == 21
    assert tokens[0].label_source == "core_ocr"
    assert tokens[0].bbox == [50, 30, 66, 48]


def test_core_recovery_rejects_two_glyph_candidate_read_as_one_digit():
    from pbs_spike.recognize import recover_core_labels

    gray = np.full((140, 120), 220, dtype=np.uint8)
    _draw_glyph(gray, 40, 30, 47, 48)
    _draw_glyph(gray, 49, 30, 56, 48)
    seg = _core_segmentation()
    ocr = _FakeCoreOCR((2, 0.99))

    tokens = recover_core_labels(gray, seg, [], [], ocr)

    assert ocr.boxes == [[40, 30, 56, 48]]
    assert tokens == []


def test_core_recovery_skips_solo_glyph_with_unpaired_neighbor():
    from pbs_spike.recognize import recover_core_labels

    gray = np.full((140, 120), 220, dtype=np.uint8)
    _draw_glyph(gray, 40, 30, 47, 50)
    _draw_glyph(gray, 49, 34, 56, 45)
    seg = _core_segmentation()
    ocr = _FakeCoreOCR((12, 0.99))

    tokens = recover_core_labels(gray, seg, [], [], ocr)

    assert ocr.boxes == []
    assert tokens == []


def test_core_recovery_dedupes_region_by_highest_confidence_and_ignores_low_conf():
    from pbs_spike.recognize import recover_core_labels

    gray = np.full((160, 180), 220, dtype=np.uint8)
    _draw_glyph(gray, 30, 40, 37, 58)
    _draw_glyph(gray, 120, 40, 127, 58)
    seg = _core_segmentation(h=160, w=180)

    class _OCR:
        name = "fake"

        def suggest_boxes(self, image, boxes):
            return [(12, 0.8), (21, 0.99)]

    ocr = _OCR()
    tokens = recover_core_labels(gray, seg, [], [], ocr)
    assert len(tokens) == 1
    assert tokens[0].suggestion == 21
    assert tokens[0].raster_id == 1

    class _LowOCR:
        name = "fake"

        def suggest_boxes(self, image, boxes):
            return [(12, 0.69) for _ in boxes]

    assert recover_core_labels(gray, seg, [], [], _LowOCR()) == []


def test_recognize_assigns_cluster_after_core_recovery():
    from pbs_spike.recognize import recognize

    gray = np.full((140, 120), 220, dtype=np.uint8)
    _draw_glyph(gray, 50, 30, 57, 48)
    seg = _core_segmentation(digit_boxes=[])
    detections = [{"bbox": [2.0, 2.0, 10.0, 20.0], "value": 5, "score": 0.1}]
    ocr = _FakeCoreOCR((23, 0.99))

    result = recognize(gray, seg, 12, ocr, detections=detections)

    assert len(result["tokens"]) == 1
    token = result["tokens"][0]
    assert token.label_source == "core_ocr"
    assert token.cluster == 23
    assert result["clusters"][23]["size"] == 1
