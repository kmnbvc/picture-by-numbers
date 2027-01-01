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


def _encode_region_ids(ids: np.ndarray) -> np.ndarray:
    raster = np.zeros((*ids.shape, 3), dtype=np.uint8)
    raster[:, :, 0] = (ids & 0xFF).astype(np.uint8)
    raster[:, :, 1] = ((ids >> 8) & 0xFF).astype(np.uint8)
    raster[:, :, 2] = ((ids >> 16) & 0xFF).astype(np.uint8)
    return raster


class _RegionStub:
    def __init__(self, raster_id, area):
        self.raster_id = raster_id
        self.area = area


def _token(bbox, *, suggestion=None, confidence=0.0, glyph_count=None):
    from pbs_spike.recognize import Token

    if glyph_count is None:
        glyph_count = 2 if suggestion is not None and suggestion >= 10 else 1
    x0, y0, x1, y1 = bbox
    return Token(
        token_id=0,
        bbox=list(bbox),
        centroid=np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=np.float32),
        suggestion=suggestion,
        suggestion_confidence=confidence,
        glyph_count=glyph_count,
    )


def test_assign_tokens_uses_bbox_overlap_instead_of_only_centroid():
    from pbs_spike.recognize import assign_tokens_to_regions

    ids = np.ones((20, 40), dtype=np.int32)
    ids[:, 20:] = 2
    regions = [_RegionStub(1, 400), _RegionStub(2, 400)]
    token = _token([2, 5, 30, 15], suggestion=5, confidence=0.9)
    # The centroid falls on the right region, but most of the label box is
    # over the left region.
    token.centroid[:] = [25.0, 10.0]

    assign_tokens_to_regions([token], _encode_region_ids(ids), regions)

    assert token.raster_id == 1


def test_assign_tokens_prefers_unowned_region_for_overflowing_micro_cell():
    from pbs_spike.recognize import assign_tokens_to_regions

    ids = np.full((20, 30), 2, dtype=np.int32)
    ids[5:10, 5:10] = 1  # 5x5 micro-cell inside the larger region
    regions = [_RegionStub(1, 25), _RegionStub(2, 575)]
    owner = _token([20, 12, 28, 18], suggestion=7, confidence=0.99)
    overflow = _token([4, 4, 15, 11], suggestion=17, confidence=0.8)
    # Without the conflict rule the overflow box has more pixels in region 2.
    assign_tokens_to_regions(
        [overflow, owner], _encode_region_ids(ids), regions
    )

    assert owner.raster_id == 2
    assert overflow.raster_id == 1


def test_assign_tokens_ignores_tiny_sliver_pocket_under_glyph_mask():
    from pbs_spike.recognize import assign_tokens_to_regions

    ids = np.full((24, 24), 2, dtype=np.int32)
    ids[10:12, 10:12] = 1  # 4 px residual pocket
    glyph_mask = np.zeros((24, 24), dtype=bool)
    glyph_mask[10:12, 10:12] = True  # all glyph pixels fall in the pocket
    regions = [_RegionStub(1, 4), _RegionStub(2, 572)]
    token = _token([5, 5, 17, 17], suggestion=8, confidence=0.9)

    assign_tokens_to_regions(
        [token],
        _encode_region_ids(ids),
        regions,
        glyph_mask=glyph_mask,
    )

    assert token.raster_id == 2


def test_assign_and_cluster_dedupes_region_tokens_and_keeps_single_unread():
    from pbs_spike.recognize import ParsedNumbers, assign_and_cluster_tokens

    gray = np.full((40, 60), 240, dtype=np.uint8)
    ids = np.ones((40, 60), dtype=np.int32)
    ids[:, 30:] = 2
    seg = {
        "label_raster": _encode_region_ids(ids),
        "regions": [_RegionStub(1, 1200), _RegionStub(2, 1200)],
    }
    two_digit = _token([5, 5, 25, 15], suggestion=23, confidence=0.8)
    partial = _token([5, 5, 12, 15], suggestion=2, confidence=0.95)
    unread = _token([35, 20, 42, 30], suggestion=None, glyph_count=1)
    parsed = ParsedNumbers(tokens=[two_digit, partial, unread])

    result = assign_and_cluster_tokens(gray, parsed, seg, num_colors=6)

    tokens = result["tokens"]
    assert len(tokens) == 2
    assert tokens[0].suggestion == 23
    assert tokens[0].cluster == 23
    assert tokens[0].crop.shape == (32, 32)
    assert tokens[1].suggestion is None
    assert tokens[1].raster_id == 2
    assert tokens[1].cluster == -1
    assert set(result["clusters"]) == {-1, 23}


def test_assign_and_cluster_single_token_handles_clustering_guard():
    from pbs_spike.recognize import ParsedNumbers, assign_and_cluster_tokens

    gray = np.full((30, 40), 240, dtype=np.uint8)
    ids = np.ones((30, 40), dtype=np.int32)
    seg = {
        "label_raster": _encode_region_ids(ids),
        "regions": [_RegionStub(1, 1200)],
    }
    token = _token([10, 5, 20, 15], suggestion=12, confidence=0.9)
    parsed = ParsedNumbers(tokens=[token])

    result = assign_and_cluster_tokens(gray, parsed, seg, num_colors=6)

    assert len(result["tokens"]) == 1
    assert result["tokens"][0].shape_cluster == 0
    assert result["tokens"][0].cluster == 12
    assert result["clusters"][12]["size"] == 1
    assert result["clusters"][12]["shape_clusters"] == [0]


def test_assign_and_cluster_keeps_highest_confidence_token_per_region():
    from pbs_spike.recognize import ParsedNumbers, assign_and_cluster_tokens

    gray = np.full((40, 60), 240, dtype=np.uint8)
    ids = np.ones((40, 60), dtype=np.int32)
    seg = {
        "label_raster": _encode_region_ids(ids),
        "regions": [_RegionStub(1, 2400)],
    }
    weak = _token([5, 5, 12, 15], suggestion=7, confidence=0.8)
    strong = _token([20, 5, 27, 15], suggestion=8, confidence=0.96)
    parsed = ParsedNumbers(tokens=[weak, strong])

    result = assign_and_cluster_tokens(gray, parsed, seg, num_colors=6)

    assert len(result["tokens"]) == 1
    assert result["tokens"][0].suggestion == 8
    assert result["tokens"][0].suggestion_confidence == 0.96


def test_legacy_recognize_single_token_handles_clustering_guard():
    from pbs_spike.recognize import recognize

    gray = np.full((60, 60), 240, dtype=np.uint8)
    seg = _core_segmentation(
        h=60,
        w=60,
        digit_boxes=[
            {
                "bbox": [20, 15, 32, 40],
                "centroid": np.array([26.0, 27.5], dtype=np.float32),
                "area": 120,
            }
        ],
    )
    result = recognize(gray, seg, 12, _FakeCoreOCR((None, 0.0)))

    assert len(result["tokens"]) == 1
    assert result["tokens"][0].shape_cluster == 0
    assert result["tokens"][0].cluster == -1
