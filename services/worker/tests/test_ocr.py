import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from pbs_spike.ocr import PaddleDigitOCR, _detection

_REAL_OCR_FLAG = "PBS_RUN_REAL_OCR_TESTS"
_REAL_OCR_MODELS = ("PP-OCRv6_medium_det_onnx", "PP-OCRv6_medium_rec_onnx")


class _FakeResult:
    def __init__(self, payload: dict) -> None:
        self.json = {"res": payload}


def _skip_unless_real_ocr_ready() -> None:
    if os.getenv(_REAL_OCR_FLAG) != "1":
        pytest.skip(
            f"set {_REAL_OCR_FLAG}=1 to run real PaddleOCR integration tests"
        )

    cache_home = os.getenv("PADDLE_PDX_CACHE_HOME")
    cache_root = (
        Path(cache_home).expanduser()
        if cache_home
        else Path.home() / ".paddlex"
    )
    model_root = cache_root / "official_models"
    missing = [
        model
        for model in _REAL_OCR_MODELS
        if not (model_root / model).is_dir()
    ]
    if missing:
        pytest.skip(
            f"PaddleOCR ONNX models are not cached at {model_root} "
            f"(missing: {', '.join(missing)}); warm the cache with "
            '`python -c "from pbs_spike.ocr import PaddleDigitOCR; '
            'PaddleDigitOCR()"`'
        )


def test_detection_normalizes_box_and_digits():
    det = _detection([[2, 1], [6, 1], [6, 4], [2, 4]], "n11!", 0.9)

    assert det == {
        "bbox": [2.0, 1.0, 6.0, 4.0],
        "poly": [[2.0, 1.0], [6.0, 1.0], [6.0, 4.0], [2.0, 4.0]],
        "text": "11",
        "value": 11,
        "score": 0.9,
    }
    assert _detection([0, 0, 3, 3], "abc", 0.5) is None


def test_detection_builds_rectangle_poly_and_accepts_polygon():
    rect = _detection([1, 2, 5, 7], "4", 0.8)
    assert rect["poly"] == [[1.0, 2.0], [5.0, 2.0], [5.0, 7.0], [1.0, 7.0]]

    poly = [[1, 2], [5, 1], [6, 7], [0, 8]]
    from_poly = _detection([1, 2, 6, 8], "4", 0.8, poly=poly)
    assert from_poly["poly"] == [[1.0, 2.0], [5.0, 1.0], [6.0, 7.0], [0.0, 8.0]]


def test_paddle_parse_reads_paddleocr_payload():
    result = [
        _FakeResult(
            {
                "rec_texts": ["5", "123", "n/a"],
                "rec_scores": [0.99, 0.8, 0.7],
                "rec_boxes": np.array([[0, 0, 4, 5], [10, 0, 20, 5], [0, 0, 1, 1]]),
                "rec_polys": np.array(
                    [
                        [[0, 0], [4, 0], [4, 5], [0, 5]],
                        [[10, 1], [20, 1], [20, 4], [10, 4]],
                        [[0, 0], [1, 0], [1, 1], [0, 1]],
                    ]
                ),
            }
        )
    ]

    dets = PaddleDigitOCR._parse(result)

    assert [det["value"] for det in dets] == [5, 23]
    assert dets[0]["bbox"] == [0.0, 0.0, 4.0, 5.0]
    assert dets[0]["poly"] == [[0.0, 0.0], [4.0, 0.0], [4.0, 5.0], [0.0, 5.0]]
    assert dets[1]["text"] == "123"
    assert dets[1]["poly"] == [[10.0, 1.0], [20.0, 1.0], [20.0, 4.0], [10.0, 4.0]]


def test_paddle_parse_falls_back_to_rectangle_poly():
    result = [
        _FakeResult(
            {
                "rec_texts": ["5"],
                "rec_scores": [0.99],
                "rec_boxes": np.array([[0, 0, 4, 5]]),
            }
        )
    ]

    dets = PaddleDigitOCR._parse(result)

    assert dets[0]["poly"] == [[0.0, 0.0], [4.0, 0.0], [4.0, 5.0], [0.0, 5.0]]


def test_paddle_dense_box_detection_and_padding():
    assert PaddleDigitOCR._is_dense_box([0, 0, 6, 8]) is True
    assert PaddleDigitOCR._is_dense_box([0, 0, 5, 12]) is True
    assert PaddleDigitOCR._is_dense_box([0, 0, 8, 18]) is False
    assert PaddleDigitOCR._is_dense_box([]) is False

    assert PaddleDigitOCR._dense_pad([0, 0, 5, 8]) == 1
    assert PaddleDigitOCR._dense_pad([0, 0, 5, 10]) == 2
    assert PaddleDigitOCR._dense_pad([0, 0, 5, 40]) == 2


def test_paddle_prepare_crop_dense_uses_tight_padding():
    gray = np.full((40, 40), 255, dtype=np.uint8)
    gray[10:20, 4] = 0

    tight = PaddleDigitOCR._prepare_crop(gray, [8, 10, 16, 20], pad=1, dense=True)
    loose = PaddleDigitOCR._prepare_crop(gray, [8, 10, 16, 20], pad=4, dense=False)

    assert tight.shape == (48, 40)
    assert loose.shape[0] == 48
    assert int(tight.min()) == 255
    assert int(loose.min()) < 128


def test_paddle_suggest_image_scales_poly_when_downscaled(monkeypatch):
    ocr = PaddleDigitOCR.__new__(PaddleDigitOCR)
    detection = {
        "bbox": [0.0, 0.0, 100.0, 50.0],
        "poly": [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]],
        "text": "1",
        "value": 1,
        "score": 0.9,
    }
    monkeypatch.setattr(ocr, "_predict", lambda image: [dict(detection)])
    image = np.zeros((3000, 4800), dtype=np.uint8)

    dets = ocr.suggest_image(image)

    assert dets[0]["bbox"] == [0.0, 0.0, 200.0, 100.0]
    assert dets[0]["poly"] == [[0.0, 0.0], [200.0, 0.0], [200.0, 100.0], [0.0, 100.0]]


def test_paddle_suggest_boxes_preprocesses_each_box_by_height(monkeypatch):
    ocr = PaddleDigitOCR.__new__(PaddleDigitOCR)
    gray = np.full((60, 80), 255, dtype=np.uint8)
    calls = []
    original = PaddleDigitOCR._prepare_crop

    def spy(image, bbox, *, pad=4, dense=False):
        calls.append((pad, dense))
        return original(image, bbox, pad=pad, dense=dense)

    monkeypatch.setattr(ocr, "_prepare_crop", spy)
    monkeypatch.setattr(
        ocr, "_recognize_crops", lambda crops: [(1, 0.9) for _ in crops]
    )

    results = ocr.suggest_boxes(gray, [[10, 10, 18, 18], [10, 30, 30, 50]])

    assert calls == [(1, True), (4, False)]
    assert results == [(1, 0.9), (1, 0.9)]


def test_paddle_suggest_boxes_tiny_fragment_second_pass_replaces_partial_read(
    monkeypatch,
):
    from pbs_spike.config import OCR_CROP_TINY_PAD

    ocr = PaddleDigitOCR.__new__(PaddleDigitOCR)
    gray = np.full((80, 100), 255, dtype=np.uint8)
    calls = []
    original = PaddleDigitOCR._prepare_crop

    def spy(image, bbox, *, pad=4, dense=False):
        calls.append((list(bbox), pad, dense))
        return original(image, bbox, pad=pad, dense=dense)

    batches = []

    def fake_recognize(crops):
        batches.append(len(crops))
        if len(batches) == 1:
            return [(1, 0.85), (20, 0.80)]
        return [(23, 0.92)]

    monkeypatch.setattr(ocr, "_prepare_crop", spy)
    monkeypatch.setattr(ocr, "_recognize_crops", fake_recognize)

    results = ocr.suggest_boxes(
        gray, [[10, 10, 13, 14], [10, 30, 30, 50]]
    )

    assert results == [(23, 0.92), (20, 0.80)]
    assert batches == [2, 1]
    assert calls == [
        ([10, 10, 13, 14], 1, True),
        ([10, 10, 13, 14], OCR_CROP_TINY_PAD, True),
        ([10, 30, 30, 50], 4, False),
    ]


def test_paddle_suggest_boxes_tiny_second_pass_keeps_confident_single_digit(
    monkeypatch,
):
    ocr = PaddleDigitOCR.__new__(PaddleDigitOCR)
    gray = np.full((80, 80), 255, dtype=np.uint8)
    batches = []

    def fake_recognize(crops):
        batches.append(len(crops))
        if len(batches) == 1:
            return [(7, 0.99)]
        return [(73, 0.88)]

    monkeypatch.setattr(ocr, "_recognize_crops", fake_recognize)

    results = ocr.suggest_boxes(gray, [[10, 10, 13, 14]])

    assert results == [(7, 0.99)]
    assert batches == [1, 1]


def test_paddle_suggest_boxes_tiny_second_pass_requires_margin_and_valid_value(
    monkeypatch,
):
    ocr = PaddleDigitOCR.__new__(PaddleDigitOCR)
    gray = np.full((80, 120), 255, dtype=np.uint8)
    tiny_boxes = [
        [10, 10, 13, 14],
        [30, 10, 33, 14],
        [50, 10, 53, 14],
        [70, 10, 73, 14],
    ]
    batches = []

    def fake_recognize(crops):
        batches.append(len(crops))
        if len(batches) == 1:
            return [(23, 0.90)] * len(crops)
        return [(24, 0.91), (24, 0.93), (5, 0.99), (24, 0.84)]

    monkeypatch.setattr(ocr, "_recognize_crops", fake_recognize)

    results = ocr.suggest_boxes(gray, tiny_boxes)

    # 0.01 margin too small, +0.03 accepted, alt <10 rejected, alt <0.85 rejected.
    assert results == [(23, 0.90), (24, 0.93), (23, 0.90), (23, 0.90)]
    assert batches == [4, 4]


def test_paddle_predict_uses_detector_polys_and_batched_recognizer(monkeypatch):
    class _Detector:
        def __init__(self, results):
            self.results = results
            self.images = []

        def predict(self, image):
            self.images.append(image)
            return self.results

    ocr = PaddleDigitOCR.__new__(PaddleDigitOCR)
    polys = [
        np.array([[10, 10], [20, 10], [20, 18], [10, 18]], dtype=np.float32),
        np.array([[30, 25], [60, 25], [60, 45], [30, 45]], dtype=np.float32),
        np.array([[5, 5], [5, 5], [5, 5], [5, 5]], dtype=np.float32),
    ]
    detector = _Detector([_FakeResult({"dt_polys": polys})])
    monkeypatch.setattr(ocr, "_detector", lambda: detector)
    prepare_calls = []

    def spy_prepare(image, bbox, *, pad=4, dense=False):
        prepare_calls.append((list(bbox), pad, dense))
        return np.zeros((48, 8), dtype=np.uint8)

    rec_calls = []

    def fake_recognize(crops):
        rec_calls.append(len(crops))
        return [(23, 0.91), (None, 0.0)]

    monkeypatch.setattr(ocr, "_prepare_crop", spy_prepare)
    monkeypatch.setattr(ocr, "_recognize_crops", fake_recognize)

    gray = np.full((60, 80), 255, dtype=np.uint8)
    detections = ocr._predict(gray)

    assert len(detector.images) == 1
    assert detector.images[0].shape == (60, 80, 3)
    assert prepare_calls == [
        ([10, 10, 20, 18], 1, True),
        ([30, 25, 60, 45], 4, False),
    ]
    assert rec_calls == [2]
    assert detections == [
        {
            "bbox": [10.0, 10.0, 20.0, 18.0],
            "poly": [[10.0, 10.0], [20.0, 10.0], [20.0, 18.0], [10.0, 18.0]],
            "text": "23",
            "value": 23,
            "score": 0.91,
        }
    ]


def test_paddle_predict_handles_missing_detector_payload(monkeypatch):
    class _Detector:
        def predict(self, image):
            return [_FakeResult({})]

    ocr = PaddleDigitOCR.__new__(PaddleDigitOCR)
    monkeypatch.setattr(ocr, "_detector", lambda: _Detector())
    gray = np.full((40, 40), 255, dtype=np.uint8)

    assert ocr._predict(gray) == []


def test_paddle_suggest_image_falls_back_to_fused_pipeline(monkeypatch):
    class _Detector:
        def predict(self, image):
            return [
                _FakeResult(
                    {
                        "dt_polys": [
                            np.array(
                                [[10, 10], [30, 10], [30, 30], [10, 30]],
                                dtype=np.float32,
                            )
                        ]
                    }
                )
            ]

    class _FusedEngine:
        def __init__(self):
            self.images = []

        def predict(self, image):
            self.images.append(image)
            return [
                _FakeResult(
                    {
                        "rec_texts": ["18"],
                        "rec_scores": [0.92],
                        "rec_boxes": np.array([[10, 10, 30, 30]]),
                    }
                )
            ]

    ocr = PaddleDigitOCR.__new__(PaddleDigitOCR)
    engine = _FusedEngine()
    ocr._engine = engine
    monkeypatch.setattr(ocr, "_detector", lambda: _Detector())

    def fail_recognizer(crops):
        raise RuntimeError("recognizer API mismatch")

    monkeypatch.setattr(ocr, "_recognize_crops", fail_recognizer)
    gray = np.full((60, 80), 255, dtype=np.uint8)

    detections = ocr.suggest_image(gray)

    assert len(engine.images) == 1
    assert engine.images[0].shape == (60, 80, 3)
    assert len(detections) == 1
    assert detections[0]["value"] == 18
    assert detections[0]["score"] == 0.92


def test_paddle_suggest_boxes_falls_back_to_fused_pipeline(monkeypatch):
    class _FusedEngine:
        def __init__(self):
            self.images = []

        def predict(self, image):
            self.images.append(image)
            return [
                _FakeResult(
                    {
                        "rec_texts": ["23"],
                        "rec_scores": [0.91],
                        "rec_boxes": np.array([[0, 0, 10, 10]]),
                    }
                )
            ]

    ocr = PaddleDigitOCR.__new__(PaddleDigitOCR)
    engine = _FusedEngine()
    ocr._engine = engine

    def fail_recognizer(crops):
        raise RuntimeError("recognizer API mismatch")

    monkeypatch.setattr(ocr, "_recognize_crops", fail_recognizer)
    gray = np.full((50, 60), 255, dtype=np.uint8)

    results = ocr.suggest_boxes(gray, [[10, 10, 30, 30]])

    assert results == [(23, 0.91)]
    assert len(engine.images) == 1


@pytest.mark.integration
def test_paddle_real_engine_reads_digits_and_returns_poly():
    _skip_unless_real_ocr_ready()
    # Do not catch initialization errors here: missing/broken dependencies or a
    # corrupt model cache must fail this integration test, not skip it.
    ocr = PaddleDigitOCR()

    image = np.full((160, 260), 255, dtype=np.uint8)
    cv2.putText(
        image, "23", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 20, 5, cv2.LINE_AA
    )

    detections = ocr.suggest_image(image)
    matches = [det for det in detections if det["value"] == 23]
    assert matches, detections
    assert len(matches[0]["poly"]) == 4
    assert all(len(point) == 2 for point in matches[0]["poly"])

    ink_y, ink_x = np.where(image < 128)
    box = [
        int(ink_x.min()) - 4,
        int(ink_y.min()) - 4,
        int(ink_x.max()) + 4,
        int(ink_y.max()) + 4,
    ]
    results = ocr.suggest_boxes(image, [box])
    assert results[0][0] == 23
    assert results[0][1] > 0.6
