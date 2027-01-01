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
