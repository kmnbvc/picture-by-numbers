import numpy as np

from pbs_spike.ocr import NoOCR, PaddleDigitOCR, _detection, build_ocr


class _FakeResult:
    def __init__(self, payload: dict) -> None:
        self.json = {"res": payload}


def test_detection_normalizes_box_and_digits():
    det = _detection([[2, 1], [6, 1], [6, 4], [2, 4]], "n11!", 0.9)

    assert det == {
        "bbox": [2.0, 1.0, 6.0, 4.0],
        "text": "11",
        "value": 11,
        "score": 0.9,
    }
    assert _detection([0, 0, 3, 3], "abc", 0.5) is None


def test_paddle_parse_reads_paddleocr_payload():
    result = [
        _FakeResult(
            {
                "rec_texts": ["5", "123", "n/a"],
                "rec_scores": [0.99, 0.8, 0.7],
                "rec_boxes": np.array([[0, 0, 4, 5], [10, 0, 20, 5], [0, 0, 1, 1]]),
            }
        )
    ]

    dets = PaddleDigitOCR._parse(result)

    assert [det["value"] for det in dets] == [5, 23]
    assert dets[0]["bbox"] == [0.0, 0.0, 4.0, 5.0]
    assert dets[1]["text"] == "123"


def test_build_ocr_none_backend():
    assert isinstance(build_ocr("none"), NoOCR)


def test_paddle_dense_batch_detection_and_padding():
    assert PaddleDigitOCR._is_dense_batch([[0, 0, 6, 10], [0, 0, 5, 12]]) is True
    assert PaddleDigitOCR._is_dense_batch([[0, 0, 6, 10], [0, 0, 8, 18]]) is False
    assert PaddleDigitOCR._is_dense_batch([]) is False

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
