"""Pluggable digit OCR for cluster labelling suggestions."""

from __future__ import annotations

import re
from typing import Any, Protocol

import cv2
import numpy as np

from .config import OCR_UPSCALE


class DigitOCR(Protocol):
    name: str

    def suggest(self, crop: np.ndarray) -> tuple[int | None, float]: ...

    def suggest_image(self, image: np.ndarray) -> list[dict]: ...


def _detection(box: Any, text: Any, score: Any) -> dict | None:
    """Normalize one OCR result into the pipeline's detection contract."""
    digits = re.sub(r"\D", "", str(text))
    if not digits:
        return None

    points = np.asarray(box, dtype=np.float32)
    if points.ndim == 1 and points.size >= 4:
        x0, y0, x1, y1 = points[:4]
    else:
        points = points.reshape(-1, 2)
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)

    return {
        "bbox": [float(x0), float(y0), float(x1), float(y1)],
        "text": digits,
        "value": int(digits) % 100,
        "score": float(score) if score is not None else 0.0,
    }


class PaddleDigitOCR:
    """PaddleOCR 3.x backend using the ONNX Runtime engine.

    The ONNX engine is used because it works on CPUs without PaddlePaddle's AVX
    requirements and on Python 3.12. Whole-image OCR is the primary path;
    per-crop inference is intentionally disabled because it is much slower and
    adds little coverage on the synthetic baseline.
    """

    name = "paddleocr"

    def __init__(self, engine: str = "onnxruntime") -> None:
        from paddleocr import PaddleOCR

        self._engine = PaddleOCR(
            lang="en",
            engine=engine,
            device="cpu",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    @staticmethod
    def _parse(result: Any) -> list[dict]:
        if not result:
            return []

        payload = result[0].json["res"]
        boxes = payload.get("rec_boxes")
        if boxes is None or len(boxes) == 0:
            boxes = payload.get("rec_polys", [])

        detections: list[dict] = []
        for text, score, box in zip(
            payload.get("rec_texts", []),
            payload.get("rec_scores", []),
            boxes,
        ):
            detection = _detection(box, text, score)
            if detection is not None:
                detections.append(detection)
        return detections

    def _predict(self, image: np.ndarray) -> list[dict]:
        if image.ndim == 2:
            img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            img = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        else:
            img = image
        results = self._engine.predict(img)
        return self._parse(results) if results else []

    def suggest_image(self, image: np.ndarray) -> list[dict]:
        h, w = image.shape[:2]
        scale = min(1.0, 2400.0 / max(h, w))
        img = (
            cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1
            else image
        )
        detections = self._predict(img)
        if scale < 1:
            for det in detections:
                det["bbox"] = [v / scale for v in det["bbox"]]
        return detections

    def suggest(self, crop: np.ndarray) -> tuple[int | None, float]:
        # Whole-image PaddleOCR already covers ~99% of synthetic tokens; running
        # the full detector/recognizer on each 32x32 crop is too slow to justify.
        return None, 0.0


class RapidDigitOCR:
    """Optional ONNX OCR backend retained from M0 for A/B comparisons."""

    name = "rapidocr"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    @staticmethod
    def _parse(result: Any) -> list[dict]:
        detections: list[dict] = []
        for item in result or []:
            detection = _detection(
                item[0] if len(item) > 0 else [],
                item[1] if len(item) > 1 else "",
                item[2] if len(item) > 2 else 0.0,
            )
            if detection is not None:
                detections.append(detection)
        return detections

    def suggest_image(self, image: np.ndarray) -> list[dict]:
        h, w = image.shape[:2]
        scale = min(1.0, 2400.0 / max(h, w))
        img = (
            cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1
            else image
        )
        result, _ = self._engine(img)
        detections = self._parse(result)
        if scale < 1:
            for det in detections:
                det["bbox"] = [v / scale for v in det["bbox"]]
        return detections

    def suggest(self, crop: np.ndarray) -> tuple[int | None, float]:
        # Normalized crops use 1 = ink, 0 = paper; OCR wants dark ink on white paper.
        img = ((1.0 - crop) * 255).astype(np.uint8) if crop.max() <= 1 else crop.astype(np.uint8)
        img = cv2.resize(img, None, fx=OCR_UPSCALE, fy=OCR_UPSCALE, interpolation=cv2.INTER_CUBIC)
        img = cv2.copyMakeBorder(img, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        result, _ = self._engine(img)
        detections = self._parse(result)
        if not detections:
            return None, 0.0
        best = max(detections, key=lambda d: d["score"])
        return best["value"], best["score"]


class NoOCR:
    name = "none"

    def suggest(self, crop: np.ndarray) -> tuple[int | None, float]:
        return None, 0.0

    def suggest_image(self, image: np.ndarray) -> list[dict]:
        return []


def build_ocr(backend: str = "auto") -> DigitOCR:
    if backend in ("auto", "paddleocr"):
        try:
            return PaddleDigitOCR()
        except Exception as exc:  # pragma: no cover - depends on optional deps
            if backend == "paddleocr":
                raise
            print(f"[ocr] PaddleOCR unavailable ({exc}); falling back to RapidOCR")

    if backend in ("auto", "rapidocr"):
        try:
            return RapidDigitOCR()
        except Exception as exc:  # pragma: no cover - depends on optional deps
            if backend == "rapidocr":
                raise RuntimeError(
                    "RapidOCR is optional; install it with "
                    "\"python -m pip install -e '.[ab]'\""
                ) from exc
            print(f"[ocr] RapidOCR unavailable ({exc}); falling back to no OCR")

    return NoOCR()
