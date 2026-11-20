"""Pluggable digit OCR for cluster labelling suggestions."""

from __future__ import annotations

import re
from typing import Protocol

import cv2
import numpy as np

from .config import OCR_UPSCALE


class DigitOCR(Protocol):
    name: str

    def suggest(self, crop: np.ndarray) -> tuple[int | None, float]: ...

    def suggest_image(self, image: np.ndarray) -> list[dict]: ...


class RapidDigitOCR:
    """ONNX OCR used as the PaddleOCR stand-in for the spike.

    PaddleOCR has no Python 3.14 wheel in this environment; RapidOCR provides
    the same class of recognizer and is swappable in M1.
    """

    name = "rapidocr"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    @staticmethod
    def _parse(result) -> list[dict]:
        detections: list[dict] = []
        if not result:
            return detections
        for item in result:
            text = str(item[1]) if len(item) > 1 else ""
            digits = re.sub(r"\D", "", text)
            if not digits:
                continue
            points = np.asarray(item[0], dtype=np.float32).reshape(-1, 2)
            x0, y0 = points.min(axis=0)
            x1, y1 = points.max(axis=0)
            detections.append(
                {
                    "bbox": [float(x0), float(y0), float(x1), float(y1)],
                    "text": digits,
                    "value": int(digits) % 100,
                    "score": float(item[2]) if len(item) > 2 else 0.0,
                }
            )
        return detections

    def suggest_image(self, image: np.ndarray) -> list[dict]:
        h, w = image.shape[:2]
        scale = min(1.0, 2400.0 / max(h, w))
        img = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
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
    if backend in ("auto", "rapidocr"):
        try:
            return RapidDigitOCR()
        except Exception as exc:  # pragma: no cover - depends on optional deps
            if backend == "rapidocr":
                raise
            print(f"[ocr] RapidOCR unavailable ({exc}); falling back to no OCR")
    return NoOCR()
