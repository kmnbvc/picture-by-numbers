"""Pluggable digit OCR for cluster labelling suggestions."""

from __future__ import annotations

import re
from typing import Any, Protocol

import cv2
import numpy as np

from .config import (
    MAX_NUMBERS,
    OCR_CROP_BATCH,
    OCR_CROP_DENSE_MAX_PAD,
    OCR_CROP_DENSE_MEDIAN_HEIGHT,
    OCR_CROP_DENSE_PAD,
    OCR_CROP_HEIGHT,
    OCR_CROP_PAD,
    OCR_CROP_WIDTH,
    OCR_UPSCALE,
)


class DigitOCR(Protocol):
    name: str

    def suggest(self, crop: np.ndarray) -> tuple[int | None, float]: ...

    def suggest_image(self, image: np.ndarray) -> list[dict]: ...


def _parse_crop_text(text: Any, score: Any) -> tuple[int | None, float]:
    digits = re.sub(r"\D", "", str(text))
    if not digits:
        return None, 0.0
    value = int(digits) % (MAX_NUMBERS + 1)
    if not 1 <= value <= MAX_NUMBERS:
        return None, 0.0
    return value, float(score) if score is not None else 0.0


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
        self._rec_model = None

    def _recognizer(self) -> Any:
        if self._rec_model is None:
            # Use the recognizer directly for already-isolated label boxes.
            # Running the detector on every tiny crop is much slower and gains
            # nothing once segmentation has proposed the boxes.
            self._rec_model = self._engine.paddlex_pipeline._pipeline.text_rec_model
        return self._rec_model

    @staticmethod
    def _prepare_crop(
        gray: np.ndarray,
        bbox: Any,
        *,
        pad: int = OCR_CROP_PAD,
        dense: bool = False,
    ) -> np.ndarray | None:
        h, w = gray.shape[:2]
        x0, y0, x1, y1 = [int(round(float(v))) for v in bbox[:4]]
        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(w, x1 + pad)
        y1 = min(h, y1 + pad)
        if x1 <= x0 or y1 <= y0:
            return None
        crop = gray[y0:y1, x0:x1]
        scale = OCR_CROP_HEIGHT / max(crop.shape[0], 1)
        new_w = max(4, int(round(crop.shape[1] * scale)))
        if dense and scale >= 1:
            interp = cv2.INTER_LANCZOS4
        else:
            interp = cv2.INTER_CUBIC if scale >= 1 else cv2.INTER_AREA
        return cv2.resize(crop, (new_w, OCR_CROP_HEIGHT), interpolation=interp)

    @staticmethod
    def _is_dense_batch(boxes: list[Any]) -> bool:
        heights: list[float] = []
        for bbox in boxes:
            try:
                heights.append(float(bbox[3]) - float(bbox[1]))
            except (IndexError, TypeError, ValueError):
                continue
        if not heights:
            return False
        return float(np.median(heights)) <= OCR_CROP_DENSE_MEDIAN_HEIGHT

    @staticmethod
    def _dense_pad(bbox: Any) -> int:
        try:
            height = max(1.0, float(bbox[3]) - float(bbox[1]))
        except (IndexError, TypeError, ValueError):
            return OCR_CROP_DENSE_PAD
        pad = int(round(height * 0.15))
        return min(OCR_CROP_DENSE_MAX_PAD, max(OCR_CROP_DENSE_PAD, pad))

    def _recognize_crops(self, crops: list[np.ndarray]) -> list[tuple[int | None, float]]:
        if not crops:
            return []
        rec = self._recognizer()
        runner = rec.runner
        width = OCR_CROP_WIDTH
        out: list[tuple[int | None, float]] = []
        for start in range(0, len(crops), OCR_CROP_BATCH):
            chunk = crops[start : start + OCR_CROP_BATCH]
            batch = np.zeros(
                (len(chunk), 3, OCR_CROP_HEIGHT, width), dtype=np.float32
            )
            for idx, crop in enumerate(chunk):
                usable_w = max(2, min(crop.shape[1], width - 2))
                if crop.shape[1] != usable_w:
                    interp = (
                        cv2.INTER_AREA if crop.shape[1] > usable_w else cv2.INTER_CUBIC
                    )
                    crop = cv2.resize(
                        crop, (usable_w, OCR_CROP_HEIGHT), interpolation=interp
                    )
                normalized = crop.astype(np.float32) / 127.5 - 1.0
                batch[idx, :, :, :usable_w] = normalized[None, :, :]
            preds = runner(x=[batch])
            texts, scores = rec.post_op(preds)
            out.extend(_parse_crop_text(text, score) for text, score in zip(texts, scores))
        return out

    def suggest_boxes(
        self, image: np.ndarray, boxes: list[Any]
    ) -> list[tuple[int | None, float]]:
        if not boxes:
            return []
        gray = (
            image
            if image.ndim == 2
            else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        )
        dense = self._is_dense_batch(boxes)
        crops: list[np.ndarray] = []
        positions: list[int] = []
        results: list[tuple[int | None, float]] = [(None, 0.0)] * len(boxes)
        for idx, bbox in enumerate(boxes):
            pad = self._dense_pad(bbox) if dense else OCR_CROP_PAD
            crop = self._prepare_crop(gray, bbox, pad=pad, dense=dense)
            if crop is not None:
                positions.append(idx)
                crops.append(crop)
        if not crops:
            return results
        try:
            decoded = self._recognize_crops(crops)
        except Exception:  # pragma: no cover - backend/version fallback
            decoded = []
            for crop in crops:
                detections = self._predict(
                    cv2.copyMakeBorder(
                        cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR),
                        8,
                        8,
                        8,
                        8,
                        cv2.BORDER_CONSTANT,
                        value=(255, 255, 255),
                    )
                )
                if detections:
                    best = max(detections, key=lambda d: d["score"])
                    decoded.append((best["value"], best["score"]))
                else:
                    decoded.append((None, 0.0))
        for idx, result in zip(positions, decoded):
            results[idx] = result
        return results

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
        # Quick whole-image OCR is preferred; batched crop recognition is
        # exposed through suggest_boxes below.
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

    def suggest_boxes(
        self, image: np.ndarray, boxes: list[Any]
    ) -> list[tuple[int | None, float]]:
        return [(None, 0.0)] * len(boxes)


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
