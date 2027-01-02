"""Digit OCR for cluster labelling suggestions."""

from __future__ import annotations

import re
from typing import Any, Protocol

import cv2
import numpy as np

from .config import (
    MAX_NUMBERS,
    OCR_CROP_BATCH,
    OCR_CROP_DENSE_HEIGHT,
    OCR_CROP_DENSE_MAX_PAD,
    OCR_CROP_DENSE_PAD,
    OCR_CROP_HEIGHT,
    OCR_CROP_PAD,
    OCR_CROP_TINY_AREA,
    OCR_CROP_TINY_CONFIDENCE_MARGIN,
    OCR_CROP_TINY_MIN_CONFIDENCE,
    OCR_CROP_TINY_PAD,
    OCR_CROP_WIDTH,
)


class DigitOCR(Protocol):
    name: str

    def suggest_image(self, image: np.ndarray) -> list[dict]: ...

    def suggest_boxes(
        self, image: np.ndarray, boxes: list[Any]
    ) -> list[tuple[int | None, float]]: ...


def _parse_crop_text(text: Any, score: Any) -> tuple[int | None, float]:
    digits = re.sub(r"\D", "", str(text))
    if not digits:
        return None, 0.0
    value = int(digits) % (MAX_NUMBERS + 1)
    if not 1 <= value <= MAX_NUMBERS:
        return None, 0.0
    return value, float(score) if score is not None else 0.0


def _polygon_points(box: Any) -> np.ndarray | None:
    try:
        points = np.asarray(box, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if points.shape != (4, 2) or not np.all(np.isfinite(points)):
        return None
    return points


def _detection(
    box: Any, text: Any, score: Any, *, poly: Any = None
) -> dict | None:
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

    polygon = _polygon_points(poly)
    if polygon is None:
        polygon = np.asarray(
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32
        )

    return {
        "bbox": [float(x0), float(y0), float(x1), float(y1)],
        "poly": [[float(x), float(y)] for x, y in polygon],
        "text": digits,
        "value": int(digits) % 100,
        "score": float(score) if score is not None else 0.0,
    }


class PaddleDigitOCR:
    """PaddleOCR 3.x backend using the ONNX Runtime engine.

    The ONNX engine is used because it works on CPUs without PaddlePaddle's AVX
    requirements and on Python 3.12. Whole-image OCR is the primary path, and
    batched recognizer-only crop OCR is available through ``suggest_boxes`` for
    tokens that need a closer read.
    """

    name = "paddleocr"
    # The fused PaddleOCR pipeline is detector+recognizer; on two-tone
    # templates the dark-core component path already finds every printed
    # label, so paying for whole-image detection and recognition duplicates
    # work and dominates scan latency.
    skip_whole_image_on_two_tone = True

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
        self._det_model = None

    def _recognizer(self) -> Any:
        if self._rec_model is None:
            # Use the recognizer directly for already-isolated label boxes.
            # Running the detector on every tiny crop is much slower and gains
            # nothing once segmentation has proposed the boxes.
            self._rec_model = self._engine.paddlex_pipeline._pipeline.text_rec_model
        return self._rec_model

    def _detector(self) -> Any:
        if self._det_model is None:
            self._det_model = self._engine.paddlex_pipeline._pipeline.text_det_model
        return self._det_model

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
    def _is_dense_box(bbox: Any) -> bool:
        try:
            height = float(bbox[3]) - float(bbox[1])
        except (IndexError, TypeError, ValueError):
            return False
        return 0.0 < height <= OCR_CROP_DENSE_HEIGHT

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
        crops: list[np.ndarray] = []
        positions: list[int] = []
        tiny_positions: list[int] = []
        tiny_crops: list[np.ndarray] = []
        results: list[tuple[int | None, float]] = [(None, 0.0)] * len(boxes)
        for idx, bbox in enumerate(boxes):
            # Choose preprocessing per box: dense/tiny glyphs get tight padding
            # and Lanczos upscaling while normal labels keep standard padding,
            # so multi-scale templates are handled optimally in one call.
            dense = self._is_dense_box(bbox)
            pad = self._dense_pad(bbox) if dense else OCR_CROP_PAD
            crop = self._prepare_crop(gray, bbox, pad=pad, dense=dense)
            if crop is not None:
                positions.append(idx)
                crops.append(crop)
                try:
                    bw = max(0.0, float(bbox[2]) - float(bbox[0]))
                    bh = max(0.0, float(bbox[3]) - float(bbox[1]))
                except (IndexError, TypeError, ValueError):
                    bw = bh = 0.0
                if 0.0 < bw * bh <= OCR_CROP_TINY_AREA:
                    alt = self._prepare_crop(
                        gray, bbox, pad=OCR_CROP_TINY_PAD, dense=True
                    )
                    if alt is not None:
                        tiny_positions.append(idx)
                        tiny_crops.append(alt)
        if not crops:
            return results
        try:
            decoded = self._recognize_crops(crops)
            if tiny_crops:
                tiny_decoded = self._recognize_crops(tiny_crops)
                tiny_by_idx = dict(zip(tiny_positions, tiny_decoded))
                pos_to_slot = {pos: slot for slot, pos in enumerate(positions)}
                for pos_idx, alt in tiny_by_idx.items():
                    if alt is None:
                        continue
                    slot = pos_to_slot.get(pos_idx)
                    if slot is None:
                        continue
                    alt_value, alt_conf = alt
                    base_value, base_conf = decoded[slot]
                    if (
                        alt_value is not None
                        and alt_value >= 10
                        and alt_conf >= OCR_CROP_TINY_MIN_CONFIDENCE
                        and (
                            base_value is None
                            or alt_conf
                            > base_conf + OCR_CROP_TINY_CONFIDENCE_MARGIN
                        )
                    ):
                        # Even a single-digit base read must clear the
                        # confidence margin: the generous tiny crop can pull
                        # in an adjacent label and hallucinate two digits.
                        decoded[slot] = alt
        except Exception:  # pragma: no cover - backend/version fallback
            decoded = []
            for crop in crops:
                detections = self._predict_fused(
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
        """Parse a fused PaddleOCR pipeline result payload.

        Whole-image OCR normally runs detector + batched recognizer directly
        in ``_predict``; this parser backs the independent fused-pipeline
        fallback in ``_predict_fused`` when the direct recognizer contract
        fails, and is also covered by payload-contract tests.
        """
        if not result:
            return []

        payload = result[0].json["res"]
        polys = payload.get("rec_polys")
        if polys is None:
            polys = []
        boxes = payload.get("rec_boxes")
        if boxes is None or len(boxes) == 0:
            boxes = polys

        detections: list[dict] = []
        for idx, (text, score, box) in enumerate(
            zip(
                payload.get("rec_texts", []),
                payload.get("rec_scores", []),
                boxes,
            )
        ):
            poly = polys[idx] if idx < len(polys) else None
            detection = _detection(box, text, score, poly=poly)
            if detection is not None:
                detections.append(detection)
        return detections

    def _predict(self, image: np.ndarray) -> list[dict]:
        if image.ndim == 2:
            gray = image
            img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            img = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = image
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        det_results = list(self._detector().predict(img))
        if not det_results:
            return []
        payload = det_results[0].json.get("res", {})
        polys = payload.get("dt_polys")
        if polys is None or len(polys) == 0:
            return []

        crops: list[np.ndarray] = []
        boxes: list[list[int]] = []
        polygons: list[list[list[float]]] = []
        for poly in polys:
            try:
                points = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            except (TypeError, ValueError):
                continue
            if points.shape[0] < 4 or not np.all(np.isfinite(points)):
                continue
            x0, y0 = points.min(axis=0)
            x1, y1 = points.max(axis=0)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            bbox = [
                int(round(float(x0))),
                int(round(float(y0))),
                int(round(float(x1))),
                int(round(float(y1))),
            ]
            dense = self._is_dense_box(bbox)
            pad = self._dense_pad(bbox) if dense else OCR_CROP_PAD
            crop = self._prepare_crop(gray, bbox, pad=pad, dense=dense)
            if crop is None:
                continue
            crops.append(crop)
            boxes.append(bbox)
            polygons.append(
                [[float(px), float(py)] for px, py in points[:4]]
            )
        if not crops:
            return []
        try:
            decoded = self._recognize_crops(crops)
        except Exception:  # pragma: no cover - backend/version fallback
            return self._predict_fused(image)
        detections: list[dict] = []
        for bbox, polygon, (value, score) in zip(boxes, polygons, decoded):
            if value is None:
                continue
            detection = _detection(bbox, str(int(value)), score, poly=polygon)
            if detection is not None:
                detections.append(detection)
        return detections

    def _predict_fused(self, image: np.ndarray) -> list[dict]:
        """Run the fused PaddleOCR pipeline as an independent fallback path.

        Both whole-image ``_predict`` and ``suggest_boxes`` fall back here when
        the shared manual recognizer contract (``_recognize_crops``) fails.
        This path uses the engine's own detector+recognizer pipeline and
        result parser.
        """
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
                det["poly"] = [[x / scale, y / scale] for x, y in det["poly"]]
        return detections
