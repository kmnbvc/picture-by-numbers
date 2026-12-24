"""Token grouping, shape clustering and cluster labelling."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA

from .config import CROP_PAD, CROP_SIZE, TOKEN_EPS
from .geometry import box_iou
from .ocr import DigitOCR
from .segment import Region


@dataclass
class Token:
    token_id: int
    bbox: list[int]
    centroid: np.ndarray
    components: list[int] = field(default_factory=list)
    crop: np.ndarray | None = None
    feature: np.ndarray | None = None
    cluster: int = -1
    shape_cluster: int = -1
    raster_id: int = 0
    suggestion: int | None = None
    suggestion_confidence: float = 0.0
    label_source: str = ""


def group_tokens(digits: list[dict], eps: float = TOKEN_EPS) -> list[Token]:
    if not digits:
        return []
    centres = np.asarray([d["centroid"] for d in digits], dtype=np.float32)
    labels = DBSCAN(eps=eps, min_samples=1).fit_predict(centres)
    tokens: dict[int, Token] = {}
    for idx, (digit, label) in enumerate(zip(digits, labels)):
        x0, y0, x1, y1 = digit["bbox"]
        if label not in tokens:
            tokens[label] = Token(
                token_id=label,
                bbox=[x0, y0, x1, y1],
                centroid=digit["centroid"].copy(),
            )
        else:
            t = tokens[label]
            t.bbox = [
                min(t.bbox[0], x0),
                min(t.bbox[1], y0),
                max(t.bbox[2], x1),
                max(t.bbox[3], y1),
            ]
            t.centroid = (t.centroid + digit["centroid"]) / 2
        tokens[label].components.append(idx)
    return sorted(tokens.values(), key=lambda t: (t.centroid[1], t.centroid[0]))


def normalize_crop(gray: np.ndarray, bbox: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    h, w = gray.shape
    x0 = max(0, x0 - CROP_PAD)
    y0 = max(0, y0 - CROP_PAD)
    x1 = min(w, x1 + CROP_PAD)
    y1 = min(h, y1 + CROP_PAD)
    raw = gray[y0:y1, x0:x1]
    if raw.size == 0:
        return np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    ink = (raw < 160).astype(np.float32)
    small = cv2.resize(ink, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    small = (small > 0.35).astype(np.float32)
    ys, xs = np.where(small > 0)
    if len(xs):
        cx, cy = xs.mean(), ys.mean()
        shift_x = CROP_SIZE / 2 - cx
        shift_y = CROP_SIZE / 2 - cy
        small = cv2.warpAffine(
            small,
            np.array([[1, 0, shift_x], [0, 1, shift_y]], dtype=np.float32),
            (CROP_SIZE, CROP_SIZE),
            flags=cv2.INTER_NEAREST,
            borderValue=0,
        )
    return small


def assign_tokens_to_regions(
    tokens: list[Token], label_raster: np.ndarray, regions: list[Region]
) -> None:
    valid = {r.raster_id for r in regions}
    for token in tokens:
        x, y = np.round(token.centroid).astype(int)
        if 0 <= y < label_raster.shape[0] and 0 <= x < label_raster.shape[1]:
            rid = int(label_raster[y, x, 0]) | (int(label_raster[y, x, 1]) << 8)
            token.raster_id = rid if rid in valid else 0


def recognize(
    rectified: np.ndarray,
    segmentation: dict,
    num_colors: int,
    ocr: DigitOCR,
) -> dict:
    gray = rectified if rectified.ndim == 2 else cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    tokens = group_tokens(segmentation["digits"])
    for token in tokens:
        token.crop = normalize_crop(gray, token.bbox)

    assign_tokens_to_regions(tokens, segmentation["label_raster"], segmentation["regions"])

    if tokens:
        features = np.asarray([t.crop.reshape(-1) for t in tokens], dtype=np.float32)
        if len(tokens) > 30:
            features = PCA(n_components=min(40, len(tokens) - 1), random_state=0).fit_transform(features)
        for token, feature in zip(tokens, features):
            token.feature = feature

        n_clusters = min(num_colors, len(tokens))
        clusters = AgglomerativeClustering(
            n_clusters=n_clusters, metric="euclidean", linkage="average"
        ).fit_predict(features)
        for token, cluster in zip(tokens, clusters):
            token.cluster = int(cluster)
            token.shape_cluster = int(cluster)

        # Whole-image OCR is much stronger than OCR on tiny 32x32 crops.
        for det in ocr.suggest_image(gray):
            db = np.asarray(det["bbox"], dtype=np.float32)
            best, best_iou = None, 0.0
            for token in tokens:
                iou = box_iou(db, np.asarray(token.bbox, dtype=np.float32))
                if iou > best_iou:
                    best, best_iou = token, iou
            if best is not None and best_iou >= 0.25:
                best.suggestion = det["value"]
                best.suggestion_confidence = det["score"]
                best.label_source = "image_ocr"

        # Fallback: OCR individual crops only when confidently read. Shape
        # clustering alone was not pure enough to propagate labels (see report).
        for t in tokens:
            if t.suggestion is not None:
                continue
            suggestion, confidence = ocr.suggest(t.crop)
            if suggestion is not None and confidence >= 0.6:
                t.suggestion, t.suggestion_confidence = suggestion, confidence
                t.label_source = "crop_ocr"

        # Unread tokens get cluster -1 and go to the human review queue.
        for t in tokens:
            t.cluster = int(t.suggestion) if t.suggestion is not None else -1

    cluster_info = {}
    for c in sorted({t.cluster for t in tokens}):
        members = [t for t in tokens if t.cluster == c]
        cluster_info[c] = {
            "size": len(members),
            "suggestion": c if c >= 0 else None,
            "confidence": max((t.suggestion_confidence for t in members), default=0.0),
            "shape_clusters": sorted({t.shape_cluster for t in members}),
        }
    return {"tokens": tokens, "clusters": cluster_info}
