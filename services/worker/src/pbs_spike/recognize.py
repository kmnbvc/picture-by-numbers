"""Token grouping, shape clustering and cluster labelling."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA

from .config import (
    CORE_CANDIDATE_INK_BG_FRAC,
    CORE_CANDIDATE_MAX_AREA,
    CORE_CANDIDATE_MAX_ASPECT,
    CORE_CANDIDATE_MAX_H_RATIO,
    CORE_CANDIDATE_MAX_TALL_ASPECT,
    CORE_CANDIDATE_MAX_W_RATIO,
    CORE_CANDIDATE_MIN_AREA,
    CORE_CANDIDATE_MIN_CONFIDENCE,
    CORE_CANDIDATE_MIN_H_RATIO,
    CORE_CANDIDATE_MIN_INK_PIXELS,
    CORE_CANDIDATE_MIN_W,
    CORE_PARTNER_MAX_DY_RATIO,
    CORE_PARTNER_MAX_GAP_RATIO,
    CORE_TOKEN_MAX_DY_RATIO,
    CORE_TOKEN_MAX_GAP_RATIO,
    CORE_TOKEN_MAX_H_RATIO,
    CORE_TOKEN_MAX_W_RATIO,
    CORE_TOKEN_MIN_H_RATIO,
    CORE_TOKEN_MIN_Y_OVERLAP,
    CROP_PAD,
    CROP_SIZE,
    DARK_CORE_BG_FRAC,
    MAX_NUMBERS,
    OCR_CROP_MIN_CONFIDENCE,
    OCR_HINT_MIN_SCORE,
    TOKEN_EPS,
    TOKEN_MAX_DIGITS,
    TOKEN_MAX_DY_RATIO,
    TOKEN_MAX_GAP_RATIO,
)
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


def _has_line_barrier(
    line_mask: np.ndarray | None, p0: np.ndarray, p1: np.ndarray
) -> bool:
    """Return True if an outline pixel lies between two glyph centres."""
    if line_mask is None:
        return False
    h, w = line_mask.shape
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dist = math.hypot(x1 - x0, y1 - y0)
    n = max(2, int(math.ceil(dist * 2.0)) + 1)
    t = np.linspace(0.0, 1.0, n)
    # Ignore the glyphs' own bounding round-trip neighbourhood.
    if dist > 4.0:
        keep = (t * dist >= 2.0) & ((1.0 - t) * dist >= 2.0)
        t = t[keep]
    if len(t) == 0:
        return False
    xs = np.clip(np.round(x0 + (x1 - x0) * t).astype(int), 0, w - 1)
    ys = np.clip(np.round(y0 + (y1 - y0) * t).astype(int), 0, h - 1)
    return bool(np.any(line_mask[ys, xs] > 0))


def group_tokens(
    digits: list[dict], eps: float = TOKEN_EPS, *, line_mask: np.ndarray | None = None
) -> list[Token]:
    """Group isolated digit components into 1- or 2-digit tokens.

    DBSCAN on centroids used to merge unrelated labels in dense templates and
    split multi-digit numbers when glyph spacing varied. Pairing is instead
    geometric and bounded to two horizontally adjacent glyphs: comparable
    height, vertical alignment, small horizontal gap, and no outline crossing
    the segment between them. ``eps`` is retained for API compatibility.
    """
    del eps
    if not digits:
        return []
    n = len(digits)
    boxes = np.asarray([d["bbox"] for d in digits], dtype=np.float64)
    cents = np.asarray([d["centroid"] for d in digits], dtype=np.float64)
    x0, y0, x1, y1 = boxes.T
    widths = np.maximum(x1 - x0, 1.0)
    heights = np.maximum(y1 - y0, 1.0)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0

    pairs: list[tuple[float, int, int]] = []
    if TOKEN_MAX_DIGITS >= 2 and n >= 2:
        indices = np.arange(n)
        for i in range(n):
            min_width = np.minimum(widths[i], widths)
            avg_h = (heights[i] + heights) / 2.0
            max_h = np.maximum(heights[i], heights)
            min_h = np.minimum(heights[i], heights)
            gap = x0 - x1[i]
            dy = np.abs(cy - cy[i])
            overlap_y = np.minimum(y1[i], y1) - np.maximum(y0[i], y0)
            ok = (
                (indices != i)
                & (cx > cx[i])
                & (x1[i] <= x0 + 0.25 * min_width)
                & (gap >= -0.15 * min_width)
                & (gap <= TOKEN_MAX_GAP_RATIO * avg_h)
                & (max_h <= 1.8 * min_h)
                & (dy <= TOKEN_MAX_DY_RATIO * avg_h)
                & (overlap_y >= 0.45 * min_h)
            )
            if not ok.any():
                continue
            for j in np.flatnonzero(ok):
                if _has_line_barrier(line_mask, cents[i], cents[j]):
                    continue
                score = (
                    max(float(gap[j]), 0.0) / float(avg_h[j])
                    + float(dy[j]) / float(avg_h[j])
                    + float(max_h[j] - min_h[j]) / float(max_h[j])
                    + 0.15 * float(cx[j] - cx[i]) / max(float(avg_h[j]), 1.0)
                )
                pairs.append((score, i, int(j)))

    pairs.sort()
    paired: dict[int, int] = {}
    used: set[int] = set()
    for _, i, j in pairs:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        paired[i] = j

    tokens: list[Token] = []
    order = sorted(range(n), key=lambda k: (cy[k], cx[k]))
    for k in order:
        if k in used and k not in paired:
            # Right member of a pair emitted with its left counterpart.
            continue
        component_ids = [k]
        if k in paired:
            component_ids.append(paired[k])
        component_ids.sort(key=lambda t: cx[t])
        xs0 = min(boxes[t, 0] for t in component_ids)
        ys0 = min(boxes[t, 1] for t in component_ids)
        xs1 = max(boxes[t, 2] for t in component_ids)
        ys1 = max(boxes[t, 3] for t in component_ids)
        weights = np.array(
            [max(float(digits[t].get("area", 1.0)), 1.0) for t in component_ids],
            dtype=np.float64,
        )
        centroid = np.average(cents[component_ids], axis=0, weights=weights)
        tokens.append(
            Token(
                token_id=0,
                bbox=[
                    int(round(xs0)),
                    int(round(ys0)),
                    int(round(xs1)),
                    int(round(ys1)),
                ],
                centroid=centroid.astype(np.float32),
                components=component_ids,
            )
        )
    tokens.sort(key=lambda t: (float(t.centroid[1]), float(t.centroid[0])))
    for idx, token in enumerate(tokens):
        token.token_id = idx
    return tokens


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
    h, w = label_raster.shape[:2]
    ids = (
        label_raster[:, :, 0].astype(np.int32)
        | (label_raster[:, :, 1].astype(np.int32) << 8)
        | (label_raster[:, :, 2].astype(np.int32) << 16)
    )
    for token in tokens:
        x, y = np.round(token.centroid).astype(int)
        rid = 0
        if 0 <= y < h and 0 <= x < w:
            rid = int(ids[y, x])
        if rid not in valid:
            # A label touching its outline can have its centroid on a line
            # pixel. Fall back to the dominant region under the token box.
            x0, y0, x1, y1 = token.bbox
            sub = ids[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
            values = sub[(sub > 0)]
            if values.size:
                unique, counts = np.unique(values, return_counts=True)
                candidate = int(unique[np.argmax(counts)])
                if candidate in valid:
                    rid = candidate
        token.raster_id = rid if rid in valid else 0


def _box_overlap(a: list[int] | np.ndarray, b: list[int] | np.ndarray) -> float:
    """Intersection over the smaller box area."""
    ax0, ay0, ax1, ay1 = [float(v) for v in a]
    bx0, by0, bx1, by1 = [float(v) for v in b]
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    smaller = min(
        max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0),
        max(0.0, bx1 - bx0) * max(0.0, by1 - by0),
    )
    return inter / max(smaller, 1.0)


def _find_core_partner(
    box: list[int],
    tokens: list[Token],
    raster_id: int,
) -> Token | None:
    """Find an adjacent unlabelled single-glyph token belonging to the label."""
    x0, y0, x1, y1 = [float(v) for v in box]
    width = max(x1 - x0, 1.0)
    height = max(y1 - y0, 1.0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    best: Token | None = None
    best_key: tuple[int, float] | None = None
    for token in tokens:
        if len(token.components) != 1:
            continue
        tx0, ty0, tx1, ty1 = [float(v) for v in token.bbox]
        tw = max(tx1 - tx0, 1.0)
        th = max(ty1 - ty0, 1.0)
        if max(height, th) > 1.5 * min(height, th):
            continue
        avg_h = (height + th) / 2.0
        tcx, tcy = (tx0 + tx1) / 2.0, (ty0 + ty1) / 2.0
        if tcx > cx:
            gap = tx0 - x1
        else:
            gap = x0 - tx1
        if gap < -0.15 * min(width, tw):
            continue
        if gap > CORE_PARTNER_MAX_GAP_RATIO * avg_h:
            continue
        if abs(cy - tcy) > CORE_PARTNER_MAX_DY_RATIO * avg_h:
            continue
        if min(y1, ty1) - max(y0, ty0) < 0.5 * min(height, th):
            continue
        score = abs(gap) / max(avg_h, 1.0) + abs(cy - tcy) / max(avg_h, 1.0)
        same_region = 0 if raster_id > 0 and token.raster_id == raster_id else 1
        key = (same_region, score)
        if best_key is None or key < best_key:
            best_key = key
            best = token
    return best


def _core_label_candidates(
    gray: np.ndarray,
    segmentation: dict,
    detections: list[dict],
    tokens: list[Token],
) -> tuple[list[dict], list[list[int]]]:
    """Propose 1-2 glyph boxes from dark cores missed by digit segmentation.

    Returns the grouped candidate boxes plus the individual glyph-like core
    boxes (including thin low-ink strokes such as the ``1`` in ``14``). The
    latter lets overlap recovery detect an adjacent glyph that was not part of
    a candidate and reject a partial single-digit read.
    """
    h, w = gray.shape[:2]
    background = float(np.median(gray))
    if background <= 0:
        return [], []
    core = (gray < background * DARK_CORE_BG_FRAC).astype(np.uint8)
    if not core.any():
        return [], []
    n_core, core_labels, core_stats, core_centroids = (
        cv2.connectedComponentsWithStats(core, connectivity=8)
    )
    ink = gray < background * CORE_CANDIDATE_INK_BG_FRAC
    ink_counts = np.bincount(core_labels[ink], minlength=n_core)

    digit_boxes = [d["bbox"] for d in segmentation.get("digits", [])]
    detection_boxes = [d["bbox"] for d in detections]
    reference = digit_boxes or detection_boxes
    if not reference:
        return [], []
    med_h = float(np.median([b[3] - b[1] for b in reference]))
    med_w = float(np.median([b[2] - b[0] for b in reference]))
    if med_h <= 0:
        med_h = 10.0
    if med_w <= 0:
        med_w = med_h * 0.6

    known = np.zeros((h, w), dtype=bool)
    for bbox in digit_boxes + detection_boxes + [t.bbox for t in tokens]:
        x0, y0, x1, y1 = [int(round(float(v))) for v in bbox[:4]]
        known[max(0, y0 - 2) : min(h, y1 + 2), max(0, x0 - 2) : min(w, x1 + 2)] = True

    glyph_boxes: list[list[int]] = []
    candidates: list[dict] = []
    for i in range(1, n_core):
        x, y, bw, bh, area = [int(v) for v in core_stats[i]]
        if area < CORE_CANDIDATE_MIN_AREA or area > CORE_CANDIDATE_MAX_AREA:
            continue
        if bh < max(2.0, med_h * CORE_CANDIDATE_MIN_H_RATIO) or bh > med_h * CORE_CANDIDATE_MAX_H_RATIO:
            continue
        if bw < 1 or bw > max(2.5, med_w * CORE_CANDIDATE_MAX_W_RATIO):
            continue
        if bw / max(bh, 1) > CORE_CANDIDATE_MAX_ASPECT or bh / max(bw, 1) > CORE_CANDIDATE_MAX_TALL_ASPECT:
            continue
        piece = core_labels[y : y + bh, x : x + bw] == i
        if float(known[y : y + bh, x : x + bw][piece].mean()) > 0.25:
            continue
        bbox = [x, y, x + bw, y + bh]
        glyph_boxes.append(bbox)
        strong = int(ink_counts[i]) >= CORE_CANDIDATE_MIN_INK_PIXELS and bw >= CORE_CANDIDATE_MIN_W
        candidates.append(
            {
                "bbox": bbox,
                "centroid": core_centroids[i].astype(np.float32),
                "area": area,
                "strong": strong,
            }
        )
    if not candidates:
        return [], glyph_boxes

    n = len(candidates)
    boxes = np.asarray([c["bbox"] for c in candidates], dtype=np.float64)
    cents = np.asarray([c["centroid"] for c in candidates], dtype=np.float64)
    x0, y0, x1, y1 = boxes.T
    widths = np.maximum(x1 - x0, 1.0)
    heights = np.maximum(y1 - y0, 1.0)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    pairs: list[tuple[float, int, int]] = []
    if n >= 2:
        indices = np.arange(n)
        for i in range(n):
            min_width = np.minimum(widths[i], widths)
            avg_h = (heights[i] + heights) / 2.0
            max_h = np.maximum(heights[i], heights)
            min_h = np.minimum(heights[i], heights)
            gap = x0 - x1[i]
            dy = np.abs(cy - cy[i])
            overlap_y = np.minimum(y1[i], y1) - np.maximum(y0[i], y0)
            ok = (
                (indices != i)
                & (cx > cx[i])
                & (x1[i] <= x0 + 0.25 * min_width)
                & (gap >= -0.2 * min_width)
                & (gap <= CORE_TOKEN_MAX_GAP_RATIO * avg_h)
                & (max_h <= 1.8 * min_h)
                & (dy <= CORE_TOKEN_MAX_DY_RATIO * avg_h)
                & (overlap_y >= CORE_TOKEN_MIN_Y_OVERLAP * min_h)
            )
            for j in np.flatnonzero(ok):
                score = (
                    max(float(gap[j]), 0.0) / float(avg_h[j])
                    + float(dy[j]) / float(avg_h[j])
                    + 0.15 * float(cx[j] - cx[i]) / max(float(avg_h[j]), 1.0)
                )
                pairs.append((score, i, int(j)))
    pairs.sort()
    paired: dict[int, int] = {}
    used: set[int] = set()
    for _, i, j in pairs:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        paired[i] = j

    grouped: list[dict] = []
    for k in range(n):
        if k in used and k not in paired:
            continue
        ids = [k] + ([paired[k]] if k in paired else [])
        ids.sort(key=lambda t: cx[t])
        bbox = [
            int(min(boxes[t, 0] for t in ids)),
            int(min(boxes[t, 1] for t in ids)),
            int(max(boxes[t, 2] for t in ids)),
            int(max(boxes[t, 3] for t in ids)),
        ]
        grouped.append(
            {
                "bbox": bbox,
                "centroid": np.mean(cents[ids], axis=0).astype(np.float32),
                "glyphs": len(ids),
                "strong": any(bool(candidates[t]["strong"]) for t in ids),
            }
        )

    out: list[dict] = []
    for candidate in grouped:
        if not candidate["strong"]:
            continue
        bx0, by0, bx1, by1 = candidate["bbox"]
        bw, bh = bx1 - bx0, by1 - by0
        if bh < max(2.0, med_h * CORE_TOKEN_MIN_H_RATIO) or bh > med_h * CORE_TOKEN_MAX_H_RATIO:
            continue
        if bw < 2 or bw > max(6.0, med_h * CORE_TOKEN_MAX_W_RATIO):
            continue
        box = np.asarray(candidate["bbox"], dtype=np.float32)
        if any(box_iou(box, np.asarray(d["bbox"], dtype=np.float32)) > 0.25 for d in detections):
            continue
        if any(box_iou(box, np.asarray(t.bbox, dtype=np.float32)) > 0.25 for t in tokens):
            continue
        out.append(candidate)
    return out, glyph_boxes


def _has_adjacent_glyph(
    box: list[int],
    probe_box: list[int],
    glyph_boxes: list[list[int]],
) -> bool:
    """Return True if another glyph-like core sits next to a solo candidate."""
    x0, y0, x1, y1 = [float(v) for v in box]
    width, height = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    for raw in glyph_boxes:
        nx0, ny0, nx1, ny1 = [float(v) for v in raw]
        if nx0 == x0 and ny0 == y0 and nx1 == x1 and ny1 == y1:
            continue
        if nx0 < x1 and nx1 > x0 and ny0 < y1 and ny1 > y0:
            continue
        ncx, ncy = (nx0 + nx1) / 2.0, (ny0 + ny1) / 2.0
        if probe_box[0] <= ncx <= probe_box[2] and probe_box[1] <= ncy <= probe_box[3]:
            continue
        nw, nh = max(nx1 - nx0, 1.0), max(ny1 - ny0, 1.0)
        if max(height, nh) > 2.0 * min(height, nh):
            continue
        if min(y1, ny1) - max(y0, ny0) < 0.45 * min(height, nh):
            continue
        if nx0 >= x1:
            gap = nx0 - x1
        elif nx1 <= x0:
            gap = x0 - nx1
        else:
            continue
        avg_h = (height + nh) / 2.0
        if gap < -0.2 * min(width, nw) or gap > 0.7 * avg_h:
            continue
        return True
    return False


def recover_core_labels(
    gray: np.ndarray,
    segmentation: dict,
    detections: list[dict],
    tokens: list[Token],
    ocr: DigitOCR,
) -> list[Token]:
    """Read residual dark-core label candidates that segmentation missed.

    A candidate glyph may be paired with one adjacent single-glyph token so a
    two-digit label like 21 is not misread as 2. When the adjacent token was
    already read as a single digit, the combined read replaces it. Only
    regions without another suggestion are considered. Labels are batched
    through the crop recognizer and rejected unless confidence is high and a
    valid free region owns the token.
    """
    suggest_boxes = getattr(ocr, "suggest_boxes", None)
    if not callable(suggest_boxes):
        return tokens
    candidates, glyph_boxes = _core_label_candidates(
        gray, segmentation, detections, tokens
    )
    if not candidates:
        return tokens

    suggested_by_region: dict[int, list[Token]] = {}
    for token in tokens:
        if token.raster_id > 0 and token.suggestion is not None:
            suggested_by_region.setdefault(token.raster_id, []).append(token)
    labeled_regions = set(suggested_by_region)
    for candidate in candidates:
        base = Token(
            token_id=0,
            bbox=[int(v) for v in candidate["bbox"]],
            centroid=candidate["centroid"].astype(np.float32),
        )
        assign_tokens_to_regions(
            [base], segmentation["label_raster"], segmentation["regions"]
        )
        candidate["base_raster_id"] = base.raster_id
        candidate["partner"] = None
        candidate["skip"] = False

    partner_use: dict[int, int] = {}
    for candidate in candidates:
        if candidate["glyphs"] != 1:
            continue
        partner = _find_core_partner(
            candidate["bbox"], tokens, candidate["base_raster_id"]
        )
        if partner is None:
            continue
        if partner.suggestion is not None and int(partner.suggestion) >= 10:
            # A neighbouring token already covers this glyph through its crop
            # padding; adding a second token would duplicate the same label.
            candidate["skip"] = True
            continue
        candidate["partner"] = partner
        partner_use[id(partner)] = partner_use.get(id(partner), 0) + 1
    for candidate in candidates:
        partner = candidate["partner"]
        if partner is not None and partner_use.get(id(partner), 0) > 1:
            candidate["partner"] = None
            candidate["skip"] = True

    probes: list[list[int]] = []
    metas: list[dict] = []
    for candidate in candidates:
        if candidate["skip"]:
            continue
        partner = candidate["partner"]
        if partner is not None:
            box = [
                int(min(candidate["bbox"][0], partner.bbox[0])),
                int(min(candidate["bbox"][1], partner.bbox[1])),
                int(max(candidate["bbox"][2], partner.bbox[2])),
                int(max(candidate["bbox"][3], partner.bbox[3])),
            ]
            nglyphs = 2
        else:
            box = [int(v) for v in candidate["bbox"]]
            nglyphs = candidate["glyphs"]
            if nglyphs == 1 and _has_adjacent_glyph(box, box, glyph_boxes):
                # Another glyph-like core sits right next to this one but was
                # not paired (e.g. too tall/short or offset). Reading only this
                # glyph risks a partial label such as 2 for 21.
                continue
        candidate["probe_box"] = box
        candidate["nglyphs"] = nglyphs
        replaces = partner is not None and partner.suggestion is not None
        candidate["replaces_partner"] = replaces
        temp = Token(
            token_id=0,
            bbox=box,
            centroid=candidate["centroid"].astype(np.float32),
        )
        assign_tokens_to_regions(
            [temp], segmentation["label_raster"], segmentation["regions"]
        )
        rid = temp.raster_id
        if rid <= 0:
            continue
        if rid in labeled_regions:
            if not replaces:
                continue
            owners = suggested_by_region.get(rid, [])
            if any(owner is not partner for owner in owners):
                continue
        candidate["raster_id"] = rid
        probes.append(box)
        metas.append(candidate)
    if not probes:
        return tokens

    results = suggest_boxes(gray, probes)
    best_by_region: dict[int, tuple[float, int, dict]] = {}
    for candidate, (suggestion, confidence) in zip(metas, results):
        if suggestion is None or confidence < CORE_CANDIDATE_MIN_CONFIDENCE:
            continue
        value = int(suggestion)
        if not 1 <= value <= MAX_NUMBERS:
            continue
        if candidate["nglyphs"] >= 2 and value < 10:
            continue
        rid = int(candidate["raster_id"])
        if rid in labeled_regions and not candidate["replaces_partner"]:
            continue
        current = best_by_region.get(rid)
        if current is None or confidence > current[0]:
            best_by_region[rid] = (float(confidence), value, candidate)
    if not best_by_region:
        return tokens

    drop: set[int] = set()
    added: list[Token] = []
    for (confidence, value, candidate) in best_by_region.values():
        partner = candidate["partner"]
        if partner is not None:
            drop.add(id(partner))
        token = Token(
            token_id=0,
            bbox=[int(v) for v in candidate["probe_box"]],
            centroid=candidate["centroid"].astype(np.float32),
            components=[],
            raster_id=int(candidate["raster_id"]),
            suggestion=value,
            suggestion_confidence=confidence,
            label_source="core_ocr",
        )
        token.crop = normalize_crop(gray, token.bbox)
        token.shape_cluster = -1
        added.append(token)
    tokens = [t for t in tokens if id(t) not in drop]
    tokens.extend(added)
    tokens.sort(key=lambda t: (float(t.centroid[1]), float(t.centroid[0])))
    for idx, token in enumerate(tokens):
        token.token_id = idx
    return tokens


def recognize(
    rectified: np.ndarray,
    segmentation: dict,
    num_colors: int,
    ocr: DigitOCR,
    *,
    detections: list[dict] | None = None,
) -> dict:
    gray = rectified if rectified.ndim == 2 else cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    tokens = group_tokens(segmentation["digits"], line_mask=segmentation.get("line_mask"))

    if detections is None:
        detections = ocr.suggest_image(gray)

    # Match whole-image OCR boxes to segmented tokens. Keep unmatched boxes
    # with high-confidence digits: they often mark labels that segmentation
    # merged into an outline in thin or border regions.
    matched: list[tuple[Token, dict]] = []
    unmatched: list[dict] = []
    for det in detections:
        db = np.asarray(det["bbox"], dtype=np.float32)
        best, best_iou = None, 0.0
        for token in tokens:
            iou = box_iou(db, np.asarray(token.bbox, dtype=np.float32))
            if iou > best_iou:
                best, best_iou = token, iou
        if best is not None and best_iou >= 0.25:
            matched.append((best, det))
        else:
            unmatched.append(det)

    synthetic: list[Token] = []
    h, w = gray.shape[:2]
    for det in unmatched:
        if float(det.get("score", 0.0)) < OCR_HINT_MIN_SCORE:
            continue
        value = int(det["value"])
        if not 1 <= value <= MAX_NUMBERS:
            continue
        x0, y0, x1, y1 = [float(v) for v in det["bbox"]]
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(w), x1), min(float(h), y1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        bbox = [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]
        if any(_box_overlap(bbox, token.bbox) >= 0.25 for token in tokens):
            continue
        token = Token(
            token_id=0,
            bbox=bbox,
            centroid=np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=np.float32),
            components=[],
            suggestion=value,
            suggestion_confidence=float(det.get("score", 0.0)),
            label_source="image_ocr",
        )
        tokens.append(token)
        synthetic.append(token)

    tokens.sort(key=lambda t: (float(t.centroid[1]), float(t.centroid[0])))
    for idx, token in enumerate(tokens):
        token.token_id = idx
    for token in tokens:
        token.crop = normalize_crop(gray, token.bbox)

    assign_tokens_to_regions(tokens, segmentation["label_raster"], segmentation["regions"])

    for token, det in matched:
        if token.suggestion is None or float(det["score"]) >= token.suggestion_confidence:
            token.suggestion = int(det["value"])
            token.suggestion_confidence = float(det["score"])
            token.label_source = "image_ocr"

    # Synthetic boxes overlapping an existing token's region duplicate it.
    # Transfer the suggestion if that token was unread, then drop the extra
    # token so region voting stays unambiguous.
    drop: set[int] = set()
    by_region: dict[int, list[Token]] = {}
    for token in tokens:
        if token.raster_id > 0:
            by_region.setdefault(token.raster_id, []).append(token)
    for token in synthetic:
        if token.raster_id <= 0:
            drop.add(id(token))
            continue
        peers = [t for t in by_region.get(token.raster_id, []) if t is not token]
        if peers:
            peer = peers[0]
            if peer.suggestion is None:
                peer.suggestion = token.suggestion
                peer.suggestion_confidence = token.suggestion_confidence
                peer.label_source = "image_ocr"
            drop.add(id(token))
    if drop:
        tokens = [t for t in tokens if id(t) not in drop]
        for idx, token in enumerate(tokens):
            token.token_id = idx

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

        # Run rec-only crop OCR in batches for tokens whole-image OCR missed.
        pending = [t for t in tokens if t.suggestion is None]
        if pending:
            suggest_boxes = getattr(ocr, "suggest_boxes", None)
            if callable(suggest_boxes):
                results = suggest_boxes(gray, [t.bbox for t in pending])
            else:
                results = [ocr.suggest(t.crop) for t in pending]
            for token, (suggestion, confidence) in zip(pending, results):
                if suggestion is None or confidence < OCR_CROP_MIN_CONFIDENCE:
                    continue
                if not 1 <= int(suggestion) <= MAX_NUMBERS:
                    continue
                token.suggestion = int(suggestion)
                token.suggestion_confidence = float(confidence)
                token.label_source = "crop_ocr"

        # Unread tokens get cluster -1 and go to the human review queue.
        # (Assigned after residual-core recovery below so recovered labels are
        # included too.)

    tokens = recover_core_labels(gray, segmentation, detections, tokens, ocr)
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
