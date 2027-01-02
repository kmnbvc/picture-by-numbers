"""Token grouping, shape clustering and cluster labelling."""

from __future__ import annotations

import math
import re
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
    GLYPH_BLOB_SPECK_MAX_AREA,
    GLYPH_CANDIDATE_MAX_ASPECT,
    GLYPH_CANDIDATE_MAX_AREA,
    GLYPH_CANDIDATE_MAX_H,
    GLYPH_CANDIDATE_MAX_W,
    GLYPH_CANDIDATE_MIN_AREA,
    GLYPH_CANDIDATE_MIN_ASPECT,
    GLYPH_CANDIDATE_MIN_EXTENT,
    GLYPH_CANDIDATE_MIN_H,
    GLYPH_CANDIDATE_MIN_INK_BG_FRAC,
    GLYPH_CANDIDATE_MIN_W,
    MAX_NUMBERS,
    MIN_REGION_AREA,
    OCR_CANDIDATE_MATCH_IOU,
    OCR_CROP_MIN_CONFIDENCE,
    OCR_HINT_MIN_SCORE,
    OCR_OUTLINE_MIN_CONFIDENCE,
    OCR_PARTIAL_SPAN_RATIO,
    OCR_TOKEN_MERGE_CONTAINMENT,
    OCR_TOKEN_MERGE_IOU,
    PROBE_TOKEN_MAX_MERGED_ASPECT,
    PROBE_TOKEN_GLYPH_BOX_MIN_HEIGHT_RATIO,
    PROBE_TOKEN_PROMOTE_AREA_RATIO,
    PROBE_TOKEN_TIGHT_GLYPH_OVERLAP,
    PROBE_TOKEN_TIGHT_INK_COVERAGE,
    PROBE_TOKEN_TIGHT_MIN_WIDTH_RATIO,
    TOKEN_EPS,
    TOKEN_MAX_DIGITS,
    TOKEN_MAX_DY_RATIO,
    TOKEN_MAX_GAP_RATIO,
    TWO_TONE_FALLBACK_MIN_INK_PIXELS,
    TWO_TONE_FALLBACK_MIN_LABELED_RATIO,
)
from .geometry import box_iou
from .imaging import (
    dark_core_mask as _dark_core_mask,
    detect_two_tone as _detect_two_tone,
    sauvola_window as _sauvola_window,
    weak_ink_mask as _weak_ink_mask,
)
from .ocr import DigitOCR

# The helpers imported below are shared pipeline primitives rather than
# module-private details: parse_numbers must estimate the same paper
# background rectification uses and reproduce the standalone segmentation's
# ink topology before any regions exist. Treat their signatures as shared
# API when rectify.py or segment.py is reworked.
from .rectify import _estimate_background
from .segment import (
    Region,
    _classify_dark,
    _free_neighbor_counts,
    _separate_border_digits,
)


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
    poly: list[list[float]] | None = None
    glyph_count: int = 0
    glyph_boxes: list[list[int]] = field(default_factory=list)
    neighbor_count: int = 0
    touches_outline: bool = False

    @property
    def isolated(self) -> bool:
        """True when the token sits inside a single region, off the outline."""
        return self.neighbor_count == 1 and not self.touches_outline


@dataclass
class ParsedNumbers:
    """Stage 2 output consumed by segmentation and region assignment."""

    tokens: list[Token] = field(default_factory=list)
    weak_ink_mask: np.ndarray | None = None
    dark_core_mask: np.ndarray | None = None
    border_mask: np.ndarray | None = None
    two_tone: bool = False
    background: float = 0.0
    glyph_boxes: list[list[int]] = field(default_factory=list)

    @property
    def line_mask(self) -> np.ndarray | None:
        """Preliminary border network used as a pairing barrier.

        The classified line mask is unioned into the faint-border halo mask
        so this carries the actual border lines on single-tone canvases,
        where every border pixel passes the strong-ink core threshold and
        the halo-only mask would be nearly empty.
        """
        return self.border_mask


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


_ASSIGN_SLIVER_AREA_RATIO = 0.35
_ASSIGN_CENTERED_BBOX_SHARE = 0.6


def _raster_ids(label_raster: np.ndarray) -> np.ndarray:
    """Decode the RGB-encoded region ID raster into one int32 ID per pixel."""
    return (
        label_raster[:, :, 0].astype(np.int32)
        | (label_raster[:, :, 1].astype(np.int32) << 8)
        | (label_raster[:, :, 2].astype(np.int32) << 16)
    )


def _valid_counts(values: np.ndarray, valid: set[int]) -> dict[int, int]:
    if values.size == 0:
        return {}
    unique, counts = np.unique(values, return_counts=True)
    return {
        int(rid): int(count)
        for rid, count in zip(unique, counts)
        if int(rid) in valid
    }


def _token_region_counts(
    token: Token,
    ids: np.ndarray,
    valid: set[int],
    glyph_mask: np.ndarray | None,
) -> tuple[dict[int, int], dict[int, int], int]:
    """Count valid regions under the token's glyph pixels and its full bbox."""
    h, w = ids.shape
    x0, y0, x1, y1 = [int(round(float(v))) for v in token.bbox[:4]]
    x0 = max(0, min(w, x0))
    y0 = max(0, min(h, y0))
    x1 = max(x0, min(w, x1))
    y1 = max(y0, min(h, y1))
    if x1 <= x0 or y1 <= y0:
        return {}, {}, 0
    sub_ids = ids[y0:y1, x0:x1]
    bbox_counts = _valid_counts(sub_ids.reshape(-1), valid)
    bbox_area = int((x1 - x0) * (y1 - y0))
    glyph_counts: dict[int, int] = {}
    if (
        glyph_mask is not None
        and glyph_mask.shape == ids.shape
    ):
        local_glyph = glyph_mask[y0:y1, x0:x1] > 0
        if local_glyph.any():
            glyph_counts = _valid_counts(sub_ids[local_glyph], valid)
    if not glyph_counts and not bbox_counts:
        # The token box may sit entirely on the zero-ID outline; fall back to
        # the nearest labelled pixel at the centroid if one is present.
        return {}, {}, bbox_area
    return glyph_counts, bbox_counts, bbox_area


def _assignment_priority(token: Token) -> tuple:
    has_suggestion = token.suggestion is not None
    value = int(token.suggestion) if has_suggestion else 0
    confidence = float(token.suggestion_confidence) if has_suggestion else -1.0
    return (
        int(has_suggestion),
        confidence,
        int(has_suggestion and value >= 10),
        int(token.glyph_count),
    )


def _token_centered_in_region(
    token: Token,
    rid: int,
    ids: np.ndarray,
    bbox_counts: dict[int, int],
    bbox_area: int,
) -> bool:
    """Return True when the token sits strictly inside one region."""
    if bbox_area <= 0:
        return False
    h, w = ids.shape
    points = [np.round(token.centroid).astype(int)]
    x0, y0, x1, y1 = [float(v) for v in token.bbox[:4]]
    points.append(np.array([round((x0 + x1 - 1.0) / 2.0), round((y0 + y1 - 1.0) / 2.0)]))
    for px, py in points:
        if not (0 <= py < h and 0 <= px < w):
            return False
        if int(ids[int(py), int(px)]) != rid:
            return False
    share = bbox_counts.get(rid, 0) / float(bbox_area)
    return share >= _ASSIGN_CENTERED_BBOX_SHARE


def _region_is_sliver(region: Region, bbox_area: int) -> bool:
    """True when a region is tiny compared with the label covering it."""
    area = float(getattr(region, "area", 0.0))
    return bbox_area > 0 and 0 < area < _ASSIGN_SLIVER_AREA_RATIO * bbox_area


def assign_tokens_to_regions(
    tokens: list[Token],
    label_raster: np.ndarray,
    regions: list[Region],
    *,
    glyph_mask: np.ndarray | None = None,
) -> None:
    """Assign each token to a region using glyph pixel overlap.

    Sampling the whole token bbox (or its erased glyph pixels when provided)
    instead of only the centroid keeps straddled labels attached to the region
    they cover most, and the conflict rules stop an overflowing micro-cell
    label from stealing an adjacent region that already owns a higher-
    confidence centred token. Conversely a tiny residual pocket overlapping a
    larger enclosing region never wins just because it holds a few glyph
    pixels.
    """
    valid_regions = {r.raster_id: r for r in regions}
    if not valid_regions:
        for token in tokens:
            token.raster_id = 0
        return
    valid = set(valid_regions)
    ids = _raster_ids(label_raster)
    h, w = ids.shape

    prepared: list[tuple[Token, dict[int, int], dict[int, int], int]] = []
    for token in tokens:
        glyph_counts, bbox_counts, bbox_area = _token_region_counts(
            token, ids, valid, glyph_mask
        )
        prepared.append((token, glyph_counts, bbox_counts, bbox_area))
        token.raster_id = 0

    order = sorted(
        range(len(prepared)),
        key=lambda i: _assignment_priority(prepared[i][0]),
        reverse=True,
    )
    # Regions already claimed by a higher-confidence token sitting strictly
    # inside them. Straddled/overflowing labels prefer unclaimed neighbours.
    centered_owner: dict[int, Token] = {}

    for idx in order:
        token, glyph_counts, bbox_counts, bbox_area = prepared[idx]
        if not glyph_counts and not bbox_counts:
            x, y = np.round(token.centroid).astype(int)
            if 0 <= y < h and 0 <= x < w:
                rid = int(ids[int(y), int(x)])
                token.raster_id = rid if rid in valid else 0
            continue

        primary = glyph_counts if glyph_counts else bbox_counts
        candidates = set(glyph_counts) | set(bbox_counts)
        centered = {
            rid: _token_centered_in_region(
                token, rid, ids, bbox_counts, bbox_area
            )
            for rid in candidates
        }

        def has_conflict(rid: int) -> bool:
            owner = centered_owner.get(rid)
            if owner is None or owner is token:
                return False
            higher = _assignment_priority(owner) > _assignment_priority(token)
            return higher and not centered[rid]

        unconflicted = {rid for rid in candidates if not has_conflict(rid)}
        if unconflicted:
            candidates = unconflicted

        non_sliver = {
            rid
            for rid in candidates
            if not _region_is_sliver(valid_regions[rid], bbox_area)
        }
        if non_sliver:
            candidates = non_sliver

        rid = max(
            candidates,
            key=lambda r: (
                primary.get(r, 0),
                bbox_counts.get(r, 0),
                float(getattr(valid_regions[r], "area", 0.0)),
            ),
        )
        token.raster_id = rid
        if centered.get(rid, False):
            existing = centered_owner.get(rid)
            if existing is None or _assignment_priority(token) > _assignment_priority(existing):
                centered_owner[rid] = token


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
    *,
    line_mask: np.ndarray | None = None,
) -> bool:
    """Return True if another glyph-like core sits next to a solo candidate."""
    x0, y0, x1, y1 = [float(v) for v in box]
    width, height = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    box_center = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=np.float32)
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
        if line_mask is not None:
            neighbor_center = np.array([ncx, ncy], dtype=np.float32)
            if _has_line_barrier(line_mask, box_center, neighbor_center):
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

    results = ocr.suggest_boxes(gray, probes)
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


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _dilate_bool(mask: np.ndarray, size: int = 3) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    kernel = np.ones((size, size), dtype=np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _weak_topology(
    weak: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dark = weak.astype(np.uint8)
    n_dark, labels, stats, _ = cv2.connectedComponentsWithStats(
        dark, connectivity=8
    )
    neighbor_counts = np.zeros(n_dark, dtype=np.int64)
    if n_dark <= 1:
        return labels, stats, neighbor_counts
    free = (dark == 0).astype(np.uint8)
    n_free, free_labels, free_stats, _ = cv2.connectedComponentsWithStats(
        free, connectivity=4
    )
    if n_free <= 1:
        return labels, stats, neighbor_counts
    neighbor_counts = _free_neighbor_counts(
        labels, free_labels, stats, free_stats, n_dark, n_free, MIN_REGION_AREA
    )
    return labels, stats, neighbor_counts


def _label_topology(
    weak_label: int,
    glyph_area: int,
    glyph_w: int,
    glyph_h: int,
    weak_stats: np.ndarray,
    neighbor_counts: np.ndarray,
) -> tuple[int, bool]:
    if (
        weak_label <= 0
        or weak_label >= len(weak_stats)
        or glyph_area <= 0
    ):
        return 0, False
    wa = int(weak_stats[weak_label, cv2.CC_STAT_AREA])
    ww = int(weak_stats[weak_label, cv2.CC_STAT_WIDTH])
    wh = int(weak_stats[weak_label, cv2.CC_STAT_HEIGHT])
    growth = max(ww - glyph_w, wh - glyph_h)
    touches_outline = bool(growth > 4 or wa > 4 * glyph_area + 50)
    return int(neighbor_counts[weak_label]), touches_outline


def _dark_core_components(
    dark_core: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Label the dark-core mask once for every glyph-extraction source."""
    return cv2.connectedComponentsWithStats(
        dark_core.astype(np.uint8), connectivity=8
    )


def _source_b_glyphs(
    core: tuple[int, np.ndarray, np.ndarray, np.ndarray],
    weak_labels: np.ndarray,
    weak_stats: np.ndarray,
    neighbor_counts: np.ndarray,
    *,
    gray: np.ndarray | None = None,
    background: np.ndarray | float | None = None,
) -> list[dict]:
    """Extract multi-scale glyph cores from the dark-core mask."""
    n_core, labels, stats, centroids = core
    glyphs: list[dict] = []
    for idx in range(1, n_core):
        x, y, bw, bh, area = [int(v) for v in stats[idx]]
        if not (GLYPH_CANDIDATE_MIN_AREA <= area <= GLYPH_CANDIDATE_MAX_AREA):
            continue
        if not (GLYPH_CANDIDATE_MIN_H <= bh <= GLYPH_CANDIDATE_MAX_H):
            continue
        if not (GLYPH_CANDIDATE_MIN_W <= bw <= GLYPH_CANDIDATE_MAX_W):
            continue
        aspect = bw / max(bh, 1)
        if aspect > GLYPH_CANDIDATE_MAX_ASPECT:
            continue
        if bw > GLYPH_CANDIDATE_MIN_W and aspect < GLYPH_CANDIDATE_MIN_ASPECT:
            # Minimum-width components (sparse ``1`` stems) are exempt from
            # the aspect floor: 1-px cores can be far taller than the floor
            # allows, while wider components that elongated are border-line
            # fragments and stay rejected.
            continue
        if area / max(bw * bh, 1) < GLYPH_CANDIDATE_MIN_EXTENT:
            continue
        sub_core = labels[y : y + bh, x : x + bw]
        component = sub_core == idx
        if gray is not None and background is not None:
            # The permissive dark-core threshold also catches dark antialias
            # pixels along faint border lines (notably 1-px vertical strands).
            # Require each candidate component to contain genuinely dark ink
            # relative to the local paper background; border-line fragments
            # sit just above this floor while printed digits are well below it.
            ink = gray[y : y + bh, x : x + bw][component].astype(np.float32)
            if ink.size:
                if np.ndim(background) == 0:
                    paper = np.full(
                        ink.shape, max(float(background), 1.0), dtype=np.float32
                    )
                else:
                    paper = np.asarray(
                        background, dtype=np.float32
                    )[y : y + bh, x : x + bw][component]
                    paper = np.maximum(paper, 1.0)
                if float(np.min(ink / paper)) > GLYPH_CANDIDATE_MIN_INK_BG_FRAC:
                    continue
        sub_weak = weak_labels[y : y + bh, x : x + bw]
        values = sub_weak[sub_core == idx]
        values = values[values > 0]
        weak_label = int(np.bincount(values).argmax()) if values.size else 0
        neighbor_count, touches_outline = _label_topology(
            weak_label, area, bw, bh, weak_stats, neighbor_counts
        )
        glyphs.append(
            {
                "bbox": [x, y, x + bw, y + bh],
                "centroid": centroids[idx].astype(np.float32),
                "area": area,
                "neighbor_count": neighbor_count,
                "touches_outline": touches_outline,
                "weak_label": weak_label,
            }
        )
    return glyphs


def _is_glyph_shaped_candidate(bw: int, bh: int, area: int) -> bool:
    """Return True when a component fits the multi-scale glyph candidate bounds."""
    if not (GLYPH_CANDIDATE_MIN_AREA <= area <= GLYPH_CANDIDATE_MAX_AREA):
        return False
    if not (GLYPH_CANDIDATE_MIN_H <= bh <= GLYPH_CANDIDATE_MAX_H):
        return False
    if not (GLYPH_CANDIDATE_MIN_W <= bw <= GLYPH_CANDIDATE_MAX_W):
        return False
    aspect = bw / max(bh, 1)
    if aspect > GLYPH_CANDIDATE_MAX_ASPECT:
        return False
    if bw > GLYPH_CANDIDATE_MIN_W and aspect < GLYPH_CANDIDATE_MIN_ASPECT:
        return False
    extent = area / max(bw * bh, 1)
    if extent < GLYPH_CANDIDATE_MIN_EXTENT:
        return False
    # A solid compact square/blob (including a filled disk, extent ~0.785) is
    # a frame speck or decorative mark, not a printed digit; keep it
    # outline-connected so it needs OCR confirmation. Only speck-sized marks
    # are excluded: thick-stroked labels reach the same extent (measured
    # frame-fused M0 digits: 0.79-0.83 at 341-843 px of core ink), so a
    # size-unconditional cut would drop their unread review tokens and leave
    # the glyphs unerased in the outline.
    if (
        area <= GLYPH_BLOB_SPECK_MAX_AREA
        and 0.5 <= aspect <= 2.0
        and extent >= 0.78
    ):
        return False
    return True


def _source_c_glyphs(
    weak: np.ndarray,
    dark_core: np.ndarray,
    weak_labels: np.ndarray,
    weak_stats: np.ndarray,
    neighbor_counts: np.ndarray,
) -> tuple[list[dict], np.ndarray]:
    """Topological isolated glyphs, including outer-margin border splits."""
    dark_u8 = weak.astype(np.uint8)
    strong_u8 = dark_core.astype(np.uint8)
    split = _classify_dark(dark_u8, strong_u8, MIN_REGION_AREA)
    line_mask, digit_mask, digits = _separate_border_digits(
        dark_u8, strong_u8, split, MIN_REGION_AREA
    )
    glyphs: list[dict] = []
    primary_digit_count = len(split.digits)
    for digit_index, digit in enumerate(digits):
        bx0, by0, bx1, by1 = [int(round(float(v))) for v in digit["bbox"]]
        bx0 = max(0, min(weak.shape[1], bx0))
        by0 = max(0, min(weak.shape[0], by0))
        bx1 = max(bx0, min(weak.shape[1], bx1))
        by1 = max(by0, min(weak.shape[0], by1))
        if bx1 <= bx0 or by1 <= by0:
            continue
        sub_digit = digit_mask[by0:by1, bx0:bx1] > 0
        sub_weak = weak_labels[by0:by1, bx0:bx1]
        values = sub_weak[sub_digit]
        if values.size == 0:
            values = sub_weak.reshape(-1)
        values = values[values > 0]
        weak_label = int(np.bincount(values).argmax()) if values.size else 0
        area = int(digit.get("area", np.count_nonzero(sub_digit)))
        neighbor_count, touches_outline = _label_topology(
            weak_label,
            max(area, 1),
            bx1 - bx0,
            by1 - by0,
            weak_stats,
            neighbor_counts,
        )
        if (
            digit_index >= primary_digit_count
            and _is_glyph_shaped_candidate(bx1 - bx0, by1 - by0, area)
        ):
            # Trade-off: border-cleared glyph-shaped components are treated as
            # detached isolated glyphs. Unread border labels therefore become
            # review tokens and are erased instead of persisting as dark
            # border islands; solid compact marks that do not look like
            # glyphs keep the OCR-confirmation gate below.
            neighbor_count = 1
            touches_outline = False
            weak_label = 0
        glyphs.append(
            {
                "bbox": [bx0, by0, bx1, by1],
                "centroid": np.asarray(digit["centroid"], dtype=np.float32),
                "area": area,
                "neighbor_count": neighbor_count,
                "touches_outline": touches_outline,
                "weak_label": weak_label,
            }
        )
    return glyphs, line_mask


def _group_with_metadata(
    glyphs: list[dict],
    barrier: np.ndarray,
    weak_stats: np.ndarray | None = None,
    neighbor_counts: np.ndarray | None = None,
) -> list[Token]:
    if not glyphs:
        return []
    component_topology = _weak_component_topology(
        glyphs, weak_stats, neighbor_counts
    )
    tokens = group_tokens(
        glyphs, line_mask=barrier.astype(np.uint8) * 255 if barrier is not None else None
    )
    for token in tokens:
        pieces = [glyphs[i] for i in token.components]
        token.glyph_count = len(pieces)
        token.glyph_boxes = [list(piece["bbox"]) for piece in pieces]
        if component_topology is not None:
            neighbors = []
            touches = False
            for piece in pieces:
                weak_label = int(piece.get("weak_label", 0))
                if weak_label in component_topology:
                    neighbor, piece_touches = component_topology[weak_label]
                    neighbors.append(neighbor)
                    touches = touches or piece_touches
                else:
                    neighbors.append(int(piece.get("neighbor_count", 0)))
                    touches = touches or bool(piece.get("touches_outline", False))
            token.neighbor_count = max(neighbors, default=0)
            token.touches_outline = touches
        else:
            token.neighbor_count = max(
                (int(piece.get("neighbor_count", 0)) for piece in pieces), default=0
            )
            token.touches_outline = any(
                bool(piece.get("touches_outline", False)) for piece in pieces
            )
    return tokens


def _weak_component_topology(
    glyphs: list[dict],
    weak_stats: np.ndarray | None,
    neighbor_counts: np.ndarray | None,
) -> dict[int, tuple[int, bool]] | None:
    """Evaluate each weak component against all glyph boxes inside it.

    Per-piece topology compares a single glyph against its whole weak-ink
    component. When the anti-aliased halos of two adjacent digits fuse into
    one weak component, each piece appears far smaller than that component and
    is misclassified as touching the outline even though the component is just
    the label itself. Evaluate the component against the union of every glyph
    box sharing that weak component instead.
    """
    if weak_stats is None or neighbor_counts is None:
        return None
    members: dict[int, list[dict]] = {}
    for glyph in glyphs:
        members.setdefault(int(glyph.get("weak_label", 0)), []).append(glyph)

    topology: dict[int, tuple[int, bool]] = {}
    for weak_label, group in members.items():
        if (
            weak_label <= 0
            or weak_label >= len(weak_stats)
            or weak_label >= len(neighbor_counts)
        ):
            continue
        wa = int(weak_stats[weak_label, cv2.CC_STAT_AREA])
        ww = int(weak_stats[weak_label, cv2.CC_STAT_WIDTH])
        wh = int(weak_stats[weak_label, cv2.CC_STAT_HEIGHT])
        union_w = max(int(g["bbox"][2]) for g in group) - min(
            int(g["bbox"][0]) for g in group
        )
        union_h = max(int(g["bbox"][3]) for g in group) - min(
            int(g["bbox"][1]) for g in group
        )
        glyph_area = sum(max(int(g.get("area", 0)), 1) for g in group)
        growth = max(ww - union_w, wh - union_h)
        touches = bool(growth > 4 or wa > 4 * glyph_area + 50)
        topology[weak_label] = (int(neighbor_counts[weak_label]), touches)
    return topology


def _detection_digits(detection: dict) -> int | None:
    value = detection.get("value")
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    text = re.sub(r"\D", "", str(detection.get("text", "")))
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _source_a_tokens(
    detections: list[dict],
    weak_labels: np.ndarray,
    weak_stats: np.ndarray,
    neighbor_counts: np.ndarray,
    dark_core: np.ndarray,
    core: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[Token]:
    tokens: list[Token] = []
    if not detections:
        # Stub/test OCR returns no whole-image detections: no token is built
        # and the dark-core component pass is skipped entirely.
        return tokens
    height, width = weak_labels.shape
    if core is None:
        core = _dark_core_components(dark_core)
    n_core, core_labels, core_stats, _ = core
    for det in detections:
        try:
            score = float(det.get("score", 0.0))
        except (TypeError, ValueError):
            continue
        if score < OCR_HINT_MIN_SCORE:
            continue
        value = _detection_digits(det)
        if value is None or not 1 <= value <= MAX_NUMBERS:
            continue
        try:
            raw_bbox = det["bbox"]
            x0, y0, x1, y1 = [float(v) for v in raw_bbox[:4]]
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            continue
        x0 = max(0.0, min(float(width), x0))
        y0 = max(0.0, min(float(height), y0))
        x1 = max(0.0, min(float(width), x1))
        y1 = max(0.0, min(float(height), y1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        bbox = [
            int(round(x0)),
            int(round(y0)),
            int(round(x1)),
            int(round(y1)),
        ]
        poly_raw = det.get("poly")
        poly: list[list[float]] | None = None
        if poly_raw is not None:
            try:
                points = np.asarray(poly_raw, dtype=np.float32).reshape(4, 2)
                if np.all(np.isfinite(points)):
                    poly = [[float(px), float(py)] for px, py in points]
            except (TypeError, ValueError):
                poly = None
        if poly is None:
            poly = [
                [float(x0), float(y0)],
                [float(x1), float(y0)],
                [float(x1), float(y1)],
                [float(x0), float(y1)],
            ]

        bx0, by0, bx1, by1 = bbox
        sub_core = dark_core[by0:by1, bx0:bx1]
        sub_weak = weak_labels[by0:by1, bx0:bx1]
        values = sub_weak[sub_core]
        if values.size == 0:
            values = sub_weak.reshape(-1)
        values = values[values > 0]
        weak_label = int(np.bincount(values).argmax()) if values.size else 0
        glyph_area = int(np.count_nonzero(sub_core)) or max(
            1, int(round(0.35 * (bx1 - bx0) * (by1 - by0)))
        )
        neighbor_count, touches_outline = _label_topology(
            weak_label,
            glyph_area,
            bx1 - bx0,
            by1 - by0,
            weak_stats,
            neighbor_counts,
        )
        glyph_boxes: list[list[int]] = []
        if n_core > 1:
            sub_labels = core_labels[by0:by1, bx0:bx1]
            for component in np.unique(sub_labels):
                component = int(component)
                if component <= 0 or component >= n_core:
                    continue
                cx, cy, cw, ch, carea = [
                    int(v) for v in core_stats[component]
                ]
                if not (
                    GLYPH_CANDIDATE_MIN_AREA
                    <= carea
                    <= GLYPH_CANDIDATE_MAX_AREA
                ):
                    continue
                if not (
                    GLYPH_CANDIDATE_MIN_H <= ch <= GLYPH_CANDIDATE_MAX_H
                    and GLYPH_CANDIDATE_MIN_W <= cw <= GLYPH_CANDIDATE_MAX_W
                ):
                    continue
                if (
                    cx < bx0 - 1
                    or cy < by0 - 1
                    or cx + cw > bx1 + 1
                    or cy + ch > by1 + 1
                ):
                    continue
                glyph_boxes.append([cx, cy, cx + cw, cy + ch])
        if not glyph_boxes:
            glyph_boxes = [bbox]
        else:
            glyph_boxes.sort(key=lambda box: (box[0], box[1]))
        tokens.append(
            Token(
                token_id=0,
                bbox=bbox,
                centroid=np.array(
                    [(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=np.float32
                ),
                suggestion=value,
                suggestion_confidence=score,
                label_source="image_ocr",
                poly=poly,
                glyph_count=2 if value >= 10 else 1,
                glyph_boxes=glyph_boxes,
                neighbor_count=neighbor_count,
                touches_outline=touches_outline,
            )
        )
    return tokens


def _box_containment(a: list[int] | np.ndarray, b: list[int] | np.ndarray) -> float:
    ax0, ay0, ax1, ay1 = [float(v) for v in a]
    bx0, by0, bx1, by1 = [float(v) for v in b]
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    smaller = min(area_a, area_b)
    return inter / smaller if smaller > 0 else 0.0


def _boxes_overlap(a: list[int] | np.ndarray, b: list[int] | np.ndarray) -> bool:
    iou = box_iou(
        np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    )
    if iou >= OCR_TOKEN_MERGE_IOU:
        return True
    return _box_containment(a, b) >= OCR_TOKEN_MERGE_CONTAINMENT


def _source_covers_candidate(
    source_bbox: list[int] | np.ndarray, token_bbox: list[int] | np.ndarray
) -> bool:
    """Return True when a whole-image detection read a candidate's full extent.

    IoU alone cannot tell a detection that covers the candidate from a
    per-glyph detection nested inside a wider candidate box. The latter saw
    only a fraction of the glyphs (one digit of a two-digit label), so it
    must not suppress reading the full candidate box.
    """
    if (
        box_iou(
            np.asarray(source_bbox, dtype=np.float32),
            np.asarray(token_bbox, dtype=np.float32),
        )
        < OCR_CANDIDATE_MATCH_IOU
    ):
        return False
    sx0, _sy0, sx1, _sy1 = [float(v) for v in source_bbox]
    tx0, _ty0, tx1, _ty1 = [float(v) for v in token_bbox]
    if (
        sx0 >= tx0 - 1
        and sx1 <= tx1 + 1
        and (tx1 - tx0) > OCR_PARTIAL_SPAN_RATIO * (sx1 - sx0)
    ):
        return False
    return True


def _token_sort_key(token: Token) -> tuple:
    has_suggestion = token.suggestion is not None
    value = int(token.suggestion) if token.suggestion is not None else 0
    confidence = float(token.suggestion_confidence) if has_suggestion else -1.0
    geometry_two = token.glyph_count >= 2 or len(token.glyph_boxes) > 1
    prefers_two = int(has_suggestion and value >= 10 and (geometry_two or token.label_source == "image_ocr"))
    isolated = int(token.neighbor_count == 1 and not token.touches_outline)
    return (
        int(has_suggestion),
        prefers_two,
        confidence,
        isolated,
        token.glyph_count,
        token.bbox[2] - token.bbox[0],
        token.bbox[3] - token.bbox[1],
    )


def _merge_adjacent_probe_tokens(
    tokens: list[Token],
    barrier: np.ndarray | None,
    source_by_token: dict[int, str] | None = None,
) -> list[Token]:
    """Pair adjacent single-glyph probe candidates from different paths.

    Source B and source C can each extract only one glyph of a faint two-digit
    label. Geometric pairing analogous to ``group_tokens`` builds the combined
    box so the recognizer reads the full label instead of a single partial
    digit. When ``source_by_token`` is supplied, only tokens with different
    extraction origins are paired.
    """
    singles = [token for token in tokens if token.glyph_count == 1]
    if len(singles) < 2:
        return []
    boxes = np.asarray([token.bbox for token in singles], dtype=np.float64)
    cents = np.asarray([token.centroid for token in singles], dtype=np.float64)
    x0, y0, x1, y1 = boxes.T
    widths = np.maximum(x1 - x0, 1.0)
    heights = np.maximum(y1 - y0, 1.0)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0

    pairs: list[tuple[float, int, int]] = []
    n = len(singles)
    for i in range(n):
        for j in range(i + 1, n):
            if cx[j] < cx[i]:
                left, right = j, i
            else:
                left, right = i, j
            if source_by_token is not None:
                left_source = source_by_token.get(id(singles[left]))
                right_source = source_by_token.get(id(singles[right]))
                if (
                    left_source is None
                    or right_source is None
                    or left_source == right_source
                ):
                    continue
            ax0, ay0, ax1, ay1 = [float(v) for v in boxes[left]]
            bx0, by0, bx1, by1 = [float(v) for v in boxes[right]]
            # Overlapping boxes are duplicates of one glyph rather than two
            # fragments; overlap merging already handles them.
            if min(ax1, bx1) - max(ax0, bx0) > 0 and min(ay1, by1) - max(ay0, by0) > 0:
                continue
            aw = max(ax1 - ax0, 1.0)
            bw = max(bx1 - bx0, 1.0)
            ah = max(ay1 - ay0, 1.0)
            bh = max(by1 - by0, 1.0)
            min_w = min(aw, bw)
            min_h = min(ah, bh)
            max_h = max(ah, bh)
            avg_h = (ah + bh) / 2.0
            gap = bx0 - ax1
            dy = abs(cy[right] - cy[left])
            overlap_y = min(ay1, by1) - max(ay0, by0)
            if not (
                gap >= -0.15 * min_w
                and gap <= TOKEN_MAX_GAP_RATIO * avg_h
                and max_h <= 1.8 * min_h
                and dy <= TOKEN_MAX_DY_RATIO * avg_h
                and overlap_y >= 0.45 * min_h
                and ax1 <= bx0 + 0.25 * min_w
            ):
                continue
            if _has_line_barrier(barrier, cents[left], cents[right]):
                continue
            score = (
                max(float(gap), 0.0) / max(avg_h, 1.0)
                + float(dy) / max(avg_h, 1.0)
                + float(max_h - min_h) / max(max_h, 1.0)
                + 0.15 * float(cx[right] - cx[left]) / max(avg_h, 1.0)
            )
            pairs.append((score, left, right))

    pairs.sort()
    used: set[int] = set()
    merged: list[Token] = []
    for _, left, right in pairs:
        if left in used or right in used:
            continue
        a = singles[left]
        b = singles[right]
        ax0, ay0, ax1, ay1 = a.bbox
        bx0, by0, bx1, by1 = b.bbox
        x_min, y_min = min(ax0, bx0), min(ay0, by0)
        x_max, y_max = max(ax1, bx1), max(ay1, by1)
        if (x_max - x_min) > PROBE_TOKEN_MAX_MERGED_ASPECT * max(
            y_max - y_min, 1
        ):
            continue
        # Commit only after every rejection: a phantom best-scoring pair that
        # fails the merged-width check must not block its members from a valid
        # lower-scoring partner.
        used.add(left)
        used.add(right)
        merged.append(
            Token(
                token_id=0,
                bbox=[x_min, y_min, x_max, y_max],
                centroid=np.asarray(
                    [
                        0.5 * (a.centroid[0] + b.centroid[0]),
                        0.5 * (a.centroid[1] + b.centroid[1]),
                    ],
                    dtype=np.float32,
                ),
                components=[],
                glyph_count=2,
                glyph_boxes=[list(a.bbox), list(b.bbox)],
                neighbor_count=max(a.neighbor_count, b.neighbor_count),
                touches_outline=bool(a.touches_outline or b.touches_outline),
            )
        )
    return merged


def _box_contains(
    outer: list[int] | np.ndarray,
    inner: list[int] | np.ndarray,
    tolerance: float = 1.0,
) -> bool:
    ox0, oy0, ox1, oy1 = [float(v) for v in outer[:4]]
    ix0, iy0, ix1, iy1 = [float(v) for v in inner[:4]]
    return (
        ox0 <= ix0 + tolerance
        and oy0 <= iy0 + tolerance
        and ox1 >= ix1 - tolerance
        and oy1 >= iy1 - tolerance
    )


def _merge_tokens(tokens: list[Token]) -> list[Token]:
    ordered = sorted(tokens, key=_token_sort_key, reverse=True)
    selected: list[Token] = []
    for token in ordered:
        overlaps = [
            winner
            for winner in selected
            if _boxes_overlap(token.bbox, winner.bbox)
        ]
        if not overlaps:
            selected.append(token)
            continue
        # Keep richer geometry metadata from a dropped overlapping candidate
        # (for example a paired dark-core box merged into a whole-image box).
        # When a confirmed single-digit read absorbs a two-glyph geometry the
        # surviving token is a partial read (the two-digit crop attempt
        # failed); the adoption still stands so every glyph gets erased, and
        # per-region token deduplication can outvote the label later when a
        # better read exists.
        winner = overlaps[0]
        winner_glyph_count = winner.glyph_count
        winner_evidence = [
            list(box) for box in winner.glyph_boxes
        ] or [list(winner.bbox)]
        if token.glyph_count > winner.glyph_count:
            winner.glyph_count = token.glyph_count
            if token.glyph_boxes:
                winner.glyph_boxes = token.glyph_boxes
        winner_area = max(
            0,
            (winner.bbox[2] - winner.bbox[0]) * (winner.bbox[3] - winner.bbox[1]),
        )
        token_area = max(
            0,
            (token.bbox[2] - token.bbox[0]) * (token.bbox[3] - token.bbox[1]),
        )
        same_read = (
            token.suggestion is None
            or winner.suggestion is None
            or int(token.suggestion) == int(winner.suggestion)
        )
        covers_evidence = all(
            _box_contains(token.bbox, evidence) for evidence in winner_evidence
        )
        if (
            same_read
            and (covers_evidence or token.glyph_count > winner_glyph_count)
            and token.glyph_count >= winner_glyph_count
            and token_area < winner_area
            and _box_containment(token.bbox, winner.bbox)
            >= OCR_TOKEN_MERGE_CONTAINMENT
        ):
            # Whole-image detector boxes pad past the glyphs (sometimes to the
            # canvas border). When an overlapping candidate of the same read
            # has the tighter glyph-tight box covering the winner's glyph
            # evidence, adopt that geometry while keeping the higher-confidence
            # read. Never let a fragment of one glyph shrink a read token's box
            # off the glyphs it read.
            winner.bbox = [int(round(float(v))) for v in token.bbox]
            winner.centroid = np.asarray(token.centroid, dtype=np.float32).copy()
            if token.glyph_boxes:
                winner.glyph_boxes = [
                    [int(round(float(v))) for v in box]
                    for box in token.glyph_boxes
                ]
        if token.suggestion is None and winner.suggestion is not None:
            # The unread candidate's tight box resolves the glyph's own weak
            # component better than the detection box: OCR boxes pad past
            # the glyph, and on single-tone canvases that padding is full of
            # dark-core outline pixels that swing the majority weak label
            # to the mesh and mark interior labels as outline-connected.
            # Trust the candidate's topology flags when the two disagree.
            winner.neighbor_count = token.neighbor_count
            winner.touches_outline = token.touches_outline
    return selected


def _dedupe_two_tone_topology_tokens(
    source_b_tokens: list[Token], source_c_tokens: list[Token]
) -> list[Token]:
    """Filter topology tokens that duplicate dark-core tokens on two-tone art.

    Returns the topology tokens that remain independent. When a single
    topology box encloses a substantially smaller dark-core fragment, it
    replaces that fragment in place so the recognizer gets the full glyph
    context.
    """
    if not source_b_tokens:
        return source_c_tokens
    kept_c: list[Token] = []
    for token in source_c_tokens:
        overlap_b = [
            idx
            for idx, other in enumerate(source_b_tokens)
            if _boxes_overlap(token.bbox, other.bbox)
        ]
        if not overlap_b:
            kept_c.append(token)
            continue
        if len(overlap_b) == 1:
            idx = overlap_b[0]
            other = source_b_tokens[idx]
            token_area = max(
                1,
                (token.bbox[2] - token.bbox[0])
                * (token.bbox[3] - token.bbox[1]),
            )
            other_area = max(
                1,
                (other.bbox[2] - other.bbox[0])
                * (other.bbox[3] - other.bbox[1]),
            )
            if (
                _box_contains(token.bbox, other.bbox, tolerance=1.0)
                and token_area > PROBE_TOKEN_PROMOTE_AREA_RATIO * other_area
                and token.glyph_count >= other.glyph_count
            ):
                source_b_tokens[idx] = token
    return kept_c


def _adopt_tight_probe_geometry(
    candidate_tokens: list[Token],
    source_a: list[Token],
    dark_core: np.ndarray,
) -> list[Token]:
    """Match candidates against whole-image detections and tighten geometry.

    Returns the candidates not already covered by a detector read. For each
    detection, the best contained tight candidate is selected against the
    original detector box and applied once after the scan, making the result
    independent of candidate order.
    """
    height, width = dark_core.shape
    probe_tokens: list[Token] = []
    best_tight: dict[int, tuple[tuple, Token]] = {}
    for token in candidate_tokens:
        token_area = max(
            1,
            (token.bbox[2] - token.bbox[0]) * (token.bbox[3] - token.bbox[1]),
        )
        tx0 = max(0, min(width, int(token.bbox[0])))
        ty0 = max(0, min(height, int(token.bbox[1])))
        tx1 = max(tx0, min(width, int(token.bbox[2])))
        ty1 = max(ty0, min(height, int(token.bbox[3])))
        token_ink = int(np.count_nonzero(dark_core[ty0:ty1, tx0:tx1]))

        matched = False
        for source_idx, source in enumerate(source_a):
            covered = _source_covers_candidate(source.bbox, token.bbox)
            tight = False
            source_area = max(
                1,
                (source.bbox[2] - source.bbox[0])
                * (source.bbox[3] - source.bbox[1]),
            )
            contained = (
                token_area < source_area
                and _box_contains(source.bbox, token.bbox, tolerance=1.0)
            )
            if contained:
                # A tight candidate must cover the detection's full glyph
                # geometry, not just 60% of its ink: one heavy glyph of a
                # two-digit detection can carry most of the ink while leaving
                # its sibling outside the tightened box.
                explicit_glyph_boxes = [
                    box
                    for box in source.glyph_boxes
                    if list(box) != list(source.bbox)
                ]
                significant_glyph_boxes = []
                if explicit_glyph_boxes:
                    max_glyph_height = max(
                        float(box[3]) - float(box[1])
                        for box in explicit_glyph_boxes
                    )
                    significant_glyph_boxes = [
                        box
                        for box in explicit_glyph_boxes
                        if float(box[3]) - float(box[1])
                        >= PROBE_TOKEN_GLYPH_BOX_MIN_HEIGHT_RATIO
                        * max_glyph_height
                    ]
                if significant_glyph_boxes:
                    geometry_ok = all(
                        _box_containment(token.bbox, box)
                        >= PROBE_TOKEN_TIGHT_GLYPH_OVERLAP
                        for box in significant_glyph_boxes
                    )
                else:
                    geometry_ok = True
                # A fused source-C token can cover both glyphs of a
                # two-digit detection while still counting as one connected
                # glyph piece. Conversely, dark-core components can split one
                # glyph into several boxes while the other glyph is missing,
                # so the width guard applies whenever the candidate reports
                # fewer glyphs than the detection, regardless of box count.
                if geometry_ok and token.glyph_count < source.glyph_count:
                    source_width = max(
                        source.bbox[2] - source.bbox[0], 1
                    )
                    token_width = max(token.bbox[2] - token.bbox[0], 1)
                    geometry_ok = (
                        token_width
                        >= PROBE_TOKEN_TIGHT_MIN_WIDTH_RATIO * source_width
                    )
                if not geometry_ok:
                    tight = False
                else:
                    sx0 = max(0, min(width, int(source.bbox[0])))
                    sy0 = max(0, min(height, int(source.bbox[1])))
                    sx1 = max(sx0, min(width, int(source.bbox[2])))
                    sy1 = max(sy0, min(height, int(source.bbox[3])))
                    total_ink = int(
                        np.count_nonzero(dark_core[sy0:sy1, sx0:sx1])
                    )
                    if total_ink > 0:
                        tight = (
                            token_ink
                            >= PROBE_TOKEN_TIGHT_INK_COVERAGE * total_ink
                        )
                    else:
                        tight = token.glyph_count == source.glyph_count
                if tight and not covered:
                    # Padded detector boxes around tight two-digit labels can
                    # have IoU just below the normal candidate threshold.
                    # A contained segmentation box that covers the detected
                    # glyph ink is still the same label.
                    covered = True
            if covered or tight:
                matched = True
                if tight:
                    key = (token.glyph_count, token_area, token_ink)
                    previous = best_tight.get(source_idx)
                    if previous is None or key > previous[0]:
                        best_tight[source_idx] = (key, token)
        if not matched:
            probe_tokens.append(token)

    for source_idx, (_, token) in best_tight.items():
        source = source_a[source_idx]
        source.bbox = [int(v) for v in token.bbox]
        source.centroid = np.asarray(token.centroid, dtype=np.float32).copy()
        if token.glyph_boxes:
            source.glyph_boxes = [list(box) for box in token.glyph_boxes]
        else:
            # Never leave the padded detector box as the token's glyph mask.
            source.glyph_boxes = [list(source.bbox)]
    return probe_tokens


def parse_numbers(
    gray: np.ndarray,
    ocr: DigitOCR,
    *,
    force_whole_image: bool = False,
) -> ParsedNumbers:
    """Detect and recognize printed number labels before segmentation.

    Combines whole-image OCR with multi-scale dark-core components (two-tone
    templates) and topological isolated components (single-tone templates and
    unread interior fallback), then reads uncertain candidates in one batched
    recognizer-only pass and spatially deduplicates the results.
    """
    gray = _to_gray(gray)
    bg = _estimate_background(gray)
    weak = _weak_ink_mask(gray, bg)
    two_tone = _detect_two_tone(gray, bg, weak)
    dark_core = _dark_core_mask(gray, bg, weak, two_tone)
    border_mask = weak & ~_dilate_bool(dark_core, 3)

    weak_labels, weak_stats, neighbor_counts = _weak_topology(weak)

    skip_whole = (
        not force_whole_image
        and two_tone
        and getattr(ocr, "skip_whole_image_on_two_tone", False)
    )
    if skip_whole:
        detections = []
    else:
        detections = ocr.suggest_image(gray)
    # One dark-core component pass is shared by both extraction sources and
    # skipped entirely when neither needs it (stub OCR on a single-tone
    # canvas never pays for it).
    core: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None
    if detections or two_tone:
        core = _dark_core_components(dark_core)
    source_a = _source_a_tokens(
        detections,
        weak_labels,
        weak_stats,
        neighbor_counts,
        dark_core,
        core,
    )

    source_b_tokens: list[Token] = []
    source_b_glyphs: list[dict] = []
    if two_tone:
        # ``core`` is guaranteed non-None here: the condition above computed
        # it for exactly this branch.
        source_b_glyphs = _source_b_glyphs(
            core,
            weak_labels,
            weak_stats,
            neighbor_counts,
            gray=gray,
            background=bg,
        )
        source_b_tokens = _group_with_metadata(
            source_b_glyphs, border_mask, weak_stats, neighbor_counts
        )

    source_c_glyphs, source_c_line_mask = _source_c_glyphs(
        weak, dark_core, weak_labels, weak_stats, neighbor_counts
    )
    source_c_tokens = _group_with_metadata(
        source_c_glyphs, source_c_line_mask, weak_stats, neighbor_counts
    )
    # Record origins before dedupe/promotion can move a source-C token into
    # the source-B list (it must keep its crop/topology provenance).
    token_source: dict[int, str] = {}
    for token in source_b_tokens:
        token_source[id(token)] = "core_ocr"
    for token in source_c_tokens:
        token_source[id(token)] = "crop_ocr"
    if two_tone and source_b_tokens:
        # On two-tone templates the topology path largely rediscovers the
        # same glyph boxes as the dark-core path. Keep only candidates that
        # the dark-core extraction did not cover (e.g. a faint digit spilled
        # into the line mask); the rest would only duplicate OCR work.
        source_c_tokens = _dedupe_two_tone_topology_tokens(
            source_b_tokens, source_c_tokens
        )

    # On single-tone canvases every border pixel also passes the strong-ink
    # core threshold, so ``border_mask`` shrinks to a near-empty halo ring
    # around the lines. Unioning in the classified line mask keeps the
    # stored border network complete in both ink regimes; digit glyphs stay
    # out of it because the classifier already excluded them.
    border_network = border_mask | (source_c_line_mask > 0)

    all_glyphs = source_b_glyphs + source_c_glyphs
    all_glyph_boxes = [list(glyph["bbox"]) for glyph in all_glyphs]
    sibling_glyph_boxes: list[list[int]] = []
    for glyph in all_glyphs:
        gx0, gy0, gx1, gy1 = glyph["bbox"]
        gw = max(int(gx1) - int(gx0), 1)
        gh = max(int(gy1) - int(gy0), 1)
        if glyph.get("touches_outline") and (
            gh >= 4 * gw or gw >= 4 * gh
        ):
            # Dark border-line fragments are not sibling digits.
            continue
        sibling_glyph_boxes.append(list(glyph["bbox"]))

    candidate_tokens = source_b_tokens + source_c_tokens
    # Both unioned masks are subsets of the weak ink mask, so border_network
    # is already the barrier ink; re-intersecting with ``weak`` is a no-op.
    pairing_barrier = border_network

    probe_tokens = _adopt_tight_probe_geometry(
        candidate_tokens, source_a, dark_core
    )

    if two_tone and probe_tokens:
        # Cross-source fragments of one label (for example a faint left digit
        # found only by the topology path and the right digit found by the
        # dark-core path) never met during per-source pairing. Pair adjacent
        # single-glyph probes across sources so the recognizer sees the whole
        # number rather than two partial reads.
        merged_probes = _merge_adjacent_probe_tokens(
            probe_tokens, pairing_barrier, token_source
        )
        if merged_probes:
            candidate_tokens.extend(merged_probes)
            probe_tokens.extend(merged_probes)

    drop_ids: set[int] = set()
    if probe_tokens:
        results = ocr.suggest_boxes(gray, [token.bbox for token in probe_tokens])
        for token, result in zip(probe_tokens, results):
            if result is None:
                continue
            try:
                suggestion, raw_confidence = result
                confidence = float(raw_confidence)
            except (TypeError, ValueError):
                continue
            if suggestion is None or not math.isfinite(confidence):
                continue
            try:
                value = int(suggestion)
            except (TypeError, ValueError):
                continue
            if not 1 <= value <= MAX_NUMBERS:
                continue
            min_confidence = (
                OCR_OUTLINE_MIN_CONFIDENCE
                if token.touches_outline
                else OCR_CROP_MIN_CONFIDENCE
            )
            if confidence < min_confidence:
                continue
            if token.glyph_count >= 2 and value < 10:
                continue
            if token.glyph_count <= 1 and _has_adjacent_glyph(
                token.bbox,
                token.bbox,
                sibling_glyph_boxes,
                line_mask=pairing_barrier,
            ):
                drop_ids.add(id(token))
                continue
            token.suggestion = value
            token.suggestion_confidence = confidence
            token.label_source = token_source.get(id(token), "crop_ocr")

    # Drop solo glyph candidates with an unpaired sibling sitting immediately
    # next to them, even when the recognizer returned no read.
    for token in probe_tokens:
        if token.glyph_count <= 1 and _has_adjacent_glyph(
            token.bbox,
            token.bbox,
            sibling_glyph_boxes,
            line_mask=pairing_barrier,
        ):
            drop_ids.add(id(token))

    tokens = source_a + [
        token for token in candidate_tokens if id(token) not in drop_ids
    ]
    tokens = _merge_tokens(tokens)

    final_tokens: list[Token] = []
    for token in tokens:
        if token.suggestion is None and not (
            token.neighbor_count == 1 and not token.touches_outline
        ):
            continue
        final_tokens.append(token)

    final_tokens.sort(
        key=lambda t: (float(t.centroid[1]), float(t.centroid[0]))
    )
    for idx, token in enumerate(final_tokens):
        token.token_id = idx

    return ParsedNumbers(
        tokens=final_tokens,
        weak_ink_mask=weak,
        dark_core_mask=dark_core,
        border_mask=border_network,
        two_tone=two_tone,
        background=float(np.median(bg)),
        glyph_boxes=all_glyph_boxes,
    )


def needs_whole_image_fallback(
    parsed: ParsedNumbers,
    segmentation: dict,
    recognition: dict,
) -> bool:
    """Return True when a two-tone skip left too few ink-bearing regions labeled.

    This is a safety net for systematic extraction failures on unusual
    two-tone templates (for example a dark-core ink floor that rejects most
    printed labels). It does not catch an isolated faint label on an otherwise
    well-read canvas, which remains out of scope for the M0 two-tone fast path.
    """
    if not parsed.two_tone:
        return False
    dark_core = parsed.dark_core_mask
    if dark_core is None:
        return False
    regions = segmentation.get("regions", [])
    if not regions:
        return False
    region_ids = {int(region.raster_id) for region in regions}
    ink_bearing_ids: set[int] = set()
    label_raster = segmentation.get("label_raster")
    if (
        isinstance(label_raster, np.ndarray)
        and label_raster.ndim == 3
        and label_raster.shape[:2] == dark_core.shape
    ):
        # Count ink over the actual region raster, not bounding boxes:
        # neighboring labels and border antialiasing inside a region's bbox
        # would otherwise inflate the ink-bearing count.
        rid_map = (
            label_raster[:, :, 0].astype(np.int64)
            | (label_raster[:, :, 1].astype(np.int64) << 8)
            | (label_raster[:, :, 2].astype(np.int64) << 16)
        )
        ink_ids = rid_map[dark_core]
        ink_ids = ink_ids[ink_ids > 0]
        if ink_ids.size:
            unique_ids, counts = np.unique(ink_ids, return_counts=True)
            ink_counts = dict(zip(unique_ids.tolist(), counts.tolist()))
            for rid in region_ids:
                if (
                    rid > 0
                    and ink_counts.get(rid, 0)
                    >= TWO_TONE_FALLBACK_MIN_INK_PIXELS
                ):
                    ink_bearing_ids.add(rid)
    else:
        height, width = dark_core.shape
        for region in regions:
            try:
                x0, y0, x1, y1 = [
                    int(round(float(v))) for v in region.bbox[:4]
                ]
            except (AttributeError, TypeError, ValueError):
                continue
            x0 = max(0, min(width, x0))
            y0 = max(0, min(height, y0))
            x1 = max(x0, min(width, x1))
            y1 = max(y0, min(height, y1))
            ink = int(np.count_nonzero(dark_core[y0:y1, x0:x1]))
            if ink >= TWO_TONE_FALLBACK_MIN_INK_PIXELS:
                ink_bearing_ids.add(int(region.raster_id))
    if not ink_bearing_ids:
        return False
    labeled_ids = {
        int(token.raster_id)
        for token in recognition.get("tokens", [])
        if int(getattr(token, "raster_id", 0)) > 0
        and getattr(token, "suggestion", None) is not None
    }
    labeled_ink_regions = len(labeled_ids & ink_bearing_ids)
    return (
        labeled_ink_regions / len(ink_bearing_ids)
        < TWO_TONE_FALLBACK_MIN_LABELED_RATIO
    )


def _prefers_two_digit(token: Token, peers: list[Token]) -> int:
    """Prefer a two-digit read over a contained partial single-digit read."""
    if token.suggestion is None or int(token.suggestion) < 10:
        return 0
    for other in peers:
        if other is token or other.suggestion is None:
            continue
        if int(other.suggestion) >= 10:
            continue
        if _box_containment(other.bbox, token.bbox) >= 0.5:
            return 1
    return 0


def _dedupe_region_tokens(tokens: list[Token]) -> list[Token]:
    """Keep at most one winning token per assigned region.

    Read tokens always beat unread review candidates. Among competing reads a
    two-digit label that boxes a partial single-digit read wins, then the
    higher confidence token. Regions with no read keep a single unread token
    for manual review.
    """
    by_region: dict[int, list[Token]] = {}
    for token in tokens:
        if token.raster_id > 0:
            by_region.setdefault(int(token.raster_id), []).append(token)
    drop: set[int] = set()
    for group in by_region.values():
        if len(group) <= 1:
            continue
        reads = [t for t in group if t.suggestion is not None]
        if reads:
            winner = max(
                reads,
                key=lambda t: (
                    _prefers_two_digit(t, reads),
                    float(t.suggestion_confidence),
                    int(int(t.suggestion) >= 10),
                    int(t.glyph_count),
                    (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]),
                ),
            )
        else:
            winner = max(
                group,
                key=lambda t: (
                    int(t.glyph_count),
                    (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]),
                    -float(t.centroid[1]),
                    -float(t.centroid[0]),
                ),
            )
        for token in group:
            if token is not winner:
                drop.add(id(token))
    return [token for token in tokens if id(token) not in drop]


def _assign_shape_clusters(tokens: list[Token], num_colors: int) -> None:
    if not tokens:
        return
    features = np.asarray(
        [t.crop.reshape(-1) for t in tokens], dtype=np.float32
    )
    if len(tokens) > 30:
        features = PCA(
            n_components=min(40, len(tokens) - 1), random_state=0
        ).fit_transform(features)
    for token, feature in zip(tokens, features):
        token.feature = feature
    if len(tokens) == 1:
        tokens[0].shape_cluster = 0
        return
    n_clusters = max(1, min(int(num_colors), len(tokens)))
    if n_clusters == 1:
        for token in tokens:
            token.shape_cluster = 0
        return
    clusters = AgglomerativeClustering(
        n_clusters=n_clusters, metric="euclidean", linkage="average"
    ).fit_predict(features)
    for token, cluster in zip(tokens, clusters):
        token.shape_cluster = int(cluster)


def _cluster_info(tokens: list[Token]) -> dict[int, dict]:
    info: dict[int, dict] = {}
    for c in sorted({t.cluster for t in tokens}):
        members = [t for t in tokens if t.cluster == c]
        info[c] = {
            "size": len(members),
            "suggestion": c if c >= 0 else None,
            "confidence": max(
                (t.suggestion_confidence for t in members), default=0.0
            ),
            "shape_clusters": sorted({t.shape_cluster for t in members}),
        }
    return info


def assign_and_cluster_tokens(
    gray: np.ndarray,
    parsed_numbers: ParsedNumbers,
    segmentation: dict,
    num_colors: int,
) -> dict:
    """Stage 4: assign parsed tokens to regions, dedupe, crop and cluster."""
    gray = _to_gray(gray)
    tokens = list(parsed_numbers.tokens)
    glyph_mask = segmentation.get("digit_mask")
    if glyph_mask is None:
        glyph_mask = segmentation.get("erase_mask")
    assign_tokens_to_regions(
        tokens,
        segmentation["label_raster"],
        segmentation["regions"],
        glyph_mask=glyph_mask,
    )
    tokens = _dedupe_region_tokens(tokens)
    tokens.sort(key=lambda t: (float(t.centroid[1]), float(t.centroid[0])))
    for idx, token in enumerate(tokens):
        token.token_id = idx
    for token in tokens:
        token.crop = normalize_crop(gray, token.bbox)
    _assign_shape_clusters(tokens, num_colors)
    for token in tokens:
        token.cluster = int(token.suggestion) if token.suggestion is not None else -1
    return {"tokens": tokens, "clusters": _cluster_info(tokens)}


def recognize(
    rectified: np.ndarray,
    segmentation: dict,
    num_colors: int,
    ocr: DigitOCR,
    *,
    detections: list[dict] | None = None,
    parsed_numbers: ParsedNumbers | None = None,
) -> dict:
    gray = rectified if rectified.ndim == 2 else cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    if parsed_numbers is not None:
        return assign_and_cluster_tokens(
            gray, parsed_numbers, segmentation, num_colors
        )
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
        _assign_shape_clusters(tokens, num_colors)

        # Run rec-only crop OCR in batches for tokens whole-image OCR missed.
        pending = [t for t in tokens if t.suggestion is None]
        if pending:
            results = ocr.suggest_boxes(gray, [t.bbox for t in pending])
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
    tokens = _dedupe_region_tokens(tokens)
    for idx, token in enumerate(tokens):
        token.token_id = idx
    for t in tokens:
        t.cluster = int(t.suggestion) if t.suggestion is not None else -1

    return {"tokens": tokens, "clusters": _cluster_info(tokens)}
