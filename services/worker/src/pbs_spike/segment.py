"""Line/digit separation, region extraction and raster label map generation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
from skimage.filters import threshold_sauvola
from skimage.morphology import skeletonize

from .config import (
    BORDER_CLEAR_DILATE,
    BORDER_CLEAR_MIN,
    BORDER_CLEAR_RATIO,
    DARK_CORE_BG_FRAC,
    DIGIT_MAX_AREA,
    DIGIT_MAX_ASPECT,
    DIGIT_MAX_H,
    DIGIT_MAX_HEIGHT_MEDIAN_RATIO,
    DIGIT_MAX_W,
    DIGIT_MAX_WIDTH_MEDIAN_RATIO,
    DIGIT_MIN_AREA,
    DIGIT_MIN_ASPECT,
    DIGIT_MIN_EXTENT,
    DIGIT_MIN_H,
    DIGIT_MIN_STRONG_FRAC,
    DIGIT_MIN_W,
    GLYPH_HOLE_MAX_FRAC,
    LABEL_HINT_BOX_PAD,
    LABEL_HINT_DETACH_DILATE,
    LABEL_HINT_MAX_COMPONENT_AREA,
    LABEL_HINT_MERGE_MIN_AREA,
    LABEL_HINT_MIN_COMPONENT_AREA,
    LABEL_HINT_TOPOLOGY_PAD,
    MIN_REGION_AREA,
    MIN_REGION_DIM,
    POLYGON_APPROX_EPS,
    POLYGON_APPROX_MAX_EPS,
    POLYGON_APPROX_MIN_EPS,
    SAUVOLA_K,
    SAUVOLA_STRONG_K,
    SAUVOLA_WINDOW,
)


@dataclass
class Region:
    raster_id: int
    component_label: int
    polygon: np.ndarray
    centroid: np.ndarray
    label_point: np.ndarray
    area: float
    bbox: list[int]


@dataclass
class _DarkSplit:
    line_mask: np.ndarray
    digit_mask: np.ndarray
    digits: list[dict]
    labels: np.ndarray
    digit_labels: np.ndarray


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _free_neighbor_counts(
    dark_labels: np.ndarray,
    free_labels: np.ndarray,
    dark_stats: np.ndarray,
    free_stats: np.ndarray,
    n_dark: int,
    n_free: int,
    min_region_area: int,
) -> np.ndarray:
    """Count distinct significant free regions touching each dark component.

    Dark components are 8-connected and free components 4-connected. A free
    component fully enclosed by a candidate's bounding box and small relative
    to it is treated as a glyph counter (a hole in 0/6/8/9) rather than a
    separate paint region. Larger enclosed components are real cells bounded
    by a closed outline, so they keep the outline from being called a digit.
    """
    h, w = dark_labels.shape
    pieces: list[np.ndarray] = []

    def _collect(a: np.ndarray, b: np.ndarray) -> None:
        mask = (a > 0) & (b > 0)
        if mask.any():
            packed = a[mask].astype(np.int64) * np.int64(n_free) + b[mask].astype(np.int64)
            pieces.append(packed)

    # Horizontal and vertical dark/free boundaries (both orientations).
    _collect(dark_labels[:, :-1], free_labels[:, 1:])
    _collect(dark_labels[:, 1:], free_labels[:, :-1])
    _collect(dark_labels[:-1, :], free_labels[1:, :])
    _collect(dark_labels[1:, :], free_labels[:-1, :])

    counts = np.zeros(n_dark, dtype=np.int64)
    if not pieces:
        return counts

    unique = np.unique(np.concatenate(pieces))
    dark_id = unique // n_free
    free_id = unique % n_free

    dx = dark_stats[:, cv2.CC_STAT_LEFT][dark_id]
    dy = dark_stats[:, cv2.CC_STAT_TOP][dark_id]
    dw = dark_stats[:, cv2.CC_STAT_WIDTH][dark_id]
    dh = dark_stats[:, cv2.CC_STAT_HEIGHT][dark_id]

    fx = free_stats[:, cv2.CC_STAT_LEFT][free_id]
    fy = free_stats[:, cv2.CC_STAT_TOP][free_id]
    fw = free_stats[:, cv2.CC_STAT_WIDTH][free_id]
    fh = free_stats[:, cv2.CC_STAT_HEIGHT][free_id]
    fa = free_stats[:, cv2.CC_STAT_AREA][free_id]

    significant = fa >= min_region_area
    inside_bbox = (
        (fx >= dx - 1)
        & (fy >= dy - 1)
        & (fx + fw <= dx + dw + 1)
        & (fy + fh <= dy + dh + 1)
    )
    is_glyph_hole = inside_bbox & (fa <= GLYPH_HOLE_MAX_FRAC * dw * dh)
    valid = significant & ~is_glyph_hole

    if valid.any():
        counts = np.bincount(dark_id[valid], minlength=n_dark).astype(np.int64)
    return counts


def _classify_dark(dark: np.ndarray, strong: np.ndarray, min_region_area: int) -> _DarkSplit:
    dark_u8 = (dark > 0).astype(np.uint8)
    strong_u8 = (strong > 0).astype(np.uint8)
    h, w = dark_u8.shape

    n_dark, dark_labels, dark_stats, dark_centroids = cv2.connectedComponentsWithStats(
        dark_u8, connectivity=8
    )
    free_u8 = (dark_u8 == 0).astype(np.uint8)
    n_free, free_labels, free_stats, _ = cv2.connectedComponentsWithStats(
        free_u8, connectivity=4
    )

    area = dark_stats[:, cv2.CC_STAT_AREA].astype(np.int64)
    bx = dark_stats[:, cv2.CC_STAT_LEFT]
    by = dark_stats[:, cv2.CC_STAT_TOP]
    bw = dark_stats[:, cv2.CC_STAT_WIDTH]
    bh = dark_stats[:, cv2.CC_STAT_HEIGHT]
    bbox_area = np.maximum(bw.astype(np.int64) * bh.astype(np.int64), 1)
    extent = area.astype(np.float64) / bbox_area
    aspect = bw.astype(np.float64) / np.maximum(bh.astype(np.float64), 1.0)
    on_border = (bx <= 0) | (by <= 0) | (bx + bw >= w) | (by + bh >= h)

    shape_ok = (
        (area >= DIGIT_MIN_AREA)
        & (area <= DIGIT_MAX_AREA)
        & (bh >= DIGIT_MIN_H)
        & (bh <= DIGIT_MAX_H)
        & (bw >= DIGIT_MIN_W)
        & (bw <= DIGIT_MAX_W)
        & (extent >= DIGIT_MIN_EXTENT)
        & (aspect >= DIGIT_MIN_ASPECT)
        & (aspect <= DIGIT_MAX_ASPECT)
        & ~on_border
    )
    shape_ok[0] = False
    tiny = (area < DIGIT_MIN_AREA) & ~on_border
    tiny[0] = False

    neighbor_count = _free_neighbor_counts(
        dark_labels,
        free_labels,
        dark_stats,
        free_stats,
        n_dark,
        n_free,
        min_region_area,
    )
    strong_mask = (dark_u8 > 0) & (strong_u8 > 0)
    strong_count = np.bincount(
        dark_labels[strong_mask], minlength=n_dark
    ).astype(np.int64)

    labels_line = np.ones(n_dark, dtype=bool)
    labels_line[0] = False
    labels_digit = np.zeros(n_dark, dtype=bool)

    for i in np.flatnonzero(shape_ok | tiny):
        if neighbor_count[i] != 1:
            continue
        if shape_ok[i]:
            min_strong = max(1.0, DIGIT_MIN_STRONG_FRAC * float(area[i]))
            if strong_count[i] >= min_strong:
                labels_digit[i] = True
                labels_line[i] = False
        elif tiny[i]:
            # Isolated dust/speck inside a region: drop it instead of
            # promoting it to an outline pixel or a digit.
            labels_line[i] = False

    # Printed digit labels on a template share a roughly uniform type size,
    # while closed outline loops (small islands / nested contours) can pass the
    # shape and topology tests at arbitrary sizes. Keep candidates in a
    # generous band around the median glyph size; rejected loops become lines.
    cand = np.flatnonzero(labels_digit)
    if len(cand) >= 5:
        heights = bh[cand].astype(np.float64)
        widths = bw[cand].astype(np.float64)
        keep = np.ones(len(cand), dtype=bool)
        for _ in range(2):
            height_med = float(np.median(heights[keep]))
            width_med = float(np.median(widths[keep]))
            max_h = max(float(DIGIT_MIN_H), DIGIT_MAX_HEIGHT_MEDIAN_RATIO * height_med)
            max_w = max(float(DIGIT_MIN_W), DIGIT_MAX_WIDTH_MEDIAN_RATIO * width_med)
            new_keep = (heights <= max_h) & (widths <= max_w)
            if new_keep.sum() == 0 or np.array_equal(new_keep, keep):
                break
            keep = new_keep
        for idx in cand[~keep]:
            labels_digit[idx] = False
            labels_line[idx] = True

    # Drop tiny dark artifacts fully enclosed by another digit's bounding box
    # (ringing/noise inside the counter of 0/6/8/9). They are neither outline
    # nor a separate label, so leaving them out of both masks lets the free
    # region absorb them instead of creating a spurious counter region.
    accepted = np.flatnonzero(labels_digit)
    if len(accepted) >= 2:
        is_candidate = np.zeros(n_dark, dtype=bool)
        is_candidate[accepted] = True
        for a in accepted:
            inside = (
                is_candidate
                & (bx >= bx[a])
                & (by >= by[a])
                & (bx + bw <= bx[a] + bw[a])
                & (by + bh <= by[a] + bh[a])
            )
            inside[a] = False
            inside[:2] = False
            for b in np.flatnonzero(inside):
                labels_digit[b] = False

    line_mask = (labels_line[dark_labels].astype(np.uint8)) * 255
    digit_mask = (labels_digit[dark_labels].astype(np.uint8)) * 255

    digits: list[dict] = []
    for i in np.flatnonzero(labels_digit):
        digits.append(
            {
                "bbox": [int(bx[i]), int(by[i]), int(bx[i] + bw[i]), int(by[i] + bh[i])],
                "centroid": dark_centroids[i].astype(np.float32),
                "area": int(area[i]),
                "_label": int(i),
            }
        )

    return _DarkSplit(line_mask, digit_mask, digits, dark_labels, labels_digit)


def _public_digits(digits: list[dict]) -> list[dict]:
    return [{k: v for k, v in d.items() if not k.startswith("_")} for d in digits]


def split_dark_components(
    dark: np.ndarray,
    strong: np.ndarray | None = None,
    *,
    min_region_area: int = MIN_REGION_AREA,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Classify dark components into outline pixels and digit candidates.

    A digit is a compact, isolated component with real ink contrast that sits
    inside exactly one significant free region. Its counters (the enclosed
    holes in 0/6/8/9) are ignored when counting neighbours. Components that are
    part of a larger outline, touch a border, or bound a real enclosed cell are
    kept as outlines. Tiny isolated specks are discarded as noise.
    """
    split = _classify_dark(dark, dark if strong is None else strong, min_region_area)
    return split.line_mask, split.digit_mask, _public_digits(split.digits)


def _separate_border_digits(
    dark: np.ndarray,
    strong: np.ndarray,
    primary: _DarkSplit,
    min_region_area: int,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Split labels that touch the outer frame in the permissive weak mask.

    With a low Sauvola threshold the anti-aliased halo around digits on the
    canvas edge can bridge into the outer frame line, making the whole merged
    component look like an outline. Re-running classification with the border
    band cleared detaches those glyphs; only pieces that actually overlap the
    existing outline are promoted from lines to digits.
    """
    h, w = dark.shape
    margin = max(BORDER_CLEAR_MIN, int(round(BORDER_CLEAR_RATIO * min(h, w))))
    cleared = dark.copy()
    cleared[:margin, :] = 0
    cleared[-margin:, :] = 0
    cleared[:, :margin] = 0
    cleared[:, -margin:] = 0
    secondary = _classify_dark(cleared, strong, min_region_area)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * BORDER_CLEAR_DILATE + 1, 2 * BORDER_CLEAR_DILATE + 1)
    )
    line_mask = primary.line_mask.copy()
    digit_mask = primary.digit_mask.copy()
    digits = list(primary.digits)
    removed = np.zeros_like(line_mask)
    added = False

    for digit in secondary.digits:
        component = (secondary.labels == digit["_label"]).astype(np.uint8)
        if not np.any((component > 0) & (line_mask > 0)):
            continue
        grown = cv2.dilate(component, kernel) > 0
        removed[grown & (line_mask > 0)] = 255
        digit_mask[component > 0] = 255
        digits.append(digit)
        added = True

    if added:
        line_mask = cv2.bitwise_and(line_mask, cv2.bitwise_not(removed))
    return line_mask, digit_mask, digits


def _erase_merges_regions(
    line_bool: np.ndarray,
    free_labels: np.ndarray,
    significant_old: set[int],
    local_erase: np.ndarray,
    xa: int,
    ya: int,
    xb: int,
    yb: int,
    h: int,
    w: int,
) -> bool:
    """Predict whether removing a label would merge two significant regions.

    The check runs on a padded local window: the baseline outline is modified
    by the candidate erase mask, closed, and its free components are compared
    with the significant free components in the unmodified outline. Any new
    free component that contains pixels from two distinct old regions would
    merge them globally, so the candidate box is rejected.
    """
    pad = LABEL_HINT_TOPOLOGY_PAD
    tx0, ty0 = max(0, xa - pad), max(0, ya - pad)
    tx1, ty1 = min(w, xb + pad), min(h, yb + pad)
    topo_erase = np.zeros((ty1 - ty0, tx1 - tx0), dtype=bool)
    topo_erase[ya - ty0 : yb - ty0, xa - tx0 : xb - tx0] = local_erase
    new_line = (line_bool[ty0:ty1, tx0:tx1] & ~topo_erase).astype(np.uint8)
    new_line = cv2.morphologyEx(
        new_line, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1
    )
    new_free = (new_line == 0).astype(np.uint8)
    _, new_labels, _, _ = cv2.connectedComponentsWithStats(new_free, connectivity=4)
    old_slice = free_labels[ty0:ty1, tx0:tx1]
    if not significant_old:
        return False
    owners: dict[int, int] = {}
    for old_id in np.unique(old_slice):
        old_int = int(old_id)
        if old_id == 0 or old_int not in significant_old:
            continue
        mask = (old_slice == old_id) & (new_free > 0)
        if not mask.any():
            continue
        for new_id in np.unique(new_labels[mask]):
            new_int = int(new_id)
            if new_int == 0:
                continue
            owner = owners.get(new_int)
            if owner is not None and owner != old_int:
                return True
            owners[new_int] = old_int
    return False


def _label_box_erase_mask(
    core_labels: np.ndarray,
    core_stats: np.ndarray,
    kernel: np.ndarray,
    xa: int,
    ya: int,
    xb: int,
    yb: int,
) -> np.ndarray | None:
    """Collect dilated dark glyph cores belonging to one OCR label box."""
    sub_labels = core_labels[ya:yb, xa:xb]
    local_erase = np.zeros((yb - ya, xb - xa), dtype=bool)
    found = False
    for component in np.unique(sub_labels):
        if component == 0:
            continue
        area = int(core_stats[component, cv2.CC_STAT_AREA])
        if not LABEL_HINT_MIN_COMPONENT_AREA <= area <= LABEL_HINT_MAX_COMPONENT_AREA:
            continue
        piece = (sub_labels == component).astype(np.uint8)
        # Only detach components that belong almost entirely to this label
        # box; fragments of an unrelated outline crossing the box are kept.
        if float(piece.sum()) < 0.8 * area:
            continue
        grown = cv2.dilate(piece, kernel) > 0
        local_erase |= grown
        found = True
    return local_erase if found else None


def _clean_label_hints(
    gray: np.ndarray,
    base: dict,
    label_boxes: list[list[float]] | tuple[tuple[float, float, float, float], ...],
    min_region_area: int,
    min_region_dim: int,
) -> np.ndarray | None:
    """Erase isolated label glyphs that touch/thicken outline masks.

    OCR boxes identify printed numbers. For boxes with no extracted digit
    component, we erase their dark glyph cores (plus a small halo) from the
    grayscale image and let segmentation re-threshold locally. This removes the
    Sauvola halo that merges a label with its cell outline. Each candidate is
    validated against the baseline free-space topology first; if erasing it
    would merge two significant regions (the label straddles a real boundary),
    that box is skipped.
    """
    if not label_boxes:
        return None
    background = float(np.median(gray))
    if background <= 0:
        return None
    h, w = gray.shape
    core = (gray < background * DARK_CORE_BG_FRAC).astype(np.uint8)
    if not core.any():
        return None
    _, core_labels, core_stats, _ = cv2.connectedComponentsWithStats(
        core, connectivity=8
    )
    line_bool = base["line_mask"] > 0
    digit_bool = base["digit_mask"] > 0
    free_u8 = (~line_bool).astype(np.uint8)
    _, free_labels, free_stats, _ = cv2.connectedComponentsWithStats(
        free_u8, connectivity=4
    )
    significant_old: set[int] = set()
    for label in range(1, len(free_stats)):
        _x, _y, bw, bh, area = free_stats[label]
        if (
            area >= min_region_area
            and bw >= min_region_dim
            and bh >= min_region_dim
            and area >= LABEL_HINT_MERGE_MIN_AREA
        ):
            significant_old.add(label)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * LABEL_HINT_DETACH_DILATE + 1, 2 * LABEL_HINT_DETACH_DILATE + 1),
    )
    bright_global = gray[gray > background * 0.9]
    fallback_fill = float(np.median(bright_global)) if bright_global.size else background
    cleaned = gray.copy()
    changed = False
    for raw_box in label_boxes:
        if len(raw_box) < 4:
            continue
        vals = [float(v) for v in raw_box[:4]]
        if not all(math.isfinite(v) for v in vals):
            continue
        x0, y0, x1, y1 = vals
        xa = max(0, int(np.floor(x0 - LABEL_HINT_BOX_PAD)))
        ya = max(0, int(np.floor(y0 - LABEL_HINT_BOX_PAD)))
        xb = min(w, int(np.ceil(x1 + LABEL_HINT_BOX_PAD)))
        yb = min(h, int(np.ceil(y1 + LABEL_HINT_BOX_PAD)))
        if xb <= xa or yb <= ya:
            continue
        # Labels that already yielded a digit component need no cleanup.
        if digit_bool[ya:yb, xa:xb].any():
            continue
        local_erase = _label_box_erase_mask(
            core_labels, core_stats, kernel, xa, ya, xb, yb
        )
        if local_erase is None:
            continue
        if _erase_merges_regions(
            line_bool,
            free_labels,
            significant_old,
            local_erase,
            xa,
            ya,
            xb,
            yb,
            h,
            w,
        ):
            continue
        patch = gray[ya:yb, xa:xb]
        bright_local = patch[patch > background * 0.9]
        fill = (
            float(np.median(bright_local)) if bright_local.size else fallback_fill
        )
        target = cleaned[ya:yb, xa:xb]
        target[local_erase] = int(round(fill))
        changed = True
    return cleaned if changed else None


def segment(
    rectified: np.ndarray,
    min_region_area: int = MIN_REGION_AREA,
    *,
    min_region_dim: int = MIN_REGION_DIM,
    label_boxes: list[list[float]] | tuple[tuple[float, float, float, float], ...] | None = None,
) -> dict:
    gray = _gray(rectified)
    base = _segment_once(gray, min_region_area, min_region_dim)
    if label_boxes:
        cleaned = _clean_label_hints(
            gray, base, label_boxes, min_region_area, min_region_dim
        )
        if cleaned is not None:
            return _segment_once(cleaned, min_region_area, min_region_dim)
    return base


def thin_outline_mask(line_mask: np.ndarray) -> np.ndarray:
    """Return a slimmer outline mask (roughly 1-2 px) for display.

    The raw Sauvola line mask includes the anti-aliased halo around printed
    strokes, which makes rendered outlines look chunky. Skeletonize to the
    stroke centreline, add back one pixel of width while staying inside the
    original mask, and keep single-pixel strokes intact.
    """
    mask = line_mask > 0
    if not mask.any():
        return np.zeros_like(line_mask, dtype=np.uint8)
    skeleton = skeletonize(mask).astype(np.uint8)
    widened = cv2.dilate(skeleton, np.ones((2, 2), np.uint8)) > 0
    thinned = widened & mask
    return thinned.astype(np.uint8) * 255


def _segment_once(
    gray: np.ndarray,
    min_region_area: int,
    min_region_dim: int,
) -> dict:
    dark_threshold = threshold_sauvola(gray, window_size=SAUVOLA_WINDOW, k=SAUVOLA_K)
    dark = (gray < dark_threshold).astype(np.uint8)
    strong_k = max(SAUVOLA_STRONG_K, SAUVOLA_K * 2.5)
    strong_threshold = threshold_sauvola(gray, window_size=SAUVOLA_WINDOW, k=strong_k)
    strong = (gray < strong_threshold).astype(np.uint8)

    split = _classify_dark(dark, strong, min_region_area)
    line_mask, digit_mask, digits = _separate_border_digits(
        dark, strong, split, min_region_area
    )
    # Bridge one-pixel breaks in outlines after digits are removed. Doing this
    # on the line-only mask closes outlines without merging digits into lines.
    # A plain morphological close also fills bright paper channels where two
    # nearby outlines nearly touch, pinching narrow paint regions apart. Only
    # accept bridge pixels close to real line endpoints: broken outline ends
    # qualify, while a pinch between two continuous parallel strokes does not.
    mask = line_mask > 0
    skeleton = skeletonize(mask).astype(np.uint8)
    neighbors = cv2.filter2D(skeleton, -1, np.ones((3, 3), np.uint8)) - skeleton
    endpoints = (skeleton > 0) & (neighbors == 1)
    closed_mask = cv2.morphologyEx(
        line_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1
    )
    bridge = (closed_mask > 0) & ~mask
    if bridge.any() and endpoints.any():
        near_endpoints = (
            cv2.dilate(
                endpoints.astype(np.uint8),
                np.ones((5, 5), np.uint8),
                iterations=1,
            )
            > 0
        )
        bridge &= near_endpoints
        if bridge.any():
            line_mask = line_mask.copy()
            line_mask[bridge] = 255

    free = (line_mask == 0).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(free, connectivity=4)

    candidates: list[dict] = []
    for label in range(1, n):
        x, y, bw, bh, area = stats[label]
        if area < min_region_area or bw < min_region_dim or bh < min_region_dim:
            continue
        sub = (labels[y : y + bh, x : x + bw] == label).astype(np.uint8)
        dist = distance_transform_edt(sub)
        iy, ix = np.unravel_index(int(np.argmax(dist)), dist.shape)
        candidates.append(
            {
                "label": label,
                "centroid": centroids[label].astype(np.float32),
                "label_point": np.array([x + ix, y + iy], dtype=np.float32),
            }
        )

    height, width = gray.shape
    remap = np.zeros(n, dtype=np.int64)
    for raster_id, candidate in enumerate(candidates, start=1):
        remap[candidate["label"]] = raster_id
    rid_map = remap[labels]

    # Render outlines thinner than the raw threshold mask, then let the
    # neighbouring regions reclaim the trimmed halo pixels. Region topology and
    # recognition barriers still use the full line mask.
    outline_mask = thin_outline_mask(line_mask)
    if candidates:
        to_fill = (line_mask > 0) & (outline_mask == 0)
        if to_fill.any():
            _, nearest_idx = distance_transform_edt(rid_map == 0, return_indices=True)
            nearest = rid_map[nearest_idx[0], nearest_idx[1]]
            rid_map[to_fill] = nearest[to_fill]

    regions: list[Region] = []
    keep: list[tuple[int, Region]] = []
    if candidates:
        slices = find_objects(rid_map, max_label=len(candidates))
        for raster_id, candidate in enumerate(candidates, start=1):
            sl = slices[raster_id - 1]
            if sl is None:
                continue
            ys, xs = sl
            y0, y1 = ys.start, ys.stop
            x0, x1 = xs.start, xs.stop
            sub = (rid_map[y0:y1, x0:x1] == raster_id).astype(np.uint8)
            contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            peri = cv2.arcLength(contour, True)
            eps = min(
                POLYGON_APPROX_MAX_EPS,
                max(POLYGON_APPROX_MIN_EPS, POLYGON_APPROX_EPS * peri),
            )
            approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2).astype(np.float32)
            if len(approx) < 3:
                continue
            approx[:, 0] += x0
            approx[:, 1] += y0
            region = Region(
                raster_id=raster_id,
                component_label=candidate["label"],
                polygon=approx,
                centroid=candidate["centroid"],
                label_point=candidate["label_point"],
                area=float(np.count_nonzero(sub)),
                bbox=[int(x0), int(y0), int(x1), int(y1)],
            )
            keep.append((candidate["label"], region))
            regions.append(region)

    label_raster = np.empty((height, width, 3), dtype=np.uint8)
    label_raster[:, :, 0] = (rid_map & 0xFF).astype(np.uint8)
    label_raster[:, :, 1] = ((rid_map >> 8) & 0xFF).astype(np.uint8)
    label_raster[:, :, 2] = ((rid_map >> 16) & 0xFF).astype(np.uint8)

    return {
        "regions": regions,
        "label_raster": label_raster,
        "line_mask": line_mask,
        "outline_mask": outline_mask,
        "digit_mask": digit_mask,
        "digits": _public_digits(digits),
        "dark": dark,
    }
