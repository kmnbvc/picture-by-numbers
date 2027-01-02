"""Line/digit separation, region extraction and raster label map generation."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
from skimage.filters import threshold_sauvola
from skimage.morphology import skeletonize

from .config import (
    BORDER_CLEAR_DILATE,
    BORDER_CLEAR_MIN,
    BORDER_CLEAR_RATIO,
    COMPLETION_BRANCH_PAD,
    COMPLETION_BRANCH_REJECT,
    COMPLETION_ENDPOINT_DIST,
    COMPLETION_KNOCKOUT_PAD,
    COMPLETION_MAX_ENDPOINTS,
    COMPLETION_MAX_PAIR_COST,
    COMPLETION_MIN_COS,
    COMPLETION_MIN_DOT,
    COMPLETION_TANGENT_STEPS,
    COMPLETION_WINDOW_PAD,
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
    ERASE_BOX_PAD,
    ERASE_HALO_STEPS,
    GLYPH_HOLE_MAX_FRAC,
    LABEL_HINT_BOX_PAD,
    LABEL_HINT_DETACH_DILATE,
    LABEL_HINT_MAX_COMPONENT_AREA,
    LABEL_HINT_MERGE_MIN_AREA,
    LABEL_HINT_MIN_COMPONENT_AREA,
    LABEL_HINT_TOPOLOGY_PAD,
    MAX_NUMBERS,
    MIN_REGION_AREA,
    MIN_REGION_DIM,
    POLYGON_APPROX_EPS,
    POLYGON_APPROX_MAX_EPS,
    POLYGON_APPROX_MIN_EPS,
    SAUVOLA_K,
    SAUVOLA_STRONG_K,
    SAUVOLA_WINDOW,
)

from .imaging import (
    dark_core_mask,
    detect_two_tone,
    weak_ink_mask,
)
from .rectify import _estimate_background

if TYPE_CHECKING:
    from .recognize import ParsedNumbers, Token

logger = logging.getLogger(__name__)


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


_NEIGHBOR_OFFSETS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def _token_glyph_mask(
    token: "Token",
    bbox: tuple[int, int, int, int],
    xa: int,
    ya: int,
    xb: int,
    yb: int,
) -> np.ndarray:
    """Restrict dark-core seeds to the token's own glyph area.

    On single-tone canvases the dark-core mask also contains the border
    network, so seeding from the whole padded bbox pulls in adjacent walls or a
    neighbouring label's glyphs. Use the token bbox and its per-glyph boxes
    (never the padded erase ROI); this still covers straddled border pixels and
    sub-glyph stroke fragments split off by thresholding, as well as glyph
    boxes that extend beyond a detached OCR box.
    """
    mask = np.zeros((yb - ya, xb - xa), dtype=bool)
    bx0, by0, bx1, by1 = bbox
    ix0, iy0 = max(xa, bx0), max(ya, by0)
    ix1, iy1 = min(xb, bx1), min(yb, by1)
    if ix1 > ix0 and iy1 > iy0:
        mask[iy0 - ya : iy1 - ya, ix0 - xa : ix1 - xa] = True
    for raw in getattr(token, "glyph_boxes", None) or []:
        try:
            gx0, gy0, gx1, gy1 = [int(round(float(v))) for v in raw[:4]]
        except (TypeError, ValueError, IndexError):
            continue
        gx0, gy0 = max(xa, gx0), max(ya, gy0)
        gx1, gy1 = min(xb, gx1), min(yb, gy1)
        if gx1 > gx0 and gy1 > gy0:
            mask[gy0 - ya : gy1 - ya, gx0 - xa : gx1 - xa] = True
    return mask


def _has_external_outline_branches(
    dark_core: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> bool:
    """Return True when a stroke has >= 3 outline arms leaving its zone.

    A structural paint cell (rather than a printed numeral) is part of the
    line network: erasing its compact outline leaves several mesh edges
    attached around the perimeter. An isolated glyph has none, and a glyph
    sitting across one line has at most two (the two sides of that line).
    """
    height, width = dark_core.shape
    x0, y0, x1, y1 = bbox
    pad = COMPLETION_BRANCH_PAD
    wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
    wx1, wy1 = min(width, x1 + pad), min(height, y1 + pad)
    if wx1 - wx0 < 3 or wy1 - wy0 < 3:
        return False
    zone = np.zeros((wy1 - wy0, wx1 - wx0), dtype=bool)
    xa, ya = x0 - wx0, y0 - wy0
    # The token's padded box is the whole erased zone for the topology test,
    # including any dark border segment passing through the box.
    zone[ya : ya + (y1 - y0), xa : xa + (x1 - x0)] = dark_core[y0:y1, x0:x1]
    if not zone.any():
        return False
    others = dark_core[wy0:wy1, wx0:wx1] & ~zone
    if not others.any():
        return False
    skeleton = skeletonize(others)
    if not skeleton.any():
        return False
    ring = (cv2.dilate(zone.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & skeleton
    if not ring.any():
        return False
    n_labels, _ = cv2.connectedComponents(ring.astype(np.uint8), connectivity=8)
    return (n_labels - 1) >= COMPLETION_BRANCH_REJECT


def _expand_monotonic_halo(
    gray_roi: np.ndarray, weak_roi: np.ndarray, seed: np.ndarray
) -> np.ndarray:
    """Grow a glyph mask outward by 1-2 px along its anti-aliased halo.

    Expansion only enters weak-ink neighbours whose intensity is at least that
    of the erased pixel they touch, so it follows the monotonically brightening
    anti-alias slope. Candidates that touch a darker external weak-ink pixel
    are rejected: they lie on the slope of an adjacent line feature (for
    example a grazing faint border wall) rather than on the glyph's own halo.
    """
    hh, ww = seed.shape
    cur = seed.astype(bool).copy()
    if not cur.any():
        return cur
    gray_i = gray_roi.astype(np.int32)
    for _ in range(ERASE_HALO_STEPS):
        cand = np.zeros_like(cur)
        for dy, dx in _NEIGHBOR_OFFSETS:
            ys0 = max(0, -dy)
            ys1 = min(hh, hh - dy)
            xs0 = max(0, -dx)
            xs1 = min(ww, ww - dx)
            if ys1 <= ys0 or xs1 <= xs0:
                continue
            p_mask = cur[ys0:ys1, xs0:xs1]
            q_slice = (slice(ys0 + dy, ys1 + dy), slice(xs0 + dx, xs1 + dx))
            q_mask = cur[q_slice]
            q_gray = gray_i[q_slice]
            p_gray = gray_i[ys0:ys1, xs0:xs1]
            q_weak = weak_roi[q_slice]
            step = p_mask & ~q_mask & q_weak & (q_gray >= p_gray)
            cand[q_slice] |= step
        if not cand.any():
            break
        # Minimum intensity among weak-ink neighbours outside the current
        # erase mask and outside this iteration's frontier. A darker external
        # neighbour exposes another ink feature rather than the remaining
        # ascending anti-aliased halo.
        external = weak_roi & ~cur & ~cand
        min_external = np.full((hh, ww), 1000, dtype=np.int32)
        for dy, dx in _NEIGHBOR_OFFSETS:
            ys0 = max(0, -dy)
            ys1 = min(hh, hh - dy)
            xs0 = max(0, -dx)
            xs1 = min(ww, ww - dx)
            if ys1 <= ys0 or xs1 <= xs0:
                continue
            src_slice = (slice(ys0, ys1), slice(xs0, xs1))
            dst_slice = (slice(ys0 + dy, ys1 + dy), slice(xs0 + dx, xs1 + dx))
            ext_n = external[src_slice]
            g_n = gray_i[src_slice]
            np.minimum(
                min_external[dst_slice],
                np.where(ext_n, g_n, 1000),
                out=min_external[dst_slice],
            )
        cand &= min_external >= gray_i
        if not cand.any():
            break
        cur |= cand
    return cur


def _stroke_erase_mask(
    gray: np.ndarray,
    weak: np.ndarray,
    dark_core: np.ndarray,
    token: "Token",
) -> tuple[int, int, int, int, np.ndarray] | None:
    """Build the pixel-accurate erase mask for one token in its padded bbox."""
    height, width = gray.shape
    try:
        bx0, by0, bx1, by1 = [int(round(float(v))) for v in token.bbox[:4]]
    except (TypeError, ValueError, IndexError):
        return None
    bx0 = max(0, min(width, bx0))
    by0 = max(0, min(height, by0))
    bx1 = max(bx0, min(width, bx1))
    by1 = max(by0, min(height, by1))
    if bx1 <= bx0 or by1 <= by0:
        return None
    pad = ERASE_BOX_PAD
    xa, ya = max(0, bx0 - pad), max(0, by0 - pad)
    xb, yb = min(width, bx1 + pad), min(height, by1 + pad)
    if xb <= xa or yb <= ya:
        return None

    seed = dark_core[ya:yb, xa:xb].astype(bool).copy()
    seed &= _token_glyph_mask(token, (bx0, by0, bx1, by1), xa, ya, xb, yb)
    if not seed.any():
        return None

    neighbor_count = int(getattr(token, "neighbor_count", 0))
    touches_outline = bool(getattr(token, "touches_outline", False))
    suggestion = getattr(token, "suggestion", None)
    isolated = neighbor_count == 1 and not touches_outline
    if not isolated:
        if suggestion is None:
            return None
        try:
            value = int(suggestion)
        except (TypeError, ValueError):
            return None
        if not 1 <= value <= MAX_NUMBERS:
            return None
        if _has_external_outline_branches(dark_core, (bx0, by0, bx1, by1)):
            return None

    erase = _expand_monotonic_halo(
        gray[ya:yb, xa:xb], weak[ya:yb, xa:xb], seed
    )
    if not erase.any():
        return None
    return xa, ya, xb, yb, erase


def _skeleton_endpoints(skeleton: np.ndarray) -> np.ndarray:
    if not skeleton.any():
        return np.zeros_like(skeleton, dtype=bool)
    counts = cv2.filter2D(
        skeleton.astype(np.uint8), cv2.CV_16S, np.ones((3, 3), np.uint8)
    )
    return skeleton & (counts == 2)


def _endpoint_tangent(
    skeleton: np.ndarray,
    ey: int,
    ex: int,
) -> np.ndarray | None:
    """Trace a short skeleton path into the stub and return its inward unit tangent.

    The returned vector points from the stub interior toward the endpoint/gap,
    i.e. the direction a bridge should continue. Only a degree-1 endpoint has
    a unique stub neighbour to start tracing from; anything else returns None.
    """
    hh, ww = skeleton.shape

    def _neighbors(y: int, x: int, exclude: tuple[int, int] | None = None) -> list[tuple[int, int]]:
        found: list[tuple[int, int]] = []
        for dy, dx in _NEIGHBOR_OFFSETS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < hh and 0 <= nx < ww and skeleton[ny, nx]:
                if exclude is not None and (ny, nx) == exclude:
                    continue
                found.append((ny, nx))
        return found

    first = _neighbors(ey, ex)
    if len(first) != 1:
        # Not a degree-1 skeleton endpoint (or an isolated pixel with no stub):
        # there is no stub tangent to estimate.
        return None
    path: list[tuple[int, int]] = [(ey, ex), first[0]]
    prev = (ey, ex)
    cur = first[0]
    for _ in range(COMPLETION_TANGENT_STEPS - 1):
        cy, cx = cur
        nbrs = _neighbors(cy, cx, exclude=prev)
        if not nbrs:
            break
        if len(nbrs) == 1:
            nxt = nbrs[0]
        else:
            direction = (cx - prev[1], cy - prev[0])
            norm = math.hypot(direction[0], direction[1])
            if norm < 1e-6:
                nxt = nbrs[0]
            else:
                ux, uy = direction[0] / norm, direction[1] / norm
                nxt = max(
                    nbrs,
                    key=lambda p: (p[1] - cx) * ux + (p[0] - cy) * uy,
                )
        path.append(nxt)
        prev, cur = cur, nxt
    vx = float(path[0][1] - path[-1][1])
    vy = float(path[0][0] - path[-1][0])
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return None
    return np.array([vx / norm, vy / norm], dtype=np.float64)


def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _segments_cross(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> bool:
    eps = 1e-6

    def _on_segment(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            abs(_orient(p, q, r)) <= eps
            and min(p[0], q[0]) - eps <= r[0] <= max(p[0], q[0]) + eps
            and min(p[1], q[1]) - eps <= r[1] <= max(p[1], q[1]) + eps
        )

    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    if (
        ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps))
        and ((o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps))
    ):
        return True
    return (
        _on_segment(a, b, c)
        or _on_segment(a, b, d)
        or _on_segment(c, d, a)
        or _on_segment(c, d, b)
    )


def _endpoints_face(
    pos_i: np.ndarray,
    tangent_i: np.ndarray,
    pos_j: np.ndarray,
    tangent_j: np.ndarray,
) -> bool:
    """True when two dangling endpoints point at each other like a severed line."""
    delta = pos_j - pos_i
    dist = float(np.linalg.norm(delta))
    if dist < 1e-6:
        return False
    direction = delta / dist
    cos_i = float(np.dot(tangent_i, direction))
    cos_j = float(np.dot(tangent_j, -direction))
    dot_opp = float(np.dot(tangent_i, -tangent_j))
    return (
        cos_i >= COMPLETION_MIN_COS
        and cos_j >= COMPLETION_MIN_COS
        and dot_opp >= COMPLETION_MIN_DOT
    )


def _match_endpoints(
    endpoints: list[dict],
    scale: float,
    *,
    max_cost: float = COMPLETION_MAX_PAIR_COST,
) -> list[tuple[int, int]]:
    """Find the minimum-cost non-crossing matching of dangling border endpoints."""
    n = len(endpoints)
    if n < 2:
        return []
    if n > COMPLETION_MAX_ENDPOINTS:
        # The non-crossing matching search is exponential in the number of
        # endpoints. Initial zone pairing already caps candidates at
        # COMPLETION_MAX_ENDPOINTS; diagnostic-only suspect zones can expose
        # many more dangling endpoints in dense line work, so leave those
        # unpaired instead of stalling the scan.
        return []
    min_cos = COMPLETION_MIN_COS
    min_dot = COMPLETION_MIN_DOT
    points = [ep["pos"] for ep in endpoints]
    tangents = [ep["tangent"] for ep in endpoints]
    valid: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            delta = points[j] - points[i]
            dist = float(np.linalg.norm(delta))
            if dist < 1e-6:
                continue
            direction = delta / dist
            cos_i = float(np.dot(tangents[i], direction))
            cos_j = float(np.dot(tangents[j], -direction))
            dot_opp = float(np.dot(tangents[i], -tangents[j]))
            if cos_i < min_cos or cos_j < min_cos or dot_opp < min_dot:
                continue
            norm_gap = dist / max(scale, 1.0)
            cost = (
                norm_gap
                + 0.5 * (1.0 - cos_i)
                + 0.5 * (1.0 - cos_j)
                + 0.25 * (1.0 - dot_opp)
            )
            if cost > max_cost:
                continue
            valid[(i, j)] = cost
    if not valid:
        return []

    best_count = 0
    best_total_cost = 0.0
    best_pairs: list[tuple[int, int]] = []

    def _crosses_any(pair: tuple[int, int], chosen: list[tuple[int, int]]) -> bool:
        i, j = pair
        for k, l in chosen:
            if _segments_cross(points[i], points[j], points[k], points[l]):
                return True
        return False

    def _search(
        remaining: list[int],
        chosen: list[tuple[int, int]],
        total_cost: float,
    ) -> None:
        nonlocal best_count, best_total_cost, best_pairs
        count = len(chosen)
        if count > best_count or (
            count == best_count and total_cost < best_total_cost - 1e-9
        ):
            best_count = count
            best_total_cost = total_cost
            best_pairs = list(chosen)
        if len(remaining) < 2:
            return
        i = remaining[0]
        _search(remaining[1:], chosen, total_cost)
        for idx in range(1, len(remaining)):
            j = remaining[idx]
            pair = (i, j) if i < j else (j, i)
            cost = valid.get(pair)
            if cost is None:
                continue
            if _crosses_any(pair, chosen):
                continue
            chosen.append(pair)
            _search(
                remaining[1:idx] + remaining[idx + 1 :],
                chosen,
                total_cost + cost,
            )
            chosen.pop()

    _search(list(range(n)), [], 0.0)
    return best_pairs


def _unmatched_facing_endpoints(
    skeleton: np.ndarray,
    diagnostic: dict[tuple[int, int], tuple[int, int]],
    matched: set[tuple[int, int]],
    tangent_by_local: dict[tuple[int, int], np.ndarray],
) -> list[dict]:
    """Unmatched diagnostic endpoints that face another unmatched endpoint.

    Only mutually facing endpoints — the two severed ends of one interrupted
    line — can be an unsealed border. Unrelated sketch danglers and skeleton
    spurs near dense line work point elsewhere and are ignored so real
    templates do not flood verification logs with false leak reports.
    """
    entries: list[dict] = []
    for local_pos, global_pos in diagnostic.items():
        if local_pos in matched:
            continue
        tangent = tangent_by_local.get(local_pos)
        if tangent is None:
            tangent = _endpoint_tangent(skeleton, local_pos[0], local_pos[1])
        if tangent is None:
            continue
        entries.append(
            {
                "pos": np.array(global_pos, dtype=np.float64),
                "tangent": tangent,
                "global": global_pos,
            }
        )
    participating: set[int] = set()
    for a in range(len(entries)):
        for b in range(a + 1, len(entries)):
            if _endpoints_face(
                entries[a]["pos"],
                entries[a]["tangent"],
                entries[b]["pos"],
                entries[b]["tangent"],
            ):
                participating.add(a)
                participating.add(b)
    return [entries[i] for i in sorted(participating)]


def _completion_window_pad(bbox: tuple[int, int, int, int]) -> int:
    """Analysis window pad, scaled with the token's longer bbox side.

    Knock-out margins around a label scale with its font size, so a fixed pad
    would leave large labels' knock-outs outside diagnostic reach. Small
    tokens keep the fixed ``COMPLETION_WINDOW_PAD``.
    """
    x0, y0, x1, y1 = bbox
    return max(
        COMPLETION_WINDOW_PAD,
        int(round(0.5 * max(float(x1 - x0), float(y1 - y0)))),
    )


def _completion_pair_cost_ceiling(
    bbox: tuple[int, int, int, int],
) -> tuple[float, float]:
    """Return ``(scale, max_pair_cost)`` for endpoint pairing around ``bbox``.

    Endpoint candidates are admitted from a knockout zone padded by
    knockout_pad + endpoint_dist on each side of the token bbox. Scale the
    pair cost ceiling with that same admitted geometry so small tokens (whose
    fixed max cost would otherwise cap reach at ~2x their tiny bbox) can
    still bridge white knock-out boxes around their labels.
    """
    x0, y0, x1, y1 = bbox
    scale = max(8.0, float(x1 - x0), float(y1 - y0))
    reach = COMPLETION_KNOCKOUT_PAD + COMPLETION_ENDPOINT_DIST
    max_admitted_gap = math.hypot(
        max(1.0, float(x1 - x0)) + 2.0 * reach,
        max(1.0, float(y1 - y0)) + 2.0 * reach,
    )
    max_alignment_penalty = (1.0 - COMPLETION_MIN_COS) + 0.25 * (
        1.0 - COMPLETION_MIN_DOT
    )
    max_pair_cost = max(
        COMPLETION_MAX_PAIR_COST,
        max_admitted_gap / scale + max_alignment_penalty + 1e-6,
    )
    return scale, max_pair_cost


def _significant_free_component_count(line_mask: np.ndarray) -> int:
    """Number of 4-connected free components of at least MIN_REGION_AREA px."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(
        (~line_mask).astype(np.uint8), connectivity=4
    )
    return sum(
        1 for label in range(1, n) if stats[label, cv2.CC_STAT_AREA] >= MIN_REGION_AREA
    )


def _seal_splits_free_space(
    line_mask: np.ndarray,
    entries: list[dict],
    pairs: list[tuple[int, int]],
    base_significant: int,
) -> bool:
    """True when sealing ``pairs`` would divide significant free space.

    The counterfactual seal is exactly the bridging that would have been
    drawn, evaluated on the full canvas: a cropped window could fake an
    edge-to-edge barrier from ink that actually continues past the crop.
    When the seal creates no new free component of at least
    ``MIN_REGION_AREA`` pixels, the open gap never separated regions — a
    severed decorative stroke over open canvas — and the zone is benign;
    otherwise the gap currently merges areas the original line kept apart:
    a real leak.
    """
    sealed = line_mask.astype(np.uint8)
    for i, j in pairs:
        gx_i, gy_i = entries[i]["global"]
        gx_j, gy_j = entries[j]["global"]
        cv2.line(
            sealed,
            (gx_i, gy_i),
            (gx_j, gy_j),
            1,
            1,
            lineType=cv2.LINE_8,
        )
    return _significant_free_component_count(sealed > 0) > base_significant


def _complete_borders_around_token(
    raw_line: np.ndarray,
    bbox: tuple[int, int, int, int],
    erase_zone: tuple[int, int, int, int, np.ndarray],
) -> tuple[int, list[dict]]:
    """Bridge dangling border endpoints around a token zone.

    Returns ``(bridges_drawn, unmatched_facing_endpoints)``. The second value
    lists dangling skeleton endpoints near the token zone (inside the wider
    diagnostic window, including beyond the admitted knockout reach) that
    remain unpaired after bridging and mutually face each other like the
    severed ends of one interrupted line. The caller verifies on the final
    line mask whether sealing them would actually divide regions, so only
    genuine unsealed borders reach verification reports.
    """
    height, width = raw_line.shape
    x0, y0, x1, y1 = bbox
    pad = _completion_window_pad(bbox)
    wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
    wx1, wy1 = min(width, x1 + pad), min(height, y1 + pad)
    if wx1 <= wx0 or wy1 <= wy0:
        return 0, []
    local_raw = raw_line[wy0:wy1, wx0:wx1]
    if not local_raw.any():
        return 0, []
    skeleton = skeletonize(local_raw)
    if not skeleton.any():
        return 0, []
    endpoint_mask = _skeleton_endpoints(skeleton)
    if not endpoint_mask.any():
        return 0, []

    # Place the token's erase zone in this local window for endpoint proximity.
    exa, eya, exb, eyb, erase_pixels = erase_zone
    erase_win = np.zeros((wy1 - wy0, wx1 - wx0), dtype=bool)
    ix0, iy0 = max(wx0, exa), max(wy0, eya)
    ix1, iy1 = min(wx1, exb), min(wy1, eyb)
    if ix1 > ix0 and iy1 > iy0:
        erase_win[iy0 - wy0 : iy1 - wy0, ix0 - wx0 : ix1 - wx0] = erase_pixels[
            iy0 - eya : iy1 - eya, ix0 - exa : ix1 - exa
        ]
    dist_erase = distance_transform_edt(~erase_win)

    knockout_pad = COMPLETION_KNOCKOUT_PAD
    zx0, zy0, zx1, zy1 = x0 - knockout_pad, y0 - knockout_pad, x1 + knockout_pad, y1 + knockout_pad
    local_h, local_w = local_raw.shape
    diagnostic_dist = max(0.0, float(pad - 1))
    ys, xs = np.where(endpoint_mask)
    candidates: list[tuple[float, int, int, int, int]] = []
    diagnostic: dict[tuple[int, int], tuple[int, int]] = {}
    for ey, ex in zip(ys, xs):
        ey, ex = int(ey), int(ex)
        gx, gy = wx0 + ex, wy0 + ey
        dx_box = max(zx0 - gx, gx - (zx1 - 1), 0)
        dy_box = max(zy0 - gy, gy - (zy1 - 1), 0)
        d_bbox = math.hypot(dx_box, dy_box)
        d_erase = float(dist_erase[ey, ex])
        d_zone = min(d_bbox, d_erase)
        if d_zone <= COMPLETION_ENDPOINT_DIST + 1e-6:
            candidates.append((d_zone, ey, ex, gy, gx))
        dx_raw = max(x0 - gx, gx - (x1 - 1), 0)
        dy_raw = max(y0 - gy, gy - (y1 - 1), 0)
        # Per-axis (Chebyshev) window: a stub offset diagonally from the bbox
        # is as suspicious as one offset along an axis, while a Euclidean
        # radius would clip the diagnostic box's corners.
        d_raw = min(max(dx_raw, dy_raw), d_erase)
        # Ignore endpoints created by the local crop border: they are not
        # dangling outlines, just lines clipped by our analysis window.
        interior = 0 < ey < local_h - 1 and 0 < ex < local_w - 1
        if interior and d_raw <= diagnostic_dist + 1e-6:
            diagnostic[(ey, ex)] = (gx, gy)

    scale, max_pair_cost = _completion_pair_cost_ceiling(bbox)
    if len(candidates) < 2:
        return 0, _unmatched_facing_endpoints(
            skeleton, diagnostic, set(), {}
        )
    candidates.sort(key=lambda item: (item[0], item[3], item[4]))
    candidates = candidates[:COMPLETION_MAX_ENDPOINTS]

    endpoints: list[dict] = []
    tangent_by_local: dict[tuple[int, int], np.ndarray] = {}
    for d_zone, ey, ex, gy, gx in candidates:
        tangent = _endpoint_tangent(skeleton, ey, ex)
        if tangent is None:
            continue
        tangent_by_local[(ey, ex)] = tangent
        endpoints.append(
            {
                "pos": np.array([float(gx), float(gy)], dtype=np.float64),
                "tangent": tangent,
                "local": (ey, ex),
                "dist": d_zone,
            }
        )
    if len(endpoints) < 2:
        return 0, _unmatched_facing_endpoints(
            skeleton, diagnostic, set(), tangent_by_local
        )
    pairs = _match_endpoints(endpoints, scale, max_cost=max_pair_cost)
    matched: set[tuple[int, int]] = set()
    for i, j in pairs:
        matched.add(endpoints[i]["local"])
        matched.add(endpoints[j]["local"])
    if pairs:
        bridge = np.zeros_like(local_raw, dtype=np.uint8)
        for i, j in pairs:
            ey_i, ex_i = endpoints[i]["local"]
            ey_j, ex_j = endpoints[j]["local"]
            cv2.line(
                bridge,
                (int(ex_i), int(ey_i)),
                (int(ex_j), int(ey_j)),
                1,
                1,
                lineType=cv2.LINE_8,
            )
        if bridge.any():
            raw_line[wy0:wy1, wx0:wx1] |= bridge > 0
            return len(pairs), _unmatched_facing_endpoints(
                skeleton, diagnostic, matched, tangent_by_local
            )
    return 0, _unmatched_facing_endpoints(
        skeleton, diagnostic, matched, tangent_by_local
    )


def _drop_tiny_line_specks(line_mask: np.ndarray) -> np.ndarray:
    """Drop tiny isolated ink specks while keeping canvas-edge marks."""
    mask = (line_mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return line_mask
    height, width = line_mask.shape
    remove: list[int] = []
    for label in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[label]]
        if area >= DIGIT_MIN_AREA:
            continue
        if x <= 0 or y <= 0 or x + bw >= width or y + bh >= height:
            continue
        remove.append(label)
    if not remove:
        return line_mask
    out = line_mask.copy()
    out[np.isin(labels, remove)] = 0
    return out


def _segment_parsed(
    gray: np.ndarray,
    parsed_numbers: "ParsedNumbers",
    min_region_area: int,
    min_region_dim: int,
) -> dict:
    weak = parsed_numbers.weak_ink_mask
    dark_core = parsed_numbers.dark_core_mask
    weak_valid = weak is not None and weak.shape == gray.shape
    dark_valid = dark_core is not None and dark_core.shape == gray.shape
    if not weak_valid or not dark_valid:
        bg = _estimate_background(gray)
        if not weak_valid:
            weak = weak_ink_mask(gray, bg)
        else:
            weak = weak.astype(bool)
        if not dark_valid:
            two_tone = detect_two_tone(gray, bg, weak)
            dark_core = dark_core_mask(gray, bg, weak, two_tone)
        else:
            dark_core = dark_core.astype(bool)
    else:
        weak = weak.astype(bool)
        dark_core = dark_core.astype(bool)

    height, width = gray.shape
    erase_mask = np.zeros((height, width), dtype=bool)
    token_erases: list[tuple["Token", tuple[int, int, int, int], np.ndarray]] = []
    erased_digits: list[dict] = []
    for token in parsed_numbers.tokens:
        result = _stroke_erase_mask(gray, weak, dark_core, token)
        if result is None:
            continue
        xa, ya, xb, yb, local_erase = result
        erase_mask[ya:yb, xa:xb] |= local_erase
        token_erases.append((token, (xa, ya, xb, yb), local_erase))
        erased_digits.append(
            {
                "bbox": [int(v) for v in token.bbox],
                "centroid": np.asarray(token.centroid, dtype=np.float32),
                "area": int(np.count_nonzero(local_erase)),
            }
        )

    raw_line = weak & ~erase_mask
    completion_bridges = 0
    pending_zones: list[tuple["Token", list[dict]]] = []
    if raw_line.any() and token_erases:
        for token, erase_bbox, local_erase in token_erases:
            xa, ya, xb, yb = erase_bbox
            bridges, facing = _complete_borders_around_token(
                raw_line,
                (int(token.bbox[0]), int(token.bbox[1]), int(token.bbox[2]), int(token.bbox[3])),
                (xa, ya, xb, yb, local_erase),
            )
            completion_bridges += bridges
            if len(facing) >= 2:
                pending_zones.append((token, facing))

    # Verify suspects on the final line mask: a zone is a real leak only when
    # sealing its facing endpoints would divide region-sized free space on
    # the full canvas, i.e. the open gap currently merges areas the original
    # line kept apart. Later tokens' bridges may already have sealed a gap,
    # which the final-mask check dismisses automatically.
    #
    # Decision (Phase E): diagnostic-only gaps are not auto-bridged. They are
    # pre-existing template breaks outside the label erase ROI (the erase
    # window reaches only ERASE_BOX_PAD = 2 px past the token bbox, while the
    # reference image's remaining zone endpoints dangle ~9-20 px, median
    # ~16 px, from their labels — mostly beyond the 11 px knock-out admission
    # reach of COMPLETION_KNOCKOUT_PAD + COMPLETION_ENDPOINT_DIST). Leak
    # verification alone cannot tell a broken real border from an accidental
    # bridge across a region: sealed individually, 49 of the 50 M0 synthetic
    # suspect zones (stub OCR, 10 canvases) add a non-ground-truth interior
    # region. Keep report-only diagnostics instead.
    suspect_zones: list[dict] = []
    suspect_positions: set[tuple[int, int]] = set()
    if pending_zones:
        base_significant = _significant_free_component_count(raw_line)
        for token, facing in pending_zones:
            bbox4 = (
                int(token.bbox[0]),
                int(token.bbox[1]),
                int(token.bbox[2]),
                int(token.bbox[3]),
            )
            scale, max_pair_cost = _completion_pair_cost_ceiling(bbox4)
            seal_pairs = _match_endpoints(facing, scale, max_cost=max_pair_cost)
            if not seal_pairs:
                continue
            if not _seal_splits_free_space(
                raw_line, facing, seal_pairs, base_significant
            ):
                continue
            zone_positions = sorted(
                {facing[i]["global"] for pair in seal_pairs for i in pair}
            )
            bbox = [int(v) for v in token.bbox]
            suspect_zones.append(
                {
                    "token_id": int(getattr(token, "token_id", -1)),
                    "bbox": bbox,
                    "unmatched_endpoints": len(zone_positions),
                }
            )
            # Windows of adjacent labels overlap, so one physical endpoint
            # can dangle into two zones; dedupe for the summary count.
            suspect_positions.update(zone_positions)
            logger.debug(
                "unmatched facing border endpoints around token %s bbox=%s count=%d",
                getattr(token, "token_id", -1),
                bbox,
                len(zone_positions),
            )
    if suspect_zones:
        logger.warning(
            "unmatched border endpoints across %d token zone(s), %d endpoints; "
            "possible knock-out gaps left open",
            len(suspect_zones),
            len(suspect_positions),
        )

    line_mask = _drop_tiny_line_specks(raw_line.astype(np.uint8) * 255)
    digit_mask = erase_mask.astype(np.uint8) * 255
    segmentation = _finalize_segmentation(
        gray.shape,
        line_mask,
        digit_mask,
        erased_digits,
        weak.astype(np.uint8),
        min_region_area,
        min_region_dim,
    )
    segmentation["border_completion"] = {
        "bridges_drawn": int(completion_bridges),
        "unmatched_endpoint_count": int(len(suspect_positions)),
        "unmatched_border_zones": suspect_zones,
    }
    return segmentation


def segment(
    rectified: np.ndarray,
    min_region_area: int = MIN_REGION_AREA,
    *,
    min_region_dim: int = MIN_REGION_DIM,
    label_boxes: list[list[float]] | tuple[tuple[float, float, float, float], ...] | None = None,
    parsed_numbers: "ParsedNumbers | None" = None,
) -> dict:
    """Segment one rectified canvas into regions and outlines.

    When ``parsed_numbers`` is supplied, the numbers-first single-pass path is
    used and ``label_boxes`` is ignored (Stage 2 has already parsed the labels).
    ``label_boxes`` is retained for the legacy standalone path used by callers
    that have not been wired to ``parse_numbers`` yet.

    Only the parsed path attaches a ``border_completion`` diagnostic summary
    (bridges drawn plus leak-verified unsealed endpoint zones) to the result;
    the legacy path result does not carry it, so consumers should read it
    with ``.get("border_completion")``.
    """
    gray = _gray(rectified)
    if parsed_numbers is not None:
        return _segment_parsed(gray, parsed_numbers, min_region_area, min_region_dim)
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


def _finalize_segmentation(
    gray_shape: tuple[int, ...],
    line_mask: np.ndarray,
    digit_mask: np.ndarray,
    digits: list[dict],
    dark: np.ndarray,
    min_region_area: int,
    min_region_dim: int,
) -> dict:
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

    height, width = gray_shape[:2]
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
    return _finalize_segmentation(
        gray.shape,
        line_mask,
        digit_mask,
        digits,
        dark,
        min_region_area,
        min_region_dim,
    )
