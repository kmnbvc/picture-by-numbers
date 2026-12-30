"""Business logic for the scan → review → template flow."""

from __future__ import annotations

import colorsys
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import MAX_NUMBERS
from .db import enqueue_job, utc_now
from .palettes import get_preset
from .storage import Storage

HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


class NotFoundError(LookupError):
    pass


class StateError(ValueError):
    """The scan is in the wrong state for the requested action."""


def _load(value: str | None, default: Any = None) -> Any:
    return json.loads(value) if value else default


def _dump(value: Any) -> str:
    return json.dumps(value)


# --- projects and scans ----------------------------------------------------


def create_project(conn: Any, title: str) -> dict:
    title = title.strip() or "Untitled"
    cur = conn.execute(
        "INSERT INTO projects(title, created_at) VALUES (?, ?)", (title, utc_now())
    )
    return get_project(conn, int(cur.lastrowid))


def get_project(conn: Any, project_id: int) -> dict:
    row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"project {project_id} not found")
    return dict(row)


def list_projects(conn: Any) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM projects ORDER BY id DESC")]


def _normalize_quad(quad: Any) -> list[list[float]]:
    if not isinstance(quad, list) or len(quad) != 4:
        raise StateError("quad must be a list of 4 [x, y] points")
    out: list[list[float]] = []
    for point in quad:
        if isinstance(point, dict) and "x" in point and "y" in point:
            raw_x, raw_y = point["x"], point["y"]
        elif isinstance(point, (list, tuple)) and len(point) == 2:
            raw_x, raw_y = point[0], point[1]
        else:
            raise StateError("quad points must be [x, y] pairs")
        try:
            x, y = float(raw_x), float(raw_y)
        except (TypeError, ValueError) as exc:
            raise StateError("quad points must be numeric") from exc
        if not (np.isfinite(x) and np.isfinite(y)):
            raise StateError("quad points must be finite numbers")
        out.append([round(x, 2), round(y, 2)])
    # Basic sanity: non-degenerate area (shoelace formula)
    pts = np.array(out, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    area = abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2.0
    if area < 100:
        raise StateError("quad is too small or degenerate")
    return out


def create_scan(
    conn: Any, project_id: int, source_name: str, quad: Any | None = None
) -> dict:
    get_project(conn, project_id)
    now = utc_now()
    requested_quad_json = _dump(_normalize_quad(quad)) if quad is not None else None
    cur = conn.execute(
        "INSERT INTO scans(project_id, source_key, source_name, status, quad_json, requested_quad_json, created_at, updated_at) "
        "VALUES (?, '', ?, 'queued', NULL, ?, ?, ?)",
        (project_id, source_name, requested_quad_json, now, now),
    )
    scan_id = int(cur.lastrowid)
    conn.execute(
        "UPDATE scans SET source_key = ? WHERE id = ?", (f"scans/{scan_id}/source.jpg", scan_id)
    )
    enqueue_job(conn, "scan", scan_id)
    return get_scan(conn, scan_id)


def get_scan(conn: Any, scan_id: int) -> dict:
    row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"scan {scan_id} not found")
    scan = dict(row)
    scan["quality"] = _load(scan["quality_json"])
    scan["quad"] = _load(scan["quad_json"])
    scan["requested_quad"] = _load(scan.get("requested_quad_json"))
    return scan


def list_scans(conn: Any, project_id: int) -> list[dict]:
    return [get_scan(conn, r["id"]) for r in conn.execute(
        "SELECT id FROM scans WHERE project_id = ? ORDER BY id DESC", (project_id,)
    )]


def get_template_for_scan(conn: Any, scan_id: int) -> dict | None:
    row = conn.execute(
        "SELECT id FROM templates WHERE scan_id = ? ORDER BY id DESC LIMIT 1", (scan_id,)
    ).fetchone()
    if row is None:
        return None
    return get_template(conn, int(row["id"]))


def delete_scan(conn: Any, scan_id: int) -> dict:
    get_scan(conn, scan_id)
    template_ids = [
        int(row["id"])
        for row in conn.execute(
            "SELECT id FROM templates WHERE scan_id = ?", (scan_id,)
        )
    ]
    conn.execute(
        "DELETE FROM jobs WHERE kind = 'scan' AND ref_id = ?", (scan_id,)
    )
    # Templates first so their palette references are gone before cascades run.
    conn.execute("DELETE FROM templates WHERE scan_id = ?", (scan_id,))
    conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
    return {"scan_id": scan_id, "template_ids": template_ids}


def fail_scan(conn: Any, scan_id: int, error: str) -> None:
    conn.execute(
        "UPDATE scans SET status = 'failed', error = ?, updated_at = ? WHERE id = ?",
        (error[:2000], utc_now(), scan_id),
    )


def persist_scan_result(
    conn: Any, scan_id: int, result: dict, storage: Storage
) -> dict:
    """Store worker output and seed review state (labels default to suggestions)."""
    base = storage.scan_dir_key(scan_id)
    artifacts = result["artifacts"]
    now = utc_now()
    conn.execute(
        "UPDATE scans SET status = 'ready', quad_json = ?, rectified_key = ?, label_key = ?, "
        "outline_key = ?, width = ?, height = ?, quality_json = ?, error = NULL, updated_at = ? "
        "WHERE id = ?",
        (
            _dump(result["quad"]),
            f"{base}/{artifacts['rectified']}",
            f"{base}/{artifacts['label']}",
            f"{base}/{artifacts['outline']}",
            result["width"],
            result["height"],
            _dump(result["quality"]),
            now,
            scan_id,
        ),
    )

    for token in result["tokens"]:
        suggestion = token["suggestion"]
        if suggestion is not None and not 1 <= int(suggestion) <= MAX_NUMBERS:
            suggestion = None
        conn.execute(
            "INSERT INTO tokens(scan_id, token_no, bbox_json, crop_key, raster_id, "
            "suggestion, confidence, label_source, label, label_manual) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
            (
                scan_id,
                token["token_id"],
                _dump(token["bbox"]),
                f"{base}/{token['crop_key']}",
                token["raster_id"],
                suggestion,
                token["confidence"],
                token["label_source"],
                suggestion,
            ),
        )

    for region in result["regions"]:
        conn.execute(
            "INSERT INTO regions(scan_id, raster_id, number, polygon_json, centroid_json, "
            "bbox_json, area_px, needs_review, manual) VALUES (?, ?, NULL, ?, ?, ?, ?, 1, 0)",
            (
                scan_id,
                region["raster_id"],
                _dump(region["polygon"]),
                _dump(region["centroid"]),
                _dump(region["bbox"]),
                region["area_px"],
            ),
        )
    recompute_region_numbers(conn, scan_id)
    return get_scan(conn, scan_id)


# --- cluster / token review ------------------------------------------------


def _token_row(row: Any) -> dict:
    token = dict(row)
    token["bbox"] = _load(token["bbox_json"])
    del token["bbox_json"]
    token["label_state"] = (
        "manual" if token.get("label_manual")
        else ("auto" if token.get("label") is not None else "needs-review")
    )
    conf = float(token.get("confidence") or 0)
    token["confidence_band"] = "high" if conf >= 0.85 else ("medium" if conf >= 0.6 else "low")
    return token


def list_tokens(conn: Any, scan_id: int) -> list[dict]:
    return [
        _token_row(r)
        for r in conn.execute(
            "SELECT * FROM tokens WHERE scan_id = ? ORDER BY token_no", (scan_id,)
        )
    ]


def list_clusters(conn: Any, scan_id: int) -> list[dict]:
    """Group tokens by their current label; cluster id 0 is the review bucket."""
    groups: dict[int, list[dict]] = defaultdict(list)
    for token in list_tokens(conn, scan_id):
        groups[int(token["label"]) if token["label"] is not None else 0].append(token)

    clusters: list[dict] = []
    for cluster_id in sorted(groups, key=lambda value: (value == 0, value)):
        members = groups[cluster_id]
        clusters.append(
            {
                "id": cluster_id,
                "label": None if cluster_id == 0 else cluster_id,
                "suggestion": next(
                    (m["suggestion"] for m in members if m["suggestion"] is not None), None
                ),
                "size": len(members),
                "confidence": max((m["confidence"] for m in members), default=0.0),
                "label_sources": sorted({m["label_source"] for m in members if m["label_source"]}),
                "label_manual_count": sum(1 for m in members if m.get("label_manual")),
                "medoid_key": members[0]["crop_key"],
                "needs_review": cluster_id == 0,
                "tokens": members,
            }
        )
    return clusters


def _get_cluster(conn: Any, scan_id: int, cluster_id: int) -> dict:
    cluster = next((c for c in list_clusters(conn, scan_id) if c["id"] == cluster_id), None)
    if cluster is None:
        raise NotFoundError(f"cluster {cluster_id} not found in scan {scan_id}")
    return cluster


def _cluster_where(cluster_id: int) -> tuple[str, tuple]:
    if cluster_id == 0:
        return "label IS NULL", ()
    return "label = ?", (cluster_id,)


def set_cluster_label(
    conn: Any, scan_id: int, cluster_id: int, label: int
) -> dict:
    _get_cluster(conn, scan_id, cluster_id)
    where, params = _cluster_where(cluster_id)
    conn.execute(
        f"UPDATE tokens SET label = ?, label_source = 'manual', label_manual = 1 "
        f"WHERE scan_id = ? AND {where}", (label, scan_id, *params)
    )
    recompute_region_numbers(conn, scan_id)
    return _get_cluster(conn, scan_id, label)


def set_token_label(conn: Any, scan_id: int, token_id: int, label: int) -> dict:
    cur = conn.execute(
        "UPDATE tokens SET label = ?, label_source = 'manual', label_manual = 1 "
        "WHERE scan_id = ? AND id = ?", (label, scan_id, token_id)
    )
    if cur.rowcount == 0:
        raise NotFoundError(f"token {token_id} not found in scan {scan_id}")
    recompute_region_numbers(conn, scan_id)
    row = conn.execute(
        "SELECT * FROM tokens WHERE scan_id = ? AND id = ?", (scan_id, token_id)
    ).fetchone()
    return _token_row(row)


def recompute_region_numbers(conn: Any, scan_id: int) -> None:
    """Assign each region the majority label of tokens inside it.

    Regions corrected by hand keep their number. Regions without a labelled
    token stay unnumbered and are flagged for review.
    """
    counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for row in conn.execute(
        "SELECT raster_id, label, COUNT(*) AS n FROM tokens "
        "WHERE scan_id = ? AND label IS NOT NULL AND raster_id > 0 "
        "GROUP BY raster_id, label ORDER BY n DESC, label ASC",
        (scan_id,),
    ):
        counts[int(row["raster_id"])][int(row["label"])] = int(row["n"])

    for region in conn.execute("SELECT id, raster_id, manual FROM regions WHERE scan_id = ?", (scan_id,)):
        if region["manual"]:
            continue
        labels = counts.get(int(region["raster_id"]), {})
        number = max(labels, key=labels.get) if labels else None
        conn.execute(
            "UPDATE regions SET number = ?, needs_review = ? WHERE id = ?",
            (number, int(number is None), region["id"]),
        )


def list_regions(conn: Any, scan_id: int) -> list[dict]:
    regions: list[dict] = []
    for row in conn.execute("SELECT * FROM regions WHERE scan_id = ? ORDER BY raster_id", (scan_id,)):
        region = dict(row)
        for field in ("polygon", "centroid", "bbox"):
            region[field] = _load(region[f"{field}_json"])
            del region[f"{field}_json"]
        region["needs_review"] = bool(region["needs_review"])
        regions.append(region)
    return regions


def set_region_number(
    conn: Any, scan_id: int, region_id: int, number: int
) -> dict:
    row = conn.execute(
        "SELECT * FROM regions WHERE scan_id = ? AND id = ?", (scan_id, region_id)
    ).fetchone()
    if row is None:
        raise NotFoundError(f"region {region_id} not found in scan {scan_id}")
    conn.execute(
        "UPDATE regions SET number = ?, needs_review = 0, manual = 1 WHERE id = ?",
        (number, region_id),
    )
    conn.execute(
        "INSERT INTO corrections(region_id, old_number, new_number, created_at) VALUES (?, ?, ?, ?)",
        (region_id, row["number"], number, utc_now()),
    )
    return next(r for r in list_regions(conn, scan_id) if r["id"] == region_id)


def list_numbers(conn: Any, scan_id: int) -> list[dict]:
    return [
        {"number": int(r["number"]), "count": int(r["n"])}
        for r in conn.execute(
            "SELECT number, COUNT(*) AS n FROM regions WHERE scan_id = ? AND number IS NOT NULL "
            "GROUP BY number ORDER BY number",
            (scan_id,),
        )
    ]


def count_needs_review(conn: Any, scan_id: int) -> int:
    return int(conn.execute(
        "SELECT COUNT(*) AS n FROM regions WHERE scan_id = ? AND needs_review = 1", (scan_id,)
    ).fetchone()["n"])


# --- palette and template --------------------------------------------------


def get_palette(conn: Any, scan_id: int) -> dict | None:
    row = conn.execute(
        "SELECT * FROM palettes WHERE scan_id = ? ORDER BY id DESC LIMIT 1", (scan_id,)
    ).fetchone()
    if row is None:
        return None
    palette = dict(row)
    palette["entries"] = _load(palette["entries_json"], {})
    return palette


def save_palette(
    conn: Any,
    scan_id: int,
    *,
    palette_id: str | None = None,
    entries: dict[str, Any] | None = None,
) -> dict:
    get_scan(conn, scan_id)
    if palette_id is not None:
        preset = get_preset(palette_id)
        if preset is None:
            raise NotFoundError(f"palette {palette_id} not found")
        name, normalized = preset["name"], dict(preset["entries"])
    elif entries is not None:
        name = "custom"
        normalized = {}
        for key, value in entries.items():
            try:
                number = int(key)
            except (TypeError, ValueError) as exc:
                raise StateError(f"invalid palette number: {key}") from exc
            if not 1 <= number <= MAX_NUMBERS:
                raise StateError(f"palette number {number} is outside 1..{MAX_NUMBERS}")
            hex_value = value.get("hex") if isinstance(value, dict) else value
            color_name = value.get("name") if isinstance(value, dict) else None
            if not isinstance(hex_value, str) or not HEX_RE.match(hex_value):
                raise StateError(f"invalid hex color for number {number}: {hex_value}")
            normalized[str(number)] = {
                "hex": hex_value.upper(),
                "name": color_name or f"Color {number}",
            }
    else:
        raise StateError("provide paletteId or entries")

    cur = conn.execute(
        "INSERT INTO palettes(scan_id, name, entries_json, created_at) VALUES (?, ?, ?, ?)",
        (scan_id, name, _dump(normalized), utc_now()),
    )
    return get_palette(conn, scan_id) | {"id": int(cur.lastrowid)}


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


def _render_export(storage: Storage, label_key: str, raster_to_color: dict[str, str], target: Path) -> None:
    label = np.asarray(Image.open(storage.path(label_key)).convert("RGB"))
    ids = (
        label[:, :, 0].astype(np.int32)
        | (label[:, :, 1].astype(np.int32) << 8)
        | (label[:, :, 2].astype(np.int32) << 16)
    )
    out = np.full((*ids.shape, 3), 32, dtype=np.uint8)  # outlines and gaps stay dark
    for raster_id_str, hex_color in raster_to_color.items():
        out[ids == int(raster_id_str)] = _hex_to_rgb(hex_color)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode="RGB").save(target)


def regenerate_template_export(conn: Any, storage: Storage, template_id: int) -> None:
    template = get_template_row(conn, template_id)
    regions = list_regions(conn, int(template["scan_id"]))
    number_to_color = _load(template["number_to_color_json"], {})
    raster_to_color = {
        str(r["raster_id"]): number_to_color[str(r["number"])]
        for r in regions
        if r.get("number") is not None and str(r["number"]) in number_to_color
    }
    export_key = template.get("export_key") or f"{storage.template_dir_key(template_id)}/export.png"
    _render_export(storage, template["label_key"], raster_to_color, storage.path(export_key))
    conn.execute("UPDATE templates SET export_key = ? WHERE id = ?", (export_key, template_id))


def generate_random_colors(numbers: list[int]) -> dict[str, str]:
    """Assign random, visually distinct colors to each number."""
    count = len(numbers)
    rng = random.SystemRandom()
    slots = list(range(count))
    rng.shuffle(slots)
    out: dict[str, str] = {}
    for number, slot in zip(numbers, slots):
        hue = (slot / count + rng.uniform(-0.25 / count, 0.25 / count)) % 1.0
        saturation = rng.uniform(0.55, 0.85)
        value = rng.uniform(0.70, 0.98)
        r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
        out[str(number)] = "#{:02X}{:02X}{:02X}".format(
            round(r * 255), round(g * 255), round(b * 255)
        )
    return out


def finalize_scan(conn: Any, storage: Storage, scan_id: int) -> dict:
    scan = get_scan(conn, scan_id)
    if scan["status"] != "ready":
        raise StateError(f"scan is {scan['status']}, expected ready")
    if conn.execute("SELECT 1 FROM templates WHERE scan_id = ?", (scan_id,)).fetchone():
        raise StateError("scan has already been finalized")

    regions = list_regions(conn, scan_id)
    unlabelled = [r["id"] for r in regions if r["number"] is None]
    if unlabelled:
        raise StateError(f"{len(unlabelled)} regions still need a number")
    numbers = sorted({int(r["number"]) for r in regions})

    # Colors are assigned randomly, evenly spread across the hue wheel.
    number_to_color = generate_random_colors(numbers)

    now = utc_now()
    cur = conn.execute(
        "INSERT INTO templates(scan_id, palette_id, label_key, outline_key, width, height, "
        "number_to_color_json, created_at) VALUES (?, NULL, '', '', ?, ?, ?, ?)",
        (scan_id, scan["width"], scan["height"], _dump(number_to_color), now),
    )
    template_id = int(cur.lastrowid)
    base = storage.template_dir_key(template_id)
    label_key, outline_key = f"{base}/label.png", f"{base}/outline.png"
    storage.path(label_key).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(storage.path(scan["label_key"]), storage.path(label_key))
    shutil.copyfile(storage.path(scan["outline_key"]), storage.path(outline_key))

    export_key = f"{base}/export.png"
    raster_to_color = {
        str(r["raster_id"]): number_to_color[str(r["number"])] for r in regions
    }
    _render_export(storage, label_key, raster_to_color, storage.path(export_key))
    conn.execute(
        "UPDATE templates SET label_key = ?, outline_key = ?, export_key = ? WHERE id = ?",
        (label_key, outline_key, export_key, template_id),
    )
    return get_template(conn, template_id)


def get_template_row(conn: Any, template_id: int) -> dict:
    row = conn.execute("SELECT * FROM templates WHERE id = ?", (template_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"template {template_id} not found")
    return dict(row)


def list_fills(conn: Any, template_id: int) -> list[dict[str, Any]]:
    get_template_row(conn, template_id)
    rows = conn.execute(
        "SELECT region_id, color_hex, updated_at FROM fills "
        "WHERE template_id = ? ORDER BY region_id",
        (template_id,),
    ).fetchall()
    return [
        {
            "region_id": int(row["region_id"]),
            "color_hex": row["color_hex"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


def compute_progress(
    regions: list[dict[str, Any]],
    number_to_color: dict[str, str],
    fills: list[dict[str, Any]],
) -> dict[str, Any]:
    fill_by_region = {int(f["region_id"]): f["color_hex"] for f in fills}
    total = len(regions)
    filled = 0
    by_number: dict[str, dict[str, Any]] = {}
    for region in regions:
        number = region.get("number")
        if number is None:
            continue
        key = str(number)
        entry = by_number.setdefault(
            key,
            {
                "number": int(number),
                "color_hex": number_to_color.get(key),
                "total": 0,
                "filled": 0,
            },
        )
        entry["total"] += 1
        if int(region["id"]) in fill_by_region:
            filled += 1
            entry["filled"] += 1

    numbers = []
    for entry in by_number.values():
        entry["remaining"] = entry["total"] - entry["filled"]
        entry["done"] = entry["remaining"] == 0
        numbers.append(entry)
    numbers.sort(key=lambda item: item["number"])
    return {
        "total_regions": total,
        "filled_regions": filled,
        "remaining_regions": total - filled,
        "percent": round((filled / total) * 100, 1) if total else 100.0,
        "by_number": numbers,
    }


def get_template(conn: Any, template_id: int) -> dict:
    template = get_template_row(conn, template_id)
    template["number_to_color"] = _load(template["number_to_color_json"], {})
    template["palette"] = get_palette(conn, int(template["scan_id"]))
    regions = list_regions(conn, int(template["scan_id"]))
    fills = list_fills(conn, template_id)
    fill_by_region = {int(f["region_id"]): f["color_hex"] for f in fills}
    template["regions"] = [
        region
        | {
            "target_color_hex": template["number_to_color"].get(str(region["number"])),
            "filled_color_hex": fill_by_region.get(int(region["id"])),
        }
        for region in regions
    ]
    template["fills"] = fills
    template["progress"] = compute_progress(
        regions, template["number_to_color"], fills
    )
    return template


def apply_fill_deltas(
    conn: Any, template_id: int, fills: list[dict[str, Any]]
) -> dict[str, Any]:
    template = get_template_row(conn, template_id)
    regions = list_regions(conn, int(template["scan_id"]))
    regions_by_id = {int(r["id"]): r for r in regions}
    now = utc_now()
    for item in fills:
        region_id = int(item["region_id"])
        if region_id not in regions_by_id:
            raise NotFoundError(f"region {region_id} not found in template {template_id}")
        color_hex = item["color_hex"]
        if color_hex is None:
            conn.execute(
                "DELETE FROM fills WHERE template_id = ? AND region_id = ?",
                (template_id, region_id),
            )
            continue
        color_hex = str(color_hex).upper()
        if not HEX_RE.match(color_hex):
            raise StateError(f"invalid color for region {region_id}: {color_hex}")
        existing = conn.execute(
            "SELECT id FROM fills WHERE template_id = ? AND region_id = ?",
            (template_id, region_id),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE fills SET color_hex = ?, updated_at = ? "
                "WHERE template_id = ? AND region_id = ?",
                (color_hex, now, template_id, region_id),
            )
        else:
            conn.execute(
                "INSERT INTO fills(template_id, region_id, color_hex, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (template_id, region_id, color_hex, now),
            )
    return get_template(conn, template_id)


def clear_fills(conn: Any, template_id: int) -> dict[str, Any]:
    get_template_row(conn, template_id)
    conn.execute("DELETE FROM fills WHERE template_id = ?", (template_id,))
    return get_template(conn, template_id)


def _recolor_filled_regions(
    conn: Any, template_id: int, scan_id: int, number: int, color_hex: str, now: str
) -> None:
    # Keep existing fills visually consistent with the updated number->color mapping.
    conn.execute(
        """
        UPDATE fills SET color_hex = ?, updated_at = ?
        WHERE template_id = ? AND region_id IN (
            SELECT id FROM regions WHERE scan_id = ? AND number = ?
        )
        """,
        (color_hex, now, template_id, scan_id, int(number)),
    )


def shuffle_template_colors(conn: Any, storage: Storage, template_id: int) -> dict[str, Any]:
    template = get_template_row(conn, template_id)
    scan_id = int(template["scan_id"])
    regions = list_regions(conn, scan_id)
    numbers = sorted({int(r["number"]) for r in regions if r.get("number") is not None})
    number_to_color = generate_random_colors(numbers)
    now = utc_now()
    conn.execute(
        "UPDATE templates SET number_to_color_json = ? WHERE id = ?",
        (_dump(number_to_color), template_id),
    )
    for number in numbers:
        _recolor_filled_regions(conn, template_id, scan_id, number, number_to_color[str(number)], now)
    regenerate_template_export(conn, storage, template_id)
    return get_template(conn, template_id)


def set_template_color(
    conn: Any, storage: Storage, template_id: int, number: int, color_hex: str
) -> dict[str, Any]:
    template = get_template_row(conn, template_id)
    scan_id = int(template["scan_id"])
    regions = list_regions(conn, scan_id)
    numbers = sorted({int(r["number"]) for r in regions if r.get("number") is not None})
    if number not in set(numbers):
        raise NotFoundError(f"number {number} not found in template {template_id}")
    if not isinstance(color_hex, str) or not HEX_RE.match(color_hex):
        raise StateError(f"invalid color for number {number}: {color_hex}")
    number_to_color = _load(template["number_to_color_json"], {})
    normalized = {str(n): str(number_to_color.get(str(n), "#CCCCCC")).upper() for n in numbers}
    normalized[str(int(number))] = color_hex.upper()
    now = utc_now()
    conn.execute(
        "UPDATE templates SET number_to_color_json = ? WHERE id = ?",
        (_dump(normalized), template_id),
    )
    _recolor_filled_regions(conn, template_id, scan_id, number, normalized[str(int(number))], now)
    regenerate_template_export(conn, storage, template_id)
    return get_template(conn, template_id)
