"""Metrics for the M0 spike: geometry, segmentation, tokens, clustering, OCR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from .geometry import box_iou, polygon_iou, quad_iou
from .recognize import Token
from .segment import Region


def _match_polygons(detected: list[Region], gt_polys: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not detected or not gt_polys:
        return np.zeros((0, 2), dtype=int), np.zeros(0)
    ious = np.array(
        [[polygon_iou(r.polygon, g) for g in gt_polys] for r in detected], dtype=np.float32
    )
    rows, cols = linear_sum_assignment(-ious)
    return np.column_stack([rows, cols]), ious[rows, cols]


def _match_boxes(tokens: list[Token], gt_boxes: list[np.ndarray]) -> tuple[dict[int, int], float, float]:
    if not tokens or not gt_boxes:
        return {}, 0.0, 0.0
    ious = np.array([[box_iou(np.array(t.bbox, dtype=float), g) for g in gt_boxes] for t in tokens])
    rows, cols = linear_sum_assignment(-ious)
    pairs = {int(r): int(c) for r, c in zip(rows, cols) if ious[r, c] >= 0.4}
    tp = len(pairs)
    precision = tp / len(tokens)
    recall = tp / len(gt_boxes)
    return pairs, precision, recall


def evaluate_sample(gt: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    rect = result["rectification"]
    segmentation = result["segmentation"]
    recognition = result["recognition"]
    regions: list[Region] = segmentation["regions"]
    tokens: list[Token] = recognition["tokens"]

    gt_quad = np.asarray(gt["photo_quad"], dtype=np.float32)
    det_quad_raw = rect.get("detected_quad")
    det_quad = np.asarray(det_quad_raw if det_quad_raw is not None else rect["quad"], dtype=np.float32)
    quad_iou_value = quad_iou(gt_quad.tolist(), det_quad.tolist())
    corner_error = float(np.linalg.norm(gt_quad - det_quad, axis=1).mean())

    # Region polygons and canonical token boxes are already in rectified coordinates.
    gt_polys = [np.asarray(region["polygon"], dtype=np.float32) for region in gt["regions"]]
    gt_numbers = [int(region["number"]) for region in gt["regions"]]

    region_pairs, matched_ious = _match_polygons(regions, gt_polys)
    matched_region_ious = matched_ious[matched_ious >= 0.3]

    gt_boxes = [np.asarray(t["canonical_bbox"], dtype=np.float32) for t in gt["tokens"]]
    gt_token_labels = [int(t["text"]) for t in gt["tokens"]]
    token_pairs, token_precision, token_recall = _match_boxes(tokens, gt_boxes)

    matched_labels = []
    matched_clusters = []
    matched_shape_clusters = []
    matched_suggestions = []
    for token_idx, gt_idx in token_pairs.items():
        matched_labels.append(gt_token_labels[gt_idx])
        matched_clusters.append(tokens[token_idx].cluster)
        matched_shape_clusters.append(tokens[token_idx].shape_cluster)
        matched_suggestions.append(tokens[token_idx].suggestion)

    labelled_idx = [i for i, c in enumerate(matched_clusters) if c >= 0]
    matched_labels = [matched_labels[i] for i in labelled_idx]
    matched_clusters = [matched_clusters[i] for i in labelled_idx]
    matched_shape_clusters = [matched_shape_clusters[i] for i in labelled_idx]
    matched_suggestions = [matched_suggestions[i] for i in labelled_idx]
    label_coverage = len(labelled_idx) / len(token_pairs) if token_pairs else 0.0

    def _purity(labels: np.ndarray, clusters: np.ndarray) -> float:
        if not len(labels):
            return 0.0
        correct = 0
        for c in np.unique(clusters):
            vals = labels[clusters == c]
            _, counts = np.unique(vals, return_counts=True)
            correct += int(counts.max())
        return float(correct / len(labels))

    purity = 0.0
    shape_purity = 0.0
    cluster_accuracy = 0.0
    ari = 0.0
    if matched_labels:
        labels = np.array(matched_labels)
        clusters = np.array(matched_clusters)
        purity = _purity(labels, clusters)
        shape_purity = _purity(labels, np.array(matched_shape_clusters))
        cluster_correct = 0
        cluster_total = 0
        for c in np.unique(clusters):
            vals = labels[clusters == c]
            uniq, counts = np.unique(vals, return_counts=True)
            majority = int(uniq[np.argmax(counts)])
            sug = [s for s, cc in zip(matched_suggestions, clusters) if cc == c]
            if sug and sug[0] is not None:
                cluster_total += 1
                cluster_correct += int(int(sug[0]) == majority)
        cluster_accuracy = cluster_correct / cluster_total if cluster_total else 0.0
        ari = float(adjusted_rand_score(labels, clusters))

    region_number_correct = 0
    region_number_total = 0
    for (det_idx, gt_idx), iou_value in zip(region_pairs, matched_ious):
        if iou_value < 0.3:
            continue
        region = regions[int(det_idx)]
        suggestions = [t.suggestion for t in tokens if t.raster_id == region.raster_id and t.suggestion]
        if not suggestions:
            continue
        region_number_total += 1
        values, counts = np.unique(suggestions, return_counts=True)
        if int(values[np.argmax(counts)]) == gt_numbers[int(gt_idx)]:
            region_number_correct += 1

    return {
        "id": gt["id"],
        "quad_iou": float(quad_iou_value),
        "corner_error_px": corner_error,
        "quad_detected": bool(rect.get("quad_detected", rect["quality"]["quad_detected"])),
        "regions_gt": len(gt_polys),
        "regions_detected": len(regions),
        "regions_matched": int(len(matched_region_ious)),
        "region_mean_iou": float(matched_region_ious.mean()) if len(matched_region_ious) else 0.0,
        "tokens_gt": len(gt_boxes),
        "tokens_detected": len(tokens),
        "token_precision": float(token_precision),
        "token_recall": float(token_recall),
        "label_coverage": float(label_coverage),
        "cluster_purity": float(purity),
        "shape_cluster_purity": float(shape_purity),
        "cluster_ari": ari,
        "ocr_cluster_accuracy": float(cluster_accuracy),
        "region_number_accuracy": (
            region_number_correct / region_number_total if region_number_total else 0.0
        ),
        "blur_variance": rect["quality"]["blur_variance"],
        "glare_fraction": rect["quality"]["glare_fraction"],
    }


def aggregate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {}
    keys = [k for k in samples[0] if k != "id" and isinstance(samples[0][k], (int, float))]
    summary = {k: float(np.mean([s[k] for s in samples])) for k in keys}
    summary["samples"] = len(samples)
    summary["quads_detected"] = sum(bool(s["quad_detected"]) for s in samples)
    summary["per_sample"] = samples
    return summary


def write_report(summary: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "m0_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    per = summary.get("per_sample", [])
    lines = [
        "# M0 spike report",
        "",
        f"Samples: **{summary.get('samples', 0)}** | quads detected: "
        f"**{summary.get('quads_detected', 0)}/{summary.get('samples', 0)}**",
        "",
        "| Metric | Mean |",
        "|---|---:|",
    ]
    for key in [
        "quad_iou",
        "corner_error_px",
        "regions_gt",
        "regions_detected",
        "regions_matched",
        "region_mean_iou",
        "tokens_gt",
        "tokens_detected",
        "token_precision",
        "token_recall",
        "label_coverage",
        "cluster_purity",
        "shape_cluster_purity",
        "cluster_ari",
        "ocr_cluster_accuracy",
        "region_number_accuracy",
    ]:
        if key in summary:
            lines.append(f"| {key} | {summary[key]:.3f} |")

    lines += [
        "",
        "## Per sample",
        "",
        "| id | quad | quad IoU | regions (det/gt) | tokens (det/gt) | purity | OCR acc | region numbers |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in per:
        lines.append(
            f"| {s['id']} | {'yes' if s['quad_detected'] else 'FALLBACK'} | {s['quad_iou']:.3f} | "
            f"{s['regions_detected']}/{s['regions_gt']} | {s['tokens_detected']}/{s['tokens_gt']} | "
            f"{s['cluster_purity']:.3f} | {s['ocr_cluster_accuracy']:.3f} | "
            f"{s['region_number_accuracy']:.3f} |"
        )
    path = out / "m0_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
