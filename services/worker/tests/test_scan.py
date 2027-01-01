import json
from pathlib import Path

import cv2
import numpy as np

from pbs_spike.scan import ScanError, run_scan
from pbs_spike.synth import generate_sample


class StubOCR:
    name = "stub"

    def suggest_image(self, image):
        return []

    def suggest_boxes(self, image, boxes):
        return [(None, 0.0)] * len(boxes)


def test_run_scan_writes_serializable_artifacts(tmp_path: Path):
    photo, _ = generate_sample("api-sample", width=900, height=1200, grid=(4, 5), num_colors=12, seed=5)
    source = tmp_path / "source.jpg"
    cv2.imwrite(str(source), photo)

    result = run_scan(source, tmp_path / "scan", StubOCR())
    json.dumps(result)  # everything handed to the API must serialize

    assert result["quality"]["quad_detected"] is True
    assert len(result["regions"]) == 20
    assert 15 <= len(result["tokens"]) <= 20
    assert [t["token_id"] for t in result["tokens"]] == list(range(1, len(result["tokens"]) + 1))
    assert {t["raster_id"] for t in result["tokens"]} <= {r["raster_id"] for r in result["regions"]} | {0}

    for name in ("rectified.png", "label.png", "outline.png"):
        assert (tmp_path / "scan" / name).is_file()
    assert (tmp_path / "scan" / "tokens" / "0001.png").is_file()

    label = np.asarray(cv2.imread(str(tmp_path / "scan" / "label.png"), cv2.IMREAD_COLOR))
    ids = {int(v) for v in np.unique(label[:, :, 2])} - {0}  # cv2 BGR: R is channel 2
    assert ids == {r["raster_id"] for r in result["regions"]}


def test_run_scan_reads_transparent_png(tmp_path: Path):
    height, width = 300, 240
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for x in range(0, width, 60):
        cv2.line(rgba, (min(x, width - 1), 0), (min(x, width - 1), height - 1), (30, 30, 30, 255), 1)
    for y in range(0, height, 60):
        cv2.line(rgba, (0, min(y, height - 1)), (width - 1, min(y, height - 1)), (30, 30, 30, 255), 1)
    source = tmp_path / "transparent.png"
    cv2.imwrite(str(source), rgba)

    result = run_scan(source, tmp_path / "scan", StubOCR())
    assert result["quality"]["quad_detected"] is True
    assert result["quad"][1][0] == width - 1
    assert len(result["regions"]) > 0


def test_run_scan_rejects_unreadable_source(tmp_path: Path):
    try:
        run_scan(tmp_path / "missing.jpg", tmp_path / "scan", StubOCR())
    except ScanError as exc:
        assert "cannot read image" in str(exc)
    else:
        raise AssertionError("expected ScanError")
