import json
from pathlib import Path

import cv2
import numpy as np

from pbs_spike.ocr import NoOCR
from pbs_spike.scan import ScanError, run_scan
from pbs_spike.synth import generate_sample


def test_run_scan_writes_serializable_artifacts(tmp_path: Path):
    photo, _ = generate_sample("api-sample", width=900, height=1200, grid=(4, 5), num_colors=12, seed=5)
    source = tmp_path / "source.jpg"
    cv2.imwrite(str(source), photo)

    result = run_scan(source, tmp_path / "scan", NoOCR())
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


def test_run_scan_rejects_unreadable_source(tmp_path: Path):
    try:
        run_scan(tmp_path / "missing.jpg", tmp_path / "scan", NoOCR())
    except ScanError as exc:
        assert "cannot read image" in str(exc)
    else:
        raise AssertionError("expected ScanError")
