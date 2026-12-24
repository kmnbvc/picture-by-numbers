from pathlib import Path

from pbs_spike.evaluate import aggregate, evaluate_sample
from pbs_spike.ocr import NoOCR
from pbs_spike.pipeline import run_sample
from pbs_spike.synth import write_dataset


def test_end_to_end_on_small_dataset(tmp_path: Path):
    gt_paths = write_dataset(tmp_path / "data", count=1, seed=7, width=900, height=1200, grid=(4, 5), num_colors=12)
    result = run_sample(gt_paths[0], ocr=NoOCR(), quad_mode="auto")

    assert len(result["segmentation"]["regions"]) == 20
    assert len(result["recognition"]["tokens"]) > 10
    assert result["rectification"]["quad"] is not None

    metrics = evaluate_sample(result["gt"], result)
    assert metrics["regions_matched"] == 20
    assert metrics["token_recall"] > 0.5
    assert aggregate([metrics])["samples"] == 1
