import json
import sys

import numpy as np
import pytest

from pbs_spike.cli import main
from pbs_spike.config import DEFAULT_COLORS
from pbs_spike.synth import (
    draw_canonical,
    find_fonts,
    generate_regions,
    generate_sample,
    simulate_photo,
    write_dataset,
)


def test_generate_regions_stays_inside_canvas():
    w, h = 600, 800
    regions = generate_regions(w, h, grid=(3, 4), num_colors=8, seed=1)
    assert len(regions) >= 8
    assert {r["number"] for r in regions} == set(range(1, 9))
    pts = np.array([p for r in regions for p in r["polygon"]])
    assert pts[:, 0].min() >= -1 and pts[:, 0].max() <= w + 1
    assert pts[:, 1].min() >= -1 and pts[:, 1].max() <= h + 1


@pytest.mark.parametrize(
    "num_regions, num_colors",
    [(1, 1), (3, 3), (17, 5), (40, 30), (60, None)],
)
def test_generate_regions_arbitrary_counts(num_regions, num_colors):
    w, h = 600, 800
    regions = generate_regions(w, h, num_regions=num_regions, num_colors=num_colors, seed=4)
    expected_colors = num_colors if num_colors is not None else min(DEFAULT_COLORS, num_regions)
    assert len(regions) == num_regions
    assert {r["number"] for r in regions} == set(range(1, expected_colors + 1))
    pts = np.array([p for r in regions for p in r["polygon"]])
    assert pts[:, 0].min() >= -1 and pts[:, 0].max() <= w + 1
    assert pts[:, 1].min() >= -1 and pts[:, 1].max() <= h + 1


def test_generate_regions_validates_counts():
    with pytest.raises(ValueError, match="exceeds the number of regions"):
        generate_regions(600, 800, num_regions=3, num_colors=4)
    with pytest.raises(ValueError, match="num_regions"):
        generate_regions(600, 800, num_regions=0)
    with pytest.raises(ValueError, match="num_colors"):
        generate_regions(600, 800, num_regions=5, num_colors=0)


def test_generate_sample_with_explicit_counts():
    photo, gt = generate_sample(
        "custom", width=600, height=800, num_regions=13, num_colors=7, seed=3
    )
    assert photo.shape == (1100, 1400)
    assert gt["num_colors"] == 7
    assert len(gt["regions"]) == 13
    assert len(gt["tokens"]) == 13
    assert {r["number"] for r in gt["regions"]} == set(range(1, 8))


def test_write_dataset_respects_counts(tmp_path):
    paths = write_dataset(
        tmp_path, count=2, width=600, height=800, num_regions=9, num_colors=4, seed=5
    )
    assert len(paths) == 2
    for path in paths:
        gt = json.loads(path.read_text())
        assert gt["num_colors"] == 4
        assert len(gt["regions"]) == 9
        assert {r["number"] for r in gt["regions"]} == set(range(1, 5))


def test_cli_synth_accepts_regions_and_colors(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pbs-spike",
            "synth",
            "--out",
            str(tmp_path),
            "--count",
            "1",
            "--width",
            "600",
            "--height",
            "800",
            "--regions",
            "11",
            "--colors",
            "4",
        ],
    )
    main()
    gt = json.loads((tmp_path / "canvas_000.json").read_text())
    assert gt["num_colors"] == 4
    assert len(gt["regions"]) == 11
    assert (tmp_path / "canvas_000.jpg").exists()


def test_draw_canonical_keeps_tokens_on_canvas():
    w, h = 600, 800
    regions = generate_regions(w, h, grid=(3, 4), num_colors=8, seed=2)
    canvas, tokens = draw_canonical(regions, w, h, find_fonts(), seed=2)
    assert canvas.shape == (h, w)
    assert len(tokens) == len(regions)
    for token in tokens:
        x0, y0, x1, y1 = token["canonical_bbox"]
        assert x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h


def test_simulate_photo_changes_geometry():
    canvas = np.full((400, 300), 255, dtype=np.uint8)
    photo, H, quad = simulate_photo(canvas, seed=3, out_size=(500, 400))
    assert photo.shape == (400, 500)
    assert quad.shape == (4, 2)
    assert np.linalg.det(H) != 0
