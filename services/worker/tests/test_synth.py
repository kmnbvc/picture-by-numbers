import numpy as np

from pbs_spike.synth import generate_regions, draw_canonical, find_fonts, simulate_photo


def test_generate_regions_stays_inside_canvas():
    w, h = 600, 800
    regions = generate_regions(w, h, grid=(3, 4), k=8, seed=1)
    assert len(regions) >= 8
    assert {r["number"] for r in regions} == set(range(1, 9))
    pts = np.array([p for r in regions for p in r["polygon"]])
    assert pts[:, 0].min() >= -1 and pts[:, 0].max() <= w + 1
    assert pts[:, 1].min() >= -1 and pts[:, 1].max() <= h + 1


def test_draw_canonical_keeps_tokens_on_canvas():
    w, h = 600, 800
    regions = generate_regions(w, h, grid=(3, 4), k=8, seed=2)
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
