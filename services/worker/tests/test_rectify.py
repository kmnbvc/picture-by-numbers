import cv2
import numpy as np

from pbs_spike.geometry import quad_iou
from pbs_spike.rectify import detect_canvas_quad
from pbs_spike.synth import generate_sample, simulate_photo


def test_detect_canvas_quad_full_frame_template():
    width, height = 450, 600
    image = np.full((height, width), 255, dtype=np.uint8)
    for x in range(0, width, 50):
        cv2.line(image, (min(x, width - 1), 0), (min(x, width - 1), height - 1), 60, 1)
    for y in range(0, height, 50):
        cv2.line(image, (0, min(y, height - 1)), (width - 1, min(y, height - 1)), 60, 1)

    quad = detect_canvas_quad(image)
    assert quad is not None
    expected = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    assert np.allclose(quad, expected, atol=1e-3)


def test_detect_canvas_quad_crops_legend_preview():
    height, width = 800, 1000
    preview = np.full((height, width), 255, dtype=np.uint8)
    canvas_right = 800
    for x in range(0, canvas_right, 40):
        x = min(x, canvas_right - 1)
        cv2.line(preview, (x, 0), (x, height - 1), 60, 1)
    for y in range(0, height, 40):
        cv2.line(preview, (0, y), (canvas_right - 1, y), 60, 1)
    for row in range(20):
        y = 30 + row * 35
        cv2.putText(
            preview, str(row + 1), (860, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 30, 1, cv2.LINE_AA
        )
        cv2.rectangle(preview, (900, y - 15), (940, y + 5), 80, -1)

    quad = detect_canvas_quad(preview)
    assert quad is not None
    assert np.allclose(quad[0], [0, 0])
    assert abs(float(quad[1, 0]) - (canvas_right - 1)) <= 2.0
    assert abs(float(quad[2, 0]) - (canvas_right - 1)) <= 2.0
    assert float(quad[1, 1]) == 0.0
    assert float(quad[2, 1]) == height - 1


def test_detect_canvas_quad_photo_matches_ground_truth():
    photo, gt = generate_sample(
        "photo", width=900, height=1200, grid=(4, 5), num_colors=12, seed=5
    )
    quad = detect_canvas_quad(photo)
    assert quad is not None
    assert quad_iou(quad.tolist(), gt["photo_quad"]) > 0.95


def test_detect_canvas_quad_rejects_bogus_inner_quad():
    rng = np.random.default_rng(3)
    width, height = 900, 1200
    canvas = np.full((height, width), 255, dtype=np.uint8)
    corners = np.array([[250, 300], [650, 300], [650, 900], [250, 900]], dtype=np.int32)
    cv2.polylines(canvas, [corners], True, 40, 2)
    for _ in range(80):
        x = int(rng.integers(60, width - 120))
        y = int(rng.integers(80, height - 140))
        if 200 < x < 700 and 250 < y < 950:
            continue
        cv2.circle(canvas, (x, y), int(rng.integers(12, 28)), 50, 1)

    photo, _, _ = simulate_photo(canvas, seed=4)
    assert detect_canvas_quad(photo) is None
