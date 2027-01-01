import cv2
import numpy as np

from pbs_spike.geometry import quad_iou
from pbs_spike.rectify import detect_canvas_quad, normalize_illumination, rectify
from pbs_spike.scan import _canonical_size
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


def test_canonical_size_preserves_native_full_frame_and_aspect():
    native_w, native_h = 920, 1077
    frame = np.array(
        [[0, 0], [native_w - 1, 0], [native_w - 1, native_h - 1], [0, native_h - 1]],
        dtype=np.float32,
    )
    assert _canonical_size(frame) == (native_w, native_h)

    # Non-full-frame quad scales uniformly to the canonical long side.
    photo_quad = np.array([[20, 30], [920, 30], [920, 1230], [20, 1230]], dtype=np.float32)
    w, h = _canonical_size(photo_quad)
    assert h == 1600
    assert abs(w / h - 900 / 1200) < 0.01

    # Large captures use the A3 long side while preserving aspect.
    a3_quad = np.array([[0, 0], [1999, 0], [1999, 2999], [0, 2999]], dtype=np.float32)
    a3_w, a3_h = _canonical_size(a3_quad)
    assert a3_h == 2262
    assert abs(a3_w / a3_h - 2000 / 3000) < 0.01

    # Narrow/tall quads keep at least a 320 px short side without distortion.
    narrow = np.array([[0, 0], [399, 0], [399, 1999], [0, 1999]], dtype=np.float32)
    narrow_w, narrow_h = _canonical_size(narrow)
    assert min(narrow_w, narrow_h) >= 320
    assert abs(narrow_w / narrow_h - 400 / 2000) < 0.01


def test_rectify_identity_fast_path_preserves_native_pixels():
    width, height = 920, 1077
    image = np.full((height, width), 255, dtype=np.uint8)
    cv2.line(image, (0, 0), (width - 1, 0), 190, 1)
    cv2.line(image, (10, 10), (width - 10, 10), 200, 1)
    cv2.line(image, (10, 20), (10, height - 20), 180, 1)
    image[100:106, 100:106] = 100
    quad = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )

    result = rectify(image, size=(width, height), quad=quad)
    assert result["image"].shape == (height, width)
    assert np.array_equal(result["image"], image)
    assert np.allclose(result["homography"], np.eye(3), atol=1e-4)


def test_rectify_honors_explicit_size_override():
    width, height = 900, 1200
    image = np.full((height, width), 255, dtype=np.uint8)
    cv2.line(image, (0, 0), (width - 1, 0), 40, 2)
    cv2.line(image, (0, 0), (0, height - 1), 40, 2)
    quad = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )

    result = rectify(image, size=(450, 600), quad=quad)
    assert result["image"].shape == (600, 450)


def test_normalize_illumination_preserves_two_tone_flat_template():
    height, width = 600, 800
    image = np.full((height, width), 255, dtype=np.uint8)
    # Faint borders (~175..240) and dark digit ink (~70..155) stay untouched.
    image[100, 100:700] = 175
    image[100:500, 100] = 235
    image[200:230, 200:230] = 80
    image[240:270, 250:280] = 150

    normalized = normalize_illumination(image)
    assert np.array_equal(normalized, image)


def test_normalize_illumination_flattens_uneven_photo_lighting():
    height, width = 400, 600
    ramp = np.linspace(150, 250, width, dtype=np.float32)
    background = np.tile(ramp[None, :], (height, 1))
    image = np.clip(background, 0, 255).astype(np.uint8)
    for x in range(40, width, 80):
        image[:, x] = 45
    for y in range(40, height, 80):
        image[y, :] = 45

    normalized = normalize_illumination(image)
    raw_paper = image[image > 120]
    norm_paper = normalized[normalized > 120]
    raw_range = float(np.percentile(raw_paper, 95) - np.percentile(raw_paper, 5))
    norm_range = float(np.percentile(norm_paper, 95) - np.percentile(norm_paper, 5))
    assert raw_range > 70
    assert norm_range < 10
    # Ink strokes remain dark relative to the flattened paper.
    ink = normalized[~(image > 120)]
    assert float(np.median(ink)) < 100


def test_normalize_illumination_preserves_flat_color_template():
    height, width = 600, 800
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    image[100, 100:700] = (175, 230, 240)  # BGR faint border
    image[100:500, 100] = (235, 235, 235)
    image[200:230, 200:230] = (80, 60, 50)  # colored dark ink

    normalized = normalize_illumination(image)
    assert np.array_equal(normalized, image)


def test_normalize_illumination_flattens_uneven_color_lighting():
    height, width = 400, 600
    ramp = np.linspace(150, 235, width, dtype=np.float32)
    background = np.stack(
        [ramp * 0.95, ramp * 0.98, ramp], axis=-1
    )
    image = np.clip(np.tile(background[None, :, :], (height, 1, 1)), 0, 255).astype(
        np.uint8
    )
    for x in range(40, width, 80):
        image[:, x] = (45, 45, 45)
    for y in range(40, height, 80):
        image[y, :] = (45, 45, 45)

    normalized = normalize_illumination(image)
    raw_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    norm_gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    paper = raw_gray > 120
    raw_range = float(np.percentile(raw_gray[paper], 95) - np.percentile(raw_gray[paper], 5))
    norm_range = float(
        np.percentile(norm_gray[paper], 95) - np.percentile(norm_gray[paper], 5)
    )
    assert raw_range > 60
    assert norm_range < 10
    assert float(np.median(norm_gray[~paper])) < 100
