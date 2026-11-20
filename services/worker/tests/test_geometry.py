import numpy as np

from pbs_spike.geometry import box_iou, order_points, polygon_iou, quad_iou


def test_order_points():
    pts = np.array([[10, 10], [90, 10], [10, 70], [90, 70]], dtype=np.float32)
    ordered = order_points(pts)
    assert ordered.tolist() == [[10, 10], [90, 10], [90, 70], [10, 70]]


def test_box_iou():
    box = np.array([0, 0, 10, 10])
    assert box_iou(box, box) == 1.0
    assert box_iou(box, np.array([20, 20, 30, 30])) == 0.0


def test_polygon_and_quad_iou():
    a = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert polygon_iou(a, a) == 1.0
    assert quad_iou(a.tolist(), a.tolist()) == 1.0
