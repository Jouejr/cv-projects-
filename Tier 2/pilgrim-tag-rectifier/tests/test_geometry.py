import cv2
import numpy as np

from rectifier.geometry import order_points, rectify, ID1_ASPECT
from rectifier.manual import parse_corners


def test_order_points_any_input_order():
    pts = np.float32([[100, 10], [10, 90], [110, 95], [5, 5]])
    o = order_points(pts)
    assert np.allclose(o, [[5, 5], [100, 10], [110, 95], [10, 90]])


def test_rectify_inverts_known_homography():
    card = np.zeros((200, 300, 3), np.uint8)
    cv2.putText(card, "TEST", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 255), 6)
    src = np.float32([[0, 0], [299, 0], [299, 199], [0, 199]])
    dst = np.float32([[60, 40], [380, 70], [360, 300], [40, 260]])
    photo = cv2.warpPerspective(card, cv2.getPerspectiveTransform(src, dst), (450, 350))
    out, H = rectify(photo, dst, out_width=300, aspect=300 / 200)
    assert out.shape[:2] == (200, 300)
    diff = np.abs(out.astype(int) - card.astype(int)).mean()
    assert diff < 12  # only interpolation error left


def test_id_aspect_forced():
    img = np.zeros((500, 500, 3), np.uint8)
    quad = np.float32([[10, 10], [400, 10], [400, 400], [10, 400]])
    out, _ = rectify(img, quad, out_width=856, aspect=ID1_ASPECT)
    assert abs(out.shape[1] / out.shape[0] - ID1_ASPECT) < 0.01


def test_parse_corners():
    q = parse_corners("100,100, 10,10, 100,10, 10,100")
    assert np.allclose(q[0], [10, 10]) and np.allclose(q[2], [100, 100])
