import cv2
import numpy as np
import pytest

from make_samples import make_photo
from scanner.detect import (corners_from_hough, detect_page, edge_map, ransac_line,
                             refine_with_edge_lines)
from scanner.enhance import linear_to_srgb, srgb_to_linear, white_balance
from scanner.geometry import apply_homography, homography_dlt, order_corners, output_size
from scanner.pipeline import scan


def test_order_corners_any_input_order():
    q = np.array([[100, 300], [10, 10], [300, 290], [280, 20]], np.float32)
    tl, tr, br, bl = order_corners(q)
    assert tuple(tl) == (10, 10) and tuple(tr) == (280, 20)
    assert tuple(br) == (300, 290) and tuple(bl) == (100, 300)


def test_dlt_matches_opencv():
    src = np.array([[12, 30], [400, 15], [420, 560], [5, 600]], np.float32)
    dst = np.array([[0, 0], [399, 0], [399, 599], [0, 599]], np.float32)
    H = homography_dlt(src, dst)
    H_cv = cv2.getPerspectiveTransform(src, dst)
    assert np.allclose(H, H_cv / H_cv[2, 2], atol=1e-6)
    assert np.allclose(apply_homography(H, src), dst, atol=1e-6)


def test_lecture6_example_homogeneous_division():
    # Lecture 6, Example 1: p = (6, 2) maps to (7, 4), not (14, 8)
    H = np.array([[2, 1, 0], [0, 2, 4], [0, 0.5, 1]], float)
    assert np.allclose(apply_homography(H, [[6, 2]]), [[7, 4]])


def test_a4_aspect():
    sq = np.array([[0, 0], [210, 0], [210, 210], [0, 210]], np.float32)
    w, h = output_size(sq, "a4")
    assert abs(h / w - 297 / 210) < 0.01


def test_gamma_roundtrip_and_linear_average():
    codes = np.arange(256, dtype=np.uint8)
    assert np.abs(linear_to_srgb(srgb_to_linear(codes)).astype(int) - codes).max() <= 1
    # Lecture 6, Example 4: blending 60 and 180 in linear light gives ~137, not 120
    lin = srgb_to_linear(np.array([60, 180], np.uint8)).mean()
    assert 133 <= int(linear_to_srgb(np.array(lin))) <= 140


def test_white_balance_removes_cast():
    page = np.full((50, 50, 3), 230, np.uint8)
    cast = np.clip(page * np.array([0.7, 0.9, 1.2]), 0, 255).astype(np.uint8)
    out = white_balance(cast).reshape(-1, 3).mean(axis=0)
    assert out.max() - out.min() < 4   # B, G, R nearly equal again


def test_ransac_line_ignores_outliers():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 100, 80)
    line = np.column_stack([x, 0.5 * x + 3])
    junk = rng.uniform(0, 100, (40, 2))
    p, d, n = ransac_line(np.vstack([line, junk]), rng=rng)
    assert n >= 75 and abs(d[1] / d[0] - 0.5) < 0.02


@pytest.mark.parametrize("seed", range(8))
def test_detection_accuracy(seed):
    img, gt = make_photo(seed=seed, occlude=(seed % 3 == 2))
    pred, method = detect_page(img)
    assert pred is not None, method
    err = np.linalg.norm(order_corners(pred) - order_corners(gt), axis=1).mean()
    assert err < 6, f"seed {seed}: mean corner error {err:.1f}px via {method}"


def test_hough_fallback_finds_page():
    img, gt = make_photo(seed=3, shadow=False)
    edges, thin = edge_map(cv2.resize(img, None, fx=0.375, fy=0.375), return_thin=True)
    quad = corners_from_hough(edges)
    assert quad is not None
    quad = refine_with_edge_lines(thin, quad)
    err = np.linalg.norm(order_corners(quad / 0.375) - order_corners(gt), axis=1).mean()
    assert err < 6


def test_scan_end_to_end_modes():
    img, _ = make_photo(seed=1)
    for mode in ("color", "gray", "bw"):
        res = scan(img, mode=mode, paper="a4")
        assert res.method in ("contour", "hough")
        h, w = res.scan.shape[:2]
        assert abs(h / w - 297 / 210) < 0.02
    bw = scan(img, mode="bw").scan
    assert set(np.unique(bw)) <= {0, 255}
    assert (bw == 255).mean() > 0.6   # mostly white paper


def test_blank_image_does_not_crash():
    res = scan(np.full((400, 300, 3), 120, np.uint8))
    assert res.method == "none" and res.scan.shape[:2] == (400, 300)
