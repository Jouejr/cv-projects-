import numpy as np
import pytest

import make_clips as mc
from lanes.detect import Params, detect, fit_side, split_segments
from lanes.track import LaneTracker, departure


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(7)
    import cv2
    rs = cv2.GaussianBlur(rng.normal(0, 8, (mc.H, mc.W)).astype(np.float32), (0, 0), 1.0)
    sh = {"z": rng.uniform(0, 120, 14), "x": rng.uniform(-4, 7, 14), "r": rng.uniform(1.5, 4, 14)}
    return rs, sh


def test_split_by_slope_and_side():
    segs = np.array([[100, 500, 300, 350],    # left lane: negative slope, left half
                     [800, 500, 620, 350],    # right lane: positive slope, right half
                     [100, 400, 500, 410],    # nearly flat: shadow edge, dropped
                     [700, 500, 900, 350]])   # negative slope but on the right: dropped
    left, right = split_segments(segs, 960, Params())
    assert len(left) == 1 and len(right) == 1


def test_fit_side_recovers_line_and_ignores_outlier():
    # true line x = -1.2 y + 900 ; one stray segment far away
    segs = [(900 - 1.2 * y1, y1, 900 - 1.2 * y2, y2, 100) for y1, y2 in [(500, 450), (440, 400), (390, 350)]]
    segs.append((50, 500, 60, 480, 20))
    a, b = fit_side(segs)
    assert abs(a + 1.2) < 0.05 and abs(b - 900) < 20


def test_tracker_smooths_and_rejects_jumps():
    tr = LaneTracker(540)
    base = (-1.0, 800.0)
    tr.update(base, None)
    l, _ = tr.update((-1.0, 810.0), None)          # small move: blended
    assert 800 < l[1] < 810
    l2, _ = tr.update((-1.0, 1100.0), None)        # 300 px jump: rejected
    assert abs(l2[1] - l[1]) < 1e-9


def test_tracker_forgets_after_hold():
    tr = LaneTracker(540, hold_frames=3)
    tr.update((-1.0, 800.0), (1.0, 100.0))
    for _ in range(3):
        l, r = tr.update(None, None)
        assert l is not None
    l, r = tr.update(None, None)
    assert l is None and r is None


def test_departure_sign_and_scale():
    W, H = 960, 540
    # lane from x=280 to x=680 at the bottom: centre 480 = image centre
    left, right = (0.0, 280.0), (0.0, 680.0)
    off, warn = departure(left, right, W, H)
    assert abs(off) < 1e-9 and not warn
    # shift the lane 100 px left -> car is right of centre by 100/400 * 3.5 m
    off, warn = departure((0.0, 180.0), (0.0, 580.0), W, H)
    assert abs(off - 0.875) < 1e-6 and not warn
    off, warn = departure((0.0, 150.0), (0.0, 550.0), W, H)
    assert off > 0.875 and warn


@pytest.mark.parametrize("cond", ["day", "shadows", "night"])
@pytest.mark.parametrize("t", [0.0, 2.3, 4.6])
def test_synthetic_frame_accuracy(scene, cond, t):
    rs, sh = scene
    frame, gt = mc.render(t, cond, rs, sh)
    res = detect(frame)
    assert res.left is not None and res.right is not None
    for side, line in (("left", res.left), ("right", res.right)):
        x_mid = line[0] * 0.75 * mc.H + line[1]
        assert abs(x_mid - gt[f"{side}_mid"]) < 12, f"{side} {cond} t={t}"
    off, _ = departure(res.left, res.right, mc.W, mc.H)
    assert abs(off - gt["offset_m"]) < 0.2


def test_blank_frame_finds_nothing():
    res = detect(np.full((540, 960, 3), 90, np.uint8))
    assert res.left is None and res.right is None
