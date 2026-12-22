"""End-to-end and unit tests (run: pytest -q). Scenes are rendered on the fly with
known ground truth, so the tests need no downloaded data."""
import csv
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fruitsizer import (synth, measure_image, Options, Calibration, load_produce_config,  # noqa: E402
                        reference_from_ruler, reference_from_corners)
from fruitsizer.measure import feret, fit_resting_spheroid, ellipsoid_quadric, silhouette_conic, measure_contour  # noqa: E402
from fruitsizer.reference import metric_aspect  # noqa: E402
from evaluate import iou_dice, boundary_f1  # noqa: E402

CFG = os.path.join(ROOT, "config", "produce.json")
CAL = Calibration(synth.TRUE_K, synth.TRUE_DIST, (synth.IMG_W, synth.IMG_H))


def _scene(produce, seed, ref="marker", tilt=12, n=3):
    rng = np.random.default_rng(seed)
    can = synth.make_canvas(rng, ref=ref)
    region = (70, 15, 360, 240) if ref == "ruler" else (70, -20, 360, 240)
    items = synth.random_items(rng, produce, n, region=region)
    anchor = {"marker": [25, 25], "card": [43, 27], "ruler": [200, -20]}[ref]
    target = np.mean([[it["cx"], it["cy"]] for it in items] + [anchor], axis=0)
    C, R = synth.random_pose(rng, target, h_range=(420, 460), tilt_max=tilt)
    img, ids = synth.render(C, R, can, items, rng=rng, return_ids=True)
    return img, ids, items, C, R


def _nearest(res, it):
    return min(res.items, key=lambda q: np.hypot(q.m.centroid_mm[0] - it["cx"], q.m.centroid_mm[1] - it["cy"]))


# ------------------------------------------------------------------ unit tests
def test_feret_and_bbox_rectangle():
    pts = np.array([[0, 0], [40, 0], [40, 10], [0, 10]], float)
    L, _, W, _ = feret(pts)
    assert abs(L - np.hypot(40, 10)) < 1e-6 and abs(W - 10) < 1e-6
    m, _, _ = measure_contour(pts, None, "none")
    assert abs(m.bbox_long_mm - 40) < 1e-3 and abs(m.bbox_short_mm - 10) < 1e-3
    assert abs(m.area_mm2 - 400) < 1e-3 and abs(m.equiv_diameter_mm - np.sqrt(1600 / np.pi)) < 1e-3


def test_circle_area_and_equiv_diameter():
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    pts = np.stack([30 * np.cos(t), 30 * np.sin(t)], 1)
    m, _, _ = measure_contour(pts, None, "none")
    assert abs(m.equiv_diameter_mm - 60) < 0.1 and abs(m.length_mm - 60) < 0.1 and m.circularity > 0.99


def test_spheroid_fit_recovers_truth():
    C = np.array([80.0, -40.0, 450.0])
    A = silhouette_conic(ellipsoid_quadric(100, 60, 30, 20, 20, 0.4), np.array([C[0], C[1], -C[2]]))
    pts = []
    for t in np.linspace(0, 2 * np.pi, 120, endpoint=False):
        d = np.array([np.cos(t), np.sin(t)])
        r = np.linspace(0, 120, 6000)
        P = np.stack([100 + r * d[0], 60 + r * d[1], np.ones_like(r)], 1)
        f = np.einsum("ij,jk,ik->i", P, A, P)
        k = np.where(np.sign(f[1:]) != np.sign(f[:-1]))[0][0]
        pts.append(P[k, :2])
    cx, cy, a, b, yaw, rms = fit_resting_spheroid(np.array(pts), C, 1.0)
    assert abs(a - 30) < 0.3 and abs(b - 20) < 0.3 and abs(cx - 100) < 0.5


def test_ruler_reference_scale():
    ref = reference_from_ruler((100, 200), (400, 200), 100.0)
    assert abs(ref.px_per_mm - 3.0) < 1e-9
    p = cv2.perspectiveTransform(np.array([[[250.0, 260.0]]]), ref.H).ravel()
    assert np.allclose(p, [50, 20])


def test_metric_aspect_undoes_perspective():
    # an ID-1 card seen at 35 deg tilt: image aspect is wrong, metric aspect is right
    R = synth.look_at(np.array([40.0, -250.0, -350.0]), np.array([40.0, 27.0, 0.0]))
    C = np.array([40.0, -250.0, -350.0])
    quad = synth.project(C, R, [[0, 0, 0], [85.6, 0, 0], [85.6, 53.98, 0], [0, 53.98, 0]],
                         dist=np.zeros((1, 5)))
    assert abs(metric_aspect(quad, synth.TRUE_K) - 85.6 / 53.98) < 0.01
    assert abs(metric_aspect(quad, None) - 85.6 / 53.98) > 0.05


def test_corner_reference_world_size():
    ref = reference_from_corners([[10, 10], [310, 10], [310, 210], [10, 210]], 150, 100)
    assert abs(ref.px_per_mm - 2.0) < 1e-6


def test_seg_metrics():
    a = np.zeros((50, 50), bool); a[10:30, 10:30] = True
    b = np.zeros((50, 50), bool); b[10:30, 20:40] = True
    iou, dice = iou_dice(a, b)
    assert abs(iou - 200 / 600) < 1e-9 and abs(dice - 0.5) < 1e-9
    assert boundary_f1(a, a, 1.0) == 1.0


def test_core_does_not_import_stretch_goal():
    for f in ("pipeline.py", "measure.py", "segmentation.py", "reference.py", "calibration.py"):
        src = open(os.path.join(ROOT, "fruitsizer", f)).read()
        assert not [ln for ln in src.splitlines() if "import" in ln and "quality" in ln], f


# ------------------------------------------------------------------ end-to-end
@pytest.mark.parametrize("produce,seed", [("tomato", 7), ("date", 11), ("apple", 5)])
def test_marker_scene(produce, seed):
    img, ids, items, C, R = _scene(produce, seed)
    res = measure_image(img, CAL, load_produce_config(CFG, produce), Options())
    assert len(res.items) == len(items)
    assert abs(res.ref.camera_height_mm - (-C[2])) < 10
    for it in items:
        p = _nearest(res, it)
        assert abs(p.m.length_mm - it["length"]) < 1.5
        assert abs(p.m.width_mm - it["width"]) < 1.5


def test_otsu_and_grabcut_both_work():
    img, ids, items, C, R = _scene("tomato", 3)
    cfg = load_produce_config(CFG, "tomato")
    for method in ("otsu", "grabcut"):
        res = measure_image(img, CAL, cfg, Options(method=method))
        assert len(res.items) == len(items)
        lab = res.labels_in_image()
        und_ids = cv2.remap(ids.astype(np.uint8), *cv2.initUndistortRectifyMap(
            CAL.K, CAL.dist, None, CAL.K, (synth.IMG_W, synth.IMG_H), cv2.CV_32FC1), cv2.INTER_NEAREST)
        assert iou_dice(lab > 0, und_ids > 0)[0] > 0.95


def test_card_reference():
    img, ids, items, C, R = _scene("tomato", 21, ref="card")
    res = measure_image(img, CAL, load_produce_config(CFG, "tomato"), Options(reference="card"))
    assert res.ref.kind == "card" and len(res.items) == len(items)
    got = sorted(round(i.m.width_mm) for i in res.items)
    want = sorted(round(i["width"]) for i in items)
    assert all(abs(g - w) <= 2 for g, w in zip(got, want))


def test_homography_beats_scale_only_when_tilted():
    img, ids, items, C, R = _scene("date", 31, tilt=28, n=4)
    cfg = load_produce_config(CFG, "date")
    errs = {}
    for geom in ("homography", "scale"):
        res = measure_image(img, CAL, cfg, Options(geometry=geom, correction="none"))
        errs[geom] = np.mean([abs(sorted(i.m.length_mm for i in res.items)[k] - sorted(t["length"] for t in items)[k])
                              for k in range(len(items))])
    assert errs["homography"] <= errs["scale"]


def test_cli_batch_writes_csv(tmp_path):
    img, *_ = _scene("tomato", 9)
    d = tmp_path / "imgs"; d.mkdir()
    cv2.imwrite(str(d / "a.jpg"), img); cv2.imwrite(str(d / "b.jpg"), img)
    np.savez(tmp_path / "cal.npz", K=CAL.K, dist=CAL.dist, image_size=np.array(CAL.image_size), rms=0.0)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "measure.py"), str(d), "--calib", str(tmp_path / "cal.npz"),
                        "--produce", "tomato", "--units", "cm", "--compare-seg", "--ripeness", "--out", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(out / "measurements.csv")))
    assert {row["image"] for row in rows} == {"a.jpg", "b.jpg"}
    assert {row["segmentation"] for row in rows} == {"otsu", "grabcut"}
    assert all(row["units"] == "cm" and row["ripeness"] for row in rows)
    for f in ("a_panel.jpg", "a_seg_compare.jpg", "a_mask.png", "a_result.json", "a_topdown.jpg"):
        assert (out / f).exists()
