#!/usr/bin/env python3
"""Render a synthetic benchmark with exact ground truth.

  python make_synthetic.py --out synthetic --scenes 20

Creates
  synthetic/calib/view_XX.jpg          chessboard views (for calibrate.py)
  synthetic/true_camera.npz            the real intrinsics + distortion used
  synthetic/<produce>/scene_XX.jpg     tomato & date scenes (3-D spheroids, true height)
  synthetic/<produce>/scene_XX_mask.png  ground-truth instance masks (value = item number)
  synthetic/<produce>/gt.csv           ground-truth length/width/stage per fruit
"""
import argparse
import csv
import os

import cv2
import numpy as np

from fruitsizer import synth
from fruitsizer.calibration import Calibration, save_calibration


def inside(p, m=25):
    return (p[:, 0] > m).all() and (p[:, 0] < synth.IMG_W - m).all() and (p[:, 1] > m).all() and (p[:, 1] < synth.IMG_H - m).all()


def calib_views(rng, out, n):
    os.makedirs(out, exist_ok=True)
    cols, rows, sq = 10, 7, 25.0
    can = synth.make_canvas(rng, chessboard=(cols, rows, sq))
    corners = np.array([[0, 0, 0], [cols * sq, 0, 0], [cols * sq, rows * sq, 0], [0, rows * sq, 0]])
    k = 0
    while k < n:
        C, R = synth.random_pose(rng, (cols * sq / 2 + rng.uniform(-30, 30), rows * sq / 2 + rng.uniform(-30, 30)),
                                 h_range=(280, 480), tilt_max=42)
        if not inside(synth.project(C, R, corners)):
            continue
        img = synth.render(C, R, can, [], rng=rng)
        cv2.imwrite(os.path.join(out, f"view_{k:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        k += 1
    print(f"  {n} calibration views -> {out}")


def scenes(rng, produce, out, n, nmin, nmax, ref="marker"):
    os.makedirs(out, exist_ok=True)
    rows, ruler_rows = [], []
    k = 0
    while k < n:
        can = synth.make_canvas(rng, ref=ref)
        region = (70, 15, 360, 240) if ref == "ruler" else (70, -20, 360, 240)
        items = synth.random_items(rng, produce, int(rng.integers(nmin, nmax + 1)), region=region)
        if ref == "card":
            pts = [[0, 0, 0], [86, 0, 0], [86, 54, 0], [0, 54, 0]]
        elif ref == "ruler":
            pts = [[synth.RULER_X0 - 10, -40, 0], [synth.RULER_X0 + 310, -40, 0], [synth.RULER_X0 + 310, 0, 0]]
        else:
            pts = [[0, 0, 0], [50, 0, 0], [50, 50, 0], [0, 50, 0], [-10, -10, 0], [60, 60, 0]]
        for it in items:
            for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                for z in (0, -it["c"], -2 * it["c"]):
                    pts.append([it["cx"] + it["a"] * np.cos(ang) * 1.1, it["cy"] + it["a"] * np.sin(ang) * 1.1, z])
        target = np.mean([[it["cx"], it["cy"]] for it in items] + [list(np.mean(pts, 0)[:2])], axis=0)
        for _ in range(200):
            C, R = synth.random_pose(rng, target)
            if inside(synth.project(C, R, pts), 40):
                break
        else:
            continue
        img, ids = synth.render(C, R, can, items, rng=rng, return_ids=True)
        name = f"scene_{k:02d}.jpg"
        cv2.imwrite(os.path.join(out, name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        # ground-truth instance mask: pixel value = item number in gt.csv (0 = background)
        cv2.imwrite(os.path.join(out, f"scene_{k:02d}_mask.png"), ids.astype(np.uint8))
        tilt = float(np.degrees(np.arccos(abs(R[2, 2]))))     # optical axis vs table normal
        for j, it in enumerate(items, 1):
            rows.append(dict(image=name, item=j, cx_mm=round(it["cx"], 2) if ref == "marker" else "",
                             cy_mm=round(it["cy"], 2) if ref == "marker" else "",
                             length_mm=round(it["length"], 2), width_mm=round(it["width"], 2),
                             height_mm=round(2 * it["c"], 2), stage=it["stage"],
                             paint_frac=round(it["paint_frac"], 3), camera_height_mm=round(-C[2], 1),
                             camera_tilt_deg=round(tilt, 1)))
        if ref == "ruler":   # the two tick marks a user would click (10 mm and 260 mm), in photo pixels
            yy = synth.RULER_EDGE_Y - 2
            p = synth.project(C, R, [[synth.RULER_X0 + 10, yy, 0], [synth.RULER_X0 + 260, yy, 0]])
            ruler_rows.append(dict(image=name, x1=round(p[0, 0], 2), y1=round(p[0, 1], 2),
                                   x2=round(p[1, 0], 2), y2=round(p[1, 1], 2), mm=250.0))
        k += 1
    if ruler_rows:
        with open(os.path.join(out, "ruler_points.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ruler_rows[0]))
            w.writeheader()
            w.writerows(ruler_rows)
    with open(os.path.join(out, "gt.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  {n} {produce} scenes ({len(rows)} fruit) -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="synthetic")
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--calib-views", type=int, default=18)
    ap.add_argument("--seed", type=int, default=381)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    save_calibration(os.path.join(a.out, "true_camera.npz"),
                     Calibration(synth.TRUE_K, synth.TRUE_DIST, (synth.IMG_W, synth.IMG_H), 0.0))
    calib_views(rng, os.path.join(a.out, "calib"), a.calib_views)
    scenes(rng, "tomato", os.path.join(a.out, "tomato"), a.scenes, 3, 5)
    scenes(rng, "date", os.path.join(a.out, "date"), a.scenes, 4, 7)
    scenes(rng, "apple", os.path.join(a.out, "apple"), a.scenes, 3, 4)
    # other reference objects (tomatoes): an ID-1 card, and a ruler (scale-only)
    scenes(rng, "tomato", os.path.join(a.out, "tomato_card"), max(4, a.scenes // 2), 3, 4, ref="card")
    scenes(rng, "tomato", os.path.join(a.out, "tomato_ruler"), max(4, a.scenes // 2), 3, 4, ref="ruler")


if __name__ == "__main__":
    main()
