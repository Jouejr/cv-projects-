#!/usr/bin/env python3
"""Measure fruit / produce in one photo or a whole folder (batch).

Examples
  # ArUco marker (auto-detected), 50 mm printed side
  python measure.py photos/ --calib calib/phone.npz --produce date --out results/

  # bank / student ID card, or any rectangle of known size
  python measure.py img.jpg --calib calib/phone.npz --produce tomato --reference card
  python measure.py img.jpg --reference card --ref-size 100 70        # custom card, mm

  # a ruler: give two pixel points and the real distance between them (scale-only model)
  python measure.py img.jpg --ruler-points 412 880 1630 902 --ruler-mm 150
  python measure.py img.jpg --pick ruler --ruler-mm 150                 # click the 2 points

  # click the 4 corners of any rectangle of known size
  python measure.py img.jpg --pick rect --ref-size 210 297              # an A4 sheet

  # compare Otsu vs GrabCut, report in cm, add the (stretch) ripeness grade
  python measure.py photos/ --calib calib/phone.npz --produce tomato --compare-seg --units cm --ripeness

Outputs (in --out): <name>_panel.jpg (original | mask | contours | measurements),
<name>_annotated.jpg, <name>_topdown.jpg, <name>_mask.png, <name>_result.json,
[<name>_seg_compare.jpg], and measurements.csv for the whole batch.
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

from fruitsizer import (measure_image, Options, load_calibration, load_produce_config,
                        reference_from_ruler, reference_from_corners, approximate_calibration)
from fruitsizer.viz import draw_original, draw_rectified, panel, seg_compare

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXT = ("jpg", "jpeg", "png", "bmp", "JPG", "JPEG", "PNG")


def collect(path):
    if os.path.isdir(path):
        return sorted(p for e in IMG_EXT for p in glob.glob(os.path.join(path, f"*.{e}"))
                      if not p.endswith("_mask.png"))
    return [path]


def pick_points(img, n, title):
    """Minimal click UI (needs a desktop OpenCV build): left-click n points, Enter to accept."""
    scale = min(1.0, 1400 / max(img.shape[:2]))
    view = cv2.resize(img, None, fx=scale, fy=scale)
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x / scale, y / scale))
            cv2.circle(view, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow(title, view)
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, cb)
    cv2.imshow(title, view)
    while True:
        k = cv2.waitKey(20)
        if k in (13, 10) and len(pts) == n:
            break
        if k == 27:
            sys.exit("cancelled")
    cv2.destroyWindow(title)
    return np.array(pts)


def manual_reference(a, img, cal):
    """Ruler / clicked-rectangle reference. Points are given on the ORIGINAL photo and
    mapped into the undistorted image the pipeline works on."""
    h, w = img.shape[:2]
    c = (cal or approximate_calibration(w, h)).scaled_to(w, h)
    if a.ruler_points or a.pick == "ruler":
        if not a.ruler_mm:
            sys.exit("--ruler-mm is required with a ruler")
        p = np.array(a.ruler_points, float).reshape(2, 2) if a.ruler_points else pick_points(img, 2, "click 2 ruler marks, Enter")
        p = c.undistort_points(p)
        return reference_from_ruler(p[0], p[1], a.ruler_mm, a.ruler_width_mm)
    if a.ref_corners or a.pick == "rect":
        if not a.ref_size:
            sys.exit("--ref-size W H is required with a clicked rectangle")
        p = np.array(a.ref_corners, float).reshape(4, 2) if a.ref_corners else pick_points(img, 4, "click 4 corners, Enter")
        return reference_from_corners(c.undistort_points(p), a.ref_size[0], a.ref_size[1],
                                      None if cal is None else c.K)
    return None


def row_for(name, it, res, units):
    f = 0.1 if units == "cm" else 1.0
    m = it.m
    r = {"image": name, "item": it.id, "produce": res.produce, "reference": res.ref.kind,
         "geometry": res.opt.geometry, "segmentation": res.opt.method, "height_correction": res.opt.correction,
         "units": units, "cx_mm": round(m.centroid_mm[0], 1), "cy_mm": round(m.centroid_mm[1], 1)}
    for k in ("length", "width", "bbox_long", "bbox_short", "bbox_x", "bbox_y",
              "ellipse_major", "ellipse_minor", "equiv_diameter", "perimeter"):
        r[k] = round(getattr(m, f"{k}_mm") * f, 3 if units == "cm" else 2)
    r[f"area_{units}2"] = round(m.area_mm2 * f * f, 3 if units == "cm" else 1)
    r.update({"volume_cm3": round(m.volume_cm3, 2),
              "est_mass_g": None if it.mass_g is None else round(it.mass_g, 1),
              "circularity": round(m.circularity, 3), "height_corr_factor": round(m.parallax_scale, 4),
              "size_class": it.size_class})
    if it.ripeness is not None:
        r.update({"ripeness": it.ripeness, "turned_frac": round(it.color.turned_frac, 3),
                  "red_frac": round(it.color.red_frac, 3), "brown_frac": round(it.color.brown_frac, 3)})
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder (batch)")
    ap.add_argument("--calib", help="calibration .npz from calibrate.py (recommended)")
    ap.add_argument("--produce", default="generic", help="tomato | date | apple | generic (config/produce.json)")
    ap.add_argument("--config", default=os.path.join(HERE, "config", "produce.json"))
    g = ap.add_argument_group("reference object")
    g.add_argument("--reference", default="auto", choices=["auto", "aruco", "card"])
    g.add_argument("--marker-mm", type=float, default=50.0, help="ArUco black-square side, measured with a ruler")
    g.add_argument("--marker-id", type=int)
    g.add_argument("--ref-size", type=float, nargs=2, metavar=("W", "H"),
                   help="real size of the card / rectangle in mm (default card: 85.60 x 53.98)")
    g.add_argument("--ref-corners", type=float, nargs=8, metavar="XY", help="4 corner pixels of the rectangle")
    g.add_argument("--ruler-points", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    g.add_argument("--ruler-mm", type=float, help="real distance between the two ruler points")
    g.add_argument("--ruler-width-mm", type=float, default=30.0, help="ruler width (masked out of segmentation)")
    g.add_argument("--pick", choices=["ruler", "rect"], help="click the reference points in a window")
    g = ap.add_argument_group("method")
    g.add_argument("--geometry", default="homography", choices=["homography", "scale"],
                   help="plane mapping: full homography (default) or naive single px/mm factor")
    g.add_argument("--method", default="grabcut", choices=["otsu", "grabcut"])
    g.add_argument("--compare-seg", action="store_true", help="also run the other method and save a comparison")
    g.add_argument("--correction", default="spheroid", choices=["spheroid", "scale", "none"],
                   help="fruit-height (parallax) handling")
    g.add_argument("--split-touching", action="store_true", help="watershed split of touching fruit")
    g.add_argument("--no-wb", action="store_true", help="disable white balance from the background sheet")
    g = ap.add_argument_group("output")
    g.add_argument("--units", default="mm", choices=["mm", "cm"])
    g.add_argument("--out", default="results")
    g.add_argument("--show", action="store_true")
    g = ap.add_argument_group("stretch goal: colour grading (separate from measurement)")
    g.add_argument("--ripeness", action="store_true", help="add colour-based ripeness / quality stage")
    g.add_argument("--color-model", help="k-NN model from train_color.py (implies --ripeness)")
    a = ap.parse_args()

    cal = load_calibration(a.calib) if a.calib else None
    if cal is None:
        print("[!] No --calib: using approximate phone intrinsics and NO distortion correction. "
              "Expect a few % extra error (see docs/MEASUREMENT_MODEL.md).")
    cfg = load_produce_config(a.config, a.produce)
    opt = Options(reference=a.reference, marker_mm=a.marker_mm, marker_id=a.marker_id,
                  card_mm=tuple(a.ref_size) if a.ref_size else (85.60, 53.98), geometry=a.geometry,
                  method=a.method, correction=a.correction, split_touching=a.split_touching,
                  white_balance=not a.no_wb)
    grader = None
    if a.ripeness or a.color_model:
        from fruitsizer.quality import grade_result, KNNColorModel   # stretch goal, imported on demand
        model = KNNColorModel.load(a.color_model) if a.color_model else None
        grader = lambda r: grade_result(r, cfg, model)               # noqa: E731
    os.makedirs(a.out, exist_ok=True)

    rows, failures = [], 0
    for p in collect(a.input):
        img = cv2.imread(p)
        if img is None:
            print(f"[skip] cannot read {p}")
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            mref = manual_reference(a, img, cal)
            res = measure_image(img, cal, cfg, opt, mref)
        except RuntimeError as e:
            print(f"[fail] {stem}: {e}")
            failures += 1
            continue
        res.produce = a.produce
        if grader:
            grader(res)
        s = res.summary()
        s.update(image=os.path.basename(p), produce=a.produce, units_in_json="mm")
        with open(os.path.join(a.out, f"{stem}_result.json"), "w") as fh:
            json.dump(s, fh, indent=2)
        ann, top = draw_original(res, a.units), draw_rectified(res, units=a.units)
        cv2.imwrite(os.path.join(a.out, f"{stem}_annotated.jpg"), ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(os.path.join(a.out, f"{stem}_topdown.jpg"), top, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(os.path.join(a.out, f"{stem}_panel.jpg"), panel(res, a.units), [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(os.path.join(a.out, f"{stem}_mask.png"),
                    np.clip(res.labels_in_image(), 0, 255).astype(np.uint8))
        for it in res.items:
            rows.append(row_for(os.path.basename(p), it, res, a.units))

        if a.compare_seg:
            other = "otsu" if a.method == "grabcut" else "grabcut"
            opt2 = Options(**{**opt.__dict__, "method": other})
            res2 = measure_image(img, cal, cfg, opt2, mref)
            res2.produce = a.produce
            if grader:
                grader(res2)
            pair = (res2, res) if other == "otsu" else (res, res2)
            cv2.imwrite(os.path.join(a.out, f"{stem}_seg_compare.jpg"), seg_compare(*pair), [cv2.IMWRITE_JPEG_QUALITY, 88])
            for it in res2.items:
                rows.append(row_for(os.path.basename(p), it, res2, a.units))

        hz = s["camera_height_mm"]
        print(f"{stem}: {len(res.items)} item(s), ref={res.ref.kind}, "
              f"camera height={'n/a' if hz is None else f'{hz:.0f} mm'}")
        for it in res.items:
            m = it.m
            f = 0.1 if a.units == "cm" else 1
            print(f"   #{it.id}: L={m.length_mm * f:7.2f}  W={m.width_mm * f:7.2f} {a.units}  "
                  f"eqD={m.equiv_diameter_mm * f:7.2f}  area={m.area_mm2 * f * f:8.1f} {a.units}2  "
                  f"{it.size_class:<11} {it.ripeness or ''}")
        if a.show:
            cv2.imshow("panel", cv2.resize(panel(res, a.units), None, fx=0.6, fy=0.6))
            if cv2.waitKey(0) == 27:
                break
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(a.out, "measurements.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {len(rows)} rows -> {os.path.join(a.out, 'measurements.csv')}"
              + (f"   ({failures} image(s) failed)" if failures else ""))
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
