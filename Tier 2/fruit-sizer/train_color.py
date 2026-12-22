#!/usr/bin/env python3
"""STRETCH GOAL - train the optional k-NN ripeness model from your own labelled photos.

  python train_color.py my_photos/ --gt my_photos/gt.csv --produce tomato --calib calib/phone.npz \
                        --out models/tomato_knn.json
  python measure.py new_photos/ --produce tomato --color-model models/tomato_knn.json

gt.csv needs: image, item, stage  (+ cx_mm, cy_mm, or items numbered left-to-right).
Prints leave-one-out accuracy for the k-NN and for the rule-based stager, so you
can report which one is better on real data.
"""
import argparse
import os

import cv2
import numpy as np

from evaluate import read_gt, match
from fruitsizer import measure_image, Options, load_calibration, load_produce_config
from fruitsizer.quality import KNNColorModel, grade_result

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--gt")
    ap.add_argument("--produce", default="generic")
    ap.add_argument("--config", default=os.path.join(HERE, "config", "produce.json"))
    ap.add_argument("--calib")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="models/color_knn.json")
    a = ap.parse_args()

    gt = read_gt(a.gt or os.path.join(a.folder, "gt.csv"))
    cal = load_calibration(a.calib) if a.calib else None
    cfg = load_produce_config(a.config, a.produce)
    X, y, rule = [], [], []
    for name, gts in sorted(gt.items()):
        img = cv2.imread(os.path.join(a.folder, name))
        if img is None:
            continue
        try:
            res = measure_image(img, cal, cfg, Options())
            grade_result(res, cfg)
        except RuntimeError as e:
            print(f"[skip] {name}: {e}")
            continue
        for p, g in match(res, gts):
            if g.get("stage"):
                X.append(p.color.vector()); y.append(g["stage"]); rule.append(p.ripeness)
    if len(X) < 2 * a.k:
        raise SystemExit(f"Only {len(X)} labelled fruit found - label more data.")
    X = np.array(X)
    loo = []
    for i in range(len(X)):
        m = KNNColorModel(np.delete(X, i, 0), y[:i] + y[i + 1:], a.k)
        loo.append(m.predict_vec(X[i]) == y[i])
    print(f"{len(X)} labelled fruit, {len(set(y))} classes")
    print(f"  rule-based accuracy : {100 * np.mean([r == t for r, t in zip(rule, y)]):.1f}%")
    print(f"  k-NN (k={a.k}) LOO acc: {100 * np.mean(loo):.1f}%")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    KNNColorModel(X, y, a.k).save(a.out)
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
