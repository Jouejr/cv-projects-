"""Measure corner accuracy on images with ground truth.

Reports, per image, the mean corner error in pixels and a pass/fail at a
tolerance (default 10 px). Use it on the synthetic set, or on your own photos
after labelling corners with: python scan.py photo.jpg --manual
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scanner.detect import detect_page
from scanner.geometry import order_corners


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="samples")
    ap.add_argument("--tol", type=float, default=10.0)
    args = ap.parse_args()
    folder = Path(args.folder)
    truth = json.loads((folder / "ground_truth.json").read_text())

    rows, ok = [], 0
    for name, gt in truth.items():
        img = cv2.imread(str(folder / name))
        pred, method = detect_page(img)
        if pred is None:
            rows.append((name, method, float("nan"), "FAIL"))
            continue
        err = np.linalg.norm(order_corners(pred) - order_corners(gt), axis=1).mean()
        passed = err <= args.tol
        ok += passed
        rows.append((name, method, err, "ok" if passed else "FAIL"))

    print(f"{'image':22s} {'method':8s} {'mean err px':>11s}  result")
    for name, m, e, r in rows:
        print(f"{name:22s} {m:8s} {e:11.2f}  {r}")
    print(f"\nDetection rate (err <= {args.tol:g} px): {ok}/{len(rows)} = {100 * ok / len(rows):.0f}%")


if __name__ == "__main__":
    main()
