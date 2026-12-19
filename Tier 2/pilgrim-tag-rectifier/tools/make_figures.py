"""Report figures: every pipeline stage for one image, side by side.

    python tools/make_figures.py data/synthetic/test/syn_002_tag.jpg
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rectifier.pipeline import process, draw_quad  # noqa: E402


def label(img, text, h=300):
    im = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
    bar = np.full((34, im.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return np.vstack([bar, im])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    img = cv2.imread(a.image)
    r = process(img, manual="never")
    st = r["stages"]
    panels = [label(draw_quad(img, r["quad"]), "1. detected corners"),
              label(r["warped"], "2. homography"),
              label(st["1_white_balance"], "3. white balance"),
              label(st["2a_light_field"], "4. light field"),
              label(st["2b_shading_corrected"], "5. shading corrected"),
              label(r["corrected"], "6. denoise+stretch+CLAHE")]
    # two rows; pad to equal width
    rows = [np.hstack(panels[:3]), np.hstack(panels[3:])]
    W = max(x.shape[1] for x in rows)
    rows = [cv2.copyMakeBorder(x, 0, 8, 0, W - x.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in rows]
    name = os.path.splitext(os.path.basename(a.image))[0]
    path = os.path.join(a.out, f"stages_{name}.jpg")
    cv2.imwrite(path, np.vstack(rows))
    print("saved", path)


if __name__ == "__main__":
    main()
