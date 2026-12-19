"""Working demo - no photos needed.

Generates 6 fictional pilgrim cards / luggage tags under harsh synthetic
sunlight and shadow, runs the full pipeline on the folder and writes a
visual processing report.

    python demo.py                 # then open demo/output/report.html
    python demo.py --manual        # also try the manual-corner window
"""
import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_synthetic import make_sample  # noqa: E402
import main as cli  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manual", action="store_true", help="confirm corners by clicking")
    ap.add_argument("--ocr", action="store_true", help="optional, needs Tesseract")
    a = ap.parse_args()
    src = os.path.join(ROOT, "demo", "input")
    out = os.path.join(ROOT, "demo", "output")
    os.makedirs(src, exist_ok=True)
    rng = np.random.default_rng(2025)
    for i, kind in enumerate(["id", "tag", "id", "tag", "id", "tag"]):
        photo, _, _ = make_sample(rng, kind=kind)
        cv2.imwrite(os.path.join(src, f"demo_{i + 1}_{kind}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"generated 6 demo photos in {src}")
    args = [src, "--out", out, "--manual", "always" if a.manual else "never"]
    if a.ocr:
        args.append("--ocr")
    cli.main(args)
    print("\nOpen this file in a browser:", os.path.join(out, "report.html"))


if __name__ == "__main__":
    main()
