#!/usr/bin/env python3
"""One-time camera calibration from 15-25 photos of the printed chessboard.

  python calibrate.py calib_photos/ --cols 9 --rows 6 --square-mm 25 --out calib/phone.npz

--cols/--rows are INNER corners (the printed board from make_targets.py is 10x7 squares = 9x6 inner).
Measure one printed square with a ruler and pass the real value to --square-mm.
Use the SAME phone, SAME lens (1x), focus not locked to macro, no zoom - and keep using
those settings for the measurement photos.
"""
import argparse
import os

import numpy as np

from fruitsizer.calibration import calibrate_from_folder, save_calibration


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--out", default="calib/camera.npz")
    a = ap.parse_args()
    cal = calibrate_from_folder(a.folder, (a.cols, a.rows), a.square_mm)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save_calibration(a.out, cal)
    np.set_printoptions(precision=3, suppress=True)
    print(f"\nRMS reprojection error: {cal.rms:.3f} px  (good: < 0.5, acceptable: < 1.0)")
    print(f"Image size: {cal.image_size}")
    print("K =\n", cal.K)
    print("dist =", cal.dist.ravel())
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
