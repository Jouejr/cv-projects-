"""One-time camera calibration (chessboard) + loading/saving the intrinsics."""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Calibration:
    K: np.ndarray            # 3x3 camera matrix
    dist: np.ndarray         # distortion coefficients (1xN)
    image_size: tuple        # (w, h) the calibration was done at
    rms: float = float("nan")
    approximate: bool = False

    def scaled_to(self, w: int, h: int) -> "Calibration":
        """Rescale K if the measurement photo has a different resolution
        (same camera, same aspect ratio, e.g. a downscaled copy)."""
        cw, ch = self.image_size
        if (cw, ch) == (w, h):
            return self
        sx, sy = w / cw, h / ch
        K = self.K.copy()
        K[0, 0] *= sx; K[0, 2] *= sx
        K[1, 1] *= sy; K[1, 2] *= sy
        return Calibration(K, self.dist, (w, h), self.rms, self.approximate)

    def undistort_points(self, pts) -> np.ndarray:
        """Map pixel coordinates clicked on the ORIGINAL photo into the undistorted image."""
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        if self.dist is None or not np.any(self.dist):
            return pts.reshape(-1, 2)
        return cv2.undistortPoints(pts, self.K, self.dist, P=self.K).reshape(-1, 2)

    def undistort(self, img: np.ndarray) -> np.ndarray:
        if self.dist is None or not np.any(self.dist):
            return img
        return cv2.undistort(img, self.K, self.dist)


def approximate_calibration(w: int, h: int) -> Calibration:
    """Fallback when no calibration file is given: typical phone camera
    (~70 deg horizontal FOV), principal point at the centre, no distortion."""
    f = 0.5 * max(w, h) / np.tan(np.radians(35))  # ~0.71 * max(w, h)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
    return Calibration(K, np.zeros((1, 5)), (w, h), approximate=True)


def save_calibration(path: str, cal: Calibration) -> None:
    np.savez(path, K=cal.K, dist=cal.dist, image_size=np.array(cal.image_size), rms=cal.rms)


def load_calibration(path: str) -> Calibration:
    d = np.load(path)
    return Calibration(d["K"], d["dist"], tuple(int(v) for v in d["image_size"]), float(d["rms"]))


def find_chessboard(gray: np.ndarray, pattern: tuple[int, int]):
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if ok:
        return corners
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)


def calibrate_from_folder(folder: str, pattern=(9, 6), square_mm=25.0, verbose=True) -> Calibration:
    """pattern = number of INNER corners (cols, rows)."""
    paths = sorted(p for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
                   for p in glob.glob(os.path.join(folder, ext)))
    if not paths:
        raise FileNotFoundError(f"No images in {folder}")
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm

    obj_pts, img_pts, size = [], [], None
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = gray.shape[::-1]
        elif gray.shape[::-1] != size:
            if verbose:
                print(f"  skip {os.path.basename(p)}: different resolution")
            continue
        c = find_chessboard(gray, pattern)
        if verbose:
            print(f"  {'OK  ' if c is not None else 'FAIL'} {os.path.basename(p)}")
        if c is not None:
            obj_pts.append(objp)
            img_pts.append(c)
    if len(obj_pts) < 5:
        raise RuntimeError(f"Only {len(obj_pts)} usable chessboard views; need >= 5 (aim for 15-25).")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return Calibration(K, dist, size, float(rms))
