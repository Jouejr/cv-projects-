"""CORE measurement pipeline (no colour grading here - see fruitsizer.quality).

photo -> undistort -> reference (+ pose) -> plane mapping (homography or scale-only)
      -> metric top-down image -> segmentation (Otsu | GrabCut) + morphology
      -> contours -> back-projection to mm -> height correction -> measurements
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import Calibration, approximate_calibration
from .reference import build_reference, Reference, to_scale_only
from .segmentation import segment, white_balance_from_background
from .measure import measure_contour, Measurement
from .config import size_class


@dataclass
class Options:
    reference: str = "auto"        # auto | aruco | card   (ignored when manual_ref is given)
    marker_mm: float = 50.0
    marker_id: int | None = None
    card_mm: tuple = (85.60, 53.98)  # used by --reference card (default: ISO ID-1 card)
    marker_margin_mm: float = 14.0   # white border around the printed marker (excluded)
    geometry: str = "homography"   # homography | scale   (scale = naive single px/mm factor)
    method: str = "grabcut"        # otsu | grabcut
    correction: str = "spheroid"   # spheroid | scale | none  (fruit-height / parallax handling)
    split_touching: bool = False
    white_balance: bool = True
    max_extent_mm: float = 600.0
    max_canvas_px: int = 4000


@dataclass
class Item:
    id: int
    label: int                    # label value in Result.labels
    m: Measurement
    size_class: str
    mass_g: float | None
    contour_mm_raw: np.ndarray = field(repr=False)   # silhouette on the plane (before height correction)
    contour_mm: np.ndarray = field(repr=False)       # after correction
    # stretch goal (filled only by fruitsizer.quality.grade_result)
    ripeness: str | None = None
    color: object = None

    def as_dict(self):
        d = {"id": self.id, "size_class": self.size_class,
             "est_mass_g": None if self.mass_g is None else round(self.mass_g, 1)}
        d.update(self.m.as_dict())
        if self.ripeness is not None:
            d["ripeness"] = self.ripeness
            d["color"] = self.color.as_dict()
        return d


@dataclass
class Result:
    items: list
    ref: Reference
    calibration_approx: bool
    rectified: np.ndarray          # metric top-down image (white-balanced)
    rect_T: np.ndarray             # plane mm -> rectified px
    px_per_mm: float               # rectified resolution
    labels: np.ndarray             # int32 label image in the rectified frame (0 = background)
    raw_mask: np.ndarray           # Otsu mask before GrabCut/filters (for visualisation)
    undistorted: np.ndarray
    original: np.ndarray
    opt: Options
    produce: str = "generic"

    @property
    def mask(self) -> np.ndarray:
        return (self.labels > 0).astype(np.uint8) * 255

    def labels_in_image(self) -> np.ndarray:
        """Back-project the label image into the (undistorted) photo."""
        h, w = self.undistorted.shape[:2]
        M = self.rect_T @ self.ref.H
        return cv2.warpPerspective(self.labels.astype(np.float32), np.linalg.inv(M), (w, h),
                                   flags=cv2.INTER_NEAREST).astype(np.int32)

    def summary(self):
        return {
            "reference": self.ref.kind,
            "geometry": self.opt.geometry,
            "segmentation": self.opt.method,
            "height_correction": self.opt.correction,
            "reference_px_per_mm": round(self.ref.px_per_mm, 3),
            "camera_height_mm": None if self.ref.camera_height_mm is None else round(self.ref.camera_height_mm, 1),
            "pose_reproj_err_px": None if np.isnan(self.ref.reproj_err_px) else round(self.ref.reproj_err_px, 3),
            "calibration": "approximate (no file)" if self.calibration_approx else "chessboard",
            "rectified_px_per_mm": round(self.px_per_mm, 3),
            "count": len(self.items),
            "items": [it.as_dict() for it in self.items],
        }


def _rectify_transform(img_shape, ref: Reference, opt: Options):
    h, w = img_shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
    wc = cv2.perspectiveTransform(corners, ref.H).reshape(-1, 2)
    c = ref.world_pts.mean(0)
    E = opt.max_extent_mm
    lo = np.clip(wc.min(0), c - E, c + E)
    hi = np.clip(wc.max(0), c - E, c + E)
    ppm = float(np.clip(ref.px_per_mm, 2.0, 8.0))
    size = (hi - lo) * ppm
    if size.max() > opt.max_canvas_px:
        ppm *= opt.max_canvas_px / size.max()
    W, Hh = int(np.ceil((hi[0] - lo[0]) * ppm)), int(np.ceil((hi[1] - lo[1]) * ppm))
    T = np.array([[ppm, 0, -lo[0] * ppm], [0, ppm, -lo[1] * ppm], [0, 0, 1]], np.float64)
    return T, ppm, (W, Hh)


def measure_image(img: np.ndarray, cal: Calibration | None, produce_cfg: dict,
                  opt: Options = Options(), manual_ref: Reference | None = None) -> Result:
    """manual_ref: a Reference built from user-clicked points (ruler / rectangle).
    Its pixel coordinates must refer to the UNDISTORTED image (use undistort_points)."""
    h, w = img.shape[:2]
    cal = approximate_calibration(w, h) if cal is None else cal.scaled_to(w, h)
    und = cal.undistort(img)

    ref = manual_ref if manual_ref is not None else \
        build_reference(und, cal.K, opt.reference, opt.marker_mm, opt.marker_id, opt.card_mm)
    if opt.geometry == "scale" and ref.kind != "ruler":
        ref = to_scale_only(ref)
    if ref.kind == "ruler" or ref.kind.endswith("scale-only"):
        opt = Options(**{**opt.__dict__, "geometry": "scale"})
    correction = opt.correction if ref.cam_center is not None else "none"

    T, ppm, (W, Hh) = _rectify_transform(und.shape, ref, opt)
    M = T @ ref.H
    rect = cv2.warpPerspective(und, M, (W, Hh), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, Hh), flags=cv2.INTER_NEAREST) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    # reference (+ its white border) is excluded from segmentation
    excl = np.zeros((Hh, W), np.uint8)
    margin = opt.marker_margin_mm if ref.kind.startswith("aruco") else 3.0
    poly = cv2.perspectiveTransform(ref.polygon_mm(margin).reshape(-1, 1, 2), T).reshape(-1, 2)
    cv2.fillPoly(excl, [np.round(poly).astype(np.int32)], 255)
    excl = excl > 0
    # support-surface colour sample: ring 5..25 mm outside the reference
    ring = np.zeros((Hh, W), np.uint8)
    for mm, val in ((margin + 25, 255), (margin + 5, 0)):
        p = cv2.perspectiveTransform(ref.polygon_mm(mm).reshape(-1, 1, 2), T).reshape(-1, 2)
        cv2.fillPoly(ring, [np.round(p).astype(np.int32)], val)
    ring = (ring > 0) & valid

    if opt.white_balance:
        rect = white_balance_from_background(rect, ring if ring.sum() > 200 else valid & ~excl)

    labels, _, raw = segment(rect, valid, ppm, opt.method, exclude=excl,
                             min_area_mm2=produce_cfg.get("min_area_mm2", 80), split=opt.split_touching,
                             bg_sample=ring)

    Tinv = np.linalg.inv(T)
    items = []
    for lab_id in range(1, labels.max() + 1):
        mask = (labels == lab_id).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        # findContours runs through boundary-pixel centres: push out by half a pixel
        v = c - c.mean(0)
        c = c + v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9) * 0.5
        c_mm = cv2.perspectiveTransform(c.reshape(-1, 1, 2), Tinv).reshape(-1, 2)
        m, c_corr, _ = measure_contour(c_mm, ref.cam_center, correction,
                                       produce_cfg.get("height_ratio", 1.0))
        dens = produce_cfg.get("density_g_cm3")
        items.append(Item(0, lab_id, m, size_class(m, produce_cfg),
                          None if dens is None else m.volume_cm3 * dens, c_mm, c_corr))

    items.sort(key=lambda it: (it.m.centroid_mm[0], it.m.centroid_mm[1]))
    for i, it in enumerate(items, 1):
        it.id = i
    return Result(items, ref, cal.approximate, rect, T, ppm, labels, raw, und, img, opt)
