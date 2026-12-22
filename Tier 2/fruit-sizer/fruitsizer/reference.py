"""Reference-object detection, plane homography and camera pose.

World frame = the support plane (table), in millimetres:
  origin at the reference's top-left corner, +x along its top edge,
  +y along its left edge, +z pointing up towards the camera.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50
ID1_CARD_MM = (85.60, 53.98)  # ISO/IEC 7810 ID-1 (bank / student ID card)


@dataclass
class Reference:
    kind: str                 # "aruco" | "card"
    image_pts: np.ndarray     # (4,2) pixel corners, TL TR BR BL (in the undistorted image)
    world_pts: np.ndarray     # (4,2) same corners in mm on the plane
    H: np.ndarray             # 3x3 homography: image px -> plane mm
    px_per_mm: float          # mean image resolution at the reference
    # camera pose (needs intrinsics)
    cam_center: np.ndarray | None = None   # (3,) camera centre in world mm
    reproj_err_px: float = float("nan")

    @property
    def camera_height_mm(self) -> float | None:
        return None if self.cam_center is None else float(self.cam_center[2])

    @property
    def nadir_mm(self) -> np.ndarray | None:
        """Foot of the perpendicular from the camera centre onto the plane."""
        return None if self.cam_center is None else self.cam_center[:2].copy()

    band_mm: float = 30.0      # physical width of a ruler (for masking it out)

    def polygon_mm(self, margin_mm: float = 0.0) -> np.ndarray:
        if len(self.world_pts) == 2:          # ruler: a band around the measured segment
            p, q = self.world_pts
            u = (q - p) / (np.linalg.norm(q - p) + 1e-9)
            n = np.array([-u[1], u[0]])
            # the clicked marks lie on one edge of the ruler; we don't know which side its
            # body is on, so mask a band of the full ruler width on BOTH sides
            e, w = 40.0 + margin_mm, self.band_mm + margin_mm
            return np.array([p - u * e - n * w, q + u * e - n * w, q + u * e + n * w, p - u * e + n * w])
        c = self.world_pts.mean(axis=0)
        v = self.world_pts - c
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return self.world_pts + v / n * margin_mm * np.sqrt(2)


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Return TL, TR, BR, BL (image orientation)."""
    pts = pts.reshape(4, 2).astype(np.float64)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                 # clockwise in image coords, starting near -180deg
    tl = np.argmin(pts.sum(axis=1))
    return np.roll(pts, -tl, axis=0)


def detect_aruco(gray: np.ndarray, marker_mm: float, marker_id: int | None = None):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return None
    best = None
    for c, i in zip(corners, ids.ravel()):
        if marker_id is not None and i != marker_id:
            continue
        area = cv2.contourArea(c.astype(np.float32))
        if best is None or area > best[0]:
            best = (area, c.reshape(4, 2))
    if best is None:
        return None
    pts = best[1].astype(np.float64)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    pts = cv2.cornerSubPix(gray, pts.astype(np.float32).reshape(-1, 1, 2), (5, 5), (-1, -1), crit).reshape(4, 2)
    # ArUco already returns TL,TR,BR,BL in the marker's own frame -> the marker
    # defines the world axes regardless of how the photo is rotated.
    world = np.array([[0, 0], [marker_mm, 0], [marker_mm, marker_mm], [0, marker_mm]], np.float64)
    return "aruco", pts.astype(np.float64), world


def metric_aspect(quad: np.ndarray, K: np.ndarray | None) -> float:
    """True long/short ratio of the rectangle seen as `quad` (TL,TR,BR,BL).
    With intrinsics K the perspective is undone exactly (Zhang & He, 'whiteboard
    scanning'): for H mapping the unit square to the image, H = s K [r1*w  r2*h  t],
    so |K^-1 h1| / |K^-1 h2| = w / h. Without K: ratio of mean opposite side lengths."""
    if K is not None:
        sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)
        H = cv2.getPerspectiveTransform(sq.astype(np.float32), quad.astype(np.float32))
        Ki = np.linalg.inv(K)
        r = np.linalg.norm(Ki @ H[:, 0]) / np.linalg.norm(Ki @ H[:, 1])
    else:
        s = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
        r = (s[0] + s[2]) / (s[1] + s[3])
    return max(r, 1 / r)


def detect_card(img: np.ndarray, card_mm=ID1_CARD_MM, K: np.ndarray | None = None, aspect_tol=None):
    """Find the convex quadrilateral whose TRUE aspect ratio best matches the card.
    Other rectangles in view (the paper sheet, a phone, a book) are rejected because
    their metric aspect ratio differs (e.g. A4/A3 = 1.414 vs ID-1 = 1.586)."""
    if aspect_tol is None:
        aspect_tol = 0.05 if K is not None else 0.20
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    target = max(card_mm) / min(card_mm)
    best = None
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 0.002 * w * h or a > 0.6 * w * h:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        q = _order_corners(approx)
        err = abs(metric_aspect(q, K) - target) / target
        if err > aspect_tol:
            continue
        if best is None or err < best[0] - 0.01 or (abs(err - best[0]) <= 0.01 and a > best[1]):
            best = (err, a, q)
    if best is None:
        return None
    q = best[2]
    # sub-pixel corner refinement on the edge contour
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    q = cv2.cornerSubPix(gray, q.astype(np.float32).reshape(-1, 1, 2), (7, 7), (-1, -1), crit).reshape(4, 2).astype(np.float64)
    s = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    L, S = max(card_mm), min(card_mm)
    if s[0] + s[2] >= s[1] + s[3]:   # top/bottom edges are the long ones
        world = np.array([[0, 0], [L, 0], [L, S], [0, S]], np.float64)
    else:
        world = np.array([[0, 0], [S, 0], [S, L], [0, L]], np.float64)
    return "card", q, world


def build_reference(img: np.ndarray, K: np.ndarray | None, mode: str = "auto",
                    marker_mm: float = 50.0, marker_id: int | None = None,
                    card_mm=ID1_CARD_MM) -> Reference:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = None
    if mode in ("auto", "aruco"):
        found = detect_aruco(gray, marker_mm, marker_id)
    if found is None and mode in ("auto", "card"):
        found = detect_card(img, card_mm, K)
    if found is None:
        raise RuntimeError("Reference object not found (ArUco marker or ID-1 card). "
                           "Make sure it is fully visible, flat and not glare-washed.")
    kind, img_pts, world = found
    return finalize_reference(kind, img_pts, world, K, marker_mm)


def finalize_reference(kind, img_pts, world, K, marker_mm=50.0) -> Reference:
    """Homography image->plane from 4 point correspondences, + camera pose if K is known."""
    img_pts = np.asarray(img_pts, np.float64).reshape(4, 2)
    world = np.asarray(world, np.float64).reshape(4, 2)
    H, _ = cv2.findHomography(img_pts, world)
    side_px = np.linalg.norm(np.roll(img_pts, -1, axis=0) - img_pts, axis=1)
    side_mm = np.linalg.norm(np.roll(world, -1, axis=0) - world, axis=1)
    ref = Reference(kind, img_pts, world, H, float(np.mean(side_px / side_mm)))

    if K is not None:
        obj = np.hstack([world, np.zeros((4, 1))]).astype(np.float64)
        flag = cv2.SOLVEPNP_IPPE_SQUARE if kind == "aruco" else cv2.SOLVEPNP_IPPE
        if kind == "aruco":   # IPPE_SQUARE needs the canonical centred square
            m = marker_mm / 2
            obj = np.array([[-m, m, 0], [m, m, 0], [m, -m, 0], [-m, -m, 0]], np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img_pts, K, None, flags=flag)
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            C = (-R.T @ tvec).ravel()
            if kind == "aruco":
                # canonical frame has +y up and origin at the centre -> convert to ours
                C = np.array([C[0] + marker_mm / 2, marker_mm / 2 - C[1], C[2]])
            if C[2] < 0:
                C[2] = -C[2]
            proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
            ref.cam_center = C
            ref.reproj_err_px = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - img_pts) ** 2, axis=1))))
    return ref


def reference_from_corners(corners_px, width_mm: float, height_mm: float, K=None) -> Reference:
    """Any rectangle of known size (card, tile, sheet of paper) whose 4 corners the
    user clicked / typed. Corners in any order; the longer side is matched to the
    longer real dimension."""
    q = _order_corners(np.asarray(corners_px, np.float64))
    s = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    L, S = max(width_mm, height_mm), min(width_mm, height_mm)
    if s[0] + s[2] >= s[1] + s[3]:
        world = np.array([[0, 0], [L, 0], [L, S], [0, S]], np.float64)
    else:
        world = np.array([[0, 0], [S, 0], [S, L], [0, L]], np.float64)
    return finalize_reference("rect", q, world, K)


def reference_from_ruler(p1, p2, length_mm: float, band_mm: float = 30.0) -> Reference:
    """Two points on a ruler a known distance apart (e.g. the 0 and 100 mm marks).
    Gives a single uniform scale only: it assumes the camera looks straight down
    (image plane parallel to the table). No homography, no pose."""
    p1, p2 = np.asarray(p1, np.float64), np.asarray(p2, np.float64)
    s = np.linalg.norm(p2 - p1) / length_mm               # px per mm
    H = np.array([[1 / s, 0, -p1[0] / s], [0, 1 / s, -p1[1] / s], [0, 0, 1]])
    world = np.array([[0, 0], (p2 - p1) / s])
    ref = Reference("ruler", np.array([p1, p2]), world, H, float(s))
    ref.band_mm = band_mm
    return ref


def to_scale_only(ref: Reference) -> Reference:
    """Naive 'ruler-style' model for ANY reference: one uniform px->mm factor taken at
    the reference, no perspective correction, no pose. Used to show WHY the
    homography is needed (see docs/MEASUREMENT_MODEL.md)."""
    s = ref.px_per_mm
    o = ref.image_pts[0]
    H = np.array([[1 / s, 0, -o[0] / s], [0, 1 / s, -o[1] / s], [0, 0, 1]])
    world = (ref.image_pts - o) / s
    out = Reference(ref.kind + "+scale-only", ref.image_pts.copy(), world, H, s)
    out.band_mm = ref.band_mm
    return out
