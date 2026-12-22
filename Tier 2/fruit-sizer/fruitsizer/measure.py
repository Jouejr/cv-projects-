"""Metric shape measurements from a contour expressed in plane millimetres.

Parallax (height) correction
----------------------------
The homography is only exact for points ON the plane. A fruit's silhouette is
traced by rays grazing its widest section, which sits at height h above the
table. With the camera centre at height Z and nadir N (foot of the camera's
perpendicular on the plane), a point at height h whose true horizontal
position is P lands on the plane at
        P' = N + (P - N) * Z / (Z - h)
so every silhouette is magnified by Z/(Z-h).

Two corrections are implemented:
  "scale"    - invert that magnification about the nadir with h = width/2
               (good when the camera looks roughly straight down);
  "spheroid" - (default) photogrammetric model fit: the fruit is modelled as a
               spheroid/ellipsoid RESTING on the plane (semi-axes a, b horizontal,
               c = k*b vertical, k from the produce config). From the camera centre
               C the ellipsoid's silhouette cone is   Kc = (C^T Q C) Q - (Q C)(Q C)^T
               (Q = 4x4 quadric). Its trace on the plane z=0 is a conic; we solve
               for (cx, cy, a, b, yaw) so that conic passes through the measured
               plane silhouette (robust least squares on the Sampson distance).
               This also removes the elongation along the viewing direction that
               an oblique photo adds, which a pure scale cannot.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class Measurement:
    length_mm: float          # max Feret diameter
    width_mm: float           # min Feret diameter (caliper width)
    bbox_long_mm: float       # minimum-area (rotated) bounding box, long side
    bbox_short_mm: float      #                                    short side
    bbox_x_mm: float          # axis-aligned bounding box along the reference's x axis
    bbox_y_mm: float          #                                    along its y axis
    ellipse_major_mm: float
    ellipse_minor_mm: float
    area_mm2: float
    perimeter_mm: float
    equiv_diameter_mm: float
    circularity: float
    aspect_ratio: float
    volume_cm3: float         # ellipsoid estimate a*b*c (c = height_ratio*b)
    centroid_mm: tuple
    orientation_deg: float
    parallax_scale: float     # net size factor applied (1.0 = no correction)
    fit_rms_mm: float = float("nan")  # spheroid fit residual

    def as_dict(self):
        d = asdict(self)
        d["centroid_mm"] = [round(float(v), 2) for v in self.centroid_mm]
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}


def feret(points: np.ndarray):
    """Max & min Feret diameters (rotating calipers on the convex hull).
    Returns (max_len, max_pair, min_width, min_angle_deg)."""
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    if len(hull) < 3:
        return 0.0, (hull[0], hull[0]), 0.0, 0.0
    D = np.linalg.norm(hull[:, None, :] - hull[None, :, :], axis=2)
    i, j = np.unravel_index(np.argmax(D), D.shape)
    best_w, best_ang = np.inf, 0.0
    for k in range(len(hull)):
        a, b = hull[k], hull[(k + 1) % len(hull)]
        e = b - a
        n = np.linalg.norm(e)
        if n < 1e-9:
            continue
        normal = np.array([-e[1], e[0]]) / n
        w = np.max(np.abs((hull - a) @ normal))
        if w < best_w:
            best_w, best_ang = w, np.degrees(np.arctan2(e[1], e[0]))
    return float(D[i, j]), (hull[i], hull[j]), float(best_w), float(best_ang)


def parallax_correct(pts_mm: np.ndarray, cam_height: float, nadir: np.ndarray, iters: int = 3):
    pts = pts_mm.copy()
    scale = 1.0
    for _ in range(iters):
        _, _, w, _ = feret(pts)
        h = 0.5 * w
        scale = (cam_height - h) / cam_height
        pts = nadir + (pts_mm - nadir) * scale
    return pts, float(scale)


def ellipsoid_quadric(cx, cy, a, b, c, yaw):
    """World frame: z into the table, so a resting ellipsoid has its centre at z = -c."""
    ca, sa = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.diag([a, b, c])
    T[:3, 3] = [cx, cy, -c]
    Ti = np.linalg.inv(T)
    return Ti.T @ np.diag([1.0, 1.0, 1.0, -1.0]) @ Ti


def silhouette_conic(Q, C):
    """Trace on z=0 of the cone of rays from C tangent to quadric Q (3x3, on (x,y,1))."""
    Ch = np.append(C, 1.0)
    QC = Q @ Ch
    Kc = (Ch @ QC) * Q - np.outer(QC, QC)
    idx = [0, 1, 3]
    return Kc[np.ix_(idx, idx)]


def fit_resting_spheroid(pts_mm, cam_center, height_ratio=1.0, init=None):
    """Returns (cx, cy, a, b, yaw, rms_mm) of the resting ellipsoid whose silhouette
    from cam_center best matches the plane contour pts_mm."""
    from scipy.optimize import least_squares
    C = np.array([cam_center[0], cam_center[1], -abs(cam_center[2])])   # camera above the table
    P = pts_mm.reshape(-1, 2)
    if len(P) > 240:
        P = P[np.linspace(0, len(P) - 1, 240).astype(int)]
    Ph = np.hstack([P, np.ones((len(P), 1))])
    if init is None:
        (ex, ey), (ea, eb), ang = cv2.fitEllipse(P.astype(np.float32))
        init = (ex, ey, max(ea, eb) / 2, min(ea, eb) / 2, np.radians(ang + (90 if eb > ea else 0)))

    def resid(x):
        cx, cy, a, b, yaw = x
        A = silhouette_conic(ellipsoid_quadric(cx, cy, a, b, height_ratio * b, yaw), C)
        f = np.einsum("ij,jk,ik->i", Ph, A, Ph)
        g = 2 * (Ph @ A.T)[:, :2]
        return f / (np.linalg.norm(g, axis=1) + 1e-12)

    x0 = np.array(init, np.float64)
    lo = [-np.inf, -np.inf, 1.0, 1.0, -np.inf]
    r = least_squares(resid, x0, loss="soft_l1", f_scale=0.5, bounds=(lo, np.inf), x_scale="jac", max_nfev=200)
    cx, cy, a, b, yaw = r.x
    if b > a:
        a, b, yaw = b, a, yaw + np.pi / 2
    return cx, cy, a, b, yaw % np.pi, float(np.sqrt(np.mean(r.fun ** 2)))


def _ellipse_points(cx, cy, a, b, yaw, n=180):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ca, sa = np.cos(yaw), np.sin(yaw)
    x, y = a * np.cos(t), b * np.sin(t)
    return np.stack([cx + ca * x - sa * y, cy + sa * x + ca * y], 1)


def measure_contour(pts_mm: np.ndarray, cam_center: np.ndarray | None = None,
                    correction: str = "spheroid", height_ratio: float = 1.0):
    """correction: 'spheroid' | 'scale' | 'none'. Returns (Measurement, corrected outline mm, fit_rms)."""
    raw = pts_mm.reshape(-1, 2).astype(np.float64)
    pts, scale, fit_rms = raw, 1.0, float("nan")
    have_pose = cam_center is not None and cam_center[2] > 0
    if have_pose and correction in ("scale", "spheroid"):
        pts, scale = parallax_correct(raw, float(cam_center[2]), cam_center[:2])
    if have_pose and correction == "spheroid":
        (ex, ey), (ea, eb), ang = cv2.fitEllipse(pts.astype(np.float32))
        init = (ex, ey, max(ea, eb) / 2, min(ea, eb) / 2, np.radians(ang + (90 if eb > ea else 0)))
        try:
            cx, cy, a, b, yaw, fit_rms = fit_resting_spheroid(raw, cam_center, height_ratio, init)
            if 0.5 < a / (init[2] + 1e-9) < 1.5 and 0.5 < b / (init[3] + 1e-9) < 1.5:
                pts = _ellipse_points(cx, cy, a, b, yaw)   # outline = fitted footprint
                scale = float(np.sqrt(a * b / (init[2] * init[3] + 1e-9))) * scale
            else:
                fit_rms = float("nan")
        except Exception:
            fit_rms = float("nan")
    L, pair, W, ang = feret(pts)
    c32 = pts.astype(np.float32).reshape(-1, 1, 2)
    area = float(cv2.contourArea(c32))
    per = float(cv2.arcLength(c32, True))
    M = cv2.moments(c32)
    cx, cy = (M["m10"] / M["m00"], M["m01"] / M["m00"]) if M["m00"] else tuple(pts.mean(0))
    if len(pts) >= 5:
        (_, _), (ea, eb), eang = cv2.fitEllipse(c32)
        emaj, emin = max(ea, eb), min(ea, eb)
    else:
        emaj, emin, eang = L, W, 0.0
    orient = float(np.degrees(np.arctan2(*(pair[1] - pair[0])[::-1]))) % 180
    a, b = L / 2, W / 2
    vol = 4.0 / 3.0 * np.pi * a * b * (height_ratio * b) / 1000.0  # mm^3 -> cm^3
    (_, _), (rw, rh), _ = cv2.minAreaRect(c32)
    bx, by = pts.max(0) - pts.min(0)
    m = Measurement(
        length_mm=L, width_mm=W, bbox_long_mm=float(max(rw, rh)), bbox_short_mm=float(min(rw, rh)),
        bbox_x_mm=float(bx), bbox_y_mm=float(by), ellipse_major_mm=float(emaj), ellipse_minor_mm=float(emin),
        area_mm2=area, perimeter_mm=per, equiv_diameter_mm=float(np.sqrt(4 * area / np.pi)),
        circularity=float(4 * np.pi * area / per ** 2) if per else 0.0,
        aspect_ratio=float(L / W) if W else 0.0, volume_cm3=float(vol),
        centroid_mm=(float(cx), float(cy)), orientation_deg=orient, parallax_scale=scale, fit_rms_mm=fit_rms)
    return m, pts, fit_rms
