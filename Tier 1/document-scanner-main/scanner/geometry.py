"""Geometry: corner ordering, homography estimation (DLT) and output size.

Lecture 6: a page is a plane, so any two photos of it are related by ONE
homography H (8 DoF, needs 4 point pairs).
"""
import numpy as np


def order_corners(pts):
    """Return the 4 corners as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)            # x + y: smallest = TL, largest = BR
    d = np.diff(pts, axis=1).ravel()  # y - x: smallest = TR, largest = BL
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _normalize(pts):
    """Hartley normalization: centre the points and scale mean distance to sqrt(2)."""
    c = pts.mean(axis=0)
    dist = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / dist if dist > 0 else 1.0
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    pts_h = np.column_stack([pts, np.ones(len(pts))])
    return (T @ pts_h.T).T, T


def homography_dlt(src, dst):
    """Estimate H with dst ~ H @ src from >= 4 point pairs (normalized DLT).

    Each pair gives 2 linear equations in the 9 entries of H; the solution is
    the right singular vector with the smallest singular value. H is defined
    only up to scale, so we fix h9 = 1 at the end.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4:
        raise ValueError("A homography needs at least 4 correspondences")
    s_n, Ts = _normalize(src)
    d_n, Td = _normalize(dst)
    rows = []
    for (x, y, _), (u, v, _) in zip(s_n, d_n):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(rows))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply_homography(H, pts):
    """Map Nx2 points through H, including the division by w."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ph = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return ph[:, :2] / ph[:, 2:3]


A4_RATIO = 297 / 210      # height / width
ID1_RATIO = 53.98 / 85.6  # ID card, height / width (landscape)


def output_size(corners, paper="auto"):
    """Choose (width, height) of the rectified scan.

    'auto' uses the longest opposite edges of the detected quad; 'a4' and 'id'
    keep the measured width and force the real-world aspect ratio, which
    removes the foreshortening that edge lengths alone cannot undo.
    """
    tl, tr, br, bl = order_corners(corners)
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if paper == "a4":
        if w > h:   # landscape page
            h = w / A4_RATIO
        else:
            h = w * A4_RATIO
    elif paper == "id":
        if w > h:
            h = w * ID1_RATIO
        else:
            h = w / ID1_RATIO
    return int(round(w)), int(round(h))


def is_reasonable_quad(quad, img_area, min_frac=0.15):
    """Convex, big enough, and no interior angle that is absurdly sharp."""
    import cv2
    q = order_corners(quad)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    if cv2.contourArea(q) < min_frac * img_area:
        return False
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        if not 40 <= ang <= 140:
            return False
    return True
