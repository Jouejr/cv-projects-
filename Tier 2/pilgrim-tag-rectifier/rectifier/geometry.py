"""Homography rectification (same idea as Project 1)."""
import cv2
import numpy as np

ID1_ASPECT = 85.6 / 54.0  # ISO/IEC 7810 ID-1 card (national ID, Nusuk card)


def order_points(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def rectify(img, quad, out_width=1000, aspect=None):
    """Warp the quad to a fronto-parallel rectangle.

    aspect=None  -> estimate from edge lengths (luggage tags vary)
    aspect=float -> force width/height (e.g. ID1_ASPECT for ID cards)
    Returns (warped, H).
    """
    tl, tr, br, bl = order_points(quad)
    wA, wB = np.linalg.norm(br - bl), np.linalg.norm(tr - tl)
    hA, hB = np.linalg.norm(tr - br), np.linalg.norm(tl - bl)
    est_aspect = max(wA, wB) / max(hA, hB, 1.0)
    if aspect is None:
        aspect = est_aspect
    W = int(out_width)
    Hh = int(round(W / aspect))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, Hh - 1], [0, Hh - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], np.float32), dst)
    warped = cv2.warpPerspective(img, H, (W, Hh), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, H
