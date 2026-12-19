"""Single-frame lane detection. Every step is a plain, inspectable operation.

grayscale + blur -> Canny -> trapezoid ROI mask -> HoughLinesP
-> slope-based left/right split -> weighted line fit per side.

Lines are stored as x = a*y + b (x as a function of y), because lane
markings are close to vertical in the image: y = m*x + c would blow up.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Params:
    # ROI trapezoid as fractions of width / height (bottom-left, top-left, top-right, bottom-right)
    roi: tuple = ((0.0, 0.95), (0.40, 0.62), (0.60, 0.62), (1.0, 0.95))
    horizon: float = 0.63          # top of the drawn lane area (fraction of height)
    blur: int = 5                  # Gaussian kernel
    canny_sigma: float = 0.33      # thresholds from ROI median (T_high ~ 2-3 x T_low)
    hough_rho: float = 1.0
    hough_theta: float = np.pi / 180
    hough_votes: int = 20
    min_len: int = 20              # px, scaled with width / 960
    max_gap: int = 120             # px, joins the gaps of dashed markings
    min_slope: float = 0.45        # |dy/dx|: flatter segments are shadows, cracks, cars
    max_slope: float = 4.0
    color_mask: bool = True        # also keep white / yellow paint (HLS); off = gray only
    clahe: bool = True             # local contrast boost: helps at night and in shadow


@dataclass
class LaneLines:
    left: tuple | None             # (a, b) with x = a*y + b, or None
    right: tuple | None
    debug: dict = field(default_factory=dict)


def roi_polygon(shape, p: Params):
    h, w = shape[:2]
    return np.array([[int(x * w), int(y * h)] for x, y in p.roi], np.int32)


def paint_mask(bgr):
    """White and yellow paint in HLS: white = very light, yellow = hue ~ 15-35 deg and saturated."""
    hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
    l = hls[..., 1]
    light = np.percentile(l, 90)
    white = cv2.inRange(hls, (0, max(150, int(light)), 0), (180, 255, 255))
    yellow = cv2.inRange(hls, (10, 60, 80), (40, 255, 255))
    return cv2.bitwise_or(white, yellow)


def edges(bgr, p: Params, mask=None):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if p.clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if p.color_mask:
        # lift painted pixels so their edges survive even on pale concrete
        paint = paint_mask(bgr)
        gray = cv2.max(gray, paint)
    blur = cv2.GaussianBlur(gray, (p.blur, p.blur), 0)
    v = float(np.median(blur[mask > 0])) if mask is not None else float(np.median(blur))
    lo = int(max(20, (1 - p.canny_sigma) * v))
    hi = int(min(255, max(2.5 * lo, (1 + p.canny_sigma) * v)))
    return cv2.Canny(blur, lo, hi)


def split_segments(segs, width, p: Params):
    """Left lane: negative slope, on the left half. Right: positive slope, right half."""
    left, right = [], []
    for x1, y1, x2, y2 in segs:
        if x2 == x1:
            continue
        m = (y2 - y1) / (x2 - x1)
        if not p.min_slope <= abs(m) <= p.max_slope:
            continue
        length = np.hypot(x2 - x1, y2 - y1)
        xm = (x1 + x2) / 2
        if m < 0 and xm < 0.55 * width:
            left.append((x1, y1, x2, y2, length))
        elif m > 0 and xm > 0.45 * width:
            right.append((x1, y1, x2, y2, length))
    return left, right


def fit_side(segs, iters=2):
    """Length-weighted least squares for x = a*y + b, then drop far outliers and refit."""
    if not segs:
        return None
    s = np.asarray(segs, float)
    ys = np.concatenate([s[:, 1], s[:, 3]])
    xs = np.concatenate([s[:, 0], s[:, 2]])
    wts = np.concatenate([s[:, 4], s[:, 4]])
    keep = np.ones(len(xs), bool)
    a = b = None
    for _ in range(iters):
        if keep.sum() < 2 or np.ptp(ys[keep]) < 5:
            return None if a is None else (a, b)
        a, b = np.polyfit(ys[keep], xs[keep], 1, w=np.sqrt(wts[keep]))
        res = np.abs(xs - (a * ys + b))
        keep = res < max(15.0, 2.5 * np.median(res[keep]) + 1e-6)
    return float(a), float(b)


def detect(bgr, p: Params | None = None) -> LaneLines:
    p = p or Params()
    h, w = bgr.shape[:2]
    poly = roi_polygon(bgr.shape, p)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    e = edges(bgr, p, mask)
    e_roi = cv2.bitwise_and(e, mask)
    k = w / 960
    segs = cv2.HoughLinesP(e_roi, p.hough_rho, p.hough_theta, p.hough_votes,
                           minLineLength=int(p.min_len * k), maxLineGap=int(p.max_gap * k))
    segs = [] if segs is None else segs.reshape(-1, 4)  # OpenCV 4: (N,1,4), OpenCV 5: (N,4)
    left_s, right_s = split_segments(segs, w, p)
    left, right = fit_side(left_s), fit_side(right_s)
    # sanity: the two lines must not cross inside the lane area
    if left and right:
        yb, yt = h, p.horizon * h
        if (left[0] * yb + left[1]) >= (right[0] * yb + right[1]) or \
           (left[0] * yt + left[1]) >= (right[0] * yt + right[1]) + 5:
            left = right = None
    return LaneLines(left, right, {"edges": e, "edges_roi": e_roi, "roi": poly,
                                   "segments": (left_s, right_s)})
