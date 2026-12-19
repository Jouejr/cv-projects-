"""Find the 4 page corners in a photo.

Method 1 (Lecture 4): blur -> Canny -> largest convex 4-sided contour.
Method 2 (fallback, the brief's stretch goal): Hough lines on the same edge
map, keep the outermost near-horizontal and near-vertical lines, and
intersect them. Works when a corner is hidden by a finger or the page edge
has a gap, because Hough voting tolerates gaps.
"""
import cv2
import numpy as np

from .geometry import order_corners, is_reasonable_quad

DETECT_HEIGHT = 600  # detection runs on a small copy: faster, less texture noise


def _resize_for_detection(img):
    scale = DETECT_HEIGHT / img.shape[0]
    if scale >= 1:
        return img.copy(), 1.0
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return small, scale


def auto_canny(gray, sigma=0.33):
    """Canny with thresholds from the median intensity (T_high ~ 2x T_low)."""
    v = float(np.median(gray))
    lo = int(max(10, (1.0 - sigma) * v))
    hi = int(min(255, max(lo * 2, (1.0 + sigma) * v)))
    return cv2.Canny(gray, lo, hi)


def edge_map(img_small, return_thin=False):
    """Grayscale -> close (erase text) -> Gaussian blur -> Canny -> dilate."""
    gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
    # Morphological closing with a big kernel paints over the dark text, so
    # the page becomes one bright blob and only its border makes edges.
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    blur = cv2.GaussianBlur(closed, (5, 5), 0)  # derivatives hate noise: smooth first
    thin = auto_canny(blur)
    edges = cv2.dilate(thin, np.ones((3, 3), np.uint8), iterations=1)  # close small gaps
    return (edges, thin) if return_thin else edges


def corners_from_contours(edges):
    """Largest contour that simplifies to a convex quadrilateral.

    The convex hull is tried after the raw contour: a hand or a thumb
    holding the page makes a bump (or a dent) in the outline, and the hull
    plus a coarser polygon approximation cuts it off.
    """
    h, w = edges.shape
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    for c in contours:
        for shape in (c, cv2.convexHull(c)):
            peri = cv2.arcLength(shape, True)
            for eps in (0.02, 0.03, 0.04, 0.06, 0.08, 0.10):
                approx = cv2.approxPolyDP(shape, eps * peri, True)
                if len(approx) < 4:
                    break
                if len(approx) == 4 and is_reasonable_quad(approx, h * w):
                    return order_corners(approx)
    return None


def _intersect(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([r1, r2]))


def corners_from_hough(edges, max_lines=40):
    """Intersect the outermost horizontal and vertical Hough lines (rho, theta)."""
    h, w = edges.shape
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=int(0.15 * min(h, w)))
    if lines is None:
        return None
    lines = lines[:max_lines, 0, :]  # OpenCV returns them sorted by votes
    horiz, vert = [], []
    cx, cy = w / 2, h / 2
    for rho, theta in lines:
        s, c = np.sin(theta), np.cos(theta)
        if abs(s) > abs(c):   # normal mostly vertical -> line mostly horizontal
            horiz.append(((rho - cx * c) / s, (rho, theta)))   # y where it crosses x = cx
        else:
            vert.append(((rho - cy * s) / c, (rho, theta)))    # x where it crosses y = cy
    if len(horiz) < 2 or len(vert) < 2:
        return None
    top, bottom = min(horiz)[1], max(horiz)[1]
    left, right = min(vert)[1], max(vert)[1]
    pts = [_intersect(top, left), _intersect(top, right),
           _intersect(bottom, right), _intersect(bottom, left)]
    if any(p is None for p in pts):
        return None
    quad = np.array(pts, dtype=np.float32)
    margin = 0.05 * max(h, w)
    if (quad[:, 0] < -margin).any() or (quad[:, 0] > w + margin).any() \
            or (quad[:, 1] < -margin).any() or (quad[:, 1] > h + margin).any():
        return None
    return order_corners(quad) if is_reasonable_quad(quad, h * w) else None


def ransac_line(pts, iters=200, tol=1.5, rng=None):
    """Fit a line to 2-D points with RANSAC (Lecture 6): sample 2 points,
    count inliers within tol px, keep the best, refit on its inliers.
    Returns (point on line, unit direction, inlier count) or None."""
    if len(pts) < 10:
        return None
    rng = rng or np.random.default_rng(0)
    best = None
    for _ in range(iters):
        a, b = pts[rng.choice(len(pts), 2, replace=False)]
        d = b - a
        n = np.linalg.norm(d)
        if n < 5:
            continue
        normal = np.array([-d[1], d[0]]) / n
        inl = np.abs((pts - a) @ normal) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 10:
        return None
    vx, vy, x0, y0 = cv2.fitLine(pts[best].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([vx, vy]), int(best.sum())


def refine_with_edge_lines(edges, quad, band=None):
    """Re-fit each side of a rough quad to the edge pixels along its MIDDLE
    part with RANSAC, then intersect neighbouring sides.

    Why: if a thumb or a shadow hides a corner, the contour polygon cuts the
    corner off. The middle of each side is still visible, and a straight
    line through it, extended, lands on the true (hidden) corner.
    """
    h, w = edges.shape
    band = band or 0.05 * max(h, w)
    ys, xs = np.nonzero(edges)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    q = order_corners(quad).astype(np.float64)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        u = d / L
        normal = np.array([-u[1], u[0]])
        t = (pts - a) @ u
        off = (pts - a) @ normal
        sel = (t > 0.15 * L) & (t < 0.85 * L) & (np.abs(off) < band)
        fit = ransac_line(pts[sel])
        if fit is None or fit[2] < 0.3 * 0.7 * L:   # too little support: keep the rough side
            lines.append((a, u))
        else:
            lines.append(fit[:2])
    out = []
    for i in range(4):   # corner i = intersection of side i-1 and side i
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.column_stack([d1, -d2])
        if abs(np.linalg.det(A)) < 1e-6:
            return quad
        s = np.linalg.solve(A, p2 - p1)[0]
        out.append(p1 + s * d1)
    out = np.array(out, dtype=np.float32)
    if not is_reasonable_quad(out, h * w):
        return quad
    margin = 0.1 * max(h, w)
    if (out < -margin).any() or (out[:, 0] > w + margin).any() or (out[:, 1] > h + margin).any():
        return quad
    return order_corners(out)


def refine_corners(gray_full, corners, win=11):
    """Sub-pixel refinement on the full-resolution image (same idea as chessboard corners)."""
    pts = corners.reshape(-1, 1, 2).astype(np.float32).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    try:
        cv2.cornerSubPix(gray_full, pts, (win, win), (-1, -1), crit)
    except cv2.error:
        return corners
    refined = pts.reshape(4, 2)
    # Accept only small moves; a big jump means it locked onto text, not the corner.
    if np.linalg.norm(refined - corners, axis=1).max() > 2 * win:
        return corners
    return order_corners(refined)


def detect_page(img, return_debug=False):
    """Return (corners in full-res pixels or None, method name, debug dict)."""
    small, scale = _resize_for_detection(img)
    # Pad with the typical colour of the photo's border (usually the table).
    # Where the page runs off the photo, page meets padding and makes an
    # edge, so its outline still closes; where the table meets the padding
    # the colours match and no false edge appears.
    pad = int(0.03 * max(small.shape[:2]))
    rim = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    bg = np.median(rim, axis=0)
    if bg.mean() > 150:  # border is mostly paper: pad darker so the frame still closes
        bg = bg * 0.4
    small = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                               value=[float(v) for v in bg])
    edges, thin = edge_map(small, return_thin=True)
    method = "contour"
    corners = corners_from_contours(edges)
    if corners is None:
        method = "hough"
        corners = corners_from_hough(edges)
    if corners is None:
        method = "none"
    else:
        # thin (non-dilated) edges of the text-erased image give a sharper line fit
        corners = refine_with_edge_lines(thin, corners)
        corners = (corners - pad) / scale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = refine_corners(gray, corners.astype(np.float32))
    debug = {"edges": edges[pad:-pad, pad:-pad], "scale": scale}
    return (corners, method, debug) if return_debug else (corners, method)
