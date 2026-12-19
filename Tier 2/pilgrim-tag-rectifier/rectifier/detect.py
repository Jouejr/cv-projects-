"""Stage 1 - find the four corners of the ID card / luggage tag.

Why this is harder than Project 1: outdoors, two things fight the card border.
  * textured ground (asphalt, marble, tiles) floods Canny with small edges
  * a hard shadow edge across the card is often as strong as the border

Strategy (primary, line-based)
  1. Median-blur at working resolution: kills grain, keeps long straight edges.
  2. Canny on grey + saturation, then probabilistic Hough -> line segments,
     merged into a short list of infinite lines.
  3. Every combination of two roughly-parallel line pairs gives a candidate
     quad. Each side is scored by
        support inside the side   (edge pixels along it - wanted)
      - support past its corners  (edge continues beyond the corner - unwanted)
     The second term is the key idea: a shadow line or a text baseline runs
     straight through the card's corners, the real border stops there.
  4. Best quad -> sub-pixel corner refinement.
Fallback: contour / segmentation candidates scored by edge support.
"""
import cv2
import numpy as np

from .geometry import order_points


def _quad_from_contour(cnt):
    peri = cv2.arcLength(cnt, True)
    for eps in (0.015, 0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.04, 0.06):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return None


def _edge_support(quad, edge_dist):
    """Fraction of perimeter samples within 3 px of an edge pixel."""
    q = order_points(quad)
    hits, total = 0, 0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        n = max(int(np.linalg.norm(b - a) / 2), 2)
        t = np.linspace(0.05, 0.95, n)[:, None]
        pts = (a + t * (b - a)).astype(int)
        h, w = edge_dist.shape
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        side = (edge_dist[pts[:, 1], pts[:, 0]] <= 3).mean()
        hits += side
        total += 1
        if side < 0.5:  # one side with almost no edge -> reject outright
            return 0.0
    return hits / total


def _rectangularity(quad):
    q = order_points(quad)
    pen = 0.0
    for i in range(4):
        v1, v2 = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        pen += abs(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
    return 1.0 - pen / 4


def _touches_border(quad, shape, margin=4):
    h, w = shape[:2]
    x, y = quad[:, 0], quad[:, 1]
    return ((x < margin) | (x > w - 1 - margin) | (y < margin) | (y > h - 1 - margin)).sum() >= 1


def _contours(binary, k=5):
    cnts, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(cnts, key=cv2.contourArea, reverse=True)[:k]


def _contour_quad(img_bgr, work_width=640):
    """Fallback detector: contour / segmentation candidates + edge support."""
    h, w = img_bgr.shape[:2]
    scale = work_width / float(max(h, w))
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 7)
    area = small.shape[0] * small.shape[1]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    # Edge map used both for candidates and for the support score
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edges_all = np.zeros_like(gray)
    candidates = []
    for lo, hi in ((0.25, 0.5), (0.4, 0.8), (0.6, 1.2)):
        e = cv2.Canny(gray, int(lo * otsu), int(hi * otsu))
        edges_all |= e
        closed = cv2.morphologyEx(cv2.dilate(e, np.ones((3, 3), np.uint8)),
                                  cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        candidates += _contours(closed)
    # Region candidates: brightness and saturation segmentation
    for ch in (cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0], hsv[:, :, 1]):
        _, th = cv2.threshold(ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for m in (th, 255 - th):
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            candidates += _contours(m, 3)
    # Gradient-magnitude edges catch low-contrast borders Canny misses
    _, gth = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges_all |= gth
    edge_dist = cv2.distanceTransform(255 - edges_all, cv2.DIST_L2, 3)

    best, best_s = None, 0.0
    for cnt in candidates:
        if cv2.contourArea(cnt) < 0.04 * area:
            continue
        quad = _quad_from_contour(cnt)
        if quad is None:
            continue
        qa = cv2.contourArea(quad) / area
        if not 0.05 < qa < 0.9 or _touches_border(quad, small.shape):
            continue
        sup = _edge_support(quad, edge_dist)
        rect = _rectangularity(quad)
        if sup < 0.7 or rect < 0.6:
            continue
        s = (qa ** 0.5) * sup ** 2 * rect
        if s > best_s:
            best, best_s = quad, s
    if best is None:
        return None
    best = _refine_corners(gray, best)
    return order_points(best / scale)


def _refine_corners(gray, quad, win=7):
    """Sub-pixel corner refinement on the working image."""
    h, w = gray.shape
    q = quad.copy()
    q[:, 0] = np.clip(q[:, 0], win, w - 1 - win)
    q[:, 1] = np.clip(q[:, 1], win, h - 1 - win)
    pts = q.reshape(-1, 1, 2).astype(np.float32).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    refined = cv2.cornerSubPix(gray, pts, (win, win), (-1, -1), crit).reshape(4, 2)
    # keep refinement only if it did not wander off
    if np.linalg.norm(refined - quad, axis=1).max() < win * 1.5:
        return refined
    return quad


# --------------------------------------------------------------- line-based
def _merge_lines(segs, dim, ang_tol=np.deg2rad(3), rho_tol=None):
    """Group Hough segments into infinite lines (theta, rho, total length)."""
    rho_tol = rho_tol or 0.012 * dim
    lines = []
    for x1, y1, x2, y2 in segs:
        L = np.hypot(x2 - x1, y2 - y1)
        th = np.arctan2(x2 - x1, -(y2 - y1)) % np.pi   # normal angle in [0, pi)
        rho = x1 * np.cos(th) + y1 * np.sin(th)
        for ln in lines:
            dth = abs(ln[0] - th)
            r = rho
            if dth > np.pi / 2:                          # wrap-around
                dth, r = np.pi - dth, -rho
            if dth < ang_tol and abs(ln[1] - r) < rho_tol:
                w = ln[2] + L
                ln[1] = (ln[1] * ln[2] + r * L) / w
                ln[2] = w
                break
        else:
            lines.append([th, rho, L])
    return sorted(lines, key=lambda l: -l[2])


def _intersect(l1, l2):
    A = np.array([[np.cos(l1[0]), np.sin(l1[0])], [np.cos(l2[0]), np.sin(l2[0])]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, [l1[1], l2[1]])


def _side_score(a, b, edge_dist, ext=0.18):
    h, w = edge_dist.shape
    d = b - a
    L = np.linalg.norm(d)

    def frac(t0, t1, n):
        t = np.linspace(t0, t1, n)[:, None]
        p = (a + t * d).astype(int)
        ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        if ok.sum() < 3:
            return 0.0
        p = p[ok]
        return float((edge_dist[p[:, 1], p[:, 0]] <= 2.5).mean())

    n = max(int(L / 2), 8)
    inside = frac(0.04, 0.96, n)
    m = max(int(L * ext / 2), 4)
    outside = 0.5 * (frac(-ext, -0.03, m) + frac(1.03, 1 + ext, m))
    return inside, outside


_LOG_LUT = np.clip(255 * np.log1p(np.arange(256) * 0.25) / np.log1p(255 * 0.25), 0, 255).astype(np.uint8)


def _edge_map(gray, sat, lo=0.3, hi=0.65):
    """Edges on log-intensity (lighting is multiplicative, so a border is
    equally strong in sun and in shadow) plus saturation."""
    edges = np.zeros_like(gray)
    for ch in (cv2.LUT(gray, _LOG_LUT), sat):
        # bilateral: flattens ground texture, keeps the sharp card border
        sm = cv2.bilateralFilter(ch, 9, 40, 7)
        sm = cv2.bilateralFilter(sm, 9, 40, 7)
        # thresholds from the gradient distribution, not from intensity
        gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1)
        p = float(np.percentile(cv2.magnitude(gx, gy), 97))
        p = max(p, 12.0)
        edges |= cv2.Canny(sm, lo * p, hi * p, L2gradient=True)
    return edges


def _line_quad(gray, sat, max_lines=16, lo=0.3, hi=0.65):
    h, w = gray.shape
    dim = max(h, w)
    edges = _edge_map(gray, sat, lo, hi)
    edge_dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=40,
                           minLineLength=int(0.08 * dim), maxLineGap=int(0.02 * dim))
    if segs is None:
        return None, 0.0
    lines = _merge_lines(segs.reshape(-1, 4).astype(np.float32), dim)[:max_lines]
    n = len(lines)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            dth = abs(lines[i][0] - lines[j][0])
            dth = min(dth, np.pi - dth)
            if dth < np.deg2rad(20):
                t1, t2 = lines[i][0], lines[j][0]
                mean_t = 0.5 * np.arctan2(np.sin(2 * t1) + np.sin(2 * t2),
                                          np.cos(2 * t1) + np.cos(2 * t2)) % np.pi
                pairs.append((i, j, mean_t))
    area_img = float(h * w)
    best, best_s = None, 0.0
    cache = {}
    for a in range(len(pairs)):
        for b in range(a + 1, len(pairs)):
            i, j, ta = pairs[a]
            k, l, tb = pairs[b]
            if len({i, j, k, l}) < 4:
                continue
            dt = abs(ta - tb)
            dt = min(dt, np.pi - dt)
            if dt < np.deg2rad(45):
                continue
            pts = [_intersect(lines[x], lines[y]) for x, y in ((i, k), (k, j), (j, l), (l, i))]
            if any(p is None for p in pts):
                continue
            q = np.array(pts, np.float32)
            if (q[:, 0] < -2).any() or (q[:, 0] > w + 1).any() or (q[:, 1] < -2).any() or (q[:, 1] > h + 1).any():
                continue
            if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
                continue
            qa = cv2.contourArea(q) / area_img
            if not 0.04 < qa < 0.92 or _touches_border(q, gray.shape, 6):
                continue
            q = order_points(q)
            score_sides = []
            for s_i in range(4):
                key = (round(float(q[s_i][0])), round(float(q[s_i][1])),
                       round(float(q[(s_i + 1) % 4][0])), round(float(q[(s_i + 1) % 4][1])))
                if key not in cache:
                    cache[key] = _side_score(q[s_i], q[(s_i + 1) % 4], edge_dist)
                score_sides.append(cache[key])
            ins = np.array([s[0] for s in score_sides])
            outs = np.array([s[1] for s in score_sides])
            if ins.min() < 0.35:
                continue
            s = (ins - 0.8 * outs).mean() * (qa ** 0.75) * _rectangularity(q)
            if s > best_s:
                best, best_s = q, s
    return best, best_s


def _line_through(p, q):
    """(theta, rho) of the infinite line through p and q."""
    th = np.arctan2(q[0] - p[0], -(q[1] - p[1])) % np.pi
    return [th, p[0] * np.cos(th) + p[1] * np.sin(th), 0]


def _expand_sides(quad, gray, sat, max_frac=0.35):
    """Push each side outward onto a weaker parallel edge if one exists.

    A strong interior line (e.g. the bottom of a coloured header band) can be
    picked instead of a low-contrast true border. The true border is a
    parallel line further out that ALSO stops at the corners.
    """
    h, w = gray.shape
    dim = max(h, w)
    edges = _edge_map(gray, sat, 0.18, 0.4)
    ed = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=25,
                           minLineLength=int(0.05 * dim), maxLineGap=int(0.03 * dim))
    if segs is None:
        return quad
    cand = _merge_lines(segs.reshape(-1, 4).astype(np.float32), dim)[:40]
    q = order_points(quad).copy()
    for s in range(4):
        a, b = q[s], q[(s + 1) % 4]
        prev_l = _line_through(q[s - 1], a)
        next_l = _line_through(b, q[(s + 2) % 4])
        side_l = _line_through(a, b)
        centre = q.mean(axis=0)
        mid = (a + b) / 2
        n_out = np.array([np.cos(side_l[0]), np.sin(side_l[0])])
        if np.dot(mid - centre, n_out) < 0:
            n_out = -n_out
        extent = abs(np.dot(centre - mid, n_out)) * 2
        best_d, best_ab = 0.0, None
        for L in cand:
            dth = abs(L[0] - side_l[0])
            dth = min(dth, np.pi - dth)
            if dth > np.deg2rad(5):
                continue
            na, nb = _intersect(prev_l, L), _intersect(L, next_l)
            if na is None or nb is None:
                continue
            d = np.dot((na + nb) / 2 - mid, n_out)
            if not (3 < d < max_frac * extent) or d <= best_d:
                continue
            if min(na[0], nb[0]) < 3 or max(na[0], nb[0]) > w - 4 or \
               min(na[1], nb[1]) < 3 or max(na[1], nb[1]) > h - 4:
                continue
            ins, outs = _side_score(na, nb, ed)
            if ins >= 0.6 and outs <= 0.35:
                best_d, best_ab = d, (na, nb)
        if best_ab is not None:
            q[s], q[(s + 1) % 4] = best_ab
    return q


def find_document_quad(img_bgr, work_width=640):
    """Return 4 ordered corners (tl, tr, br, bl) in original-image pixels,
    or None if nothing plausible is found."""
    h, w = img_bgr.shape[:2]
    scale = work_width / float(max(h, w))
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 7)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    quad, s = _line_quad(gray, sat)
    if quad is not None and s > 0.15:
        quad = _expand_sides(quad, gray, sat)
        return order_points(_refine_corners(gray, quad) / scale)
    return _contour_quad(img_bgr, work_width)
