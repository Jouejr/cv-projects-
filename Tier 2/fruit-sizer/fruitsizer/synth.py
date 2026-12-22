"""Synthetic test-scene renderer with exact ground truth.

Ray-casts real 3-D spheroids (fruit) resting on a textured plane that carries the
ArUco marker, seen by a pinhole camera WITH radial/tangential lens distortion.
Because the fruit have true height, the renders contain the same perspective
(parallax) effect as real photos, so the whole pipeline - calibration,
undistortion, homography, parallax correction, segmentation, colour staging -
is tested end to end.

World frame: x, y on the table (mm, origin = marker top-left), z INTO the table
(right-handed), so the camera sits at negative z.
"""
from __future__ import annotations

import cv2
import numpy as np

IMG_W, IMG_H = 1600, 1200
TRUE_K = np.array([[1350.0, 0, 806.0], [0, 1350.0, 596.0], [0, 0, 1]])
TRUE_DIST = np.array([[-0.11, 0.09, 0.0008, -0.0005, -0.02]])

# canvas (plane texture) covers this world window
CAN_X0, CAN_Y0, CAN_W_MM, CAN_H_MM, CAN_PPM = -260.0, -220.0, 760.0, 620.0, 5.0

LIGHT = np.array([-0.35, -0.45, -1.0])
LIGHT = LIGHT / np.linalg.norm(LIGHT)

TOMATO_STAGES = {  # stage: (red fraction range of visible surface, base RGB, red RGB)
    "Green":     ((0.00, 0.00), (95, 150, 60), (195, 40, 32)),
    "Breaker":   ((0.03, 0.07), (150, 175, 75), (225, 150, 70)),
    "Turning":   ((0.15, 0.25), (175, 180, 80), (220, 95, 60)),
    "Pink":      ((0.38, 0.52), (200, 180, 90), (230, 105, 95)),
    "Light red": ((0.68, 0.82), (215, 165, 80), (220, 60, 50)),
    "Red":       ((0.96, 1.00), (215, 165, 80), (195, 35, 30)),
}
APPLE_STAGES = {   # stage: (red-blush fraction range, base RGB, blush RGB)
    "Green":         ((0.00, 0.04), (165, 190, 75), (170, 30, 38)),
    "Partial blush": ((0.18, 0.40), (175, 190, 80), (175, 35, 40)),
    "Blushed":       ((0.58, 0.78), (190, 180, 80), (165, 28, 36)),
    "Full red":      ((0.93, 1.00), (190, 180, 80), (150, 22, 32)),
}
DATE_STAGES = {    # stage: (brown fraction range, base RGB, brown RGB)
    "Kimri":  ((0.00, 0.00), (125, 160, 55), (100, 55, 30)),
    "Khalal": ((0.00, 0.04), None, (100, 55, 30)),          # base = yellow or red khalal
    "Rutab":  ((0.30, 0.70), None, (95, 52, 28)),
    "Tamr":   ((0.96, 1.00), (120, 70, 35), (80, 42, 24)),
}


def look_at(C, target, roll_deg=0.0):
    z = target - C
    z /= np.linalg.norm(z)
    r = np.radians(roll_deg)
    yh = np.array([-np.sin(r), np.cos(r), 0.0])
    x = np.cross(yh, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])          # world -> camera rotation


RULER_X0, RULER_EDGE_Y = 70.0, -8.0      # ruler '0' mark position and its ticked edge (world mm)
CARD_MM = (85.60, 53.98)


def make_canvas(rng, marker_mm=50.0, marker_id=0, chessboard=None, ref="marker"):
    W, H = int(CAN_W_MM * CAN_PPM), int(CAN_H_MM * CAN_PPM)
    def to_px(x, y):
        return int(round((x - CAN_X0) * CAN_PPM)), int(round((y - CAN_Y0) * CAN_PPM))
    # table
    table = np.array([92, 118, 140], np.float32) + rng.normal(0, 4, 3)
    can = np.empty((H, W, 3), np.float32)
    can[:] = table
    grain = cv2.resize(rng.normal(0, 1, (H // 40, W // 4)).astype(np.float32), (W, H))
    can += grain[..., None] * 6
    # paper sheet
    paper = np.array([232, 236, 238], np.float32) + rng.normal(0, 5, 3)
    p0 = to_px(-40, -110 if ref == "ruler" else -40)    # the ruler lies ON the sheet
    p1 = to_px(380, 260)
    can[p0[1]:p1[1], p0[0]:p1[0]] = paper
    if chessboard is not None:
        cols, rows, sq = chessboard
        can[:] = 235
        for r in range(rows):
            for c in range(cols):
                if (r + c) % 2 == 0:
                    a = to_px(c * sq, r * sq); b = to_px((c + 1) * sq, (r + 1) * sq)
                    can[a[1]:b[1], a[0]:b[0]] = 25
    elif ref == "card":
        # ISO ID-1 card (dark blue with a lighter stripe), top-left corner at the world origin
        a, b = to_px(0, 0), to_px(*CARD_MM)
        can[a[1]:b[1], a[0]:b[0]] = (150, 85, 35)
        s0, s1 = to_px(0, 12), to_px(CARD_MM[0], 22)
        can[s0[1]:s1[1], s0[0]:s1[0]] = (190, 140, 90)
    elif ref == "ruler":
        # 300 mm ruler, mm ticks along its lower edge, '0' at x = RULER_X0
        a, b = to_px(RULER_X0 - 10, RULER_EDGE_Y - 30), to_px(RULER_X0 + 310, RULER_EDGE_Y)
        can[a[1]:b[1], a[0]:b[0]] = (150, 215, 235)
        for i in range(0, 301):
            L = 8 if i % 10 == 0 else (5.5 if i % 5 == 0 else 3.5)
            x = int(round((RULER_X0 + i - CAN_X0) * CAN_PPM))
            y0, y1 = to_px(0, RULER_EDGE_Y)[1], to_px(0, RULER_EDGE_Y - L)[1]
            can[y1:y0, x:x + 1] = 20
    else:
        # marker card (white border 10 mm) + marker
        b0 = to_px(-10, -10); b1 = to_px(marker_mm + 10, marker_mm + 10)
        can[b0[1]:b1[1], b0[0]:b1[0]] = 250
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        m = cv2.aruco.generateImageMarker(d, marker_id, int(round(marker_mm * CAN_PPM)))
        m0 = to_px(0, 0)
        can[m0[1]:m0[1] + m.shape[0], m0[0]:m0[0] + m.shape[1]] = (m.astype(np.float32)[..., None] * 0.9 + 15)
    noise = rng.normal(0, 2.0, (H, W, 1)).astype(np.float32)
    return can + noise


def _shadow(can, items):
    H, W = can.shape[:2]
    sh = np.zeros((H, W), np.float32)
    off = -LIGHT[:2] / abs(LIGHT[2])
    for it in items:
        cx, cy = it["cx"] + off[0] * it["c"] * 0.8, it["cy"] + off[1] * it["c"] * 0.8
        cv2.ellipse(sh, (int((cx - CAN_X0) * CAN_PPM), int((cy - CAN_Y0) * CAN_PPM)),
                    (int(it["a"] * CAN_PPM * 0.95), int(it["b"] * CAN_PPM * 0.95)),
                    np.degrees(it["yaw"]), 0, 360, 1.0, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 4 * CAN_PPM)
    return can * (1 - 0.30 * sh[..., None])


def render(C, R, can, items, K=TRUE_K, dist=TRUE_DIST, rng=None, return_ids=False):
    """Ray-cast the scene. items: list of dicts with cx, cy, a, b, c, yaw, colours."""
    uu, vv = np.meshgrid(np.arange(IMG_W, dtype=np.float32), np.arange(IMG_H, dtype=np.float32))
    pts = np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2)
    nrm = cv2.undistortPoints(pts, K, dist).reshape(-1, 2).astype(np.float64)
    d = np.hstack([nrm, np.ones((len(nrm), 1))]) @ R          # camera -> world directions
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    N = len(d)
    # plane
    t_plane = -C[2] / d[:, 2]
    X = C[0] + t_plane * d[:, 0]
    Y = C[1] + t_plane * d[:, 1]
    mapx = ((X - CAN_X0) * CAN_PPM).reshape(IMG_H, IMG_W).astype(np.float32)
    mapy = ((Y - CAN_Y0) * CAN_PPM).reshape(IMG_H, IMG_W).astype(np.float32)
    canvas = _shadow(can, items) if items else can
    # pre-filter the texture to the on-screen footprint (anti-aliasing)
    canvas = cv2.GaussianBlur(np.clip(canvas, 0, 255).astype(np.uint8), (0, 0), 0.9)
    img = cv2.remap(canvas, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3).astype(np.float32)
    depth = np.where(t_plane > 0, t_plane, np.inf)
    ids = np.zeros(N, np.int32)

    for k, it in enumerate(items, 1):
        ca, sa = np.cos(it["yaw"]), np.sin(it["yaw"])
        Rl = np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]])  # world -> local
        ax = np.array([it["a"], it["b"], it["c"]])
        cen = np.array([it["cx"], it["cy"], -it["c"]])
        o = (Rl @ (C - cen)) / ax
        dl = (d @ Rl.T) / ax
        A = (dl ** 2).sum(1)
        B = 2 * dl @ o
        Cc = o @ o - 1
        disc = B * B - 4 * A * Cc
        hit = disc > 0
        t = np.full(N, np.inf)
        t[hit] = (-B[hit] - np.sqrt(disc[hit])) / (2 * A[hit])
        hit &= (t > 0) & (t < depth)
        if not hit.any():
            continue
        depth[hit] = t[hit]
        ids[hit] = k
        q = o + t[hit, None] * dl[hit]                  # unit-sphere coords
        n_local = q / ax
        n = n_local @ Rl                                # back to world
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        it["_q"], it["_hit"], it["_n"] = q, hit, n

    # colours after visibility is final -> ripeness fraction on the VISIBLE surface
    for k, it in enumerate(items, 1):
        if "_hit" not in it:
            continue
        vis = ids[it["_hit"]] == k
        q, n = it["_q"][vis], it["_n"][vis]
        sel = np.where(it["_hit"])[0][vis]
        u = it["paint_dir"]
        s = q @ u
        frac = it["paint_frac"]
        if frac <= 0:
            w = np.zeros(len(s))
        elif frac >= 1:
            w = np.ones(len(s))
        else:
            thr = np.quantile(s, 1 - frac)
            w = np.clip((s - thr) / 0.08 + 0.5, 0, 1)
        base, paint = np.array(it["base"][::-1], np.float32), np.array(it["paint"][::-1], np.float32)
        col = base * (1 - w[:, None]) + paint * w[:, None]
        lam = np.clip(n @ LIGHT, 0, 1)
        shade = 0.45 + 0.55 * lam
        view = -d[sel]
        hvec = (LIGHT + view); hvec /= np.linalg.norm(hvec, axis=1, keepdims=True)
        spec = np.clip((n * hvec).sum(1), 0, 1) ** 60 * it.get("gloss", 0.6) * 255
        img[sel] = col * shade[:, None] + spec[:, None]
        for key in ("_q", "_hit", "_n"):
            it.pop(key, None)

    out = img.reshape(IMG_H, IMG_W, 3)
    if rng is not None:
        out = out + rng.normal(0, 2.5, out.shape)
    out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (0, 0), 0.6)
    return (out, ids.reshape(IMG_H, IMG_W)) if return_ids else out


def random_items(rng, produce, n, region=(70, -20, 360, 240), gap=18.0):
    items = []
    tries = 0
    while len(items) < n and tries < 2000:
        tries += 1
        if produce == "tomato":
            W = rng.uniform(46, 86)
            L = W * rng.uniform(1.0, 1.12)
            stage = rng.choice(list(TOMATO_STAGES))
            (f0, f1), base, paint = TOMATO_STAGES[stage]
            c_h = W / 2 * rng.uniform(0.85, 0.95)       # tomatoes are slightly oblate
            gloss = 0.55
        elif produce == "apple":
            W = rng.uniform(58, 90)
            L = W * rng.uniform(1.0, 1.06)
            stage = rng.choice(list(APPLE_STAGES))
            (f0, f1), base, paint = APPLE_STAGES[stage]
            c_h = W / 2 * rng.uniform(0.85, 0.95)
            gloss = 0.45
        else:
            L = rng.uniform(26, 54)
            W = L * rng.uniform(0.48, 0.62)
            stage = rng.choice(list(DATE_STAGES))
            (f0, f1), base, paint = DATE_STAGES[stage]
            if base is None:
                base = (232, 190, 55) if rng.random() < 0.6 else (185, 45, 40)
            c_h = W / 2
            gloss = 0.35
        a, b = L / 2, W / 2
        cx, cy = rng.uniform(region[0] + a, region[2] - a), rng.uniform(region[1] + a, region[3] - a)
        if any(np.hypot(cx - o["cx"], cy - o["cy"]) < a + o["a"] + gap for o in items):
            continue
        if cx - a < 105 and cy - a < 75:                # keep clear of the marker / card area
            continue
        v = rng.normal(0, 1, 3)
        if produce == "date":
            v = np.array([rng.choice([-1, 1]), 0.0, rng.uniform(-0.3, 0.3)])   # brown spreads from a tip
        items.append(dict(cx=cx, cy=cy, a=a, b=b, c=c_h, yaw=rng.uniform(0, np.pi), stage=str(stage),
                          base=base, paint=paint, paint_frac=rng.uniform(f0, f1),
                          paint_dir=v / np.linalg.norm(v), gloss=gloss, length=L, width=W))
    return items


def random_pose(rng, target, h_range=(330, 520), tilt_max=28.0):
    h = rng.uniform(*h_range)
    tilt = np.radians(rng.uniform(0, tilt_max))
    az = rng.uniform(0, 2 * np.pi)
    C = np.array([target[0] + h * np.tan(tilt) * np.cos(az),
                  target[1] + h * np.tan(tilt) * np.sin(az), -h])
    R = look_at(C, np.array([target[0], target[1], 0.0]), rng.uniform(-30, 30))
    return C, R


def project(C, R, Pw, K=TRUE_K, dist=TRUE_DIST):
    rvec, _ = cv2.Rodrigues(R)
    tvec = -R @ C
    p, _ = cv2.projectPoints(np.asarray(Pw, np.float64).reshape(-1, 1, 3), rvec, tvec, K, dist)
    return p.reshape(-1, 2)
