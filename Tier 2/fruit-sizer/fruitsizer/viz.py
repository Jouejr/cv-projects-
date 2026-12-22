"""Annotated outputs: original photo overlay + metric top-down view."""
from __future__ import annotations

import cv2
import numpy as np

from .measure import feret

PALETTE = [(46, 204, 113), (52, 152, 219), (155, 89, 182), (241, 196, 15), (230, 126, 34),
           (231, 76, 60), (26, 188, 156), (236, 240, 241)]


def _label(img, text_lines, org, color, scale):
    x, y = int(org[0]), int(org[1])
    th = max(1, int(round(scale * 2)))
    for k, t in enumerate(text_lines):
        (tw, tht), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
        yy = y + k * int(tht * 1.6)
        cv2.rectangle(img, (x - 3, yy - tht - 4), (x + tw + 3, yy + 5), (20, 20, 20), cv2.FILLED)
        cv2.putText(img, t, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def fmt_len(v_mm, units="mm"):
    return f"{v_mm / 10:.2f}" if units == "cm" else f"{v_mm:.1f}"


def _item_text(it, units="mm"):
    lines = [f"#{it.id}  L {fmt_len(it.m.length_mm, units)}  W {fmt_len(it.m.width_mm, units)} {units}"]
    extra = it.size_class
    if it.ripeness:
        extra += f" | {it.ripeness}"
    if it.mass_g is not None:
        extra += f" | ~{it.mass_g:.0f} g"
    lines.append(extra)
    return lines


def draw_rectified(res, show_grid=True, units="mm"):
    img = res.rectified.copy()
    T = res.rect_T
    ppm = res.px_per_mm
    scale = max(0.5, min(1.4, img.shape[1] / 1600))
    if show_grid:  # 10 mm grid, faint
        step = 10 * ppm
        ov = img.copy()
        for x in np.arange(T[0, 2] % step, img.shape[1], step):
            cv2.line(ov, (int(x), 0), (int(x), img.shape[0]), (200, 200, 200), 1)
        for y in np.arange(T[1, 2] % step, img.shape[0], step):
            cv2.line(ov, (0, int(y)), (img.shape[1], int(y)), (200, 200, 200), 1)
        img = cv2.addWeighted(ov, 0.25, img, 0.75, 0)
    ref = cv2.perspectiveTransform(res.ref.world_pts.reshape(-1, 1, 2), T).reshape(-1, 2)
    cv2.polylines(img, [np.round(ref).astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
    for it in res.items:
        col = PALETTE[(it.id - 1) % len(PALETTE)]
        c = cv2.perspectiveTransform(it.contour_mm_raw.reshape(-1, 1, 2), T).reshape(-1, 2)
        cv2.polylines(img, [np.round(c).astype(np.int32)], True, col, 2, cv2.LINE_AA)
        _, (p, q), _, _ = feret(it.contour_mm_raw)
        pq = cv2.perspectiveTransform(np.array([p, q]).reshape(-1, 1, 2), T).reshape(-1, 2)
        cv2.line(img, tuple(np.round(pq[0]).astype(int)), tuple(np.round(pq[1]).astype(int)), col, 1, cv2.LINE_AA)
        top = c[np.argmin(c[:, 1])]
        cc = cv2.perspectiveTransform(it.contour_mm.reshape(-1, 1, 2), T).reshape(-1, 2)
        if it.m.parallax_scale != 1.0:   # corrected footprint (dashed look: thin white over colour)
            cv2.polylines(img, [np.round(cc).astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)
        box = cv2.boxPoints(cv2.minAreaRect(cc.astype(np.float32)))
        cv2.polylines(img, [np.round(box).astype(np.int32)], True, col, 1, cv2.LINE_AA)
        _label(img, _item_text(it, units), (c[:, 0].min(), max(20, top[1] - 30 * scale)), col, 0.5 * scale)
    return img


def draw_original(res, units="mm"):
    img = res.undistorted.copy()
    Hinv = np.linalg.inv(res.ref.H)
    scale = max(0.6, min(2.0, img.shape[1] / 1500))
    cv2.polylines(img, [np.round(res.ref.image_pts).astype(np.int32)], len(res.ref.image_pts) > 2,
                  (0, 0, 255), max(2, int(2 * scale)), cv2.LINE_AA)
    for it in res.items:
        col = PALETTE[(it.id - 1) % len(PALETTE)]
        c = cv2.perspectiveTransform(it.contour_mm_raw.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        cv2.polylines(img, [np.round(c).astype(np.int32)], True, col, max(2, int(2 * scale)), cv2.LINE_AA)
        _label(img, _item_text(it, units), (c[:, 0].min(), max(25, c[:, 1].min() - 35 * scale)), col, 0.55 * scale)
    hdr = [f"{len(res.items)} items | ref: {res.ref.kind} | {res.ref.px_per_mm:.1f} px/mm at ref | "
           f"{res.opt.geometry} / {res.opt.method}"]
    if res.ref.camera_height_mm is not None:
        hdr.append(f"camera height {res.ref.camera_height_mm:.0f} mm"
                   + (" (approx. intrinsics)" if res.calibration_approx else ""))
    _label(img, hdr, (15, 35 * scale), (255, 255, 255), 0.7 * scale)
    return img


def mask_in_photo(res):
    """Binary segmentation mask in the (undistorted) photo frame, items coloured."""
    lab = res.labels_in_image()
    out = np.zeros(res.undistorted.shape, np.uint8)
    for it in res.items:
        out[lab == it.label] = PALETTE[(it.id - 1) % len(PALETTE)]
    return out


def contours_in_photo(res):
    img = (res.undistorted * 0.55).astype(np.uint8)
    lab = res.labels_in_image()
    for it in res.items:
        m = (lab == it.label).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, PALETTE[(it.id - 1) % len(PALETTE)], 3, cv2.LINE_AA)
    return img


def _tile(img, title, w):
    h = int(img.shape[0] * w / img.shape[1])
    t = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    bar = np.full((34, w, 3), 30, np.uint8)
    fs = min(0.7, w / (len(title) * 14.5))
    cv2.putText(bar, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2 if fs > 0.5 else 1, cv2.LINE_AA)
    return np.vstack([bar, t])


def _grid(tiles, cols):
    h = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((h - t.shape[0], t.shape[1], 3), np.uint8)]) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def panel(res, units="mm", w=800):
    """Before/after overview: original | mask | contours | annotated (+ top-down)."""
    tiles = [_tile(res.original, "1. Original photo", w),
             _tile(mask_in_photo(res), f"2. Segmentation mask ({res.opt.method})", w),
             _tile(contours_in_photo(res), "3. Detected contours", w),
             _tile(draw_original(res, units), f"4. Measurements ({units})", w)]
    return _grid(tiles, 2)


def seg_compare(res_a, res_b, w=700):
    """Side-by-side Otsu vs GrabCut in the metric top-down frame.
    green = both, red = only A, blue = only B."""
    a, b = res_a.mask > 0, res_b.mask > 0
    base = (res_a.rectified * 0.6).astype(np.uint8)
    diff = base.copy()
    diff[a & b] = (60, 200, 60)
    diff[a & ~b] = (40, 40, 230)
    diff[~a & b] = (230, 120, 40)
    def mk(m):
        return cv2.cvtColor(m.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
    inter, union = (a & b).sum(), (a | b).sum()
    tiles = [_tile(mk(a), f"{res_a.opt.method}: {len(res_a.items)} items", w),
             _tile(mk(b), f"{res_b.opt.method}: {len(res_b.items)} items", w),
             _tile(diff, f"agreement IoU {inter / max(union, 1):.3f} (red={res_a.opt.method} only, "
                         f"blue={res_b.opt.method} only)", w)]
    return _grid(tiles, 3)
