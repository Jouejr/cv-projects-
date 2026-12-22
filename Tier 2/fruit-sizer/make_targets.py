#!/usr/bin/env python3
"""Generate the printable targets (A4, 300 dpi):
  page 1 - ArUco reference marker (DICT_4X4_50, default id 0, 50 mm) + 100 mm check ruler
  page 2 - calibration chessboard, 10x7 squares of 25 mm (= 9x6 inner corners)

Print at 100% / "Actual size" (NOT "fit to page"), then MEASURE the marker and a
chessboard square with a ruler and use those real numbers in the commands.

  python make_targets.py --out targets/
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image

DPI = 300
MM = DPI / 25.4
A4 = (int(round(210 * MM)), int(round(297 * MM)))


def px(mm):
    return int(round(mm * MM))


def text(img, s, x_mm, y_mm, scale=1.0, th=2):
    cv2.putText(img, s, (px(x_mm), px(y_mm)), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.6, 0, th * 2, cv2.LINE_AA)


def marker_page(marker_mm, marker_id, border_mm):
    page = np.full((A4[1], A4[0]), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m = cv2.aruco.generateImageMarker(d, marker_id, px(marker_mm))
    x0, y0 = px(105 - marker_mm / 2), px(60)
    page[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
    # dashed cut line around the white quiet zone
    b = px(border_mm)
    x1, y1, x2, y2 = x0 - b, y0 - b, x0 + m.shape[1] + b, y0 + m.shape[0] + b
    for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        n = int(np.hypot(bx - ax, by - ay) / px(3))
        for k in range(0, n, 2):
            p = (int(ax + (bx - ax) * k / n), int(ay + (by - ay) * k / n))
            q = (int(ax + (bx - ax) * (k + 1) / n), int(ay + (by - ay) * (k + 1) / n))
            cv2.line(page, p, q, 150, 2)
    text(page, "Fruit & Produce Sizer - reference marker", 20, 25, 1.0)
    text(page, f"ArUco DICT_4X4_50  id={marker_id}  side={marker_mm:g} mm (black square edge to edge)", 20, 35, 0.6, 1)
    text(page, "Cut along the dashed line. Keep it flat, beside the produce, same surface.", 20, 45, 0.6, 1)
    # 100 mm check ruler
    ry = 150
    x = px(55)
    cv2.line(page, (x, px(ry)), (x + px(100), px(ry)), 0, 3)
    for i in range(0, 101):
        L = 6 if i % 10 == 0 else (4 if i % 5 == 0 else 2)
        cv2.line(page, (x + px(i), px(ry)), (x + px(i), px(ry - L)), 0, 2)
        if i % 10 == 0:
            text(page, str(i // 10), 55 + i - 1, ry + 6, 0.5, 1)
    text(page, "Print check: this bar must measure exactly 100 mm (cm marks).", 20, ry + 18, 0.6, 1)
    text(page, "If it does not, pass the measured marker size with --marker-mm.", 20, ry + 26, 0.6, 1)
    return page


def chessboard_page(sq_mm=25.0, cols=10, rows=7):
    page = np.full((A4[1], A4[0]), 255, np.uint8)
    W, H = cols * sq_mm, rows * sq_mm
    # portrait page: put the long side vertically
    x0, y0 = (210 - H) / 2, (297 - W) / 2 + 8
    for r in range(cols):          # rows along the page height
        for c in range(rows):
            if (r + c) % 2 == 0:
                page[px(y0 + r * sq_mm):px(y0 + (r + 1) * sq_mm), px(x0 + c * sq_mm):px(x0 + (c + 1) * sq_mm)] = 0
    text(page, f"Calibration board {cols}x{rows} squares, {sq_mm:g} mm -> --cols {cols-1} --rows {rows-1}", 12, 12, 0.6, 1)
    return page


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="targets")
    ap.add_argument("--marker-mm", type=float, default=50.0)
    ap.add_argument("--marker-id", type=int, default=0)
    ap.add_argument("--border-mm", type=float, default=10.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p1 = marker_page(a.marker_mm, a.marker_id, a.border_mm)
    p2 = chessboard_page()
    cv2.imwrite(os.path.join(a.out, "marker_A4.png"), p1)
    cv2.imwrite(os.path.join(a.out, "chessboard_A4.png"), p2)
    pdf = os.path.join(a.out, "print_targets_A4.pdf")
    Image.fromarray(p1).convert("L").save(pdf, save_all=True, append_images=[Image.fromarray(p2).convert("L")],
                                         resolution=DPI)
    print(f"Saved {pdf} (+ PNGs). Print at 100% scale.")


if __name__ == "__main__":
    main()
