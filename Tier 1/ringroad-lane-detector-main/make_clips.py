"""Render synthetic dashcam clips with KNOWN lane positions (ground truth).

A pinhole camera 1.3 m above a flat road looks forward. A road point at
lateral offset X and distance Z (metres) lands at
    x = cx + f * (X - cam_x) / Z,   y = y0 + f * h_cam / Z
which is the projection model of Lecture 6. The car drifts left and right
inside its lane (cam_x), the road curves gently, and dashes move with speed.
Because the geometry is known, every frame has an exact answer for where
each lane line is and how far the car is from the lane centre.

Conditions: day, shadows (tree shadows across the road), night (dark,
headlight cone, sensor noise, oncoming glare).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 540
F = 800.0              # focal length, px
Y0 = 0.56 * H          # horizon row
H_CAM = 1.3            # camera height, m
LANE_W = 3.5           # m
FPS = 25


def lane_x(X_line, z, curve):
    """Lateral position of a line at distance z on a gently curving road."""
    return X_line + curve * z * z


def render(t, cond, rng_static, shadows):
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    road = ys > Y0 + 2
    z = np.where(road, F * H_CAM / np.maximum(ys - Y0, 1e-3), 1e9).astype(np.float32)
    cam_x = 1.0 * np.sin(2 * np.pi * t / 9.0)            # drift inside the lane, +-1 m
    curve = 0.0006 * np.sin(2 * np.pi * t / 14.0)        # 1/m^2, gentle bends
    travel = 22.0 * t                                    # 22 m/s ~ 80 km/h
    X = (xs - W / 2) * z / F + cam_x                     # world lateral position of every pixel
    px_m = z / F                                         # metres per pixel at that row (for antialiasing)

    img = np.zeros((H, W, 3), np.float32)
    # sky and far background
    sky = np.linspace(200, 150, H)[:, None, None] * np.array([1.0, 0.85, 0.65])[None, None, :]
    img[:] = sky
    # ground: grass beyond the road edges, asphalt on the road
    Xc = X - curve * z * z                               # straighten the curve: lines are at fixed Xc
    on_road = road & (np.abs(Xc - 1.75) < 7.5)
    grass = road & ~on_road
    img[grass] = (60, 110, 80)
    asphalt = 88 + rng_static[..., None] * 1.0
    img[on_road] = asphalt[on_road]

    def paint(X_line, width, color, dash=None):
        d = np.abs(Xc - X_line)
        a = np.clip((width / 2 - d) / np.maximum(px_m, 1e-4) + 0.5, 0, 1)
        if dash:
            on, period = dash
            a *= (((z + travel) % period) < on).astype(np.float32)
        a *= on_road
        img[:] = img * (1 - a[..., None]) + np.array(color, np.float32) * a[..., None]

    paint(-1.75, 0.15, (40, 200, 230))                   # left: solid yellow (BGR)
    paint(1.75, 0.15, (235, 235, 235), dash=(3.0, 12.0)) # right: dashed white
    paint(5.25, 0.15, (235, 235, 235), dash=(3.0, 12.0)) # next lane
    paint(8.6, 0.20, (235, 235, 235))                    # road edge

    if cond == "shadows":
        sz = (shadows["z"] - travel) % 120.0 + 5.0
        dark = np.ones((H, W), np.float32)
        for zc, xc, r in zip(sz, shadows["x"], shadows["r"]):
            dd = ((Xc - xc) / (r * 1.6)) ** 2 + ((z - zc) / r) ** 2
            dark *= np.where(dd < 1, 0.45, 1.0)
        img[road] *= dark[road][:, None]

    if cond == "night":
        img *= 0.12                                      # ambient light
        # headlight cone: bright near the car, falling off with distance
        beam = np.clip(1.0 - (z - 4) / 45.0, 0, 1) * np.exp(-((X - cam_x) / (2.8 + 0.12 * z)) ** 2)
        lit = road * beam
        img += np.where(lit[..., None] > 0, img / 0.12 * 0.85 * lit[..., None], 0)
        # retroreflective paint stays visible further out
        for gx in (W * 0.47, W * 0.55):                  # two oncoming headlights near the horizon
            cv2.circle(img, (int(gx + 30 * np.sin(t)), int(Y0 + 6)), 9, (255, 255, 255), -1)
        img = cv2.GaussianBlur(img, (0, 0), 1.2)

    noise = {"day": 3.0, "shadows": 3.0, "night": 7.0}[cond]
    img += np.random.default_rng(int(t * 1000)).normal(0, noise, img.shape).astype(np.float32)
    frame = np.clip(img, 0, 255).astype(np.uint8)

    # ground truth in image coordinates: x of each line at the bottom row and at 75 % height
    gt = {"offset_m": float(cam_x)}
    for name, Xl in (("left", -1.75), ("right", 1.75)):
        for tag, y in (("bottom", H - 1), ("mid", 0.75 * H)):
            zz = F * H_CAM / (y - Y0)
            gt[f"{name}_{tag}"] = float(W / 2 + F * (lane_x(Xl, zz, curve) - cam_x) / zz)
    return frame, gt


def make_clip(cond, seconds, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    rng_static = cv2.GaussianBlur(rng.normal(0, 8, (H, W)).astype(np.float32), (0, 0), 1.0)
    shadows = {"z": rng.uniform(0, 120, 14), "x": rng.uniform(-4, 7, 14), "r": rng.uniform(1.5, 4, 14)}
    path = out_dir / f"synthetic_{cond}.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    truth = []
    for i in range(int(seconds * FPS)):
        frame, gt = render(i / FPS, cond, rng_static, shadows)
        vw.write(frame)
        truth.append(gt)
    vw.release()
    (out_dir / f"synthetic_{cond}.json").write_text(json.dumps(truth))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--outdir", default="clips")
    ap.add_argument("-s", "--seconds", type=float, default=10)
    ap.add_argument("--cond", nargs="+", default=["day", "shadows", "night"])
    a = ap.parse_args()
    for c in a.cond:
        print("wrote", make_clip(c, a.seconds, Path(a.outdir)))


if __name__ == "__main__":
    main()
