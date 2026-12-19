"""Command-line lane detector.

Examples
  python run.py drive.mp4                         # -> output/drive_lanes.mp4 + output/drive_lanes.csv
  python run.py drive.mp4 --roi-bottom 0.90       # crop out the car hood
  python run.py frame.jpg --debug                 # one image, with edge / ROI / Hough stages
  python run.py drive.mp4 --no-smooth             # raw per-frame detection, for comparison
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from lanes.detect import Params, detect
from lanes.pipeline import draw, process_video
from lanes.track import departure

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def debug_panel(img, res, p):
    """Four stages side by side: edges, ROI edges, Hough segments, result."""
    h, w = img.shape[:2]
    e = cv2.cvtColor(res.debug["edges"], cv2.COLOR_GRAY2BGR)
    roi = cv2.cvtColor(res.debug["edges_roi"], cv2.COLOR_GRAY2BGR)
    cv2.polylines(roi, [res.debug["roi"]], True, (255, 200, 0), 2)
    segs = img.copy()
    for color, group in zip(((255, 0, 0), (0, 0, 255)), res.debug["segments"]):
        for x1, y1, x2, y2, _ in group:
            cv2.line(segs, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    off, warn = departure(res.left, res.right, w, h)
    final = draw(img, res.left, res.right, p, off, warn, res.debug["roi"])
    small = [cv2.resize(x, (w // 2, h // 2)) for x in (e, roi, segs, final)]
    return np.vstack([np.hstack(small[:2]), np.hstack(small[2:])])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Classical lane & departure detector")
    ap.add_argument("input", help="video or image")
    ap.add_argument("-o", "--outdir", default="output")
    ap.add_argument("--roi-bottom", type=float, help="bottom edge of the ROI (fraction of height), to skip the hood")
    ap.add_argument("--roi-top", type=float, help="top edge of the ROI (fraction of height)")
    ap.add_argument("--no-smooth", action="store_true", help="disable temporal smoothing")
    ap.add_argument("--gray-only", action="store_true", help="use grayscale edges only (no white/yellow mask)")
    ap.add_argument("--debug", action="store_true", help="images: save the 4-stage panel")
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args(argv)

    p = Params(color_mask=not a.gray_only)
    if a.roi_bottom or a.roi_top:
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = p.roi
        yb = a.roi_bottom or y0
        yt = a.roi_top or y1
        p.roi = ((x0, yb), (x1, yt), (x2, yt), (x3, yb))
        p.horizon = yt + 0.01
    src = Path(a.input)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    if src.suffix.lower() in VIDEO_EXT:
        rows = process_video(src, out / f"{src.stem}_lanes.mp4", out / f"{src.stem}_lanes.csv",
                             p, smooth=not a.no_smooth, max_frames=a.max_frames)
        n = len(rows)
        both = sum(r["left_a"] is not None and r["right_a"] is not None for r in rows)
        warns = sum(r["warning"] for r in rows)
        print(f"{n} frames | both lanes in {100 * both / max(n, 1):.0f} % | departure warnings in {warns} frames")
        print(f"wrote {out / (src.stem + '_lanes.mp4')} and {out / (src.stem + '_lanes.csv')}")
    else:
        img = cv2.imread(str(src))
        if img is None:
            raise SystemExit(f"cannot read {src}")
        res = detect(img, p)
        h, w = img.shape[:2]
        off, warn = departure(res.left, res.right, w, h)
        cv2.imwrite(str(out / f"{src.stem}_lanes.png"), draw(img, res.left, res.right, p, off, warn, res.debug["roi"]))
        if a.debug:
            cv2.imwrite(str(out / f"{src.stem}_stages.png"), debug_panel(img, res, p))
        print(f"left={'yes' if res.left else 'no'} right={'yes' if res.right else 'no'} "
              f"offset={'-' if off is None else f'{off:+.2f} m'} warning={warn}")


if __name__ == "__main__":
    main()
