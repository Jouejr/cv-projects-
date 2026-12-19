"""Frame and video processing, plus the overlay drawing."""
import csv
from pathlib import Path

import cv2
import numpy as np

from .detect import Params, detect
from .track import LaneTracker, departure


def draw(frame, left, right, p: Params, offset_m=None, warn=False, roi=None):
    h, w = frame.shape[:2]
    out = frame.copy()
    yb, yt = h, int(p.horizon * h)
    if roi is not None:
        cv2.polylines(out, [roi], True, (255, 200, 0), 1, cv2.LINE_AA)
    if left is not None and right is not None:
        pts = np.array([[left[0] * yb + left[1], yb], [left[0] * yt + left[1], yt],
                        [right[0] * yt + right[1], yt], [right[0] * yb + right[1], yb]], np.int32)
        fill = out.copy()
        cv2.fillPoly(fill, [pts], (0, 0, 255) if warn else (0, 200, 0))
        out = cv2.addWeighted(fill, 0.25, out, 0.75, 0)
    t = max(2, w // 200)
    for line in (left, right):
        if line is not None:
            p1 = (int(line[0] * yb + line[1]), yb)
            p2 = (int(line[0] * yt + line[1]), yt)
            cv2.line(out, p1, p2, (0, 0, 255), t, cv2.LINE_AA)
    s = w / 960
    if offset_m is not None:
        side = "right" if offset_m > 0 else "left"
        txt = f"offset {abs(offset_m):.2f} m {side}"
        cv2.putText(out, txt, (int(20 * s), int(40 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s,
                    (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    if warn:
        cv2.putText(out, "LANE DEPARTURE", (int(20 * s), int(80 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1 * s, (0, 0, 255), max(2, int(3 * s)), cv2.LINE_AA)
    return out


def process_video(src, dst=None, csv_path=None, p: Params | None = None, smooth=True,
                  max_frames=None):
    """Run on a clip. Returns per-frame records; optionally writes an annotated mp4 and a CSV."""
    p = p or Params()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = None
    if dst:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    tracker = LaneTracker(h, horizon=p.horizon)
    rows, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        res = detect(frame, p)
        left, right = tracker.update(res.left, res.right) if smooth else (res.left, res.right)
        off, warn = departure(left, right, w, h)
        rows.append({"frame": i, "raw_left": res.left is not None, "raw_right": res.right is not None,
                     "left_a": None if left is None else left[0], "left_b": None if left is None else left[1],
                     "right_a": None if right is None else right[0], "right_b": None if right is None else right[1],
                     "offset_m": off, "warning": warn})
        if writer:
            writer.write(draw(frame, left, right, p, off, warn, res.debug["roi"]))
        i += 1
    cap.release()
    if writer:
        writer.release()
    if csv_path and rows:
        with open(csv_path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return rows
