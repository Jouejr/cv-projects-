"""Measure the detector.

Synthetic clips (with ground truth from make_clips.py):
  - detection rate: frames with both lane lines
  - mean |x error| of each line at the bottom row and at 75 % height (px)
  - mean |offset error| (m) and lane-departure warning accuracy

Real clips (no ground truth):
  - detection rate
  - jitter: mean frame-to-frame change of each line's bottom x (px).
    A steady lane should barely move between frames; jitter shows how much
    the temporal smoothing helps.

Every clip is run twice: raw single-frame detection, and with smoothing.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lanes.detect import Params
from lanes.pipeline import process_video


def x_at(a, b, y):
    return None if a is None else a * y + b


def eval_synthetic(video, truth, p, smooth):
    rows = process_video(video, p=p, smooth=smooth)
    H = 540
    n = min(len(rows), len(truth))
    both, eb, em, eo, agree = 0, [], [], [], 0
    for r, g in zip(rows[:n], truth[:n]):
        ok = r["left_a"] is not None and r["right_a"] is not None
        both += ok
        if ok:
            for side in ("left", "right"):
                eb.append(abs(x_at(r[f"{side}_a"], r[f"{side}_b"], H - 1) - g[f"{side}_bottom"]))
                em.append(abs(x_at(r[f"{side}_a"], r[f"{side}_b"], 0.75 * H) - g[f"{side}_mid"]))
            eo.append(abs(r["offset_m"] - g["offset_m"]))   # both: positive = car right of centre
        gt_warn = abs(g["offset_m"]) > 0.25 * 3.5
        agree += (r["warning"] == gt_warn)
    return {"frames": n, "detected": both / n, "err_bottom_px": float(np.mean(eb)) if eb else None,
            "err_mid_px": float(np.mean(em)) if em else None,
            "offset_err_m": float(np.mean(eo)) if eo else None, "warning_acc": agree / n}


def eval_real(video, p, smooth):
    rows = process_video(video, p=p, smooth=smooth)
    import cv2
    H = int(cv2.VideoCapture(str(video)).get(4))
    both = sum(r["left_a"] is not None and r["right_a"] is not None for r in rows)
    jit = []
    for side in ("left", "right"):
        xs = [x_at(r[f"{side}_a"], r[f"{side}_b"], H) for r in rows]
        jit += [abs(b - a) for a, b in zip(xs, xs[1:]) if a is not None and b is not None]
    return {"frames": len(rows), "detected": both / len(rows),
            "jitter_px": float(np.mean(jit)) if jit else None,
            "warnings": sum(r["warning"] for r in rows)}


def fmt(v, nd=2):
    return "-" if v is None else (f"{100 * v:.0f} %" if isinstance(v, float) and v <= 1 and nd == "pct" else f"{v:.{nd}f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default="clips", help="folder from make_clips.py")
    ap.add_argument("--real", nargs="*", default=[], help="real clips: path or path:roi_bottom")
    a = ap.parse_args()
    print("SYNTHETIC (ground truth)")
    print(f"{'clip':22s} {'mode':7s} {'detected':>8s} {'err bot px':>10s} {'err mid px':>10s} {'offset err m':>12s} {'warn acc':>8s}")
    for js in sorted(Path(a.synthetic).glob("synthetic_*.json")):
        truth = json.loads(js.read_text())
        for smooth in (False, True):
            r = eval_synthetic(js.with_suffix(".mp4"), truth, Params(), smooth)
            print(f"{js.stem:22s} {'smooth' if smooth else 'raw':7s} {100 * r['detected']:7.0f}% "
                  f"{fmt(r['err_bottom_px'], 1):>10s} {fmt(r['err_mid_px'], 1):>10s} "
                  f"{fmt(r['offset_err_m'], 2):>12s} {100 * r['warning_acc']:7.0f}%")
    if a.real:
        print("\nREAL (no ground truth)")
        print(f"{'clip':22s} {'mode':7s} {'detected':>8s} {'jitter px':>9s} {'warnings':>8s}")
        for spec in a.real:
            path, _, bottom = spec.partition(":")
            p = Params()
            if bottom:   # crop out the car hood: move the ROI's bottom edge up
                b = float(bottom)
                p.roi = tuple((x, min(y, b)) for x, y in p.roi)
            for smooth in (False, True):
                r = eval_real(path, p, smooth)
                print(f"{Path(path).stem:22s} {'smooth' if smooth else 'raw':7s} {100 * r['detected']:7.0f}% "
                      f"{fmt(r['jitter_px'], 1):>9s} {r['warnings']:8d}")


if __name__ == "__main__":
    main()
