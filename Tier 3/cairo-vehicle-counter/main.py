"""Cairo Junction Vehicle Counter & Classifier - main pipeline.

detect (MOG2 + morphology) -> track (centroid) -> classify crops (CNN, majority vote)
-> count on line crossing (per class) -> [optional] speed via ground-plane homography

Usage:
    python main.py --config config.yaml
    python main.py --video data/junction.mp4 --show
"""
import argparse
import csv
import os
import time
from collections import Counter

import cv2
import numpy as np
import yaml

from src.detector import MOG2Detector
from src.tracker import CentroidTracker
from src.counter import LineCounter
from src.classifier import build_classifier, GeometricClassifier
from src.speed import SpeedEstimator

COLORS = {"car": (0, 200, 0), "bus": (0, 140, 255), "truck": (0, 0, 220),
          "motorcycle": (220, 120, 0), "unknown": (180, 180, 180)}


def resize(frame, width):
    h, w = frame.shape[:2]
    if w == width:
        return frame
    return cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)


def crop(frame, box, pad=0.1):
    x, y, w, h = box
    px, py = int(w * pad), int(h * pad)
    H, W = frame.shape[:2]
    return frame[max(0, y - py):min(H, y + h + py), max(0, x - px):min(W, x + w + px)]


def classify_track(clf, frame, track, vote_frames):
    if isinstance(clf, GeometricClassifier):
        label, _ = clf.predict_box(track.box)
    else:
        c = crop(frame, track.box)
        if c.size == 0:
            return
        label, conf = clf.predict(c)
        if conf < 0.4:
            return
    track.votes.append(label)
    recent = list(track.votes)[-vote_frames:]
    track.label = Counter(recent).most_common(1)[0][0]


def draw_hud(frame, counter, line, fps_proc):
    cv2.line(frame, tuple(line[0]), tuple(line[1]), (0, 255, 255), 2)
    panel_h = 30 + 24 * (len(COLORS))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (230, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, f"TOTAL: {counter.total}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    y = 50
    for cls in ["car", "bus", "truck", "motorcycle", "unknown"]:
        cv2.putText(frame, f"{cls:<11}{counter.tally.get(cls, 0)}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[cls], 2)
        y += 24
    cv2.putText(frame, f"{fps_proc:.1f} fps", (frame.shape[1] - 110, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def run(cfg):
    src = cfg["video"]
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    ok, first = cap.read()
    if not ok:
        raise SystemExit("Empty video")
    first = resize(first, cfg["resize_width"])
    H, W = first.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    det = MOG2Detector(cfg)
    trk = CentroidTracker(**cfg["tracker"])
    cnt = LineCounter(cfg["count_line"], cfg["count_direction"])
    clf = build_classifier(cfg, W * H)
    spd = None
    if cfg["speed"]["enabled"]:
        s = cfg["speed"]
        spd = SpeedEstimator(s["image_points"], s["world_points"], fps, s["smooth_frames"])

    out = cfg["output"]
    os.makedirs(os.path.dirname(out["video"]) or ".", exist_ok=True)
    writer = cv2.VideoWriter(out["video"], cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    idx, t0, fps_proc = 0, time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize(frame, cfg["resize_width"])
        boxes, _ = det.detect(frame)
        if idx < cfg["warmup_frames"]:
            boxes = []            # background model still learning
        tracks = trk.update(boxes, idx)

        for t in tracks:
            classify_track(clf, frame, t, cfg["classifier"]["vote_frames"])
            if spd:
                spd.update(t)
            d = cnt.check(t, idx)
            if d:
                cnt.register(t, idx, d)

            x, y, w, h = t.box
            col = COLORS.get(t.label or "unknown", COLORS["unknown"])
            cv2.rectangle(frame, (x, y), (x + w, y + h), col, 2)
            txt = f"#{t.id} {t.label or '?'}"
            if t.speed_kmh is not None:
                txt += f" {t.speed_kmh:.0f}km/h"
            cv2.putText(frame, txt, (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
            cv2.circle(frame, tuple(int(v) for v in t.centroid), 3, col, -1)

        if idx % 10 == 0:
            fps_proc = 10 / max(time.time() - t0, 1e-6)
            t0 = time.time()
        draw_hud(frame, cnt, cfg["count_line"], fps_proc)
        writer.write(frame)
        if out.get("show"):
            cv2.imshow("Cairo Junction Counter", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    with open(out["csv"], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "track_id", "class", "direction", "speed_kmh"])
        for fr, tid, lab, d, sp in cnt.events:
            w.writerow([fr, round(fr / fps, 2), tid, lab, d, sp])

    print("\n===== RESULTS =====")
    print(f"frames processed : {idx}")
    for k in ["car", "bus", "truck", "motorcycle", "unknown"]:
        print(f"{k:<11}: {cnt.tally.get(k, 0)}")
    print(f"TOTAL      : {cnt.total}")
    print(f"video -> {out['video']}\ncsv   -> {out['csv']}")
    return cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--video")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--speed", action="store_true", help="enable speed estimation")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    if a.video:
        cfg["video"] = a.video
    if a.show:
        cfg["output"]["show"] = True
    if a.speed:
        cfg["speed"]["enabled"] = True
    run(cfg)


if __name__ == "__main__":
    main()
