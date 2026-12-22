"""Dump vehicle crops from footage (one every N frames per track) for labelling.

    python scripts/extract_crops.py --video data/junction.mp4 --out data/unlabeled --every 8

Then sort them with scripts/label_crops.py into data/crops/<class>/.
"""
import argparse
import os
import sys

import cv2
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.detector import MOG2Detector
from src.tracker import CentroidTracker
from main import resize, crop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="data/unlabeled")
    ap.add_argument("--every", type=int, default=8, help="save a crop every N frames per track")
    ap.add_argument("--min_side", type=int, default=24)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    os.makedirs(a.out, exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    det, trk = MOG2Detector(cfg), CentroidTracker(**cfg["tracker"])
    idx = saved = 0
    stem = os.path.splitext(os.path.basename(a.video))[0]
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize(frame, cfg["resize_width"])
        boxes, _ = det.detect(frame)
        if idx < cfg["warmup_frames"]:
            boxes = []
        for t in trk.update(boxes, idx):
            if len(t.frames) % a.every == 1:
                c = crop(frame, t.box)
                if min(c.shape[:2]) >= a.min_side:
                    cv2.imwrite(os.path.join(a.out, f"{stem}_f{idx:06d}_t{t.id}.jpg"), c)
                    saved += 1
        idx += 1
    print(f"saved {saved} crops to {a.out}")


if __name__ == "__main__":
    main()
