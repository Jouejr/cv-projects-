"""Synthetic junction clip with a known ground truth, to test the pipeline end-to-end
before real footage is ready.

    python scripts/make_demo_video.py --out data/demo.mp4
    python main.py --video data/demo.mp4 --speed
"""
import argparse
import cv2
import numpy as np

# (class, w, h, colour, speed px/frame)
TYPES = {"car": (70, 40, (40, 40, 200), 7), "bus": (190, 60, (30, 160, 230), 5),
         "truck": (150, 70, (60, 140, 60), 5), "motorcycle": (26, 34, (200, 60, 20), 9)}


def background(W, H):
    bg = np.full((H, W, 3), (95, 100, 105), np.uint8)
    cv2.rectangle(bg, (0, 0), (W, 120), (170, 190, 200), -1)          # buildings / sky
    cv2.rectangle(bg, (0, H - 70), (W, H), (150, 160, 150), -1)       # pavement
    for x in range(0, W, 60):
        cv2.line(bg, (x, 300), (x + 30, 300), (230, 230, 230), 3)     # lane dashes
    noise = np.random.default_rng(0).integers(0, 12, bg.shape, dtype=np.uint8)
    return cv2.add(bg, noise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo.mp4")
    ap.add_argument("--frames", type=int, default=900)
    a = ap.parse_args()
    W, H = 960, 540
    rng = np.random.default_rng(1)
    bg = background(W, H)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))

    seq = ["car", "car", "motorcycle", "bus", "car", "truck", "car", "motorcycle", "car", "bus", "truck", "car"]
    spawns = [(90 + 60 * i, seq[i], (180, 360)[i % 2]) for i in range(len(seq))]  # (frame, class, lane y)
    live, truth = [], {}
    for f in range(a.frames):
        frame = bg.copy()
        for sf, cls, lane in spawns:
            if sf == f:
                live.append([cls, -TYPES[cls][0], lane])
        for v in live:
            cls, x, lane = v
            w, h, col, sp = TYPES[cls]
            # vehicles move left -> right, crossing the counting line at x=480
            v[1] += sp
            y = lane + 80 - h // 2
            cv2.rectangle(frame, (int(v[1]), y), (int(v[1]) + w, y + h), col, -1)
            cv2.rectangle(frame, (int(v[1]) + 6, y + 4), (int(v[1]) + w // 3, y + h // 3), (40, 40, 40), -1)
            if x < 480 - w / 2 <= v[1]:
                truth[cls] = truth.get(cls, 0) + 1
        live = [v for v in live if v[1] < W + 10]
        frame = cv2.add(frame, rng.integers(0, 6, frame.shape, dtype=np.uint8))
        vw.write(frame)
    vw.release()
    print(f"wrote {a.out}; ground truth counts: {truth}  (set count_line to [[480,130],[480,520]])")


if __name__ == "__main__":
    main()
