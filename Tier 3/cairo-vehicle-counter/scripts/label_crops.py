"""Keyboard labeller: shows each crop, you press a key, it moves to data/crops/<class>/.

    python scripts/label_crops.py --src data/unlabeled

Keys:  c = car   b = bus   t = truck   m = motorcycle   d = delete (not a vehicle / bad crop)
       s = skip  q = quit
"""
import argparse
import os
import shutil

import cv2

KEYS = {ord("c"): "car", ord("b"): "bus", ord("t"): "truck", ord("m"): "motorcycle"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/unlabeled")
    ap.add_argument("--dst", default="data/crops")
    a = ap.parse_args()
    for c in KEYS.values():
        os.makedirs(os.path.join(a.dst, c), exist_ok=True)
    os.makedirs(os.path.join(a.src, "_rejected"), exist_ok=True)

    files = sorted(f for f in os.listdir(a.src) if f.lower().endswith((".jpg", ".png")))
    for i, f in enumerate(files):
        p = os.path.join(a.src, f)
        img = cv2.imread(p)
        if img is None:
            continue
        s = 256 / max(img.shape[:2])
        view = cv2.resize(img, None, fx=s, fy=s)
        cv2.imshow("c=car b=bus t=truck m=moto d=reject s=skip q=quit", view)
        print(f"[{i + 1}/{len(files)}] {f}")
        k = cv2.waitKey(0) & 0xFF
        if k == ord("q"):
            break
        if k in KEYS:
            shutil.move(p, os.path.join(a.dst, KEYS[k], f))
        elif k == ord("d"):
            shutil.move(p, os.path.join(a.src, "_rejected", f))
    cv2.destroyAllWindows()
    for c in KEYS.values():
        print(f"{c:<11}{len(os.listdir(os.path.join(a.dst, c)))}")


if __name__ == "__main__":
    main()
