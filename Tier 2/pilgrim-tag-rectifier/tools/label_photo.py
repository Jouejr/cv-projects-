"""Label a real photo for evaluation: click 4 card corners, type the text.

    python tools/label_photo.py data/raw/IMG_0012.jpg --kind tag

Click the corners in any order (the code sorts them), press ENTER, then type
the card's text in the terminal line by line (empty line to finish). Writes
data/raw/IMG_0012.json next to the photo - the same format the synthetic
generator writes, so evaluate.py --data data/raw works unchanged.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rectifier.preprocess import load_image  # noqa: E402
from rectifier.manual import select_corners  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--kind", choices=["id", "tag"], required=True)
    a = ap.parse_args()
    img = load_image(a.image)
    pts = select_corners(img)
    if pts is None:
        print("cancelled")
        return
    print("Type the card text, one line per field (empty line to finish):")
    lines = []
    while True:
        line = input("> ").strip()
        if not line:
            break
        lines.append(line)
    out = os.path.splitext(a.image)[0] + ".json"
    with open(out, "w") as fh:
        json.dump({"kind": a.kind, "text": "\n".join(lines),
                   "corners": np.array(pts).tolist()}, fh, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
