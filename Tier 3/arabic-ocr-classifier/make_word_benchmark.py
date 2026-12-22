"""Build a word-level test set from HELD-OUT test characters.

No public dataset gives Arabic words written as separated handwritten
letters, so we compose them: for every lexicon word we sample a different
writer's test-set image for each letter and paste them right-to-left with
random spacing, size, baseline jitter, blur and paper noise. Only the TEST
split is used, so the classifier has never seen these strokes.

Output: <out>/images/*.png and <out>/labels.csv (file,text,boxes)
where boxes is a JSON list of ground-truth letter boxes in reading order.

Example:
  python make_word_benchmark.py --dataset ahcd --data-dir data/ahcd --out data/words_synth
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from arabic_ocr.data import DATASETS, default_label_set, load_split
from arabic_ocr.labels import get_label_set
from arabic_ocr.reader import load_lexicon


def compose_word(word, pools, letters, rng, h=64, return_boxes=False):
    """Paste letter images right-to-left onto a white canvas.

    With return_boxes=True also returns the ground-truth box (x, y, w, h) of
    every letter in reading order, used to score segmentation separately.
    """
    tiles = []
    for ch in word:
        cls = letters.index(ch)
        img = pools[cls][rng.integers(len(pools[cls]))]
        s = int(h * rng.uniform(0.8, 1.15))
        big = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)
        ys, xs = np.where(big > 60)
        tiles.append(big[ys.min():ys.max() + 1, xs.min():xs.max() + 1])

    gaps = [int(rng.integers(6, 18)) for _ in tiles]
    width = sum(t.shape[1] for t in tiles) + sum(gaps) + 40
    height = int(h * 1.8)
    canvas = np.zeros((height, width), np.uint8)
    x = width - 20                                   # start at the right edge
    boxes = []
    for t, g in zip(tiles, gaps):
        th, tw = t.shape
        y = (height - th) // 2 + int(rng.integers(-5, 6))
        y = int(np.clip(y, 0, height - th))
        x -= tw
        region = canvas[y:y + th, x:x + tw]
        np.maximum(region, t, out=region)
        boxes.append((int(x), int(y), int(tw), int(th)))
        x -= g

    ink = canvas.astype(np.float32) / 255.0
    paper = rng.uniform(200, 245)
    pen = rng.uniform(10, 70)
    img = paper * (1 - ink) + pen * ink
    # Uneven lighting + sensor noise + slight blur, like a phone photo
    grad = np.linspace(rng.uniform(-20, 0), rng.uniform(0, 20), width)[None, :]
    img = img + grad + rng.normal(0, rng.uniform(2, 8), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return (img, boxes) if return_boxes else img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="ahcd", choices=DATASETS)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--label-set", default=None)
    p.add_argument("--lexicon", default="data/lexicon_ar.txt")
    p.add_argument("--variants", type=int, default=3, help="renderings per word")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", default="data/words_synth")
    args = p.parse_args()

    X, y = load_split(args.dataset, args.data_dir, "test", label_set=args.label_set)
    label_set = args.label_set or default_label_set(args.dataset, int(y.max()) + 1)
    letters, _ = get_label_set(label_set)
    pools = {c: X[y == c] for c in range(len(letters)) if (y == c).any()}
    words = [w for w in load_lexicon(args.lexicon, letters)
             if all(letters.index(ch) in pools for ch in w)]

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for wi, w in enumerate(words):
        for v in range(args.variants):
            name = f"w{wi:04d}_{v}.png"
            img, boxes = compose_word(w, pools, letters, rng, return_boxes=True)
            cv2.imwrite(str(out / "images" / name), img)
            rows.append((name, w, json.dumps(boxes)))
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "text", "boxes"])
        wr.writerows(rows)
    print(f"{len(rows)} word images ({len(words)} words x {args.variants}) -> {out}")


if __name__ == "__main__":
    main()
