"""Render a PRINTED Arabic character dataset from TrueType fonts.

Covers the "printed" half of the brief and is handy for a quick pipeline
test before the handwritten datasets are downloaded. Output is
<out>/train.npz and <out>/test.npz (use --dataset npz). Train and test use
different random renderings; with --test-fonts you can hold out whole fonts.

Example:
  python make_printed_dataset.py --fonts /path/Amiri-Regular.ttf /path/NotoNaskhArabic-Regular.ttf --out data/printed
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from arabic_ocr.labels import get_label_set
from arabic_ocr.preprocess import canonicalize

DEFAULT_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


def render(ch, font_path, rng, size=96):
    font = ImageFont.truetype(font_path, int(size * rng.uniform(0.55, 0.8)))
    im = Image.new("L", (size * 2, size * 2), 0)
    d = ImageDraw.Draw(im)
    d.text((size, size), ch, fill=255, font=font, anchor="mm")
    a = np.array(im)
    M = cv2.getRotationMatrix2D((size, size), rng.uniform(-8, 8), rng.uniform(0.9, 1.1))
    M[0, 1] += rng.uniform(-0.15, 0.15)
    a = cv2.warpAffine(a, M, a.shape[::-1])
    if rng.random() < 0.3:
        a = cv2.dilate(a, np.ones((2, 2), np.uint8))
    return canonicalize(a)


def build(letters, fonts, per_font, rng):
    X, y = [], []
    for ci, ch in enumerate(letters):
        for f in fonts:
            for _ in range(per_font):
                X.append(render(ch, f, rng))
                y.append(ci)
    return np.stack(X), np.array(y, np.int64)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fonts", nargs="*", default=None)
    p.add_argument("--test-fonts", nargs="*", default=None, help="fonts used only for the test split")
    p.add_argument("--label-set", default="ahcd")
    p.add_argument("--train-per-font", type=int, default=120)
    p.add_argument("--test-per-font", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/printed")
    args = p.parse_args()

    fonts = [f for f in (args.fonts or DEFAULT_FONTS) if Path(f).exists()]
    if not fonts:
        raise SystemExit("No font files found; pass --fonts with Arabic-capable .ttf files")
    test_fonts = [f for f in (args.test_fonts or fonts) if Path(f).exists()]
    letters, _ = get_label_set(args.label_set)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Xtr, ytr = build(letters, fonts, args.train_per_font, rng)
    Xte, yte = build(letters, test_fonts, args.test_per_font, rng)
    np.savez_compressed(out / "train.npz", X=Xtr, y=ytr)
    np.savez_compressed(out / "test.npz", X=Xte, y=yte)
    print(f"fonts: {[Path(f).name for f in fonts]}")
    print(f"train {Xtr.shape}  test {Xte.shape} -> {out}")


if __name__ == "__main__":
    main()
