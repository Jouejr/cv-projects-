"""Turn a photo of a hand-written alphabet sheet into a labelled test set.

How to capture:
  1. On white paper, write the 28 letters in alphabetical order (ا ب ت ... ي),
     right-to-left, row after row, with clear gaps between letters and rows.
     You can repeat the alphabet several times on one sheet.
  2. Photograph it flat, in good light, filling the frame.
  3. python capture_sheet.py --image sheet1.jpg --out data/captured/test --writer youssef

The script segments every glyph in reading order (top-to-bottom lines,
right-to-left within a line) and labels glyph k as letter (start + k) mod 28.
Check <out>/../<stem>_check.png - if a count is off (a letter merged or split)
fix that glyph or re-shoot before using the crops.
"""
import argparse
from pathlib import Path

import cv2

from arabic_ocr.labels import get_label_set
from arabic_ocr.preprocess import canonicalize, load_gray, preprocess
from arabic_ocr.segment import segment_lines, segment_word
from arabic_ocr.viz import draw_glyphs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="data/captured/test")
    p.add_argument("--label-set", default="ahcd")
    p.add_argument("--start", type=int, default=0, help="class index of the first glyph")
    p.add_argument("--writer", default="w0", help="prefix for file names")
    p.add_argument("--binarize", default="sauvola", choices=["otsu", "adaptive", "sauvola"])
    p.add_argument("--max-side", type=int, default=2000)
    args = p.parse_args()

    letters, names = get_label_set(args.label_set)
    gray = load_gray(args.image)
    s = args.max_side / max(gray.shape)
    if s < 1:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ink = preprocess(gray, binarize_method=args.binarize)

    glyphs = []
    for y0, y1 in segment_lines(ink):
        line = segment_word(ink[y0:y1])
        for g in line:
            g.y += y0
        glyphs += line

    out = Path(args.out)
    stem = Path(args.image).stem
    labels = []
    for k, g in enumerate(glyphs):
        cls = (args.start + k) % len(letters)
        labels.append(names[cls])
        d = out / names[cls]
        d.mkdir(parents=True, exist_ok=True)
        # Saved dark-on-light like a normal photo crop; the folder loader re-binarizes
        cv2.imwrite(str(d / f"{args.writer}_{stem}_{k:03d}.png"), 255 - canonicalize(g.mask, size=64, pad=6))

    check = out.parent / f"{stem}_check.png"
    cv2.imwrite(str(check), draw_glyphs(gray, glyphs, labels))
    n = len(glyphs)
    print(f"{n} glyphs -> {out}  (check: {check})")
    if n % len(letters):
        print(f"WARNING: {n} is not a multiple of {len(letters)}; some letters were merged or split. "
              "Inspect the check image before using these labels.")


if __name__ == "__main__":
    main()
