"""Demo: read a photo of a single character, a word, or a whole page.

Examples:
  python read_word.py --ckpt runs/resnet18/best.pt --image samples/word.jpg
  python read_word.py --ckpt runs/resnet18/best.pt --image samples/page.jpg --mode page
  python read_word.py --ckpt runs/resnet18/best.pt --image samples/beh.jpg --mode char

Saves <image>_annotated.png (boxes numbered in reading order) and
<image>_binary.png next to the output folder, and prints the text.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from arabic_ocr.labels import get_label_set
from arabic_ocr.models import load_checkpoint, pick_device
from arabic_ocr.preprocess import load_gray, prepare_char_image
from arabic_ocr.reader import WordReader, load_lexicon
from arabic_ocr.viz import draw_glyphs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--mode", default="word", choices=["char", "word", "page"])
    p.add_argument("--lexicon", default="data/lexicon_ar.txt", help="'' to disable")
    p.add_argument("--binarize", default="sauvola", choices=["otsu", "adaptive", "sauvola"])
    p.add_argument("--denoise", default="median", choices=["none", "median", "gaussian", "bilateral", "nlm"])
    p.add_argument("--no-dot-prior", action="store_true", help="disable the dot-position prior")
    p.add_argument("--split-connected", action="store_true",
                   help="EXPERIMENTAL: try to cut joined (cursive) letters")
    p.add_argument("--max-side", type=int, default=1600, help="downscale large phone photos")
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()

    device = pick_device(args.device)
    model, meta = load_checkpoint(args.ckpt, device)
    letters, names = get_label_set(meta["label_set"])
    lexicon = load_lexicon(args.lexicon, letters) if args.lexicon else []
    reader = WordReader(model, meta, device, lexicon=lexicon, binarize_method=args.binarize,
                        denoise_method=args.denoise, dot_prior=not args.no_dot_prior)

    gray = load_gray(args.image)
    s = args.max_side / max(gray.shape)
    if s < 1:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    cv2.imwrite(str(out / f"{stem}_binary.png"), 255 - reader.binarize(gray))

    if args.mode == "char":
        crop = prepare_char_image(gray)
        probs = reader.classify([crop])[0]
        order = np.argsort(-probs)[:args.topk]
        for i in order:
            print(f"{letters[i]}  {names[i]:<6} {probs[i]:.3f}")
        cv2.imwrite(str(out / f"{stem}_input32.png"), 255 - crop)
        return

    if args.mode == "word":
        lines = [[reader.read_word(gray, split_connected=args.split_connected)]]
    else:
        lines = reader.read_page(gray, split_connected=args.split_connected)

    glyphs, labels, word_ids, wid = [], [], [], 0
    for li, line in enumerate(lines, 1):
        texts = []
        for res in line:
            texts.append(res.text)
            glyphs += res.glyphs
            labels += [names[i] for i in res.probs.argmax(1)]
            word_ids += [wid] * len(res.glyphs)
            wid += 1
            extra = f"  (raw: {res.raw})" if res.raw != res.text else ""
            print(f"  word: {res.text}{extra}  conf={res.confidence:.2f}  glyphs={len(res.glyphs)}")
            for g, pr in zip(res.glyphs, res.probs):
                j = int(pr.argmax())
                print(f"      {letters[j]}  {names[j]:<6} {pr[j]:.2f}  box={g.bbox}")
        print(f"line {li}: {' '.join(texts)}")

    ann = draw_glyphs(gray, glyphs, labels, color_by_word=word_ids)
    cv2.imwrite(str(out / f"{stem}_annotated.png"), ann)
    print(f"annotated image -> {out / f'{stem}_annotated.png'}")


if __name__ == "__main__":
    main()
