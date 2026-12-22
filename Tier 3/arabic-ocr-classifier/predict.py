"""Batch prediction for single-character images.

Accepts image files and/or folders. For each image it runs the classical
preprocessing (denoise -> binarize -> morphology -> components -> canonical
32x32) and the CNN, then reports the predicted letter and its confidence.

Outputs (in --out):
  predictions.csv     file, letter, name, confidence, top-k, low_confidence flag
  predictions.png     grid: original | processed 32x32 with prediction + confidence
  stages_<name>.png   every preprocessing stage for the first --stages images

Examples:
  python predict.py --ckpt runs/resnet18/best.pt --inputs photos/letters/
  python predict.py --ckpt runs/resnet18/best.pt --inputs a.jpg b.jpg --topk 5 --stages 2
"""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from arabic_ocr.data import IMG_EXTS  # noqa: E402
from arabic_ocr.models import load_checkpoint, pick_device  # noqa: E402
from arabic_ocr.preprocess import canonicalize, load_gray, run_pipeline  # noqa: E402
from arabic_ocr.reader import WordReader  # noqa: E402


def collect(inputs):
    files = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXTS)
        elif p.suffix.lower() in IMG_EXTS:
            files.append(p)
    return files


def process(gray, denoise, binarize):
    small = max(gray.shape) <= 64
    stages = run_pipeline(gray, "none" if small else denoise, binarize)
    stages["canonical"] = canonicalize(stages["clean"])
    return stages


def plot_stages(stages, title, path):
    keys = ["gray", "denoised", "binary", "morph", "clean", "canonical"]
    fig, axes = plt.subplots(1, len(keys), figsize=(2.2 * len(keys), 2.6))
    for a, k in zip(axes, keys):
        img = stages[k] if k in ("gray", "denoised") else 255 - stages[k]
        a.imshow(img, cmap="gray", vmin=0, vmax=255)
        a.set_title(k, fontsize=9)
        a.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_predictions(rows, originals, canon, path, cols=6):
    n = len(rows)
    r = int(np.ceil(n / cols))
    fig, axes = plt.subplots(r, cols * 2, figsize=(cols * 2.4, r * 1.6))
    axes = np.atleast_2d(axes)
    for a in axes.ravel():
        a.axis("off")
    for i, row in enumerate(rows):
        ax_o = axes[i // cols, (i % cols) * 2]
        ax_c = axes[i // cols, (i % cols) * 2 + 1]
        ax_o.imshow(originals[i], cmap="gray")
        ax_o.set_title(Path(row["file"]).name[:14], fontsize=6)
        ax_c.imshow(255 - canon[i], cmap="gray", vmin=0, vmax=255)
        color = "crimson" if row["low_confidence"] else "black"
        ax_c.set_title(f"{row['letter']} {row['name']} {row['confidence']:.2f}", fontsize=7, color=color)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--inputs", nargs="+", required=True, help="image files and/or folders")
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--min-conf", type=float, default=0.4, help="flag predictions below this")
    p.add_argument("--denoise", default="median", choices=["none", "median", "gaussian", "bilateral", "nlm"])
    p.add_argument("--binarize", default="otsu", choices=["otsu", "adaptive", "sauvola"])
    p.add_argument("--stages", type=int, default=1, help="save stage figures for the first N images")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="outputs/predict")
    args = p.parse_args()

    files = collect(args.inputs)
    if not files:
        raise SystemExit("No images found in --inputs")
    device = pick_device(args.device)
    model, meta = load_checkpoint(args.ckpt, device)
    reader = WordReader(model, meta, device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    originals, canon = [], []
    for i, f in enumerate(files):
        gray = load_gray(f)
        st = process(gray, args.denoise, args.binarize)
        originals.append(cv2.resize(gray, (64, max(1, int(64 * gray.shape[0] / gray.shape[1])))))
        canon.append(st["canonical"])
        if i < args.stages:
            plot_stages(st, f.name, out / f"stages_{f.stem}.png")

    probs = np.concatenate([reader.classify(canon[s:s + args.batch_size])
                            for s in range(0, len(canon), args.batch_size)])
    rows = []
    for f, pr in zip(files, probs):
        order = np.argsort(-pr)[:args.topk]
        rows.append({
            "file": str(f),
            "letter": reader.letters[order[0]],
            "name": reader.names[order[0]],
            "confidence": float(pr[order[0]]),
            "topk": " | ".join(f"{reader.letters[j]} {reader.names[j]} {pr[j]:.3f}" for j in order),
            "low_confidence": bool(pr[order[0]] < args.min_conf),
        })
        flag = "  <- low confidence" if rows[-1]["low_confidence"] else ""
        print(f"{f.name:<30} {rows[-1]['letter']}  {rows[-1]['name']:<6} {rows[-1]['confidence']:.3f}{flag}")

    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_predictions(rows, originals, canon, out / "predictions.png")
    print(f"{len(rows)} images -> {out / 'predictions.csv'}, {out / 'predictions.png'}")


if __name__ == "__main__":
    main()
