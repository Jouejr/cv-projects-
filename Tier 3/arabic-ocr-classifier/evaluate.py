"""Character-level evaluation on a held-out split.

This scores the CNN on dataset crops, i.e. with perfect segmentation.
Writes metrics.json (accuracy, macro/weighted precision, recall, F1, top-3),
per_class.csv, per_class_f1.png, classification_report.txt,
confusion_matrix.png, top_confusions.txt and misclassified.png into --out.

Example:
  python evaluate.py --ckpt runs/resnet18/best.pt --dataset ahcd --data-dir data/ahcd
  python evaluate.py --ckpt runs/resnet18/best.pt --dataset folder --data-dir data/captured --split test
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from arabic_ocr.data import DATASETS, CharDataset, load_split
from arabic_ocr.engine import evaluate
from arabic_ocr.metrics import classification_summary
from arabic_ocr.models import load_checkpoint, pick_device
from arabic_ocr.viz import plot_confusion, plot_grid, plot_per_class


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dataset", default="ahcd", choices=DATASETS)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="default: <ckpt dir>/eval_<dataset>_<split>")
    args = p.parse_args()

    device = pick_device(args.device)
    model, meta = load_checkpoint(args.ckpt, device)
    names = meta["class_names"]
    out = Path(args.out or Path(args.ckpt).parent / f"eval_{args.dataset}_{args.split}")
    out.mkdir(parents=True, exist_ok=True)

    X, y = load_split(args.dataset, args.data_dir, args.split, label_set=meta["label_set"])
    dl = DataLoader(CharDataset(X, y, meta["img_size"]), args.batch_size, shuffle=False)
    r = evaluate(model, dl, device)
    preds, labels = r["preds"], r["labels"]

    labels_idx = list(range(len(names)))
    cm = confusion_matrix(labels, preds, labels=labels_idx)
    metrics = classification_summary(labels, preds, len(names))
    metrics.update({"top3_accuracy": r["top3"], "checkpoint": str(args.ckpt), "arch": meta["arch"],
                    "dataset": args.dataset, "split": args.split})

    prec, rec, f1, sup = precision_recall_fscore_support(labels, preds, labels=labels_idx, zero_division=0)
    with open(out / "per_class.csv", "w", encoding="utf-8") as f:
        f.write("class,letter,precision,recall,f1,support\n")
        for i in labels_idx:
            f.write(f"{names[i]},{meta['letters'][i]},{prec[i]:.4f},{rec[i]:.4f},{f1[i]:.4f},{sup[i]}\n")
    plot_per_class(names, prec, rec, f1, out / "per_class_f1.png")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "classification_report.txt").write_text(
        classification_report(labels, preds, labels=labels_idx, target_names=names, digits=4, zero_division=0))
    plot_confusion(cm, names, out / "confusion_matrix.png")

    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], i, j) for i in range(len(names)) for j in range(len(names)) if off[i, j]),
                   reverse=True)[:15]
    with open(out / "top_confusions.txt", "w", encoding="utf-8") as f:
        f.write("count  true -> predicted\n")
        for c, i, j in pairs:
            f.write(f"{c:5d}  {names[i]} ({meta['letters'][i]}) -> {names[j]} ({meta['letters'][j]})\n")

    wrong = np.where(preds != labels)[0][:60]
    plot_grid([X[i] for i in wrong], [f"{names[labels[i]]}>{names[preds[i]]}" for i in wrong],
              out / "misclassified.png", cols=10)

    print(json.dumps(metrics, indent=2))
    print(f"outputs -> {out}")


if __name__ == "__main__":
    main()
