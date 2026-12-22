"""Check a dataset's train / val / test splits for leakage.

Uses the SAME split procedure as train.py (val carved from train with the
same seed), then reports exact and near-duplicate images shared between
splits and duplicates inside each split. Writes leakage_report.json.

Example:
  python check_leakage.py --dataset ahcd --data-dir data/ahcd
"""
import argparse
import json
from pathlib import Path

from arabic_ocr.data import DATASETS, load_split, stratified_split
from arabic_ocr.leakage import leakage_report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="ahcd", choices=DATASETS)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-bits", type=int, default=2, help="dhash distance for near-duplicates")
    p.add_argument("--out", default="runs/leakage_report.json")
    args = p.parse_args()

    # Raw (non-canonicalized) images, so duplicates are judged on the stored data
    Xtr, ytr = load_split(args.dataset, args.data_dir, "train", canonical=False)
    Xte, _ = load_split(args.dataset, args.data_dir, "test", canonical=False)
    tr, va = stratified_split(ytr, args.val_frac, args.seed)
    report = {"sizes": {"train": len(tr), "val": len(va), "test": len(Xte)}}
    report.update(leakage_report({"train": Xtr[tr], "val": Xtr[va], "test": Xte}, max_bits=args.max_bits))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    shared = report["train_vs_test"]["exact_shared_images"] + report["val_vs_test"]["exact_shared_images"]
    print("OK: no exact train/val image appears in test" if shared == 0 else
          f"WARNING: {shared} test images also appear in train/val; train.py --dedup removes them")


if __name__ == "__main__":
    main()
