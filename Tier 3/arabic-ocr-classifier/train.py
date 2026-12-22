"""Train the character classifier.

Two-stage transfer learning:
  stage 1 (--freeze-epochs): backbone frozen, only the new head learns
  stage 2: whole network fine-tuned, backbone at a 10x smaller LR

Example:
  python train.py --dataset ahcd --data-dir data/ahcd --arch resnet18 --epochs 15
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from arabic_ocr.data import DATASETS, CharDataset, default_label_set, load_split, stratified_split
from arabic_ocr.engine import evaluate, train_one_epoch
from arabic_ocr.labels import get_label_set
from arabic_ocr.leakage import drop_duplicates_of
from arabic_ocr.models import (ARCHS, build_model, param_groups, pick_device, save_checkpoint,
                               set_backbone_trainable)
from arabic_ocr.viz import plot_curves, plot_grid


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="ahcd", choices=DATASETS)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--label-set", default=None, help="ahcd (28) or hijja (29); inferred if omitted")
    p.add_argument("--arch", default="resnet18", choices=ARCHS)
    p.add_argument("--no-pretrained", action="store_true", help="random init (ablation)")
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--freeze-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr-mult", type=float, default=0.1)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=5, help="early stopping on val acc")
    p.add_argument("--dedup", action="store_true",
                   help="drop training images that are byte-identical to test images")
    p.add_argument("--limit", type=int, default=0, help="use only N training images (quick tests)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs/exp")
    return p.parse_args()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(model, args, epochs_left, steps_per_epoch):
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.backbone_lr_mult))
    total = epochs_left * steps_per_epoch
    if total < 20:      # too few steps for a warm-up/anneal cycle (tiny smoke runs)
        return opt, None
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=total, pct_start=0.2)
    return opt, sched


def main():
    args = parse_args()
    seed_all(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)

    X, y = load_split(args.dataset, args.data_dir, "train", label_set=args.label_set)
    num_classes = int(y.max()) + 1
    label_set = args.label_set or default_label_set(args.dataset, num_classes)
    letters, names = get_label_set(label_set)
    num_classes = len(letters)
    n_dropped = 0
    if args.dedup:
        Xte, _ = load_split(args.dataset, args.data_dir, "test", label_set=args.label_set)
        X, y, n_dropped = drop_duplicates_of(X, y, Xte)
        print(f"dedup: removed {n_dropped} training images duplicated in test")
    if args.limit:
        idx = np.random.default_rng(args.seed).permutation(len(y))[:args.limit]
        X, y = X[idx], y[idx]
    tr_idx, va_idx = stratified_split(y, args.val_frac, args.seed)
    # Validation comes from TRAIN only; the official test split is never touched here
    (out / "split.json").write_text(json.dumps(
        {"seed": args.seed, "val_frac": args.val_frac, "train_idx": tr_idx.tolist(),
         "val_idx": va_idx.tolist(), "dedup_removed": n_dropped}))
    print(f"device={device} | train={len(tr_idx)} val={len(va_idx)} | classes={num_classes} ({label_set})")

    # Sanity-check image orientation/polarity before spending time training
    pick = [int(np.where(y == c)[0][0]) for c in range(num_classes) if (y == c).any()]
    plot_grid([X[i] for i in pick], [names[y[i]] for i in pick], out / "samples.png", cols=10)

    train_ds = CharDataset(X[tr_idx], y[tr_idx], args.img_size, train=True, seed=args.seed)
    val_ds = CharDataset(X[va_idx], y[va_idx], args.img_size, train=False)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers,
                          drop_last=len(train_ds) > args.batch_size)
    val_dl = DataLoader(val_ds, args.batch_size * 2, shuffle=False, num_workers=args.workers)

    model = build_model(args.arch, num_classes, pretrained=not args.no_pretrained).to(device)
    meta = {"arch": args.arch, "num_classes": num_classes, "label_set": label_set,
            "img_size": args.img_size, "class_names": names, "letters": letters,
            "dataset": args.dataset, "args": vars(args)}
    (out / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    freeze = args.freeze_epochs if args.arch != "smallcnn" else 0
    history, best_acc, bad_epochs = [], -1.0, 0
    stage = None
    for epoch in range(1, args.epochs + 1):
        new_stage = "head" if epoch <= freeze else "full"
        if new_stage != stage:
            stage = new_stage
            set_backbone_trainable(model, stage == "full")
            left = (freeze - epoch + 1) if stage == "head" else (args.epochs - epoch + 1)
            opt, sched = make_optimizer(model, args, left, len(train_dl))
            print(f"-- stage: {'head only (backbone frozen)' if stage == 'head' else 'full fine-tune'}")

        tr = train_one_epoch(model, train_dl, opt, device, sched)
        va = evaluate(model, val_dl, device)
        history.append({"epoch": epoch, "stage": stage, "train_loss": tr["loss"], "train_acc": tr["acc"],
                        "val_loss": va["loss"], "val_acc": va["acc"], "val_top3": va["top3"]})
        print(f"epoch {epoch:02d} [{stage}] train loss {tr['loss']:.3f} acc {tr['acc']:.4f} | "
              f"val loss {va['loss']:.3f} acc {va['acc']:.4f} top3 {va['top3']:.4f} | {tr['time']:.0f}s")

        save_checkpoint(out / "last.pt", model, meta)
        if va["acc"] > best_acc:
            best_acc, bad_epochs = va["acc"], 0
            save_checkpoint(out / "best.pt", model, {**meta, "epoch": epoch, "val_acc": best_acc})
        else:
            bad_epochs += 1
            if stage == "full" and bad_epochs >= args.patience:
                print(f"early stopping (no val improvement for {args.patience} epochs)")
                break

    with open(out / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_curves(history, out / "curves.png")
    print(f"best val acc {best_acc:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
