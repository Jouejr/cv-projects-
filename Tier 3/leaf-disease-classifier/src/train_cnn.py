"""Step 3 - transfer learning (Week 12).

Stage 1 (required): frozen ImageNet backbone, train only the new head.
    python -m src.train_cnn --arch mobilenet_v2 --epochs 10
Stage 2 (optional, separate): fine-tune the last N backbone blocks at a low learning rate,
starting from the best stage-1 weights.
    python -m src.train_cnn --stage finetune --finetune-blocks 3 --epochs 8 --lr 1e-4

Outputs: models/cnn_frozen.pt | models/cnn_finetuned.pt, models/<same name>_meta.json,
         results/figures/curves_cnn_<stage>.png
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .cnn import (build_model, eval_tf, freeze_bn_stats, head_and_backbone_params, load_checkpoint,
                  save_checkpoint, train_tf, trainable, unfreeze_last)
from .config import CropConfig
from .metrics import save_json
from .visualize import plot_curves


class LeafCSV(Dataset):
    def __init__(self, csv, classes, tf):
        self.df = pd.read_csv(csv)
        self.idx = {c: i for i, c in enumerate(classes)}
        self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(r.path).convert("RGB")), self.idx[r.label]


def run_epoch(net, loader, crit, device, opt=None):
    train = opt is not None
    if train:
        net.train()
        freeze_bn_stats(net)
    else:
        net.eval()
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = net(x)
            loss = crit(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tomato.json")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--fig-dir", default="results/figures")
    ap.add_argument("--stage", choices=["frozen", "finetune"], default="frozen")
    ap.add_argument("--arch", default="mobilenet_v2",
                    choices=["mobilenet_v2", "mobilenet_v3_large", "efficientnet_b0", "resnet50"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-3 (frozen) / 1e-4 (finetune)")
    ap.add_argument("--finetune-blocks", type=int, default=3)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--class-weights", action="store_true", help="inverse-frequency loss weights")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="debug/tests only (offline)")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = CropConfig(a.config)
    sp, md = Path(a.splits), Path(a.models_dir)
    md.mkdir(parents=True, exist_ok=True)
    classes = json.loads((sp / "classes.json").read_text())

    def loader(name, tf, shuffle):
        return DataLoader(LeafCSV(sp / f"{name}.csv", classes, tf), batch_size=a.bs, shuffle=shuffle,
                          num_workers=a.workers, pin_memory=device == "cuda")

    tr, va = loader("train", train_tf(a.img_size), True), loader("val", eval_tf(a.img_size), False)

    if a.stage == "frozen":
        net = build_model(a.arch, len(classes), pretrained=not a.no_pretrained).to(device)
        lr = a.lr or 1e-3
        opt = torch.optim.AdamW(trainable(net), lr=lr, weight_decay=1e-4)
        out_ckpt = md / "cnn_frozen.pt"
    else:
        src = md / "cnn_frozen.pt"
        if not src.exists():
            raise SystemExit("Run the frozen stage first (models/cnn_frozen.pt missing).")
        net, ck = load_checkpoint(src, device)
        a.arch = ck["arch"]
        unfreeze_last(net, a.arch, a.finetune_blocks)
        lr = a.lr or 1e-4
        hp, bp = head_and_backbone_params(net, a.arch)
        opt = torch.optim.AdamW([{"params": hp, "lr": lr}, {"params": bp, "lr": lr / 2}], weight_decay=1e-4)
        out_ckpt = md / "cnn_finetuned.pt"

    n_train = sum(p.numel() for p in trainable(net))
    n_total = sum(p.numel() for p in net.parameters())
    print(f"[{a.stage}] {a.arch}: {n_train:,} trainable / {n_total:,} params | device={device}")

    weight = None
    if a.class_weights:
        counts = tr.dataset.df.label.value_counts().reindex(classes).values.astype(float)
        weight = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    hist, best, bad = [], -1.0, 0
    t_start = time.perf_counter()
    for ep in range(1, a.epochs + 1):
        t = time.perf_counter()
        tl, tacc = run_epoch(net, tr, crit, device, opt)
        vl, vacc = run_epoch(net, va, crit, device)
        sched.step()
        hist.append({"epoch": ep, "train_loss": tl, "train_acc": tacc, "val_loss": vl, "val_acc": vacc,
                     "seconds": time.perf_counter() - t})
        print(f"ep {ep:02d}  train {tl:.4f}/{tacc:.4f}  val {vl:.4f}/{vacc:.4f}  ({hist[-1]['seconds']:.0f}s)")
        if vacc > best:
            best, bad = vacc, 0
            save_checkpoint(out_ckpt, net, a.arch, classes, a.img_size, cfg.raw, a.stage)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break
    train_time = time.perf_counter() - t_start

    plot_curves(hist, Path(a.fig_dir) / f"curves_cnn_{a.stage}.png", f"{a.arch} - {a.stage}")
    meta = {"model": f"CNN {a.arch} ({a.stage})", "arch": a.arch, "stage": a.stage, "lr": lr,
            "finetune_blocks": a.finetune_blocks if a.stage == "finetune" else 0,
            "trainable_params": n_train, "total_params": n_total, "best_val_acc": best,
            "epochs_run": len(hist), "device": device, "train_time_s": {"total": train_time}, "history": hist}
    save_json(meta, md / f"{out_ckpt.stem}_meta.json")
    print(f"Saved {out_ckpt} | best val acc {best:.4f} | train time {train_time:.0f}s")


if __name__ == "__main__":
    main()
