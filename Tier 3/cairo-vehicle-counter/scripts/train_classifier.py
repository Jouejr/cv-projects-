"""Transfer-learn MobileNetV3-Small (ImageNet weights) on labelled vehicle crops.

Data layout (ImageFolder):
    data/crops/bus/*.jpg  data/crops/car/*.jpg  data/crops/motorcycle/*.jpg  data/crops/truck/*.jpg

    python scripts/train_classifier.py --data data/crops --epochs 15

Stage 1: freeze the backbone, train only the new head (fast, avoids wrecking features).
Stage 2: unfreeze everything and fine-tune with a 10x smaller learning rate.
Saves models/vehicle_cnn.pt and prints a confusion matrix + per-class accuracy.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, models, transforms


def loaders(root, size, bs, val_frac, seed):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.6, 1.7)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),   # day/night/dust variation
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),  # motion / low-res cams
        transforms.ToTensor(), norm])
    val_tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), norm])

    base = datasets.ImageFolder(root)
    n = len(base)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    tr = Subset(datasets.ImageFolder(root, train_tf), tr_idx)
    va = Subset(datasets.ImageFolder(root, val_tf), val_idx)

    # class-balanced sampling: Cairo footage is mostly cars
    targets = np.array(base.targets)[tr_idx]
    counts = np.bincount(targets, minlength=len(base.classes))
    weights = 1.0 / np.maximum(counts[targets], 1)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    print("classes:", base.classes, "| train counts:", counts.tolist(), "| val:", n_val)
    return (DataLoader(tr, bs, sampler=sampler, num_workers=2),
            DataLoader(va, bs, shuffle=False, num_workers=2), base.classes)


def evaluate(net, dl, dev, k):
    net.eval()
    cm = np.zeros((k, k), int)
    with torch.no_grad():
        for x, y in dl:
            p = net(x.to(dev)).argmax(1).cpu().numpy()
            for t, q in zip(y.numpy(), p):
                cm[t, q] += 1
    return cm.trace() / max(cm.sum(), 1), cm


def run_epochs(net, tr, va, dev, k, epochs, lr, params, tag, best, out, classes, size):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1))
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = lossf(net(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        sched.step()
        acc, _ = evaluate(net, va, dev, k)
        print(f"[{tag}] epoch {ep + 1}/{epochs}  loss {tot / len(tr.dataset):.4f}  val_acc {acc:.3f}")
        if acc >= best:
            best = acc
            torch.save({"state_dict": net.state_dict(), "classes": classes, "input_size": size}, out)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/crops")
    ap.add_argument("--out", default="models/vehicle_cnn.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--head_epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tr, va, classes = loaders(a.data, a.size, a.bs, a.val, a.seed)
    k = len(classes)
    net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, k)
    net.to(dev)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    # stage 1: head only
    for p in net.features.parameters():
        p.requires_grad = False
    best = run_epochs(net, tr, va, dev, k, a.head_epochs, 1e-3,
                      [p for p in net.parameters() if p.requires_grad], "head", 0.0, a.out, classes, a.size)
    # stage 2: full fine-tune
    for p in net.parameters():
        p.requires_grad = True
    best = run_epochs(net, tr, va, dev, k, a.epochs - a.head_epochs, 1e-4,
                      net.parameters(), "finetune", best, a.out, classes, a.size)

    net.load_state_dict(torch.load(a.out, map_location=dev)["state_dict"])
    acc, cm = evaluate(net, va, dev, k)
    print(f"\nbest val accuracy: {acc:.3f}\nconfusion matrix (rows=true, cols=pred) {classes}")
    print(cm)
    for i, c in enumerate(classes):
        print(f"  {c:<11} acc {cm[i, i] / max(cm[i].sum(), 1):.3f}  (n={cm[i].sum()})")
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
