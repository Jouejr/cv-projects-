"""Training / evaluation loops."""
import time

import numpy as np
import torch
import torch.nn as nn


def train_one_epoch(model, loader, optimizer, device, scheduler=None, label_smoothing=0.1):
    model.train()
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    total, correct, loss_sum = 0, 0, 0.0
    t0 = time.time()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = crit(out, y)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        loss_sum += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        total += len(y)
    return {"loss": loss_sum / total, "acc": correct / total, "time": time.time() - t0}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1)
        probs.append(p.cpu().numpy())
        labels.append(np.asarray(y))
    return np.concatenate(probs), np.concatenate(labels)


@torch.no_grad()
def evaluate(model, loader, device):
    probs, labels = predict(model, loader, device)
    eps = 1e-9
    loss = float(-np.log(probs[np.arange(len(labels)), labels] + eps).mean())
    preds = probs.argmax(1)
    top3 = np.argsort(-probs, axis=1)[:, :3]
    return {
        "loss": loss,
        "acc": float((preds == labels).mean()),
        "top3": float((top3 == labels[:, None]).any(1).mean()),
        "probs": probs,
        "labels": labels,
        "preds": preds,
    }
