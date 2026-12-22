"""All figures: class distribution, sample images, confusion matrices, prediction grids, curves."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _short(cfg, name):
    return cfg.display(name) if cfg is not None else name.split("___")[-1].replace("_", " ")


def _save(fig, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_class_distribution(dist, cfg, out):
    """dist: DataFrame index=classes, columns=splits."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottom = np.zeros(len(dist))
    for col in dist.columns:
        ax.bar(range(len(dist)), dist[col].values, bottom=bottom, label=col)
        bottom += dist[col].values
    for i, v in enumerate(bottom):
        ax.text(i, v, int(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(dist)), [_short(cfg, c) for c in dist.index], rotation=35, ha="right")
    ax.set_ylabel("images")
    ax.set_title("Class distribution per split")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    _save(fig, out)


def _thumb(path, size=160):
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size))
    return im


def sample_grid(df, classes, cfg, out, per_class=4, seed=0):
    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 1.6, len(classes) * 1.6))
    axes = np.atleast_2d(axes)
    for i, c in enumerate(classes):
        sub = df[df.label == c]
        sub = sub.sample(min(per_class, len(sub)), random_state=seed)
        for j in range(per_class):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(sub):
                ax.imshow(_thumb(sub.path.iloc[j]))
        axes[i, 0].set_title(_short(cfg, c), fontsize=7, loc="left")
    _save(fig, out)


def plot_confusion(cm, classes, cfg, title, out):
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(1.5 + 0.75 * n, 1.2 + 0.65 * n))
    ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=6.5,
                        color="white" if norm[i, j] > 0.5 else "black")
    names = [_short(cfg, c) for c in classes]
    ax.set_xticks(range(n), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n), names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    _save(fig, out)


def prediction_grid(paths, pred_names, confs, cfg, out, true_names=None, cols=4, title=None):
    """Input images with predicted label + confidence. Green = correct, red = wrong (if truth given)."""
    n = len(paths)
    if n == 0:
        return
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for k in range(n):
        ax = axes[k]
        ax.imshow(_thumb(paths[k], 240))
        txt = f"{_short(cfg, pred_names[k])}\n{confs[k]:.0%}"
        color = "black"
        if true_names is not None:
            ok = true_names[k] == pred_names[k]
            color = "green" if ok else "red"
            if not ok:
                txt += f"\n(true: {_short(cfg, true_names[k])})"
        ax.set_title(txt, fontsize=7.5, color=color)
    if title:
        fig.suptitle(title, fontsize=10)
    _save(fig, out)


def plot_curves(history, out, title="Training curves"):
    e = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(6.5, 3.6))
    ax1.plot(e, [h["train_loss"] for h in history], "o-", label="train loss")
    ax1.plot(e, [h["val_loss"] for h in history], "o--", label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax2 = ax1.twinx()
    ax2.plot(e, [h["train_acc"] for h in history], "s-", color="tab:green", label="train acc")
    ax2.plot(e, [h["val_acc"] for h in history], "s--", color="tab:olive", label="val acc")
    ax2.set_ylabel("accuracy")
    fig.legend(loc="center right", fontsize=8)
    ax1.set_title(title)
    _save(fig, out)


def plot_model_comparison(results, classes, cfg, out):
    """results: {model_name: metrics_dict}. Per-class F1 grouped bars."""
    names = list(results)
    x = np.arange(len(classes))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(classes)), 4.2))
    for i, m in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * w, [results[m]["per_class"][c]["f1"] for c in classes], w,
               label=f"{m} (acc {results[m]['accuracy']:.3f})")
    ax.set_xticks(x, [_short(cfg, c) for c in classes], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("F1 on test")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Per-class F1 - same test split")
    _save(fig, out)
