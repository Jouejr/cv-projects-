"""Plots and annotated images for the report."""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Distinct box colours (BGR)
_COLORS = [(46, 139, 87), (200, 90, 30), (40, 40, 200), (160, 40, 160), (30, 150, 200)]


def plot_curves(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(cm, names, path, normalize=True):
    m = cm.astype(float)
    if normalize:
        m = m / np.maximum(m.sum(1, keepdims=True), 1)
    n = len(names)
    fig, ax = plt.subplots(figsize=(0.38 * n + 2, 0.38 * n + 1.5))
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_per_class(names, prec, rec, f1, path):
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(8, 0.42 * len(names)), 3.8))
    ax.bar(x - 0.27, prec, 0.27, label="precision")
    ax.bar(x, rec, 0.27, label="recall")
    ax.bar(x + 0.27, f1, 0.27, label="F1")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_ylim(min(0.5, float(np.min(f1)) - 0.05), 1.0)
    ax.legend(ncol=3, fontsize=8); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Per-class performance")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_grid(images, titles, path, cols=10, invert=True):
    n = len(images)
    if n == 0:
        return
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.1, rows * 1.3))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for a, img, t in zip(axes, images, titles):
        a.imshow(255 - img if invert else img, cmap="gray", vmin=0, vmax=255)
        a.set_title(t, fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def draw_glyphs(gray, glyphs, labels=None, color_by_word=None):
    """Draw numbered boxes (reading order) and optional text labels."""
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    th = max(1, round(max(out.shape[:2]) / 600))
    for i, g in enumerate(glyphs):
        c = _COLORS[(color_by_word[i] if color_by_word else 0) % len(_COLORS)]
        cv2.rectangle(out, (g.x, g.y), (g.x + g.w, g.y + g.h), c, th)
        txt = str(i + 1) if labels is None else f"{i + 1}:{labels[i]}"
        cv2.putText(out, txt, (g.x, max(10, g.y - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35 * th + 0.1, c, th, cv2.LINE_AA)
    return out
