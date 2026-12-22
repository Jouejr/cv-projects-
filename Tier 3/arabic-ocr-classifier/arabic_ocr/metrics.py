"""Metrics for the separate evaluation of segmentation and classification."""
import numpy as np
from sklearn.metrics import precision_recall_fscore_support


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def match_boxes(pred, gt, thr=0.5):
    """Greedy one-to-one matching by IoU. Returns list of (pred_i, gt_j, iou)."""
    cand = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)),
                  reverse=True)
    used_p, used_g, pairs = set(), set(), []
    for v, i, j in cand:
        if v < thr:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((i, j, v))
    return pairs


class SegmentationScorer:
    """Accumulates box-level precision/recall/F1 and word-level count accuracy."""

    def __init__(self, thr=0.5):
        self.thr = thr
        self.tp = self.n_pred = self.n_gt = 0
        self.count_ok = self.order_ok = self.words = 0
        self.ious = []

    def add(self, pred_boxes, gt_boxes):
        pairs = match_boxes(pred_boxes, gt_boxes, self.thr)
        self.tp += len(pairs)
        self.n_pred += len(pred_boxes)
        self.n_gt += len(gt_boxes)
        self.words += 1
        self.count_ok += len(pred_boxes) == len(gt_boxes)
        # reading order: every glyph matched AND matched to the same index
        self.order_ok += len(pairs) == len(gt_boxes) == len(pred_boxes) and all(i == j for i, j, _ in pairs)
        self.ious += [v for *_, v in pairs]
        return pairs

    def result(self):
        p = self.tp / self.n_pred if self.n_pred else 0.0
        r = self.tp / self.n_gt if self.n_gt else 0.0
        return {
            "glyph_precision": p,
            "glyph_recall": r,
            "glyph_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "mean_iou_of_matches": float(np.mean(self.ious)) if self.ious else 0.0,
            "words_with_correct_glyph_count": self.count_ok / self.words if self.words else 0.0,
            "words_perfectly_segmented_in_order": self.order_ok / self.words if self.words else 0.0,
        }


def classification_summary(y_true, y_pred, n_classes):
    labels = list(range(n_classes))
    out = {"n": int(len(y_true)), "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
           if len(y_true) else 0.0}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg,
                                                     zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = float(p), float(r), float(f)
    return out
