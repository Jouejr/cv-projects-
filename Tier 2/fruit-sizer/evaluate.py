#!/usr/bin/env python3
"""Evaluate measurement accuracy (and segmentation quality) against ground truth.

  python evaluate.py synthetic/tomato --produce tomato --calib calib/synthetic_estimated.npz --ablation
  python evaluate.py my_photos/ --produce date --calib calib/phone.npz --gt my_photos/gt.csv

Ground truth (CSV):  image, item, length_mm, width_mm  [, stage] [, cx_mm, cy_mm]
  * length = longest dimension, width = largest dimension perpendicular to it
    (vernier calipers, fruit in the same resting pose as in the photo).
Ground-truth masks (optional): <image stem>_mask.png next to the image,
  pixel value = item number from gt.csv (0 = background). A plain binary mask
  (0/255) also works - then only image-level foreground IoU/Dice is reported.

Matching of predicted fruit to ground truth, in order of preference:
  1. GT instance mask overlap   2. plane position (cx_mm, cy_mm)   3. left-to-right order.

Metrics: MAE, bias, RMSE, MAPE (%), max error, % within 1 / 2 mm, size-class
accuracy, detection recall/precision; segmentation IoU, Dice and boundary-F1
(1 mm tolerance) per fruit; ripeness accuracy only with --ripeness (stretch goal).
Nothing is estimated or filled in: if a metric cannot be computed it is omitted.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import cv2
import numpy as np

from fruitsizer import (measure_image, Options, load_calibration, load_produce_config, approximate_calibration,
                        reference_from_ruler)
from fruitsizer.config import size_class

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ I/O + matching
def read_gt(path):
    by_img = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            by_img[r["image"]].append(r)
    return by_img


def load_gt_mask(folder, image_name, cal, shape):
    p = os.path.join(folder, os.path.splitext(image_name)[0] + "_mask.png")
    if not os.path.exists(p):
        return None, False
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m.shape != shape[:2]:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    binary = set(np.unique(m)) <= {0, 255}
    if cal is not None and np.any(cal.dist):     # bring into the undistorted frame used by the pipeline
        mx, my = cv2.initUndistortRectifyMap(cal.K, cal.dist, None, cal.K, (shape[1], shape[0]), cv2.CV_32FC1)
        m = cv2.remap(m, mx, my, cv2.INTER_NEAREST)
    return m, binary


def match(res, gts, gt_mask=None, pred_lab=None, max_dist=25.0):
    preds = res.items
    if not preds or not gts:
        return []
    if gt_mask is not None and pred_lab is not None:
        pairs, used = [], set()
        for it in preds:
            vals = gt_mask[pred_lab == it.label]
            vals = vals[vals > 0]
            if not len(vals):
                continue
            v = int(np.bincount(vals).argmax())
            g = next((g for g in gts if int(g["item"]) == v), None)
            if g is not None and v not in used:
                used.add(v)
                pairs.append((it, g))
        return pairs
    if "cx_mm" in gts[0] and gts[0]["cx_mm"] not in ("", None) and res.opt.geometry == "homography":
        from scipy.optimize import linear_sum_assignment
        P = np.array([it.m.centroid_mm for it in preds])
        G = np.array([[float(g["cx_mm"]), float(g["cy_mm"])] for g in gts])
        D = np.linalg.norm(P[:, None] - G[None], axis=2)
        ri, ci = linear_sum_assignment(D)
        return [(preds[i], gts[j]) for i, j in zip(ri, ci) if D[i, j] < max_dist]
    return list(zip(preds, sorted(gts, key=lambda g: int(g["item"]))))


# ------------------------------------------------------------------ segmentation metrics
def iou_dice(a, b):
    inter, union, s = (a & b).sum(), (a | b).sum(), a.sum() + b.sum()
    return (inter / union if union else float("nan")), (2 * inter / s if s else float("nan"))


def boundary_f1(a, b, tol_px):
    def edge(m):
        m = m.astype(np.uint8)
        return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
    ea, eb = edge(a), edge(b)
    if not ea.any() or not eb.any():
        return float("nan")
    da = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 3)
    prec = (db[ea] <= tol_px).mean()
    rec = (da[eb] <= tol_px).mean()
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


# ------------------------------------------------------------------ run
def read_ruler(path):
    if not path or not os.path.exists(path):
        return None
    with open(path) as fh:
        return {r["image"]: r for r in csv.DictReader(fh)}


def run(folder, gt, cal, cfg, opt, ripeness=False, ruler=None):
    recs, n_pred, n_gt, fails, seg_img = [], 0, 0, 0, []
    for name, gts in sorted(gt.items()):
        img = cv2.imread(os.path.join(folder, name))
        n_gt += len(gts)
        if img is None:
            fails += 1
            continue
        mref = None
        if ruler is not None:
            r = ruler[name]
            c0 = (cal or approximate_calibration(img.shape[1], img.shape[0])).scaled_to(img.shape[1], img.shape[0])
            p = c0.undistort_points([[float(r["x1"]), float(r["y1"])], [float(r["x2"]), float(r["y2"])]])
            mref = reference_from_ruler(p[0], p[1], float(r["mm"]))
        try:
            res = measure_image(img, cal, cfg, opt, mref)
        except RuntimeError:
            fails += 1
            continue
        if ripeness:
            from fruitsizer.quality import grade_result
            grade_result(res, cfg)
        n_pred += len(res.items)
        c = cal.scaled_to(img.shape[1], img.shape[0]) if cal is not None else None
        gmask, binary = load_gt_mask(folder, name, c, img.shape)
        plab = res.labels_in_image() if gmask is not None else None
        tol = max(1.0, res.ref.px_per_mm * 1.0)          # 1 mm in image pixels at the reference
        if gmask is not None:
            fg_iou, fg_dice = iou_dice(plab > 0, gmask > 0)
            seg_img.append((fg_iou, fg_dice))
        for p, g in match(res, gts, None if binary else gmask, plab):
            r = {"image": name, "p": p, "g": g}
            if gmask is not None and not binary:
                a, b = plab == p.label, gmask == int(g["item"])
                r["iou"], r["dice"] = iou_dice(a, b)
                r["bf1"] = boundary_f1(a, b, tol)
            recs.append(r)
    return recs, n_pred, n_gt, fails, seg_img


def size_stats(recs, key):
    e = np.array([getattr(r["p"].m, key) - float(r["g"][key]) for r in recs])
    t = np.array([float(r["g"][key]) for r in recs])
    if not len(e):
        return {}
    return {"MAE_mm": float(np.abs(e).mean()), "bias_mm": float(e.mean()), "RMSE_mm": float(np.sqrt((e ** 2).mean())),
            "MAPE_%": float((np.abs(e) / t).mean() * 100), "max_abs_mm": float(np.abs(e).max()),
            "within_1mm_%": float((np.abs(e) <= 1).mean() * 100), "within_2mm_%": float((np.abs(e) <= 2).mean() * 100)}


def summarise(recs, n_pred, n_gt, fails, seg_img, cfg, ripeness):
    out = {"gt_fruit": n_gt, "pred_fruit": n_pred, "matched": len(recs), "failed_images": fails,
           "recall_%": 100 * len(recs) / max(n_gt, 1), "precision_%": 100 * len(recs) / max(n_pred, 1),
           "length": size_stats(recs, "length_mm"), "width": size_stats(recs, "width_mm")}

    class _M:
        def __init__(self, g):
            self.length_mm, self.width_mm = float(g["length_mm"]), float(g["width_mm"])
            self.equiv_diameter_mm = float(np.sqrt(self.length_mm * self.width_mm))
    if recs:
        out["size_class_acc_%"] = 100 * float(np.mean([r["p"].size_class == size_class(_M(r["g"]), cfg) for r in recs]))
    seg = [r for r in recs if "iou" in r]
    if seg:
        out["segmentation"] = {"per_fruit_IoU": float(np.nanmean([r["iou"] for r in seg])),
                               "per_fruit_Dice": float(np.nanmean([r["dice"] for r in seg])),
                               "boundary_F1_1mm": float(np.nanmean([r["bf1"] for r in seg])),
                               "n": len(seg)}
    if seg_img:
        out.setdefault("segmentation", {}).update(image_fg_IoU=float(np.mean([s[0] for s in seg_img])),
                                                  image_fg_Dice=float(np.mean([s[1] for s in seg_img])))
    st = [(r["g"].get("stage"), r["p"].ripeness) for r in recs if r["g"].get("stage")]
    if ripeness and st:
        out["ripeness_acc_%"] = 100 * float(np.mean([a == b for a, b in st]))
        labels = sorted({a for a, _ in st} | {b for _, b in st if b})
        cm = {a: {b: 0 for b in labels} for a in labels}
        for a, b in st:
            cm[a][b] += 1
        out["ripeness_confusion"] = cm
    return out


def plot(recs, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, key, lab in ((axs[0], "length_mm", "Length (max Feret)"), (axs[1], "width_mm", "Width (min Feret)")):
        t = np.array([float(r["g"][key]) for r in recs])
        p = np.array([getattr(r["p"].m, key) for r in recs])
        lo, hi = min(t.min(), p.min()) - 3, max(t.max(), p.max()) + 3
        ax.plot([lo, hi], [lo, hi], color="#888", lw=1, ls="--")
        ax.scatter(t, p, s=18, color="#2a6f97", alpha=0.8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("ground truth (mm)"); ax.set_ylabel("measured (mm)")
        ax.set_title(f"{lab}: MAE {np.abs(p - t).mean():.2f} mm")
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def tilt_plot(all_recs, path, produce):
    """|length error| (%) against camera tilt, one series per configuration."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keep = [t for t in all_recs if t.endswith("|none") or t.endswith("grabcut|spheroid")]
    colors = ["#c0392b", "#e67e22", "#8e44ad", "#2a6f97", "#27ae60", "#7f8c8d"]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for k, tag in enumerate(keep):
        recs = all_recs[tag]
        x = np.array([float(r["g"]["camera_tilt_deg"]) for r in recs])
        y = np.array([100 * abs(r["p"].m.length_mm - float(r["g"]["length_mm"])) / float(r["g"]["length_mm"]) for r in recs])
        ax.scatter(x, y, s=14, alpha=0.7, color=colors[k % len(colors)], label=tag.replace("|", " / "))
    ax.set_xlabel("camera tilt from straight-down (deg)")
    ax.set_ylabel("|length error| (%)")
    ax.set_title(f"{produce}: error vs camera tilt")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fmt(v, d=2):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def markdown(produce, report, data_note):
    L = [f"### {produce}  ({data_note})", "",
         "| Geometry | Segmentation | Height corr. | Recall | Length MAE mm (MAPE) | Width MAE mm (MAPE) | Size class | IoU | Dice | BF1@1mm |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for tag, m in report.items():
        g, s, c = tag.split("|")
        seg = m.get("segmentation", {})
        L.append(f"| {g} | {s} | {c} | {fmt(m['recall_%'], 1)} % | "
                 f"{fmt(m['length'].get('MAE_mm'))} ({fmt(m['length'].get('MAPE_%'), 1)} %) | "
                 f"{fmt(m['width'].get('MAE_mm'))} ({fmt(m['width'].get('MAPE_%'), 1)} %) | "
                 f"{fmt(m.get('size_class_acc_%'), 0)} % | {fmt(seg.get('per_fruit_IoU'), 3)} | "
                 f"{fmt(seg.get('per_fruit_Dice'), 3)} | {fmt(seg.get('boundary_F1_1mm'), 3)} |")
    return "\n".join(L) + "\n"


ABLATION = [("scale", "grabcut", "none"),
            ("homography", "otsu", "none"), ("homography", "grabcut", "none"),
            ("homography", "otsu", "scale"), ("homography", "grabcut", "scale"),
            ("homography", "otsu", "spheroid"), ("homography", "grabcut", "spheroid")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--gt", help="default: <folder>/gt.csv")
    ap.add_argument("--produce", default="generic")
    ap.add_argument("--config", default=os.path.join(HERE, "config", "produce.json"))
    ap.add_argument("--calib")
    ap.add_argument("--marker-mm", type=float, default=50.0)
    ap.add_argument("--reference", default="auto", choices=["auto", "aruco", "card"])
    ap.add_argument("--geometry", default="homography", choices=["homography", "scale"])
    ap.add_argument("--method", default="grabcut", choices=["otsu", "grabcut"])
    ap.add_argument("--correction", default="spheroid", choices=["spheroid", "scale", "none"])
    ap.add_argument("--ruler-csv", help="image,x1,y1,x2,y2,mm - two clicked ruler marks per photo "
                                        "(default: <folder>/ruler_points.csv if present)")
    ap.add_argument("--ablation", action="store_true", help="geometry x segmentation x height-correction table")
    ap.add_argument("--ripeness", action="store_true", help="also score the stretch-goal ripeness stage")
    ap.add_argument("--data-note", default="", help="label for the report, e.g. 'synthetic' or 'real, 24 photos'")
    ap.add_argument("--out", default="eval")
    a = ap.parse_args()

    gt = read_gt(a.gt or os.path.join(a.folder, "gt.csv"))
    cal = load_calibration(a.calib) if a.calib else None
    cfg = load_produce_config(a.config, a.produce)
    os.makedirs(a.out, exist_ok=True)

    ruler = read_ruler(a.ruler_csv or os.path.join(a.folder, "ruler_points.csv"))
    configs = ABLATION if a.ablation else [(a.geometry, a.method, a.correction)]
    if ruler is not None:      # a ruler only defines a scale: no homography, no pose
        configs = [("scale", m, "none") for m in ("otsu", "grabcut")] if a.ablation else [("scale", a.method, "none")]
    report, all_recs = {}, {}
    for geom, method, corr in configs:
        tag = f"{geom}|{method}|{corr}"
        opt = Options(reference=a.reference, marker_mm=a.marker_mm, geometry=geom, method=method, correction=corr)
        recs, n_pred, n_gt, fails, seg_img = run(a.folder, gt, cal, cfg, opt, a.ripeness, ruler)
        m = summarise(recs, n_pred, n_gt, fails, seg_img, cfg, a.ripeness)
        report[tag] = m
        all_recs[tag] = recs
        Ls, Ws, sg = m["length"], m["width"], m.get("segmentation", {})
        print(f"[{a.produce:6s}] {geom:10s} {method:7s} {corr:8s} recall {m['recall_%']:5.1f}%  "
              f"L MAE {fmt(Ls.get('MAE_mm'))} mm ({fmt(Ls.get('MAPE_%'), 1)}%)  "
              f"W MAE {fmt(Ws.get('MAE_mm'))} mm ({fmt(Ws.get('MAPE_%'), 1)}%)  "
              f"IoU {fmt(sg.get('per_fruit_IoU'), 3)}  BF1 {fmt(sg.get('boundary_F1_1mm'), 3)}"
              + (f"  ripeness {fmt(m.get('ripeness_acc_%'), 0)}%" if a.ripeness else ""))
        safe = tag.replace("|", "_")
        if recs:
            plot(recs, os.path.join(a.out, f"{a.produce}_{safe}_scatter.png"), f"{a.produce}: {geom} / {method} / {corr}")
            with open(os.path.join(a.out, f"{a.produce}_{safe}_pairs.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["image", "item", "gt_length_mm", "pred_length_mm", "err_length_mm", "gt_width_mm",
                            "pred_width_mm", "err_width_mm", "iou", "gt_stage", "pred_stage"])
                for r in recs:
                    p, g = r["p"], r["g"]
                    w.writerow([r["image"], g["item"], g["length_mm"], round(p.m.length_mm, 2),
                                round(p.m.length_mm - float(g["length_mm"]), 2), g["width_mm"], round(p.m.width_mm, 2),
                                round(p.m.width_mm - float(g["width_mm"]), 2), fmt(r.get("iou"), 4),
                                g.get("stage", ""), p.ripeness or ""])
    if len(all_recs) > 1 and any(r["g"].get("camera_tilt_deg") for v in all_recs.values() for r in v):
        tilt_plot(all_recs, os.path.join(a.out, f"{a.produce}_error_vs_tilt.png"), a.produce)
    with open(os.path.join(a.out, f"{a.produce}_report.json"), "w") as fh:
        json.dump({"data": a.data_note, "calibration": a.calib or "approximate", "results": report}, fh, indent=2)
    with open(os.path.join(a.out, f"{a.produce}_report.md"), "w") as fh:
        fh.write(markdown(a.produce, report, a.data_note or "unlabelled data"))


if __name__ == "__main__":
    main()
