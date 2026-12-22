"""Step 5 - evaluate any saved model on any split with identical metrics.

    python -m src.evaluate --ckpt models/knn.joblib      --name knn
    python -m src.evaluate --ckpt models/cnn_frozen.pt    --name cnn_frozen
    python -m src.evaluate --ckpt models/cnn_finetuned.pt --name cnn_finetuned
    python -m src.evaluate --ckpt models/cnn_frozen.pt    --name cnn_frozen --split local

Writes results/<name>_<split>.json, results/<name>_<split>_per_class.csv and figures:
confusion matrix, sample predictions, misclassified examples.

Timing: inference latency = end-to-end per image (load + preprocess + predict), batch size 1,
measured on the same device for every model, after warm-up.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CropConfig
from .infer import CNNPredictor, load_predictor
from .metrics import compute, save_json
from .visualize import plot_confusion, prediction_grid


def measure_latency(pred, paths, n=50, warmup=5):
    paths = paths[:n + warmup]
    times = []
    for i, p in enumerate(paths):
        t = time.perf_counter()
        pred.predict_proba([p])
        if i >= warmup:
            times.append(time.perf_counter() - t)
    return {"ms_per_image_mean": 1000 * float(np.mean(times)), "ms_per_image_median": 1000 * float(np.median(times)),
            "n_timed": len(times)} if times else {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True, help="e.g. knn, cnn_frozen, cnn_finetuned")
    ap.add_argument("--split", default="test", help="test | val | local | external")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--latency-n", type=int, default=50)
    a = ap.parse_args(argv)

    csv = Path(a.splits) / f"{a.split}.csv"
    if not csv.exists():
        raise SystemExit(f"{csv} not found")
    df = pd.read_csv(csv)
    pred = load_predictor(a.ckpt)
    classes = pred.classes
    cfg = CropConfig(pred.config) if pred.config else None
    idx = {c: i for i, c in enumerate(classes)}
    df = df[df.label.isin(idx)].reset_index(drop=True)
    paths = df.path.tolist()
    y = df.label.map(idx).values

    t = time.perf_counter()
    P = pred.predict_proba(paths) if isinstance(pred, CNNPredictor) else pred.predict_proba(paths, n_jobs=-1)
    batch_time = time.perf_counter() - t
    yp, conf = P.argmax(1), P.max(1)

    res = compute(y, yp, classes)
    res.update({"model": pred.name, "checkpoint": str(a.ckpt), "split": a.split,
                "mean_confidence": float(conf.mean()),
                "mean_confidence_correct": float(conf[yp == y].mean()) if (yp == y).any() else None,
                "mean_confidence_wrong": float(conf[yp != y].mean()) if (yp != y).any() else None,
                "batch_inference_s": batch_time, "throughput_img_per_s": len(paths) / batch_time,
                "latency": measure_latency(pred, paths, a.latency_n),
                "model_size_mb": Path(a.ckpt).stat().st_size / 1e6,
                "hardware": {"device": getattr(pred, "device", "cpu"), "cpu": platform.processor() or platform.machine()}})

    rd, fd = Path(a.results_dir), Path(a.results_dir) / "figures"
    tag = f"{a.name}_{a.split}"
    save_json(res, rd / f"{tag}.json")
    pd.DataFrame(res["per_class"]).T.to_csv(rd / f"{tag}_per_class.csv")

    plot_confusion(res["confusion_matrix"], classes, cfg,
                   f"{a.name} on {a.split}\nacc {res['accuracy']:.3f}, macro-F1 {res['f1_macro']:.3f}",
                   fd / f"cm_{tag}.png")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(paths), size=min(16, len(paths)), replace=False)
    prediction_grid([paths[i] for i in pick], [classes[yp[i]] for i in pick], conf[pick], cfg,
                    fd / f"pred_{tag}.png", true_names=[classes[y[i]] for i in pick], title=f"{a.name} - {a.split}")
    wrong = np.where(yp != y)[0][:16]
    if len(wrong):
        prediction_grid([paths[i] for i in wrong], [classes[yp[i]] for i in wrong], conf[wrong], cfg,
                        fd / f"errors_{tag}.png", true_names=[classes[y[i]] for i in wrong],
                        title=f"{a.name} - misclassified ({a.split})")

    print(f"{a.name} on {a.split} (n={res['n']}): acc {res['accuracy']:.4f} | "
          f"P {res['precision_macro']:.4f} R {res['recall_macro']:.4f} F1 {res['f1_macro']:.4f} (macro) | "
          f"{res['latency'].get('ms_per_image_mean', float('nan')):.1f} ms/img")


if __name__ == "__main__":
    main()
