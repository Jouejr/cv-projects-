"""Step 2 - classical baseline (Week 11): colour + texture features -> StandardScaler -> kNN.

    python -m src.baseline_knn --config configs/tomato.json

Tunes k, weighting and distance metric on the VALIDATION split only, refits on train+val,
saves models/knn.joblib + models/knn_meta.json. Test evaluation is done by src.evaluate.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CropConfig
from .features import N_FEATURES, extract_many
from .metrics import save_json


def featurize(csv, cache_dir, jobs=-1):
    df = pd.read_csv(csv)
    cache = Path(cache_dir) / (Path(csv).stem + "_feats.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == df.path.tolist():
            return z["X"], df, 0.0
    t = time.perf_counter()
    X = extract_many(df.path.tolist(), jobs)
    dt = time.perf_counter() - t
    print(f"  {Path(csv).stem}: {len(df)} images x {X.shape[1]} features in {dt:.1f}s")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, paths=np.array(df.path.tolist(), dtype=object))
    return X, df, dt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tomato.json")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args(argv)

    cfg = CropConfig(a.config)
    sp = Path(a.splits)
    classes = json.loads((sp / "classes.json").read_text())
    idx = {c: i for i, c in enumerate(classes)}

    print("Extracting colour/texture features (cached in data/splits/cache)...")
    Xtr, dtr, t_tr = featurize(sp / "train.csv", sp / "cache", a.jobs)
    Xva, dva, t_va = featurize(sp / "val.csv", sp / "cache", a.jobs)
    ytr, yva = dtr.label.map(idx).values, dva.label.map(idx).values
    assert Xtr.shape[1] == N_FEATURES

    t0 = time.perf_counter()
    grid = []
    for k in (1, 3, 5, 7, 9, 11, 15, 21):
        for w in ("uniform", "distance"):
            for metric in ("euclidean", "manhattan"):
                m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights=w, metric=metric))
                m.fit(Xtr, ytr)
                acc = float((m.predict(Xva) == yva).mean())
                grid.append({"k": k, "weights": w, "metric": metric, "val_acc": acc})
    tune_time = time.perf_counter() - t0
    best = max(grid, key=lambda g: (g["val_acc"], -g["k"]))
    for g in sorted(grid, key=lambda g: -g["val_acc"])[:5]:
        print(f"  k={g['k']:<2} {g['weights']:<8} {g['metric']:<9} val_acc={g['val_acc']:.4f}")
    print(f"Best on validation: {best}")

    t0 = time.perf_counter()
    model = make_pipeline(StandardScaler(),
                          KNeighborsClassifier(n_neighbors=best["k"], weights=best["weights"], metric=best["metric"]))
    model.fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    fit_time = time.perf_counter() - t0

    md = Path(a.models_dir)
    md.mkdir(parents=True, exist_ok=True)
    joblib.dump({"type": "knn", "model": model, "classes": classes, "config": cfg.raw}, md / "knn.joblib")
    meta = {"model": "kNN (colour + texture)", "best_params": best, "val_acc": best["val_acc"],
            "n_features": N_FEATURES, "n_train": int(len(Xtr) + len(Xva)), "grid": grid,
            "train_time_s": {"feature_extraction": t_tr + t_va, "tuning": tune_time, "final_fit": fit_time,
                             "total": t_tr + t_va + tune_time + fit_time}}
    save_json(meta, md / "knn_meta.json")
    print(f"Saved {md / 'knn.joblib'} | total train time {meta['train_time_s']['total']:.1f}s")


if __name__ == "__main__":
    main()
