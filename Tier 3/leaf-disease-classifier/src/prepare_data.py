"""Step 1 - build reproducible, leak-free splits.

Preferred (real leaf IDs from the Hugging Face copy of PlantVillage):
    python -m src.prepare_data --config configs/tomato.json --source hf

From a folder tree (e.g. Kaggle PlantVillage), grouped by near-duplicate hash:
    python -m src.prepare_data --config configs/tomato.json --source folder --src "data/raw/plantvillage dataset/color"

Optional out-of-distribution test sets (never used for training or tuning):
    --local data/local            our own phone photos   -> data/splits/local.csv
    --external data/raw/PlantDoc  field photos (PlantDoc) -> data/splits/external.csv

Outputs: data/splits/{train,val,test}.csv, classes.json, dataset_stats.json,
         results/figures/class_distribution.png, results/figures/samples_per_class.png
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .config import CropConfig
from .data_sources import export_hf, scan_folder
from .splits import distribution, grouped_split, leakage_report
from .visualize import plot_class_distribution, sample_grid


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tomato.json")
    ap.add_argument("--source", choices=["hf", "folder"], default="hf")
    ap.add_argument("--src", help="root folder (for --source folder)")
    ap.add_argument("--processed", default="data/processed", help="where HF images are written")
    ap.add_argument("--max-per-class", type=int, default=None, help="override config cap (0 = no cap)")
    ap.add_argument("--local", default=None)
    ap.add_argument("--external", default=None)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--fig-dir", default="results/figures")
    a = ap.parse_args(argv)

    cfg = CropConfig(a.config)
    cap = cfg.max_per_class if a.max_per_class is None else a.max_per_class

    if a.source == "hf":
        df = export_hf(cfg, Path(a.processed) / cfg.crop.lower(), cap, a.seed)
    else:
        if not a.src:
            raise SystemExit("--src is required with --source folder")
        df = scan_folder(a.src, cfg, "pv_folder", group_mode="dhash")
        if cap:
            from .data_sources import _cap_by_group
            df = _cap_by_group(df, cap, a.seed).reset_index(drop=True)
    if df.empty:
        raise SystemExit("No images found for this crop.")

    classes = [c for c in cfg.classes if c in set(df.label)]
    missing = sorted(set(cfg.classes) - set(classes))
    if missing:
        print(f"[warn] classes in config but not in data: {missing}")

    train, val, test = grouped_split(df, a.test, a.val, a.seed)
    splits = {"train": train, "val": val, "test": test}

    for name, root in (("local", a.local), ("external", a.external)):
        if root:
            extra = scan_folder(root, cfg, name, group_mode="file")
            extra = extra[extra.label.isin(classes)].reset_index(drop=True)
            if len(extra):
                splits[name] = extra

    rep = leakage_report(splits)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for n, s in splits.items():
        s.to_csv(out / f"{n}.csv", index=False)
    (out / "classes.json").write_text(json.dumps(classes, indent=2))

    dist = distribution(splits, classes)
    stats = {"config": str(cfg.path), "source": a.source, "seed": a.seed, "cap_per_class": cap,
             "n_groups": {n: int(s.group.nunique()) for n, s in splits.items()},
             "n_images": {n: int(len(s)) for n, s in splits.items()},
             "distribution": dist.to_dict(orient="index"), "leakage_check": rep}
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2))

    plot_class_distribution(dist.drop(columns="total"), cfg, Path(a.fig_dir) / "class_distribution.png")
    sample_grid(train, classes, cfg, Path(a.fig_dir) / "samples_per_class.png")

    pd.set_option("display.width", 140)
    print(dist.to_string())
    print(f"\nGroups (leaves): {stats['n_groups']}")
    print(f"Leakage check passed: {rep['ok']} (group overlaps & identical files across splits = 0)")


if __name__ == "__main__":
    main()
