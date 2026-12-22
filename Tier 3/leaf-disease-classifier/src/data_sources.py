"""Load images + labels + leakage groups from the supported sources.

Every source returns a DataFrame with columns: path, label, group, source
  * group = identifier of the physical leaf (or near-duplicate cluster). Images that share a
    group are always kept in the same split, so the model is never tested on a leaf it saw in training.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------- hashing helpers
def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def dhash(path, size=8):
    """64-bit difference hash. Identical / re-encoded / resized copies get the same value."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return "%016x" % int("".join("1" if b else "0" for b in bits), 2)


# --------------------------------------------------------------------------- source 1: Hugging Face (preferred)
def export_hf(cfg, out_dir, max_per_class=0, seed=42):
    """Download PlantVillage from the Hugging Face Hub (has a real `leaf_id`), keep this crop,
    optionally cap images per class by sampling whole leaves, and write JPEGs to out_dir/<class>/."""
    from datasets import concatenate_datasets, load_dataset

    out_dir = Path(out_dir)
    parts = load_dataset(cfg.hf_dataset, cfg.hf_config)
    ds = concatenate_datasets([parts[s] for s in parts])      # we re-split ourselves (grouped by leaf_id)

    feats = ds.features
    lab_name = feats["label"].int2str if hasattr(feats["label"], "int2str") else str
    meta = ds.select_columns(["label", "leaf_id"]).to_pandas()
    meta["src_label"] = [lab_name(v) for v in meta["label"]]
    meta["label"] = meta["src_label"].map(cfg.canonical)
    meta = meta.dropna(subset=["label"])
    meta["group"] = "hf_" + meta["leaf_id"].astype(str)

    if max_per_class:
        meta = _cap_by_group(meta, max_per_class, seed)

    rows = []
    for idx, r in meta.iterrows():
        d = out_dir / r.label
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"pv_{idx}.jpg"
        if not p.exists():
            ds[int(idx)]["image"].convert("RGB").save(p, quality=95)
        rows.append((str(p), r.label, r.group, "plantvillage_hf"))
    return pd.DataFrame(rows, columns=["path", "label", "group", "source"])


# --------------------------------------------------------------------------- source 2: any folder tree
def scan_folder(root, cfg, source_name, group_mode="dhash"):
    """<root>/.../<ClassFolder>/<img>. Class folder names are mapped with cfg.canonical(), so
    Kaggle PlantVillage, PlantDoc and our own photos all land on the same class names.
    group_mode: 'dhash' (near-duplicate clusters), 'file' (each image alone)."""
    rows, skipped = [], set()
    for d in sorted(p for p in Path(root).rglob("*") if p.is_dir()):
        imgs = sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
        if not imgs:
            continue
        label = cfg.canonical(d.name)
        if label is None:
            skipped.add(d.name)
            continue
        for f in imgs:
            g = dhash(f) if group_mode == "dhash" else f.stem
            if g is None:
                continue
            rows.append((str(f), label, f"{source_name}_{g}", source_name))
    if skipped:
        print(f"[{source_name}] skipped folders (other crop / unmapped): {len(skipped)}")
    return pd.DataFrame(rows, columns=["path", "label", "group", "source"])


def _cap_by_group(df, cap, seed):
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in df.groupby("label"):
        idx_map = g.groupby("group").groups
        groups = list(idx_map)
        rng.shuffle(groups)
        n = 0
        for grp in groups:
            idx = idx_map[grp]
            keep.extend(idx)
            n += len(idx)
            if n >= cap:
                break
    return df.loc[sorted(keep)]
