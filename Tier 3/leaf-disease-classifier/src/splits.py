"""Leak-free, stratified, grouped train/val/test split + leakage checks."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .data_sources import md5


def grouped_split(df, test=0.15, val=0.15, seed=42):
    """Returns train, val, test DataFrames. No `group` appears in more than one split,
    and class proportions are kept as close as possible (StratifiedGroupKFold)."""
    n_test = max(2, round(1 / test))
    sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sgkf.split(df, df["label"], df["group"]))
    rest, test_df = df.iloc[rest_idx], df.iloc[test_idx]

    n_val = max(2, round((1 - test) / val))
    sgkf = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed + 1)
    tr_idx, va_idx = next(sgkf.split(rest, rest["label"], rest["group"]))
    return (rest.iloc[tr_idx].reset_index(drop=True),
            rest.iloc[va_idx].reset_index(drop=True),
            test_df.reset_index(drop=True))


def leakage_report(splits: dict, check_md5=True):
    """splits: {"train": df, "val": df, "test": df, ...}. Raises if any group or identical file is shared."""
    names = list(splits)
    report = {"group_overlap": {}, "md5_overlap": {}}
    hashes = {}
    if check_md5:
        for n in names:
            hashes[n] = set(md5(p) for p in splits[n]["path"])
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            g = set(splits[a]["group"]) & set(splits[b]["group"])
            report["group_overlap"][f"{a}-{b}"] = len(g)
            if check_md5:
                report["md5_overlap"][f"{a}-{b}"] = len(hashes[a] & hashes[b])
    bad = {k: v for d in report.values() for k, v in d.items() if v}
    report["ok"] = not bad
    if bad:
        raise RuntimeError(f"Data leakage detected between splits: {bad}")
    return report


def distribution(splits: dict, classes):
    t = pd.DataFrame({n: s["label"].value_counts() for n, s in splits.items()}).reindex(classes).fillna(0).astype(int)
    t["total"] = t.sum(axis=1)
    return t
