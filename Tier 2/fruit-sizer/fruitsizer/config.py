"""Produce configuration (config/produce.json) and size classes - part of the core."""
from __future__ import annotations

import json

import numpy as np


def size_class(m, cfg: dict) -> str:
    metric = cfg.get("size_metric", "width_mm")
    v = getattr(m, metric)
    for c in cfg.get("size_classes", []):
        lo = c.get("min", -np.inf)
        hi = c.get("max", np.inf)
        if lo <= v < hi:
            return c["name"]
    return "Out of range"


def load_produce_config(path: str, produce: str) -> dict:
    with open(path) as fh:
        allcfg = json.load(fh)
    if produce not in allcfg:
        raise KeyError(f"'{produce}' not in {path}. Available: {', '.join(allcfg)}")
    return allcfg[produce]
