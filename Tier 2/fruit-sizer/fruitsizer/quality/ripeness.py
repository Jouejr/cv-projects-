"""STRETCH GOAL - colour-based ripeness / quality grading.

Kept deliberately separate from the measurement pipeline: nothing in
fruitsizer.pipeline depends on this module. It is only called when the user
passes --ripeness, and it only READS the rectified image and the masks the
core pipeline already produced.

Colour features are computed in CIE Lab on the white-balanced rectified image,
using an eroded mask with specular highlights removed. Hue angle
h = atan2(b*, a*) in degrees (0 = magenta/red, ~60 = orange/yellow-orange,
~90 = yellow, ~120+ = green), chroma C = sqrt(a*^2 + b*^2).
OpenCV 8-bit Lab is converted to true L* (0..100), a*, b* (about -128..127).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ColorFeatures:
    L_mean: float
    a_mean: float
    b_mean: float
    hue_deg: float
    chroma: float
    red_frac: float      # share of surface that is red / pink
    turned_frac: float   # share showing tannish-yellow / orange / pink / red (i.e. no longer green)
    green_frac: float
    yellow_frac: float
    brown_frac: float    # dark, low-lightness (cured date flesh)
    hue_hist: list       # 12-bin histogram of hue angle (30 deg bins), chroma-weighted

    def vector(self) -> np.ndarray:
        return np.array([self.L_mean / 100, self.a_mean / 60, self.b_mean / 60, self.chroma / 60,
                         self.red_frac, self.turned_frac, self.green_frac, self.yellow_frac, self.brown_frac, *self.hue_hist])

    def as_dict(self):
        return {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v] if isinstance(v, list) else v)
                for k, v in self.__dict__.items()}


def color_features(img_bgr: np.ndarray, mask: np.ndarray, px_per_mm: float, rules: dict | None = None) -> ColorFeatures:
    r = {"red_max_hue": 55.0, "turned_max_hue": 75.0, "green_min_hue": 100.0, "min_chroma": 18.0, "brown_max_L": 42.0,
         "brown_min_hue": 40.0}
    if rules:
        r.update({k: v for k, v in rules.items() if k in r})
    e = max(1, int(0.8 * px_per_mm))
    m = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1))) > 0
    if m.sum() < 30:
        m = mask.astype(bool)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0][m] * 100 / 255
    a = lab[..., 1][m] - 128
    b = lab[..., 2][m] - 128
    C = np.sqrt(a ** 2 + b ** 2)
    keep = ~((L > 90) & (C < 15))          # drop specular highlights
    if keep.sum() > 30:
        L, a, b, C = L[keep], a[keep], b[keep], C[keep]
    h = np.degrees(np.arctan2(b, a)) % 360
    h_signed = np.where(h > 300, h - 360, h)   # magenta-red wraps to negative
    chromatic = C >= r["min_chroma"]
    # dark + not a saturated red  ->  brown (a shaded red tomato flank stays "red")
    # (and not green: a shaded green flank is still green)
    # brown = dark AND orange-brown hue (h >= brown_min_hue). Deep red in shadow (h ~ 20-35)
    # stays red and shaded green stays green.
    brown = (L < r["brown_max_L"]) & (h_signed >= r["brown_min_hue"]) & (h_signed < r["green_min_hue"])
    red = chromatic & ~brown & (h_signed < r["red_max_hue"])
    turned = chromatic & ~brown & (h_signed < r["turned_max_hue"])
    green = chromatic & (h_signed >= r["green_min_hue"]) & (h_signed < 250)
    yellow = chromatic & ~brown & (h_signed >= r["red_max_hue"]) & (h_signed < r["green_min_hue"])
    n = max(len(L), 1)
    hist, _ = np.histogram(h, bins=12, range=(0, 360), weights=C)
    hist = hist / max(hist.sum(), 1e-6)
    am, bm = float(a.mean()), float(b.mean())
    return ColorFeatures(float(L.mean()), am, bm, float(np.degrees(np.arctan2(bm, am)) % 360),
                         float(np.hypot(am, bm)), float(red.sum() / n), float(turned.sum() / n), float(green.sum() / n),
                         float(yellow.sum() / n), float(brown.sum() / n), [float(x) for x in hist])


# ---------------------------------------------------------------- rule-based staging
def stage_tomato(f: ColorFeatures, cfg: dict) -> str:
    """Six-stage tomato colour classes (Green, Breaker, Turning, Pink, Light red, Red),
    following the USDA colour-classification idea: stage = share of the visible
    surface that shows tannish-yellow, pink or red instead of green
    (<=10 %, 10-30 %, 30-60 %, 60-90 %, >90 %)."""
    t = cfg.get("turned_frac_thresholds", [0.10, 0.30, 0.60, 0.90])
    rf = f.turned_frac
    if rf < cfg.get("green_max_turned", 0.015):
        return "Green"
    if rf <= t[0]:
        return "Breaker"
    if rf <= t[1]:
        return "Turning"
    if rf <= t[2]:
        return "Pink"
    if rf <= t[3]:
        return "Light red"
    return "Red"


def stage_date(f: ColorFeatures, cfg: dict) -> str:
    """Date palm maturity: Kimri (green) -> Khalal (yellow/red, crisp)
    -> Rutab (partly browned, soft) -> Tamr (fully cured, dark brown)."""
    t = cfg.get("brown_frac_thresholds", [0.15, 0.85])
    if f.green_frac > 0.5 and f.brown_frac < t[0]:
        return "Kimri"
    if f.brown_frac < t[0]:
        return "Khalal"
    if f.brown_frac < t[1]:
        return "Rutab"
    return "Tamr"


def stage_generic(f: ColorFeatures, cfg: dict) -> str:
    h = f.hue_deg
    if f.chroma < 12:
        return "Neutral/brown" if f.L_mean < 45 else "Pale"
    for name, lo, hi in (("Red", -60, 40), ("Orange", 40, 75), ("Yellow", 75, 100), ("Green", 100, 200)):
        hs = h - 360 if h > 300 else h
        if lo <= hs < hi:
            return name
    return "Other"


def stage_apple(f: ColorFeatures, cfg: dict) -> str:
    """Red-variety apples: colour grade by the share of surface carrying red blush."""
    t = cfg.get("blush_frac_thresholds", [0.10, 0.50, 0.85])
    rf = f.red_frac
    if rf < t[0]:
        return "Green"
    if rf < t[1]:
        return "Partial blush"
    if rf < t[2]:
        return "Blushed"
    return "Full red"


STAGERS = {"tomato_usda": stage_tomato, "date_palm": stage_date, "apple_blush": stage_apple,
           "generic_hue": stage_generic}


def grade_result(res, produce_cfg: dict, model: "KNNColorModel | None" = None):
    """Attach colour features + a ripeness stage to every measured item (in place).
    Uses only the rectified image and the per-item masks from the core pipeline."""
    rip_cfg = produce_cfg.get("ripeness", {})
    stager = STAGERS.get(rip_cfg.get("method", "generic_hue"), stage_generic)
    for it in res.items:
        mask = (res.labels == it.label).astype(np.uint8)
        it.color = color_features(res.rectified, mask, res.px_per_mm, rip_cfg)
        it.ripeness = model.predict(it.color) if model is not None else stager(it.color, rip_cfg)
    return res


class KNNColorModel:
    """Tiny k-NN on the colour feature vector, trained from your own labelled photos
    (see train_color.py). Use it instead of the rules once you have data."""

    def __init__(self, X: np.ndarray, y: list, k: int = 5, mu=None, sd=None):
        self.mu = X.mean(0) if mu is None else np.asarray(mu)
        self.sd = (X.std(0) + 1e-6) if sd is None else np.asarray(sd)
        self.X = (X - self.mu) / self.sd
        self.y = list(y)
        self.k = k

    def predict(self, f: ColorFeatures) -> str:
        return self.predict_vec(f.vector())

    def predict_vec(self, v: np.ndarray) -> str:
        x = (np.asarray(v) - self.mu) / self.sd
        d = np.linalg.norm(self.X - x, axis=1)
        idx = np.argsort(d)[: self.k]
        votes = {}
        for i in idx:
            votes[self.y[i]] = votes.get(self.y[i], 0) + 1.0 / (d[i] + 1e-6)
        return max(votes, key=votes.get)

    def save(self, path):
        with open(path, "w") as fh:
            json.dump({"k": self.k, "mu": self.mu.tolist(), "sd": self.sd.tolist(),
                       "X": (self.X * self.sd + self.mu).tolist(), "y": self.y}, fh)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        return cls(np.array(d["X"]), d["y"], d["k"], d["mu"], d["sd"])


