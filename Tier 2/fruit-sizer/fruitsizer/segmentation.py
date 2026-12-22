"""Produce segmentation on the rectified (top-down, metric) image.

Assumes a plain, roughly uniform background (paper, tray, tablecloth).
Foreground score = colour distance from the estimated background in CIE Lab,
with lightness down-weighted so soft shadows are not picked up.
  * otsu    : Otsu threshold on that score
  * grabcut : Otsu mask used to seed GrabCut, refined per object
"""
from __future__ import annotations

import cv2
import numpy as np


def white_balance_from_background(img: np.ndarray, valid: np.ndarray, fg_guess: np.ndarray | None = None) -> np.ndarray:
    """Scale B,G,R so the background median becomes neutral grey (keeps brightness)."""
    bgmask = valid.copy()
    if fg_guess is not None:
        bgmask &= ~cv2.dilate(fg_guess.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    px = img[bgmask]
    if len(px) < 500:
        return img
    med = np.median(px, axis=0).astype(np.float64) + 1e-6
    gain = med.mean() / med
    gain = np.clip(gain, 0.6, 1.6)
    lut = [np.clip(np.arange(256) * g, 0, 255).astype(np.uint8) for g in gain]
    return cv2.merge([cv2.LUT(c, l) for c, l in zip(cv2.split(img), lut)])


def foreground_score(img: np.ndarray, valid: np.ndarray, bg_sample: np.ndarray | None = None,
                     l_weight: float = 0.15) -> np.ndarray:
    """Colour distance from the support surface. The surface colour is sampled in a
    ring around the reference object (it lies on the same surface as the produce);
    falls back to the median of the whole valid area."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    src = bg_sample if bg_sample is not None and bg_sample.sum() > 200 else valid
    bg = np.median(lab[src], axis=0)
    d = lab - bg
    d[..., 0] *= l_weight
    score = np.sqrt((d ** 2).sum(axis=2))
    score[~valid] = 0
    s = np.clip(score * (255.0 / 60.0), 0, 255).astype(np.uint8)   # 60 Lab units -> 255
    return cv2.GaussianBlur(s, (5, 5), 0)


def surface_holes(fg: np.ndarray, valid: np.ndarray, bg_sample: np.ndarray | None,
                  exclude: np.ndarray | None) -> np.ndarray:
    """Produce = holes in the support surface. Keeps only the surface region that is
    connected to the reference's surroundings, so a different-coloured table or
    floor around the sheet is not mistaken for produce."""
    surf = ((fg == 0) & valid).astype(np.uint8)
    if exclude is not None:
        surf[exclude] = 1
    n, lbl = cv2.connectedComponents(surf)
    if bg_sample is not None and n > 1:
        votes = np.bincount(lbl[bg_sample & (surf > 0)], minlength=n)
        votes[0] = 0
        keep = int(np.argmax(votes)) if votes.max() > 0 else 0
    else:
        sizes = np.bincount(lbl.ravel(), minlength=n); sizes[0] = 0
        keep = int(np.argmax(sizes))
    sheet = (lbl == keep).astype(np.uint8) * 255
    filled = _fill_holes(sheet)
    holes = (filled > 0) & (sheet == 0)
    if exclude is not None:
        holes &= ~exclude
    return holes.astype(np.uint8) * 255, filled > 0


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 255, cv2.FILLED)
    return out


def otsu_mask(score: np.ndarray, valid: np.ndarray, px_per_mm: float) -> np.ndarray:
    vals = score[valid]
    t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = float(np.clip(t, 20, 90))  # ~5..22 Lab units: guard against Otsu splitting noise / two foregrounds
    m = ((score > t) & valid).astype(np.uint8) * 255
    k = max(3, int(round(1.5 * px_per_mm)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, se)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se, iterations=2)
    return m, t


def grabcut_refine(img: np.ndarray, mask: np.ndarray, px_per_mm: float, iters: int = 5) -> np.ndarray:
    out = np.zeros_like(mask)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask)
    H, W = mask.shape
    pad = int(8 * px_per_mm)
    band = max(2, int(2 * px_per_mm))
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        comp = (lbl[y0:y1, x0:x1] == i).astype(np.uint8)
        others = ((lbl[y0:y1, x0:x1] > 0) & (lbl[y0:y1, x0:x1] != i))
        gc = np.full(comp.shape, cv2.GC_BGD, np.uint8)
        dil = cv2.dilate(comp, np.ones((2 * band + 1, 2 * band + 1), np.uint8))
        ero = cv2.erode(comp, np.ones((2 * band + 1, 2 * band + 1), np.uint8))
        gc[dil > 0] = cv2.GC_PR_BGD
        gc[comp > 0] = cv2.GC_PR_FGD
        gc[ero > 0] = cv2.GC_FGD
        gc[others] = cv2.GC_BGD
        crop = img[y0:y1, x0:x1]
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(crop, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            out[y0:y1, x0:x1][comp > 0] = 255
            continue
        res = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        # keep only the blob overlapping the seed
        nn, l2, st2, _ = cv2.connectedComponentsWithStats(res)
        if nn > 1:
            best = 1 + np.argmax([(l2 == j)[ero > 0].sum() + st2[j, 4] * 1e-6 for j in range(1, nn)])
            res = (l2 == best).astype(np.uint8)
        out[y0:y1, x0:x1][res > 0] = 255
    return _fill_holes(out)


def split_touching(mask: np.ndarray, img: np.ndarray, min_sep_frac: float = 0.55) -> np.ndarray:
    """Distance-transform + watershed to separate touching fruits.
    Returns a label image (0 = background)."""
    n, lbl = cv2.connectedComponents(mask)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    markers = np.zeros(mask.shape, np.int32)
    nid = 1
    for i in range(1, n):
        comp = lbl == i
        dmax = dist[comp].max()
        seeds = ((dist >= min_sep_frac * dmax) & comp).astype(np.uint8)
        k, sl = cv2.connectedComponents(seeds)
        for j in range(1, k):
            markers[sl == j] = nid
            nid += 1
    markers[mask == 0] = 0
    bg = cv2.dilate(mask, np.ones((3, 3), np.uint8)) == 0
    ws = markers.copy()
    ws[bg] = nid  # background marker
    cv2.watershed(img, ws)
    ws[(ws == nid) | (ws < 0) | (mask == 0)] = 0
    return ws


def segment(img: np.ndarray, valid: np.ndarray, px_per_mm: float, method: str = "grabcut",
            exclude: np.ndarray | None = None, min_area_mm2: float = 80.0,
            max_area_frac: float = 0.5, split: bool = False, bg_sample: np.ndarray | None = None):
    """Returns (label_image, foreground_score, otsu_mask). Labels are 1..N.
    Morphology: opening (removes specks / texture) + closing (bridges small gaps
    such as specular highlights on the boundary) + hole filling."""
    v = valid.copy()
    if exclude is not None:
        v &= ~exclude
    score = foreground_score(img, v, bg_sample)
    fg, t = otsu_mask(score, v, px_per_mm)
    holes, sheet = surface_holes(fg, valid, bg_sample, exclude)
    mask = _fill_holes(holes)
    # produce hanging over the edge of the sheet is not a "hole": recover it as foreground
    # that differs from BOTH the sheet colour and the colour of whatever surrounds the sheet
    off = valid & ~sheet & ~(exclude if exclude is not None else False)
    if off.sum() > 2000:
        score_out = foreground_score(img, v, off & (fg == 0) if (off & (fg == 0)).sum() > 500 else off)
        extra = ((fg > 0) & (score_out > t) & off).astype(np.uint8) * 255
        k = max(3, int(round(2.5 * px_per_mm)) | 1)
        extra = cv2.morphologyEx(extra, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        mask = _fill_holes(cv2.bitwise_or(mask, extra))
    otsu_only = mask.copy()
    if method == "grabcut":
        mask = grabcut_refine(img, mask, px_per_mm)
        mask[~v] = 0
    if split:
        labels = split_touching(mask, img)
    else:
        _, labels = cv2.connectedComponents(mask)
    # area filtering + drop blobs touching the image/valid border (cut-off produce)
    border = ~cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    out = np.zeros(labels.shape, np.int32)
    k = 1
    min_px = min_area_mm2 * px_per_mm ** 2
    for i in range(1, labels.max() + 1):
        comp = labels == i
        a = comp.sum()
        if a < min_px or a > max_area_frac * v.sum():
            continue
        if (comp & border).any():      # cut off by the photo edge -> size would be wrong
            continue
        out[comp] = k
        k += 1
    return out, score, otsu_only
