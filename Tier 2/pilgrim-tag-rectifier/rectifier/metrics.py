"""Evaluation metrics. None of these need OCR.

Reference-based (need ground truth, e.g. synthetic set or labelled photos)
  corner_error         mean distance between detected and true corners
  reprojection_error   true corners mapped through the estimated homography
                       vs. where they should land in the output (rectification)
  ssim                 structural similarity to the clean card (rectification
                       + readability; computed on grey, luminance-normalised)
  delta_e              mean CIELAB colour error to the clean card (white balance)

No-reference (work on any photo)
  local_contrast       mean local RMS contrast of L* (31 px windows)
  illumination_std     std of the large-scale light field (lower = more even)
  text_separability    per-tile Fisher ratio between Otsu ink / paper classes
                       (median over tiles that contain text). Higher = text
                       stands out more cleanly from its local background.
  sharpness            variance of the Laplacian
"""
import cv2
import numpy as np

from .geometry import order_points


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


# ------------------------------------------------------------ reference-based
def corner_error(pred, truth):
    p, t = order_points(pred), order_points(truth)
    err = float(np.linalg.norm(p - t, axis=1).mean())
    diag = float(np.linalg.norm(t[2] - t[0]))
    return err, 100.0 * err / diag


def reprojection_error(H, true_corners, out_size):
    """Where the TRUE corners land after warping with the estimated H,
    vs. the output rectangle's corners. In output pixels."""
    w, h = out_size
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    src = order_points(true_corners).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(src, H).reshape(4, 2)
    return float(np.linalg.norm(proj - dst, axis=1).mean())


def ssim(a, b, normalise=True):
    """Mean SSIM (Wang et al. 2004) on grey images of equal size.
    normalise=True z-scores both images first, so SSIM measures structure
    (text shape and layout) rather than overall brightness."""
    x = _gray(a).astype(np.float64)
    y = _gray(b).astype(np.float64)
    if x.shape != y.shape:
        y = cv2.resize(y, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)
    if normalise:
        x = (x - x.mean()) / (x.std() + 1e-6) * 40 + 128
        y = (y - y.mean()) / (y.std() + 1e-6) * 40 + 128
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return float(m.mean())


def delta_e(a, b):
    """Mean CIE76 colour difference between two aligned BGR images."""
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    la = cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    lb = cv2.cvtColor(b.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    return float(np.linalg.norm(la - lb, axis=2).mean())


# ---------------------------------------------------------------- no-reference
def local_contrast(img, win=31):
    """Mean local RMS contrast of L* in win x win windows, as a fraction of
    the local mean (Weber-like). Unlike global RMS contrast it does not
    reward a big sun/shadow step - only fine detail such as text strokes."""
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    mu = cv2.blur(L, (win, win))
    var = cv2.blur(L * L, (win, win)) - mu * mu
    return float((np.sqrt(np.maximum(var, 0)) / (mu + 10)).mean())


def illumination_std(img):
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    h, w = L.shape
    small = cv2.resize(L, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    k = max(9, int(0.12 * max(h, w) / 4) | 1)
    return float(cv2.medianBlur(small, k).std())


def text_separability(img, tiles=(6, 8)):
    """Readability proxy, measured LOCALLY: the image is cut into tiles, each
    tile gets its own Otsu split into ink / paper and a Fisher ratio
    (mu_paper - mu_ink)^2 / (var_paper + var_ink). Only tiles that actually
    contain ink (2-40 % dark pixels) count; the median is reported.
    Local measurement matters: a global Otsu would split sunlight from shadow
    and score the shadow itself as 'text'."""
    g = _gray(img)
    h, w = g.shape
    ty, tx = tiles
    scores = []
    for i in range(ty):
        for j in range(tx):
            t = g[i * h // ty:(i + 1) * h // ty, j * w // tx:(j + 1) * w // tx]
            if t.size < 400 or t.std() < 3:
                continue
            _, th = cv2.threshold(t, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            ink, paper = t[th == 0].astype(np.float64), t[th == 255].astype(np.float64)
            frac = ink.size / t.size
            if not 0.02 < frac < 0.40:
                continue
            scores.append((paper.mean() - ink.mean()) ** 2 / (paper.var() + ink.var() + 1e-6))
    return float(np.median(scores)) if scores else 0.0


def sharpness(img):
    return float(cv2.Laplacian(_gray(img), cv2.CV_64F).var())


def no_reference(img):
    return {"local_contrast": round(local_contrast(img), 4),
            "illumination_std": round(illumination_std(img), 2),
            "text_separability": round(text_separability(img), 3),
            "sharpness": round(sharpness(img), 1)}
