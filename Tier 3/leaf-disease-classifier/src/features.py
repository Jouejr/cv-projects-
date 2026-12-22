"""Hand-crafted colour + texture features for the classical baseline (Week 11).

Pipeline per image (same preprocessing at training and inference time):
  resize 256x256 -> leaf segmentation (HSV saturation + Otsu, largest blob) -> features on leaf pixels only

Feature vector (81-D):
  colour  : HSV histograms H18+S8+V8 (34), Lab mean+std (6), green/yellow/brown pixel ratios (3)
  texture : uniform LBP histograms (P=8,R=1 -> 10) + (P=16,R=2 -> 18), GLCM 5 props x 2 distances (10)
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

IMG_SIZE = 256
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
FEATURE_GROUPS = {"hsv_hist": 34, "lab_stats": 6, "lesion_ratios": 3, "lbp": 28, "glcm": 10}
N_FEATURES = sum(FEATURE_GROUPS.values())


def load_bgr(path, size=IMG_SIZE):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def leaf_mask(bgr):
    """Binary leaf mask; falls back to the full frame if segmentation fails (e.g. busy field photo)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    _, m = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m[hsv[..., 2] < 30] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        m = np.where(lab == big, 255, 0).astype(np.uint8)
    if m.mean() / 255 < 0.05:
        m = np.full(m.shape, 255, np.uint8)
    return m


def _hist(ch, mask, bins, rng):
    h = cv2.calcHist([ch], [0], mask, [bins], rng).ravel()
    return h / (h.sum() + 1e-8)


def color_features(bgr, mask):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    f = [_hist(hsv[..., 0], mask, 18, [0, 180]),
         _hist(hsv[..., 1], mask, 8, [0, 256]),
         _hist(hsv[..., 2], mask, 8, [0, 256])]
    px = lab[mask > 0].astype(np.float32)
    f.append(np.concatenate([px.mean(0), px.std(0)]) / 255.0)
    hue, sat = hsv[..., 0][mask > 0], hsv[..., 1][mask > 0]
    n = max(len(hue), 1)
    green = np.sum((hue >= 35) & (hue <= 85)) / n
    yellow = np.sum((hue >= 20) & (hue < 35) & (sat > 60)) / n   # chlorosis / mosaic / curl virus
    brown = np.sum((hue < 20) & (sat > 40)) / n                  # necrotic spots / blight
    f.append(np.array([green, yellow, brown]))
    return np.concatenate(f)


def texture_features(bgr, mask):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    f = []
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        h, _ = np.histogram(lbp[mask > 0], bins=P + 2, range=(0, P + 2))
        f.append(h / (h.sum() + 1e-8))
    x, y, w, h = cv2.boundingRect(mask)
    crop = (gray[y:y + h, x:x + w] // 8).astype(np.uint8)       # 32 grey levels
    glcm = graycomatrix(crop, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    f.append(np.concatenate([graycoprops(glcm, p).mean(axis=1) for p in GLCM_PROPS]))
    return np.concatenate(f)


def extract_from_bgr(bgr):
    bgr = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    m = leaf_mask(bgr)
    return np.concatenate([color_features(bgr, m), texture_features(bgr, m)]).astype(np.float32)


def extract(path):
    return extract_from_bgr(load_bgr(path))


def extract_many(paths, n_jobs=-1):
    from joblib import Parallel, delayed
    return np.stack(Parallel(n_jobs=n_jobs)(delayed(extract)(p) for p in paths))
