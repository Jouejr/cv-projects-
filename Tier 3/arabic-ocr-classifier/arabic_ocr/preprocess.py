"""Classical preprocessing: grayscale, binarization, cleanup and the
canonical 32x32 character format shared by training and inference.

Convention used everywhere in this repo: ink = 255 (white), background = 0.
That matches AHCD/Hijja, which store white strokes on a black background.
"""
import cv2
import numpy as np


def to_gray(img):
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return to_gray(img)


def is_light_on_dark(gray):
    """True when the image already has light strokes on a dark background."""
    # Background dominates most images, so the median tells us its colour.
    return float(np.median(gray)) < 110


def denoise(gray, method="median", strength=3):
    """Noise removal before thresholding.

    median     - removes salt-and-pepper specks, keeps stroke edges (default)
    gaussian   - smooths sensor noise; blurs edges slightly
    bilateral  - edge-preserving smoothing, good for JPEG noise in photos
    nlm        - non-local means; strongest and slowest
    none       - skip
    """
    k = max(1, int(strength)) | 1
    if method == "none" or k <= 1:
        return gray
    if method == "median":
        return cv2.medianBlur(gray, k)
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, k * 2 + 1, 40, 7)
    if method == "nlm":
        return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    raise ValueError(f"Unknown denoise method: {method}")


def morphology(ink, close_k=2, open_k=0):
    """Closing bridges tiny gaps inside strokes; opening removes thin noise.

    Kept small on purpose: a large closing would glue dots to their letter
    body (or to the neighbouring letter) and destroy the information that
    distinguishes ب / ت / ث.
    """
    if close_k:
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    if open_k:
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    return ink


def binarize(gray, method="sauvola", block=31, k=0.2, blur=3):
    """Return a binary ink mask (ink=255) from a grayscale photo or scan.

    method:
      otsu      - one global threshold, good for clean scans
      adaptive  - local mean threshold (cv2.adaptiveThreshold)
      sauvola   - local mean/std threshold, best for phone photos with shadows
    """
    g = gray.copy()
    if is_light_on_dark(g):
        g = 255 - g
    if blur and blur > 1:
        g = cv2.GaussianBlur(g, (blur, blur), 0)

    if method == "otsu":
        _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif method == "adaptive":
        block = block | 1
        ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, block, 10)
    elif method == "sauvola":
        block = block | 1
        f = g.astype(np.float32)
        mean = cv2.boxFilter(f, -1, (block, block), borderType=cv2.BORDER_REFLECT)
        sq_mean = cv2.boxFilter(f * f, -1, (block, block), borderType=cv2.BORDER_REFLECT)
        std = np.sqrt(np.maximum(sq_mean - mean * mean, 0))
        thresh = mean * (1 + k * (std / 128.0 - 1))
        ink = np.where(f < thresh, 255, 0).astype(np.uint8)
        # Sauvola marks faint paper texture in flat regions; an Otsu "veto"
        # keeps only pixels that are also reasonably dark globally.
        otsu_t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink[g > min(otsu_t + 25, 250)] = 0
    else:
        raise ValueError(f"Unknown binarization method: {method}")
    return ink


def remove_small_components(ink, min_area):
    """Delete connected components smaller than min_area pixels (noise/specks)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def clean(ink, min_area=None):
    """Light morphological cleanup + speck removal scaled to image size.

    min_area is deliberately small relative to the image: Arabic dots are
    tiny, and a speck filter tuned for Latin text would delete them.
    """
    if min_area is None:
        min_area = max(6, int(ink.size * 2e-5))
    return remove_small_components(morphology(ink, close_k=2), min_area)


def run_pipeline(gray, denoise_method="median", binarize_method="sauvola", min_area=None):
    """Full classical preprocessing, returning every intermediate stage.

    Returns dict: gray, denoised, binary, morph, clean (final ink mask).
    """
    g = gray if not is_light_on_dark(gray) else 255 - gray
    den = denoise(g, denoise_method)
    binary = binarize(den, method=binarize_method, blur=0)
    morph = morphology(binary, close_k=2)
    if min_area is None:
        floor = 2 if max(morph.shape) <= 64 else 6     # dots are a few px at 32x32
        min_area = max(floor, int(morph.size * 2e-5))
    final =remove_small_components(morph, min_area)
    return {"gray": g, "denoised": den, "binary": binary, "morph": morph, "clean": final}


def preprocess(gray, denoise_method="median", binarize_method="sauvola"):
    """Photo/scan -> clean binary ink mask (ink = 255)."""
    return run_pipeline(gray, denoise_method, binarize_method)["clean"]


def estimate_stroke_width(mask):
    """Rough pen width in pixels: 2 * area / perimeter."""
    m = (mask > 0).astype(np.uint8)
    area = float(m.sum())
    if area == 0:
        return 0.0
    contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in contours)
    return 2.0 * area / max(perim, 1.0)


def canonicalize(img, size=32, pad=2, target_stroke=2.4, ink_thresh=40):
    """Map any single-character image (ink = bright) to the training format.

    Crops to the ink bounding box, keeps the aspect ratio, scales the longest
    side to (size - 2*pad), centres it, and thickens thin pen strokes so phone
    captures look like the dataset. Applied to dataset images AND to segmented
    crops so train and test go through exactly the same normalization.
    """
    img = img.astype(np.uint8)
    ys, xs = np.where(img > ink_thresh)
    canvas = np.zeros((size, size), np.uint8)
    if len(xs) == 0:
        return canvas
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    inner = size - 2 * pad
    scale = inner / max(h, w)

    if target_stroke:
        sw = estimate_stroke_width(crop > ink_thresh)
        if sw * scale < target_stroke * 0.8 and scale < 1:
            grow = int(np.ceil((target_stroke - sw * scale) / scale))
            if grow > 0:
                k = np.ones((grow + 1, grow + 1), np.uint8)
                crop = cv2.dilate(np.pad(crop, grow), k)
                h, w = crop.shape
                scale = inner / max(h, w)

    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def prepare_char_image(gray, size=32, method="otsu", denoise_method="median"):
    """Photo/scan of ONE character -> canonical 32x32 (ink = 255).

    Small images (already-cropped dataset-style characters) skip denoising,
    which would erase dots at that resolution.
    """
    if max(gray.shape) <= 64:
        denoise_method = "none"
    ink = run_pipeline(gray, denoise_method, method)["clean"]
    return canonicalize(ink, size=size)
