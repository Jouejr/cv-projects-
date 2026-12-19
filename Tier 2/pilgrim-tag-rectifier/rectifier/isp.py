"""Stage 2 - ISP-style correction for harsh sun / shadow lighting.

Order mirrors a camera ISP:
  1. white balance       -> remove the global colour cast (shades-of-grey)
  2. shading correction  -> divide each channel by its own light field
                            (kills the hard shadow edge and its blue tint)
  3. denoise             -> shadow regions were dark, so dividing them out
                            amplified sensor noise; non-local means removes it
  4. contrast stretch    -> 1st-99th percentile of L to full range
  5. CLAHE               -> local contrast enhancement (gentle clip, because
                            the field is already flat and CLAHE amplifies noise)
  6. sharpen (optional)  -> mild unsharp mask; off by default (see ablation)
Steps 4-5 work on the L channel of CIELAB so colours stay stable.
Ablation results for each stage are in results/eval_test/summary.md.
"""
import cv2
import numpy as np


# ---------------------------------------------------------------- white balance
def estimate_gains(ref, method="shades_of_gray", p=6, percentile=99):
    """Per-channel gains from a reference image (often the whole scene)."""
    f = ref.astype(np.float32).reshape(-1, 3) + 1.0
    if method == "gray_world":
        illum = f.mean(axis=0)
    elif method == "white_patch":
        illum = np.percentile(f, percentile, axis=0)
    elif method == "shades_of_gray":  # Minkowski p-norm (Finlayson & Trezzi 2004)
        illum = np.power(np.power(f, p).mean(axis=0), 1.0 / p)
    else:
        raise ValueError(method)
    return illum.mean() / illum


def white_balance(img, method="shades_of_gray", p=6, percentile=99, reference=None):
    """Von Kries white balance. If `reference` is given (e.g. the full photo),
    the illuminant is estimated there and applied to `img` - better than
    estimating on a card crop whose own colour (a yellow tag) breaks the
    grey-world assumption."""
    if reference is not None:
        gain = estimate_gains(reference, method, p, percentile)
        return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    f = img.astype(np.float32) + 1.0
    if method == "gray_world":
        illum = f.reshape(-1, 3).mean(axis=0)
    elif method == "white_patch":
        illum = np.percentile(f.reshape(-1, 3), percentile, axis=0)
    elif method == "shades_of_gray":  # Minkowski p-norm (Finlayson & Trezzi)
        illum = np.power(np.power(f.reshape(-1, 3), p).mean(axis=0), 1.0 / p)
    else:
        raise ValueError(method)
    gain = illum.mean() / illum
    return np.clip(f * gain, 0, 255).astype(np.uint8)


# --------------------------------------------------------- shading correction
def estimate_illumination(ch, kernel_frac=0.1):
    """Light field of one channel.

    A large MEDIAN filter is used (not a Gaussian): text strokes are a
    minority of any window so they vanish, while the hard shadow boundary is
    a step edge, which a median preserves. A Gaussian smears that step and
    leaves bright/dark halos after division.
    """
    h, w = ch.shape
    small = cv2.resize(ch, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    k = max(9, int(kernel_frac * max(h, w) / 2) | 1)
    bg = cv2.medianBlur(small, k)
    bg = cv2.medianBlur(bg, 5)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def flatten_illumination(img):
    """Per-channel shading correction (a per-pixel von Kries adaptation).

    Each channel is divided by its own light field and re-scaled to that
    field's median. This removes the sun/shadow intensity step AND the
    spatially varying tint (blue skylight in shadow, warm direct sun),
    while the card's own colour (yellow tag, white ID) is kept.
    """
    out = np.empty_like(img)
    maps = []
    for c in range(3):
        ch = img[:, :, c]
        bg = estimate_illumination(ch).astype(np.float32) + 1.0
        target = float(np.percentile(bg, 75))
        out[:, :, c] = np.clip(ch.astype(np.float32) / bg * target, 0, 255).astype(np.uint8)
        maps.append(bg)
    light = cv2.merge([np.clip(m, 0, 255).astype(np.uint8) for m in maps])
    return out, light


# ------------------------------------------------------------- local contrast
def clahe(L, clip=2.0, tiles=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(L)


def unsharp(L, amount=0.3, sigma=1.0):
    blur = cv2.GaussianBlur(L, (0, 0), sigma)
    return cv2.addWeighted(L, 1 + amount, blur, -amount, 0)


def paper_normalise(L, paper=235, lo=1):
    """Map the paper level (median of L - paper dominates a document) to
    `paper` and the darkest 1 % (ink) to 0. Text gets darker, paper whiter,
    without letting bright headers decide the range."""
    a = float(np.percentile(L, lo))
    m = float(np.median(L))
    lut = np.clip((np.arange(256) - a) * paper / max(m - a, 1.0), 0, 255).astype(np.uint8)
    return cv2.LUT(L, lut)


def stretch(L, lo=1, hi=99):
    a, b = np.percentile(L, [lo, hi])
    lut = np.clip((np.arange(256) - a) * 255.0 / max(b - a, 1.0), 0, 255).astype(np.uint8)
    return cv2.LUT(L, lut)


# ------------------------------------------------------------------ pipeline
def correct(img, wb=True, flatten=True, denoise=True, contrast=True, use_clahe=True,
            sharpen=False, wb_method="shades_of_gray", clahe_clip=1.2, clahe_tiles=8,
            sharpen_amount=0.3, wb_reference=None, contrast_mode="stretch", denoise_h=7):
    """Full ISP correction. Returns (corrected_bgr, stages dict)."""
    stages = {}
    x = white_balance(img, wb_method, reference=wb_reference) if wb else img.copy()
    stages["1_white_balance"] = x
    if flatten:
        x, light = flatten_illumination(x)
        stages["2a_light_field"] = light
        stages["2b_shading_corrected"] = x
    if denoise:
        x = cv2.fastNlMeansDenoisingColored(x, None, denoise_h, denoise_h, 7, 21)
        stages["3_denoised"] = x
    L, A, B = cv2.split(cv2.cvtColor(x, cv2.COLOR_BGR2LAB))
    if contrast:
        L = paper_normalise(L) if contrast_mode == "paper" else stretch(L)
        stages["4_stretched"] = cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR)
    if use_clahe:
        L = clahe(L, clahe_clip, clahe_tiles)
        stages["5_clahe"] = cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR)
    if sharpen:  # off by default: on flat, denoised text it mostly adds halos
        L = unsharp(L, amount=sharpen_amount, sigma=1.0)
    out = cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR)
    stages["6_final"] = out
    return out, stages


def binarize(img, block=41, C=15):
    """OCR-ready black-on-white image (adaptive threshold after denoise)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, C)
