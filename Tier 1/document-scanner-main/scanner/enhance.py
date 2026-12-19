"""Make the warped page look like a scan (Lecture 6, light -> pixel).

- White balance is done in LINEAR light (undo sRGB gamma first), because
  codes are not proportional to light.
- 'White patch' suits documents better than Gray World: a page is mostly
  white paper, so its bright pixels tell us the colour of the light. Gray
  World is kept as an option and fails on red-dominated pages, as in the lab.
- 'bw' mode uses an adaptive threshold, which copes with shadows across the
  page that a single global threshold cannot.
"""
import cv2
import numpy as np


def srgb_to_linear(img_u8):
    c = img_u8.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return (c * 255 + 0.5).astype(np.uint8)


def white_balance(img, method="white_patch", percentile=95):
    lin = srgb_to_linear(img)
    if method == "gray_world":
        ref = lin.reshape(-1, 3).mean(axis=0)
    else:  # white patch, robust: a high percentile instead of the max (clipped highlights)
        ref = np.percentile(lin.reshape(-1, 3), percentile, axis=0)
    gains = ref.mean() / np.maximum(ref, 1e-6)
    return linear_to_srgb(lin * gains)


def estimate_paper(channel, ksize):
    """Paper brightness everywhere: a closing erases the dark text, a blur smooths it."""
    k = ksize | 1
    closed = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, np.ones((k // 3 | 1, k // 3 | 1), np.uint8))
    return cv2.GaussianBlur(closed, (k, k), 0)


def flatten_illumination(gray, ksize=51):
    """Divide by the paper estimate: removes slow shading (shadows, vignetting)."""
    bg = estimate_paper(gray, ksize).astype(np.float32)
    flat = gray.astype(np.float32) / np.maximum(bg, 1) * 245
    return np.clip(flat, 0, 255).astype(np.uint8)


def enhance(page, mode="color", wb="white_patch"):
    """mode: 'color' | 'gray' | 'bw' | 'none'."""
    if mode == "none":
        return page
    balanced = white_balance(page, method=wb)
    ksize = max(31, (min(page.shape[:2]) // 15) | 1)
    if mode == "color":
        # Divide each channel by the paper estimate in LINEAR light: the shadow
        # is a multiplication (illuminant x reflectance), so division undoes it.
        lin = srgb_to_linear(balanced)
        out = np.empty_like(lin)
        for c in range(3):
            bg = estimate_paper(lin[..., c], ksize)
            out[..., c] = lin[..., c] / np.maximum(bg, 1e-3) * 0.92
        return linear_to_srgb(out)
    gray = cv2.cvtColor(balanced, cv2.COLOR_BGR2GRAY)
    flat = flatten_illumination(gray, ksize=ksize)
    if mode == "gray":
        return flat
    # bw: adaptive Gaussian threshold; block size scales with the page.
    block = max(25, (min(gray.shape) // 20) | 1)
    flat = cv2.GaussianBlur(flat, (3, 3), 0)
    return cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, 15)
