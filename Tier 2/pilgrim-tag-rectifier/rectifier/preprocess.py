"""Stage 0 - image acquisition and preprocessing.

* load_image  : any format OpenCV or Pillow can read (JPEG, PNG, BMP, TIFF,
                WebP, GIF first frame ...), honours the phone's EXIF rotation.
* resize_max  : downscale very large phone photos (12-50 MP) to a working size.
* denoise     : edge-preserving noise reduction used before detection.
"""
import os

import cv2
import numpy as np

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif")


def load_image(path):
    """Return a BGR uint8 image. Raises FileNotFoundError / ValueError."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    img = None
    try:  # Pillow first: it applies EXIF orientation (phones store rotated JPEGs)
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            img = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    except Exception:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"unsupported or corrupt image: {path}")
    return img


def list_images(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(SUPPORTED_EXTS) and "_clean" not in f)


def resize_max(img, max_side=2000):
    """Downscale so the longest side is <= max_side. Returns (img, scale)."""
    h, w = img.shape[:2]
    s = max_side / float(max(h, w))
    if s >= 1.0:
        return img, 1.0
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def denoise(img, strength="light"):
    """Edge-preserving noise reduction (bilateral). 'light' keeps text edges."""
    d, sc = (5, 30) if strength == "light" else (9, 60)
    return cv2.bilateralFilter(img, d, sc, sc)
