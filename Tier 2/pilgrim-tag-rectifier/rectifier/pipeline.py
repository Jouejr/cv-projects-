"""End-to-end pipeline.

    preprocess -> detect corners (auto | given | manual fallback)
               -> homography + warpPerspective -> ISP correction -> binarize

OCR is deliberately NOT part of this module, so the core works without
Tesseract installed. See rectifier/ocr.py.
"""
import cv2
import numpy as np

from .detect import find_document_quad
from .geometry import rectify, ID1_ASPECT
from .isp import correct, binarize
from .preprocess import resize_max, denoise


def process(img, kind="auto", out_width=1000, corners=None, manual="fallback",
            isp=True, isp_kwargs=None, max_side=2000):
    """
    kind     : 'id' forces ISO ID-1 aspect ratio, 'tag'/'auto' measure it
    corners  : 4x2 array in ORIGINAL image pixels to skip detection
    manual   : 'never'    - never open a window
               'fallback' - open the click window only if detection fails
                            and a display exists
               'always'   - always confirm/adjust corners by hand
    Returns a dict with the corners, the method used, every intermediate image
    and the homography.
    """
    work, s = resize_max(img, max_side)
    method = "given"
    quad = None
    if corners is not None:
        quad = np.asarray(corners, np.float32) * s
    else:
        quad = find_document_quad(denoise(work, "light"))
        method = "auto" if quad is not None else "failed"
        if manual == "always" or (manual == "fallback" and quad is None):
            from .manual import select_corners, display_available
            if display_available():
                picked = select_corners(work, initial=quad)
                if picked is not None:
                    quad, method = picked, "manual"
    if quad is None:  # last resort: whole frame
        h, w = work.shape[:2]
        quad = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        method = "full_frame"
    aspect = ID1_ASPECT if kind == "id" else None
    warped, H = rectify(work, quad, out_width=out_width, aspect=aspect)
    if isp:
        kw = dict(isp_kwargs or {})
        if kw.pop("wb_scope", "scene") == "scene":
            kw.setdefault("wb_reference", work)  # illuminant from the whole photo
        corrected, stages = correct(warped, **kw)
    else:
        corrected, stages = warped.copy(), {}
    return {"method": method, "found": method in ("auto", "manual", "given"),
            "quad": quad / s, "H": H, "work_scale": s, "input": img,
            "warped": warped, "corrected": corrected,
            "binary": binarize(corrected), "stages": stages}


def draw_quad(img, quad, color=(0, 255, 0)):
    out = img.copy()
    t = max(2, img.shape[1] // 300)
    cv2.polylines(out, [np.asarray(quad).astype(np.int32)], True, color, t, cv2.LINE_AA)
    for p in np.asarray(quad).astype(int):
        cv2.circle(out, tuple(int(v) for v in p), 3 * t, (0, 0, 255), -1, cv2.LINE_AA)
    return out
