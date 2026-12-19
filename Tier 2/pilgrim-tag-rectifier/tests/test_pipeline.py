import os
import sys

import cv2
import numpy as np

from rectifier import metrics as M
from rectifier.detect import find_document_quad
from rectifier.geometry import order_points
from rectifier.pipeline import process
from rectifier.preprocess import load_image, resize_max


def test_detection_on_synthetic(sample):
    photo, gt, _ = sample
    q = find_document_quad(photo)
    assert q is not None
    _, pct = M.corner_error(q, gt["corners"])
    assert pct < 3.0


def test_given_corners_skip_detection(sample):
    photo, gt, _ = sample
    r = process(photo, corners=order_points(gt["corners"]), manual="never")
    assert r["method"] == "given"


def test_full_frame_fallback_on_blank_image():
    r = process(np.full((400, 600, 3), 128, np.uint8), manual="never")
    assert r["method"] == "full_frame"
    assert r["corrected"].shape[2] == 3


def test_enhancement_evens_lighting(sample):
    photo, gt, _ = sample
    r = process(photo, manual="never")
    assert M.illumination_std(r["corrected"]) < 0.5 * M.illumination_std(r["warped"])


def test_core_works_without_tesseract(sample, monkeypatch):
    """OCR is optional: hide pytesseract and run the whole core pipeline."""
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    for m in [m for m in sys.modules if m == "rectifier.ocr"]:
        monkeypatch.delitem(sys.modules, m)
    photo, _, _ = sample
    r = process(photo, manual="never")
    assert r["found"]
    from rectifier import ocr
    assert ocr.has_tesseract() is False


def test_load_formats_and_resize(tmp_path, sample):
    photo, _, _ = sample
    for ext in (".jpg", ".png", ".bmp", ".webp", ".tif"):
        p = str(tmp_path / f"x{ext}")
        assert cv2.imwrite(p, photo)
        img = load_image(p)
        assert img.shape == photo.shape
    big = np.zeros((4000, 3000, 3), np.uint8)
    small, s = resize_max(big, 2000)
    assert max(small.shape[:2]) == 2000 and abs(s - 0.5) < 1e-6


def test_ssim_identity_and_metrics():
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    assert M.ssim(img, img) > 0.999
    assert M.delta_e(img, img) < 1e-6
    assert set(M.no_reference(img)) == {"local_contrast", "illumination_std",
                                        "text_separability", "sharpness"}
