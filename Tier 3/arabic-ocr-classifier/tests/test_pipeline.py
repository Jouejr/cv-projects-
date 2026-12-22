"""Fast tests that need no dataset download (run: python -m pytest -q)."""
import cv2
import numpy as np
import torch

from arabic_ocr.labels import AHCD_LETTERS, normalize_word
from arabic_ocr.models import build_model
from arabic_ocr.preprocess import binarize, canonicalize, clean
from arabic_ocr.reader import levenshtein
from arabic_ocr.segment import group_components, segment_lines, split_wide_glyph, Glyph


def _blank(h=120, w=400):
    return np.full((h, w), 235, np.uint8)


def test_normalize_word():
    assert normalize_word("مَدْرَسَة") == "مدرسه"
    assert normalize_word("أحمد") == "احمد"
    assert normalize_word("مستشفى") == "مستشفي"


def test_levenshtein():
    assert levenshtein("كتاب", "كتاب") == 0
    assert levenshtein("كتاب", "كتب") == 1


def test_binarize_polarity():
    img = _blank()
    cv2.circle(img, (200, 60), 25, 20, 6)
    for m in ("otsu", "adaptive", "sauvola"):
        ink = binarize(img, method=m)
        assert ink[60, 175] == 255 or ink[60, 176] == 255   # ring is ink
        assert ink[5, 5] == 0                               # paper is background


def test_dots_grouped_with_bodies_right_to_left():
    img = _blank()
    # three "letter bodies", the left two with dots above/below
    cv2.line(img, (320, 30), (320, 90), 0, 7)                      # alef-like, rightmost
    cv2.ellipse(img, (210, 70), (40, 15), 0, 0, 180, 0, 7)        # beh-like body
    cv2.circle(img, (210, 105), 5, 0, -1)                          # dot below
    cv2.ellipse(img, (90, 70), (40, 15), 0, 0, 180, 0, 7)         # teh-like body
    cv2.circle(img, (80, 45), 5, 0, -1)                            # two dots above
    cv2.circle(img, (100, 45), 5, 0, -1)
    glyphs = group_components(clean(binarize(img, "otsu")))
    assert len(glyphs) == 3
    assert [g.n_parts for g in glyphs] == [1, 2, 3]                # right-to-left order
    assert glyphs[0].cx > glyphs[1].cx > glyphs[2].cx


def test_line_segmentation():
    img = np.full((300, 300), 235, np.uint8)
    for y in (60, 160, 250):
        cv2.line(img, (30, y), (270, y), 0, 12)
    assert len(segment_lines(binarize(img, "otsu"))) == 3


def test_split_wide_glyph():
    m = np.zeros((40, 150), np.uint8)
    m[30:34, :] = 255                     # baseline stroke joining letters
    for x in (10, 70, 130):               # three tall strokes
        m[2:34, x:x + 5] = 255
    parts = split_wide_glyph(Glyph(0, 0, 150, 40, m))
    assert len(parts) == 3


def test_canonicalize_centres_and_sizes():
    img = np.zeros((200, 100), np.uint8)
    img[20:180, 40:60] = 255
    c = canonicalize(img, size=32, pad=2)
    ys, xs = np.where(c > 40)
    assert c.shape == (32, 32)
    assert ys.min() >= 1 and ys.max() <= 30
    assert abs((xs.min() + xs.max()) / 2 - 15.5) < 2


def test_models_forward():
    x = torch.rand(2, 1, 64, 64)
    for arch in ("smallcnn", "resnet18", "mobilenet_v3_small"):
        m = build_model(arch, len(AHCD_LETTERS), pretrained=False).eval()
        assert m(x).shape == (2, 28)


# ---------------------------------------------------------------- additions
from arabic_ocr.data import load_hijja, stratified_split  # noqa: E402
from arabic_ocr.dots import apply_dot_prior, mark_signature  # noqa: E402
from arabic_ocr.leakage import drop_duplicates_of, leakage_report  # noqa: E402
from arabic_ocr.metrics import SegmentationScorer, classification_summary  # noqa: E402
from arabic_ocr.preprocess import run_pipeline  # noqa: E402


def test_pipeline_stages_keep_small_dots():
    img = np.full((32, 32), 230, np.uint8)
    cv2.line(img, (6, 18), (26, 18), 0, 3)
    cv2.circle(img, (16, 25), 1, 0, -1)                 # a 3x3 dot under the stroke
    st = run_pipeline(img, denoise_method="none", binarize_method="otsu")
    assert set(st) == {"gray", "denoised", "binary", "morph", "clean"}
    n, *_ = cv2.connectedComponentsWithStats(st["clean"])
    assert n - 1 == 2                                    # body + dot survive cleanup


def test_hijja_xy_csv_loader(tmp_path):
    X = np.random.randint(0, 255, (10, 1024))
    y = np.arange(1, 11)
    np.savetxt(tmp_path / "X_train.csv", X, fmt="%d", delimiter=",")
    np.savetxt(tmp_path / "y_train.csv", y, fmt="%d")
    Xl, yl = load_hijja(tmp_path, "train")
    assert Xl.shape == (10, 32, 32) and yl.min() == 0 and yl.max() == 9


def test_split_has_no_overlap_and_is_stratified():
    y = np.repeat(np.arange(5), 20)
    tr, va = stratified_split(y, 0.1, seed=1)
    assert not set(tr) & set(va)
    assert len(tr) + len(va) == len(y)
    assert all((y[va] == c).sum() == 2 for c in range(5))


def test_leakage_detects_shared_images():
    rng = np.random.default_rng(0)
    A = rng.integers(0, 255, (20, 32, 32), dtype=np.uint8)
    B = np.concatenate([A[:3], rng.integers(0, 255, (5, 32, 32), dtype=np.uint8)])
    rep = leakage_report({"train": A, "test": B}, near=True)
    assert rep["train_vs_test"]["exact_shared_images"] == 3
    X, y, dropped = drop_duplicates_of(A, np.zeros(20), B)
    assert dropped == 3 and len(X) == 17


def test_segmentation_scorer():
    s = SegmentationScorer()
    s.add([(0, 0, 10, 10), (20, 0, 10, 10)], [(0, 0, 10, 10), (20, 0, 10, 10), (40, 0, 10, 10)])
    r = s.result()
    assert r["glyph_precision"] == 1.0 and abs(r["glyph_recall"] - 2 / 3) < 1e-9
    assert r["words_with_correct_glyph_count"] == 0.0


def test_classification_summary():
    r = classification_summary([0, 0, 1, 1], [0, 1, 1, 1], 2)
    assert r["accuracy"] == 0.75 and 0 < r["f1_macro"] < 1


def test_dot_prior_uses_mark_position():
    img = _blank()
    cv2.ellipse(img, (200, 60), (40, 15), 0, 0, 180, 0, 7)   # tooth/bowl body
    cv2.circle(img, (200, 100), 5, 0, -1)                     # one dot BELOW -> beh-like
    g = group_components(clean(binarize(img, "otsu")))[0]
    assert mark_signature(g) == {"below"}
    probs = np.full((1, 28), 0.01)
    probs[0, AHCD_LETTERS.index("ت")] = 0.5                  # CNN unsure between teh and beh
    probs[0, AHCD_LETTERS.index("ب")] = 0.4
    out = apply_dot_prior(probs / probs.sum(), [g], AHCD_LETTERS)
    assert out[0].argmax() == AHCD_LETTERS.index("ب")
