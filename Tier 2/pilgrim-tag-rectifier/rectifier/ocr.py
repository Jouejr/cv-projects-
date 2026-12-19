"""OPTIONAL stretch goal - OCR with Tesseract and character accuracy (1 - CER).

The core pipeline never imports this module; it is only loaded with --ocr or
by evaluate.py, and everything degrades gracefully if pytesseract or the
Tesseract binary is missing.
"""
import re

try:
    import pytesseract
    _HAS_TESS = True
except ImportError:  # pragma: no cover
    _HAS_TESS = False


def has_tesseract():
    if not _HAS_TESS:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def tesseract_version():
    try:
        return str(pytesseract.get_tesseract_version())
    except Exception:
        return "unknown"


def run_ocr(img, psm=6, lang="eng"):
    if not has_tesseract():
        raise RuntimeError("Tesseract not installed - see README")
    return pytesseract.image_to_string(img, lang=lang, config=f"--psm {psm}")


def normalise(text):
    text = text.upper()
    text = re.sub(r"[^A-Z0-9:/\-\n ]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(pred, truth):
    """1 - CER, clipped to [0, 1]."""
    p, t = normalise(pred), normalise(truth)
    if not t:
        return 1.0 if not p else 0.0
    return max(0.0, 1.0 - levenshtein(p, t) / len(t))
