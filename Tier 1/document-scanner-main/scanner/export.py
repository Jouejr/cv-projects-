"""Batch export: many scans -> one PDF (searchable when Tesseract is installed)."""
import io
import shutil

import cv2
from PIL import Image


def _to_pil(img):
    if img.ndim == 2:
        return Image.fromarray(img)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def ocr_available():
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None


def save_pdf(images, path, ocr=False, lang="eng+ara"):
    """Write one page per image. With ocr=True each page gets an invisible
    text layer (Tesseract), so the PDF is searchable and copyable."""
    if not images:
        raise ValueError("No pages to save")
    if ocr and ocr_available():
        import pytesseract
        from pypdf import PdfReader, PdfWriter
        have = set(pytesseract.get_languages(config=""))
        lang = "+".join(l for l in lang.split("+") if l in have) or "eng"
        writer = PdfWriter()
        for img in images:
            pdf_bytes = pytesseract.image_to_pdf_or_hocr(_to_pil(img), extension="pdf", lang=lang)
            writer.add_page(PdfReader(io.BytesIO(pdf_bytes)).pages[0])
        with open(path, "wb") as f:
            writer.write(f)
        return True
    pages = [_to_pil(i).convert("RGB") for i in images]
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=200)
    return False
