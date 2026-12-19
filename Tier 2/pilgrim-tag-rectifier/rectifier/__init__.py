"""Pilgrim ID & Luggage-Tag Rectifier (CSE381 Project 9).

Core package - works without Tesseract. OCR lives in rectifier.ocr and is
imported only when asked for.
"""
from .detect import find_document_quad
from .geometry import rectify, order_points, ID1_ASPECT
from .isp import correct, binarize, white_balance, clahe
from .pipeline import process, draw_quad
from .preprocess import load_image, list_images, resize_max

__all__ = ["find_document_quad", "rectify", "order_points", "ID1_ASPECT",
           "correct", "binarize", "white_balance", "clahe", "process",
           "draw_quad", "load_image", "list_images", "resize_max"]
__version__ = "1.0.0"
