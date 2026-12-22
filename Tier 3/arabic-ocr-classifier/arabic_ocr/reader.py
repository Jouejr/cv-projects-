"""Stretch goal: chain segmentation + character classifier into a word reader.

image -> binarize -> segment glyphs (right-to-left) -> canonicalize each ->
CNN -> letter sequence -> optional lexicon correction.
"""
from dataclasses import dataclass

import numpy as np
import torch

from .data import to_batch
from .labels import get_label_set, normalize_word
from .dots import apply_dot_prior
from .preprocess import canonicalize, preprocess
from .segment import segment_page, segment_word


def levenshtein(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_lexicon(path, letters):
    words = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            w = normalize_word(line.split("#")[0], letters)
            if w:
                words.append(w)
    return sorted(set(words))


@dataclass
class WordResult:
    raw: str                 # argmax letters
    text: str                # after lexicon correction (== raw without lexicon)
    glyphs: list             # Glyph objects (bboxes in image coordinates)
    probs: np.ndarray        # (n_chars, n_classes)
    confidence: float        # mean max-probability over characters


class WordReader:
    def __init__(self, model, ckpt_meta, device="cpu", lexicon=None, binarize_method="sauvola",
                 denoise_method="median", dot_prior=True):
        self.model = model.eval()
        self.device = device
        self.img_size = ckpt_meta.get("img_size", 64)
        self.letters, self.names = get_label_set(ckpt_meta.get("label_set", "ahcd"))
        self.lexicon = lexicon or []
        self.method = binarize_method
        self.denoise_method = denoise_method
        self.dot_prior = dot_prior

    @torch.no_grad()
    def classify(self, crops32):
        if not crops32:
            return np.zeros((0, len(self.letters)), np.float32)
        x = to_batch(crops32, self.img_size).to(self.device)
        return torch.softmax(self.model(x), dim=1).cpu().numpy()

    def correct(self, probs, raw, max_cost_frac=0.34):
        """Pick the lexicon word that best explains the classifier output.

        Uses a probability-weighted edit distance: substituting glyph i by
        letter c costs 1 - P(c | glyph i) / max P(. | glyph i), so swapping in the CNN's second
        choice is cheap, while insertions/deletions (segmentation errors) cost 1.
        The best word is accepted only if its cost is small relative to the
        word length; otherwise the raw reading is kept.
        """
        if not self.lexicon or len(raw) == 0:
            return raw
        idx = {c: i for i, c in enumerate(self.letters)}
        n = len(raw)
        # Relative to each glyph's top score: agreeing with the top-1 costs 0
        # even when the softmax is flat (e.g. after label smoothing)
        probs = probs / np.maximum(probs.max(1, keepdims=True), 1e-9)
        best, best_cost = raw, float("inf")
        for w in self.lexicon:
            if abs(len(w) - n) > max(1, n // 3):
                continue
            prev = [float(j) for j in range(len(w) + 1)]
            for i in range(1, n + 1):
                cur = [float(i)]
                for j, c in enumerate(w, 1):
                    sub = prev[j - 1] + (1.0 - probs[i - 1, idx[c]])
                    cur.append(min(prev[j] + 1.0, cur[j - 1] + 1.0, sub))
                prev = cur
            if prev[-1] < best_cost:
                best, best_cost = w, prev[-1]
        return best if best_cost <= max(1.0, max_cost_frac * n) else raw

    def read_glyphs(self, glyphs, dot_prior=None):
        """Classify already-segmented glyphs (right-to-left) into a word."""
        crops = [canonicalize(g.mask) for g in glyphs]
        probs = self.classify(crops)
        use_prior = self.dot_prior if dot_prior is None else dot_prior
        if use_prior and len(probs):
            probs = apply_dot_prior(probs, glyphs, self.letters)
        raw = "".join(self.letters[i] for i in probs.argmax(1)) if len(probs) else ""
        conf = float(probs.max(1).mean()) if len(probs) else 0.0
        return WordResult(raw, self.correct(probs, raw), glyphs, probs, conf)

    def binarize(self, gray):
        return preprocess(gray, denoise_method=self.denoise_method, binarize_method=self.method)

    def read_word(self, gray, split_connected=False):
        ink = self.binarize(gray)
        return self.read_glyphs(segment_word(ink, split_connected=split_connected))

    def read_page(self, gray, split_connected=False):
        """Returns a list of lines, each a list of WordResult (right-to-left)."""
        ink = self.binarize(gray)
        return [[self.read_glyphs(w) for w in line] for line in
                segment_page(ink, split_connected=split_connected)]
