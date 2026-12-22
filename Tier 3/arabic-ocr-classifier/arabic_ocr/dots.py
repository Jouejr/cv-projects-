"""Dot-position prior: use the classical segmentation to help the CNN.

Many Arabic letters share one body shape and differ only in their dots:
    ب ت ث ن ي  (same tooth/bowl body)     ح ج خ     د ذ    ر ز
    س ش        ص ض        ط ظ        ع غ        ف ق
These pairs dominate the confusion matrix of any character classifier.
Segmentation already knows where each glyph's secondary components (dots,
hamza) sit relative to the letter body, so we can reweight the CNN's
probabilities with that evidence.

The rule is asymmetric on purpose:
  * dots found ABOVE the body -> letters that never have marks above are
    down-weighted (and the same for BELOW);
  * NO dots found -> nothing is penalised, because handwritten dots often
    touch the body and merge into it.
"""
import numpy as np

# Where each letter's secondary marks can appear (isolated forms).
# ك's inner stroke and ج's dot sit inside the body, so they can land either side.
MARK_POSITIONS = {
    "ا": set(), "ب": {"below"}, "ت": {"above"}, "ث": {"above"},
    "ج": {"above", "below"}, "ح": set(), "خ": {"above"}, "د": set(),
    "ذ": {"above"}, "ر": set(), "ز": {"above"}, "س": set(), "ش": {"above"},
    "ص": set(), "ض": {"above"}, "ط": set(), "ظ": {"above"}, "ع": set(),
    "غ": {"above"}, "ف": {"above"}, "ق": {"above"}, "ك": {"above", "below"},
    "ل": set(), "م": set(), "ن": {"above"}, "ه": set(), "و": set(),
    "ي": {"below"}, "ء": set(),
}


def mark_signature(glyph):
    """Set of positions ('above'/'below') of secondary components, or None."""
    meta = glyph.meta or {}
    if "body" not in meta:
        return None                       # e.g. a glyph cut from a connected word
    bx, by, bw, bh = meta["body"]
    centre = by + bh / 2
    return {"above" if cy < centre else "below" for _, cy, _ in meta["secondaries"]}


def apply_dot_prior(probs, glyphs, letters, penalty=0.2):
    """Down-weight letters whose mark positions contradict the segmentation."""
    probs = probs.copy()
    for i, g in enumerate(glyphs):
        sig = mark_signature(g)
        if not sig:
            continue
        w = np.ones(len(letters))
        for k, ch in enumerate(letters):
            allowed = MARK_POSITIONS.get(ch, {"above", "below"})
            if not sig <= allowed:
                w[k] = penalty
        probs[i] *= w
        probs[i] /= probs[i].sum()
    return probs
