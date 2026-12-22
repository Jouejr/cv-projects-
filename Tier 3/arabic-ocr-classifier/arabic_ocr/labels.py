"""Class definitions for the supported Arabic character datasets.

AHCD labels are 1..28 in the standard alphabetical (alef -> yeh) order.
Hijja adds hamza as class 29. If your copy of a dataset uses a different
order, edit the lists below - everything else reads from here.
"""
import re

AHCD_LETTERS = [
    "ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص",
    "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي",
]
AHCD_NAMES = [
    "alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh",
    "zain", "seen", "sheen", "sad", "dad", "tah", "zah", "ain", "ghain", "feh",
    "qaf", "kaf", "lam", "meem", "noon", "heh", "waw", "yeh",
]

HIJJA_LETTERS = AHCD_LETTERS + ["ء"]
HIJJA_NAMES = AHCD_NAMES + ["hamza"]

LABEL_SETS = {
    "ahcd": (AHCD_LETTERS, AHCD_NAMES),
    "hijja": (HIJJA_LETTERS, HIJJA_NAMES),
}

# Tashkeel (short vowels, shadda, sukun...) and tatweel
_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")

# Letter variants folded onto the base letters the classifier knows
_FOLD = {
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ة": "ه", "ى": "ي", "ئ": "ي", "ؤ": "و",
}


def get_label_set(name):
    """Return (letters, names) for a label set name."""
    key = name.lower()
    if key not in LABEL_SETS:
        raise ValueError(f"Unknown label set '{name}'. Options: {list(LABEL_SETS)}")
    return LABEL_SETS[key]


def normalize_word(text, letters=AHCD_LETTERS):
    """Fold a word onto the classifier's alphabet.

    Removes diacritics/tatweel, maps letter variants (أ -> ا, ة -> ه, ...) and
    drops anything the model cannot output, so ground truth and predictions
    are compared on equal terms.
    """
    text = _DIACRITICS.sub("", text.strip())
    allowed = set(letters)
    out = []
    for ch in text:
        ch = _FOLD.get(ch, ch)
        if ch == "ء" and "ء" not in allowed:
            continue
        if ch in allowed:
            out.append(ch)
    return "".join(out)
