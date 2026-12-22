"""Data-leakage checks between splits.

Neither AHCD nor Hijja ships writer IDs in the CSVs, so we cannot split by
writer ourselves. What we can do:
  * keep the official test split untouched (AHCD's train/test writers are
    exclusive according to the dataset authors),
  * carve validation out of TRAIN only (never out of test),
  * detect exact and near-duplicate images across splits with perceptual
    hashes, and optionally drop train images that duplicate test images.
"""
import hashlib

import cv2
import numpy as np

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def exact_hashes(X):
    return [hashlib.md5(x.tobytes()).hexdigest() for x in X]


def dhash(X, size=8):
    """64-bit difference hash per image -> (N, 8) uint8 byte array."""
    out = np.empty((len(X), size * size // 8), np.uint8)
    for i, x in enumerate(X):
        small = cv2.resize(x, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
        bits = (small[:, 1:] > small[:, :-1]).ravel()
        out[i] = np.packbits(bits)
    return out


def near_duplicates(Xa, Xb, max_bits=2, chunk=2048, ink_min=20):
    """Pairs (i, j) where dhash(Xa[i]) and dhash(Xb[j]) differ in <= max_bits.

    Near-empty images are skipped (they all hash alike).
    """
    ha, hb = dhash(Xa), dhash(Xb)
    ok_a = (Xa > 40).reshape(len(Xa), -1).sum(1) >= ink_min
    ok_b = (Xb > 40).reshape(len(Xb), -1).sum(1) >= ink_min
    pairs = []
    for s in range(0, len(ha), chunk):
        block = ha[s:s + chunk]
        dist = _POPCOUNT[block[:, None, :] ^ hb[None, :, :]].sum(-1)
        ii, jj = np.where(dist <= max_bits)
        for i, j in zip(ii + s, jj):
            if ok_a[i] and ok_b[j]:
                pairs.append((int(i), int(j)))
    return pairs


def leakage_report(splits, near=True, max_bits=2):
    """splits: dict name -> X. Returns a dict of counts per split pair."""
    names = list(splits)
    hashes = {n: exact_hashes(splits[n]) for n in names}
    report = {}
    for a_i, a in enumerate(names):
        report[f"{a}_internal_exact_duplicates"] = len(hashes[a]) - len(set(hashes[a]))
        for b in names[a_i + 1:]:
            exact = len(set(hashes[a]) & set(hashes[b]))
            entry = {"exact_shared_images": exact}
            if near:
                pairs = near_duplicates(splits[a], splits[b], max_bits=max_bits)
                entry["near_duplicate_pairs"] = len(pairs)
                entry[f"{a}_images_involved"] = len({i for i, _ in pairs})
            report[f"{a}_vs_{b}"] = entry
    return report


def drop_duplicates_of(X_train, y_train, X_ref):
    """Remove train images that are byte-identical to any reference image."""
    ref = set(exact_hashes(X_ref))
    keep = np.array([h not in ref for h in exact_hashes(X_train)])
    return X_train[keep], y_train[keep], int((~keep).sum())
