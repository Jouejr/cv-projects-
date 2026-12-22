"""Dataset loaders and the PyTorch Dataset used for training.

Every loader returns (X, y):
    X: uint8 array (N, 32, 32), ink = 255 on black, already canonicalized
    y: int64 array (N,), 0-based class ids

Supported sources
    ahcd    Kaggle AHCD CSVs (csvTrainImages 13440x1024.csv, csvTrainLabel ...,
            csvTestImages 3360x1024.csv, csvTestLabel ...). Labels 1..28.
    hijja   Hijja2 CSV.zip: X_train.csv, y_train.csv, X_test.csv, y_test.csv
            (or train.csv / test.csv with the label first). Labels 1..29.
    combined  AHCD + Hijja together (29 classes); --data-dir holds ahcd/ and hijja/
    npz     train.npz / test.npz with arrays X and y (see make_printed_dataset.py)
    folder  <data-dir>/<split>/<class>/*.png where <class> is the class index,
            the transliterated name (e.g. "beh") or the Arabic letter itself.
            Images are binarized + canonicalized, so raw phone crops work.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .labels import get_label_set
from .preprocess import canonicalize, load_gray, prepare_char_image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _canon_all(X, size=32):
    return np.stack([canonicalize(x, size=size) for x in X]).astype(np.uint8)


def _read_csv_numeric(path):
    df = pd.read_csv(path, header=None)
    # Drop a header row if the file has one
    if not np.issubdtype(df.dtypes.iloc[0], np.number):
        df = pd.read_csv(path)
    return df.to_numpy()


def _find(data_dir, *patterns):
    for p in patterns:
        hits = sorted(Path(data_dir).rglob(p))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No file matching {patterns} under {data_dir}")


def load_ahcd(data_dir, split, transpose=True):
    tag = "Train" if split in ("train", "val") else "Test"
    img_csv = _find(data_dir, f"csv{tag}Images*.csv", f"*{tag.lower()}*images*.csv")
    lbl_csv = _find(data_dir, f"csv{tag}Label*.csv", f"*{tag.lower()}*label*.csv")
    X = _read_csv_numeric(img_csv).astype(np.float32)
    X = np.clip(X, 0, 255).astype(np.uint8).reshape(-1, 32, 32)
    if transpose:                     # AHCD stores each image column-major
        X = X.transpose(0, 2, 1)
    y = _read_csv_numeric(lbl_csv).ravel().astype(np.int64)
    if y.min() == 1:
        y = y - 1
    return X, y


def _to_images(arr):
    side = int(round(np.sqrt(arr.shape[1])))
    if side * side != arr.shape[1]:
        raise ValueError(f"Rows have {arr.shape[1]} pixels, not a square image")
    X = arr.astype(np.float32)
    if X.max() <= 1.0:                          # some copies store 0..1 floats
        X = X * 255
    X = np.clip(X, 0, 255).astype(np.uint8).reshape(-1, side, side)
    if side != 32:
        X = np.stack([cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA) for x in X])
    return X


def load_hijja(data_dir, split, transpose=False):
    """Hijja2 CSV.zip layout: X_train.csv / y_train.csv / X_test.csv / y_test.csv.

    Also accepts a single train.csv / test.csv with the label in column 0.
    Labels 1..29 (alef .. yeh, hamza) are mapped to 0..28.
    """
    name = "train" if split in ("train", "val") else "test"
    root = Path(data_dir)
    x_hits = sorted(root.rglob(f"X_{name}*.csv"))
    y_hits = sorted(root.rglob(f"y_{name}*.csv"))
    if x_hits and y_hits:
        X = _to_images(_read_csv_numeric(x_hits[0]))
        y = _read_csv_numeric(y_hits[0]).ravel().astype(np.int64)
    else:
        arr = _read_csv_numeric(_find(data_dir, f"{name}.csv", f"*{name}*.csv"))
        y = arr[:, 0].astype(np.int64)
        X = _to_images(arr[:, 1:])
    if transpose:
        X = X.transpose(0, 2, 1)
    if y.min() == 1:
        y = y - 1
    if len(X) != len(y):
        raise ValueError(f"Hijja {name}: {len(X)} images but {len(y)} labels")
    return X, y


def load_npz(data_dir, split):
    name = "train" if split in ("train", "val") else "test"
    d = np.load(Path(data_dir) / f"{name}.npz")
    return d["X"].astype(np.uint8), d["y"].astype(np.int64)


def _class_index(folder_name, letters, names):
    if folder_name.isdigit():
        return int(folder_name)
    if folder_name in letters:
        return letters.index(folder_name)
    low = folder_name.lower()
    if low in names:
        return names.index(low)
    raise ValueError(f"Cannot map folder '{folder_name}' to a class")


def load_folder(data_dir, split, label_set="ahcd"):
    letters, names = get_label_set(label_set)
    root = Path(data_dir) / split
    if not root.exists():
        root = Path(data_dir)
    X, y = [], []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        idx = _class_index(cls_dir.name, letters, names)
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() in IMG_EXTS:
                X.append(prepare_char_image(load_gray(f)))
                y.append(idx)
    if not X:
        raise FileNotFoundError(f"No class folders with images under {root}")
    return np.stack(X), np.array(y, dtype=np.int64)


def load_split(dataset, data_dir, split, label_set=None, transpose=None, canonical=True):
    """Load one split. 'val' is carved out of train by the caller."""
    if dataset == "ahcd":
        X, y = load_ahcd(data_dir, split, transpose=True if transpose is None else transpose)
    elif dataset == "hijja":
        X, y = load_hijja(data_dir, split, transpose=False if transpose is None else transpose)
    elif dataset == "npz":
        X, y = load_npz(data_dir, split)
    elif dataset == "folder":
        return load_folder(data_dir, split, label_set or "ahcd")   # already canonical
    elif dataset == "combined":
        # AHCD (adult, isolated forms) + Hijja (children, all positional forms).
        # AHCD labels 0..27 coincide with Hijja's, hamza stays 28 -> 29 classes.
        Xa, ya = load_ahcd(Path(data_dir) / "ahcd", split)
        Xh, yh = load_hijja(Path(data_dir) / "hijja", split)
        X, y = np.concatenate([Xa, Xh]), np.concatenate([ya, yh])
    else:
        raise ValueError(f"Unknown dataset '{dataset}'")
    if canonical:
        X = _canon_all(X)
    return X, y


DATASETS = ["ahcd", "hijja", "combined", "npz", "folder"]


def default_label_set(dataset, num_classes=None):
    if dataset in ("hijja", "combined") or num_classes == 29:
        return "hijja"
    return "ahcd"


def stratified_split(y, val_frac, seed=0):
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_frac)))
        va.extend(idx[:n_val])
        tr.extend(idx[n_val:])
    return np.array(sorted(tr)), np.array(sorted(va))


class CharDataset(Dataset):
    """32x32 uint8 characters -> float tensors in [0, 1] of shape (1, S, S)."""

    def __init__(self, X, y, img_size=64, train=False, seed=0):
        self.X, self.y = X, y
        self.size = img_size
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def _augment(self, img):
        r = self.rng
        s = self.size
        # Random affine: rotation, scale, shear, translation
        ang = r.uniform(-12, 12)
        sc = r.uniform(0.85, 1.1)
        M = cv2.getRotationMatrix2D((s / 2, s / 2), ang, sc)
        sh = r.uniform(-0.15, 0.15)
        M[0, 1] += sh
        M[0, 2] += r.uniform(-0.08, 0.08) * s - sh * s / 2
        M[1, 2] += r.uniform(-0.08, 0.08) * s
        img = cv2.warpAffine(img, M, (s, s), flags=cv2.INTER_LINEAR, borderValue=0)
        # Pen-thickness variation (phone pens vs dataset scans)
        p = r.random()
        if p < 0.2:
            img = cv2.dilate(img, np.ones((2, 2), np.uint8))
        elif p < 0.35:
            img = cv2.erode(img, np.ones((2, 2), np.uint8))
        # Mild blur / noise
        if r.random() < 0.2:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        if r.random() < 0.2:
            noise = r.normal(0, 12, img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img

    def __getitem__(self, i):
        img = cv2.resize(self.X[i], (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        if self.train:
            img = self._augment(img)
        t = torch.from_numpy(img).float().div_(255).unsqueeze(0)
        return t, int(self.y[i])


def to_batch(chars32, img_size=64):
    """List of canonical 32x32 crops -> model-ready tensor (N, 1, S, S)."""
    arr = [cv2.resize(c, (img_size, img_size), interpolation=cv2.INTER_LINEAR) for c in chars32]
    return torch.from_numpy(np.stack(arr)).float().div_(255).unsqueeze(1)
