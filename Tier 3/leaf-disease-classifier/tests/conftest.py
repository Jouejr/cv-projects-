"""Synthetic leaf images so the whole pipeline can be tested offline in seconds.
(They are NOT a substitute for the real dataset - they only check that the code works.)"""
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPOTS = {"Tomato___healthy": None, "Tomato___Early_blight": (30, 60, 110),
         "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (40, 200, 220)}


def make_leaf(rng, spot):
    img = np.full((240, 240, 3), int(rng.integers(20, 60)), np.uint8)
    cv2.ellipse(img, (120, 120), (int(rng.integers(70, 105)), int(rng.integers(50, 75))), int(rng.integers(0, 180)),
                0, 360, (40, int(rng.integers(130, 180)), 50), -1)
    if spot:
        for _ in range(int(rng.integers(8, 20))):
            cv2.circle(img, (int(rng.integers(60, 180)), int(rng.integers(80, 160))), int(rng.integers(4, 10)), spot, -1)
    return cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    base = tmp_path_factory.mktemp("synth")
    rng = np.random.default_rng(0)
    for root, n in (("raw", 30), ("local", 4)):
        for c, spot in SPOTS.items():
            d = base / root / c
            d.mkdir(parents=True)
            for i in range(n):
                cv2.imwrite(str(d / f"{i}.jpg"), make_leaf(rng, spot))
    # an exact duplicate inside the same class: must end up in the same split
    shutil.copy(base / "raw/Tomato___healthy/0.jpg", base / "raw/Tomato___healthy/dup_of_0.jpg")
    (base / "raw/Pepper___healthy").mkdir()                  # other crop -> must be ignored
    cv2.imwrite(str(base / "raw/Pepper___healthy/0.jpg"), make_leaf(rng, None))
    shutil.copytree(ROOT / "configs", base / "configs")
    return base
