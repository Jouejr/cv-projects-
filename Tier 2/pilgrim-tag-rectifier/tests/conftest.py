import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))


@pytest.fixture(scope="session")
def sample():
    """One synthetic harsh-light photo with ground truth (fixed seed)."""
    from make_synthetic import make_sample
    rng = np.random.default_rng(3)
    photo, gt, clean = make_sample(rng, kind="tag")
    return photo, gt, clean
