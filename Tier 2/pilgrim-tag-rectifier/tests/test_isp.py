import cv2
import numpy as np
import pytest

from rectifier.isp import white_balance, clahe, correct, flatten_illumination


def _grey_card():
    img = np.full((200, 300, 3), 180, np.uint8)
    cv2.putText(img, "ABC 123", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (30, 30, 30), 4)
    return img


@pytest.mark.parametrize("method", ["gray_world", "white_patch", "shades_of_gray"])
def test_white_balance_removes_cast(method):
    img = _grey_card().astype(np.float32)
    cast = np.clip(img * [0.7, 1.0, 1.3], 0, 255).astype(np.uint8)  # warm cast (BGR)
    out = white_balance(cast, method).reshape(-1, 3).astype(float).mean(0)
    before = cast.reshape(-1, 3).astype(float).mean(0)
    assert np.ptp(out) < 0.5 * np.ptp(before)


def test_white_balance_scene_reference():
    scene = np.full((100, 100, 3), (100, 130, 170), np.uint8)  # warm-lit scene
    crop = scene[:20, :20].copy()
    out = white_balance(crop, reference=scene).reshape(-1, 3).mean(0)
    assert np.ptp(out) < 3


def test_clahe_parameters_change_output():
    L = cv2.cvtColor(_grey_card(), cv2.COLOR_BGR2GRAY)
    L = cv2.GaussianBlur(L, (0, 0), 3)
    a, b = clahe(L, 1.0, 8), clahe(L, 4.0, 8)
    c = clahe(L, 2.0, 2)
    assert b.std() > a.std()
    assert not np.array_equal(a, c)


def test_shading_correction_flattens_shadow():
    img = _grey_card()
    shaded = img.copy()
    shaded[:, 150:] = (shaded[:, 150:] * 0.4).astype(np.uint8)  # hard shadow
    out, _ = flatten_illumination(shaded)
    paper = out[150:190]  # strip below the text
    left, right = paper[:, 20:130].mean(), paper[:, 170:280].mean()
    assert abs(left - right) < 0.1 * left


def test_correct_returns_all_stages():
    out, st = correct(_grey_card(), sharpen=True)
    assert out.shape == (200, 300, 3)
    for k in ["1_white_balance", "2a_light_field", "2b_shading_corrected",
              "3_denoised", "4_stretched", "5_clahe", "6_final"]:
        assert k in st
