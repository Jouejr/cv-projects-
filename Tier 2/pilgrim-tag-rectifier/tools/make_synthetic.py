"""Generate synthetic pilgrim ID cards / luggage tags under harsh outdoor light.

Used to test and benchmark the pipeline before (and alongside) the real
self-captured photos. Each sample gets a ground-truth JSON with the true
text and the true corner positions, so detection error AND OCR accuracy can
be measured automatically. All names / numbers are random and fictional.

    python tools/make_synthetic.py --n 40 --out data/synthetic
"""
import argparse
import json
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

FIRST = ["AHMED", "FATIMA", "OMAR", "AISHA", "YUSUF", "MARYAM", "KHALID", "SARA",
         "IBRAHIM", "HAFSA", "HASSAN", "ZAINAB", "BILAL", "NOUR", "TAREK", "HUDA"]
LAST = ["SALEH", "MANSOUR", "HADDAD", "RAHMAN", "KHAN", "ABDELAZIZ", "FAROUK",
        "NASSER", "QURESHI", "OSMAN", "BAKR", "HAMDI"]
NATION = ["EGYPT", "PAKISTAN", "INDONESIA", "MOROCCO", "NIGERIA", "TURKEY",
          "MALAYSIA", "JORDAN", "BANGLADESH", "TUNISIA"]
HOTEL = ["AJYAD TOWER", "MISFALAH 3", "AZIZIYAH B12", "KUDAI 7", "JARWAL 21"]


def _font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size)   # no DejaVu (Windows, macOS): Pillow's own font, same size


def make_card(kind, rng):
    """Return (card_bgr, ground_truth_text)."""
    if kind == "id":
        W, H = 856, 540
        bg = tuple(int(c) for c in rng.choice([(245, 242, 232), (232, 244, 236), (236, 240, 250)]))
        head = rng.choice(["PILGRIM IDENTIFICATION", "HAJJ PERMIT CARD", "UMRAH VISITOR CARD"])
    else:
        W, H = 760, 420
        bg = tuple(int(c) for c in rng.choice([(255, 236, 120), (190, 235, 190), (255, 210, 170)]))
        head = rng.choice(["LUGGAGE TAG", "BAGGAGE TAG"])
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    band = tuple(int(c * 0.55) for c in bg)
    d.rectangle([0, 0, W, 78], fill=band)
    d.text((24, 18), head, font=_font(FONT_B, 38), fill=(255, 255, 255))

    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    fields = [
        ("NAME", name),
        ("PASSPORT", f"{rng.choice(list('ABCPN'))}{rng.integers(10_000_000, 99_999_999)}"),
        ("NATION", rng.choice(NATION)),
        ("GROUP", f"G-{rng.integers(100, 999)}/{rng.integers(1, 60):02d}"),
    ]
    if kind == "tag":
        fields.append(("HOTEL", rng.choice(HOTEL)))
    else:
        fields.append(("PERMIT", f"{rng.integers(1000, 9999)}-{rng.integers(1000, 9999)}"))
    fs = 34 if kind == "id" else 32
    y = 105
    lines = [head]
    x_text = 300 if kind == "id" else 24
    if kind == "id":  # photo placeholder
        d.rectangle([28, 110, 260, 400], fill=tuple(int(c * 0.8) for c in bg), outline=band, width=3)
    for k, v in fields:
        line = f"{k}: {v}"
        d.text((x_text, y), line, font=_font(FONT_R, fs), fill=(20, 20, 30))
        lines.append(line)
        y += int(fs * 1.55)
    card = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return card, "\n".join(lines)


def background(h, w, rng):
    base = np.array([(110, 115, 120), (150, 140, 125), (70, 75, 80), (175, 165, 150)])[rng.integers(0, 4)]
    bg = np.full((h, w, 3), base, np.uint8)
    noise = rng.normal(0, 18, (h // 8, w // 8, 1)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    fine = rng.normal(0, 10, (h, w, 1)).astype(np.float32)
    return np.clip(bg + noise + fine, 0, 255).astype(np.uint8)


def harsh_lighting(img, rng, card_mask):
    """Multiplicative sun gradient + hard shadow + colour casts + clipping."""
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    # 1) directional sun gradient
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = (np.cos(ang) * xx / w + np.sin(ang) * yy / h)
    g = (g - g.min()) / (g.max() - g.min() + 1e-6)
    light = 0.75 + rng.uniform(0.5, 0.9) * g
    # 2) hard shadow polygon (a person / tent / pole) with slightly soft edge
    shadow = np.zeros((h, w), np.float32)
    pts = np.array([[rng.integers(0, w), 0], [rng.integers(0, w), 0],
                    [rng.integers(0, w), h], [rng.integers(0, w), h]], np.int32)
    pts[:, 0].sort()
    pts = pts[[0, 1, 3, 2]]
    cv2.fillPoly(shadow, [pts], 1.0)
    shadow = cv2.GaussianBlur(shadow, (0, 0), rng.uniform(1.5, 5))
    depth = rng.uniform(0.28, 0.5)
    light = light * (1 - shadow * (1 - depth))
    f *= light[..., None]
    # 3) colour casts: warm sun, blue skylight inside the shadow
    warm = np.array([rng.uniform(0.75, 0.9), rng.uniform(0.92, 1.0), rng.uniform(1.08, 1.25)])  # BGR
    blue = np.array([1.2, 1.0, 0.82])
    cast = warm[None, None, :] * (1 - shadow[..., None]) + blue[None, None, :] * shadow[..., None]
    f *= cast
    # 4) sensor noise + overexposure clipping + JPEG
    f += rng.normal(0, 4, f.shape)
    out = np.clip(f, 0, 255).astype(np.uint8)
    q = int(rng.integers(60, 85))
    return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def make_sample(rng, kind=None, size=(1200, 1600)):
    kind = kind or str(rng.choice(["id", "tag"]))
    card, text = make_card(kind, rng)
    H, W = size
    ch, cw = card.shape[:2]
    # random perspective: place card at 45-70% of frame width, jitter corners
    s = rng.uniform(0.45, 0.7) * W / cw
    cx, cy = W / 2 + rng.uniform(-0.08, 0.08) * W, H / 2 + rng.uniform(-0.08, 0.08) * H
    rot = np.deg2rad(rng.uniform(-25, 25))
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    base = np.array([[-cw, -ch], [cw, -ch], [cw, ch], [-cw, ch]], np.float32) / 2 * s
    dst = (base @ R.T) + [cx, cy]
    dst += rng.uniform(-0.07, 0.07, (4, 2)) * cw * s  # perspective tilt
    src = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    bg = background(H, W, rng)
    warped = cv2.warpPerspective(card, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), M, (W, H))
    comp = np.where(mask[..., None] > 127, warped, bg)
    photo = harsh_lighting(comp, rng, mask)
    return photo, {"kind": kind, "text": text, "corners": dst.tolist(),
                   "clean_size": [cw, ch]}, card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)
    for i in range(a.n):
        photo, gt, clean = make_sample(rng)
        stem = f"syn_{i:03d}_{gt['kind']}"
        cv2.imwrite(os.path.join(a.out, stem + ".jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(a.out, stem + "_clean.png"), clean)
        with open(os.path.join(a.out, stem + ".json"), "w") as fh:
            json.dump(gt, fh, indent=2)
    print(f"wrote {a.n} samples to {a.out}")


if __name__ == "__main__":
    main()
