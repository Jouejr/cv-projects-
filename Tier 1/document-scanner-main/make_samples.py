"""Generate synthetic test photos with KNOWN corners (ground truth).

A flat 'page' with text is pasted onto a textured table through a known
homography, then lighting effects from Lecture 6 are added: a colour cast
(warm bulb), a shadow gradient and sensor noise. Because we know where the
corners really are, we can measure the detector's error in pixels.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def make_page(w=840, h=1188, rng=None):
    rng = rng or np.random.default_rng(0)
    page = np.full((h, w, 3), 245, np.uint8)
    cv2.putText(page, "CSE381 - Computer Vision", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    y = 200
    while y < h - 80:
        n = rng.integers(4, 9)
        x = 60
        for _ in range(n):
            word_w = int(rng.integers(40, 110))
            if x + word_w > w - 60:
                break
            cv2.rectangle(page, (x, y), (x + word_w, y + 14), (40, 40, 40), -1)
            x += word_w + 18
        y += 38
    cv2.rectangle(page, (60, h - 300), (w - 60, h - 160), (180, 60, 40), 3)
    return page


def make_photo(seed=0, size=(1600, 1200), cast=(0.75, 0.95, 1.25), shadow=True,
               noise=6.0, occlude=False):
    """Return (photo BGR, true corners TL,TR,BR,BL)."""
    rng = np.random.default_rng(seed)
    W, H = size
    # Table: dark wood-like texture
    base = rng.normal(90, 12, (H // 8, W // 8, 3)).astype(np.float32)
    table = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
    table[..., 2] += 25
    table = np.clip(table, 0, 255).astype(np.uint8)

    page = make_page(rng=rng)
    ph, pw = page.shape[:2]
    cx, cy = W / 2 + rng.uniform(-80, 80), H / 2 + rng.uniform(-60, 60)
    hw, hh = rng.uniform(330, 380), rng.uniform(430, 500)
    jitter = lambda: rng.uniform(-60, 60, 2)
    dst = np.array([[cx - hw, cy - hh] + jitter(), [cx + hw, cy - hh] + jitter(),
                    [cx + hw * 1.05, cy + hh] + jitter(), [cx - hw * 1.05, cy + hh] + jitter()],
                   np.float32)
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, Hm, (W, H))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), Hm, (W, H))
    photo = np.where(mask[..., None] > 127, warped, table).astype(np.float32)

    # Light: colour cast (illuminant x reflectance) and a soft shadow ramp
    photo *= np.array(cast, np.float32)
    if shadow:
        ramp = np.linspace(1.0, 0.55, W, dtype=np.float32)[None, :, None]
        photo *= ramp
    if occlude:  # a 'thumb' over one corner
        x, y = dst[3].astype(int)
        cv2.ellipse(photo, (x + 10, y + 20), (70, 110), 30, 0, 360, (90, 120, 170), -1)
    photo += rng.normal(0, noise, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8), dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--outdir", default="samples")
    ap.add_argument("-n", type=int, default=6)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(exist_ok=True)
    truth = {}
    for i in range(args.n):
        img, corners = make_photo(seed=i, occlude=(i % 3 == 2))
        name = f"synthetic_{i:02d}.jpg"
        cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        truth[name] = corners.tolist()
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    print(f"Wrote {args.n} images + ground_truth.json to {out}/")


if __name__ == "__main__":
    main()
