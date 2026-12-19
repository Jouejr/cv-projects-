# Pilgrim ID & Luggage-Tag Rectifier

**CSE381 Computer Vision — Project 9 (Tier 2)**

Corrects phone photos of ID cards and luggage tags taken under harsh outdoor sun, hard shadows and perspective distortion (a Hajj/Umrah crowd-logistics scenario), and outputs clean, readable document images. OCR with Tesseract is an **optional** extension; the core project runs without it.

```
load + resize + denoise ─► corner detection ─► homography ─► white balance ─► shading correction
   (any format, EXIF)      (auto / manual       warpPerspective  (scene-level)    (per-channel light field)
                             fallback / CLI)
                                         ─► denoise ─► contrast stretch ─► CLAHE ─► [sharpen] ─► [OCR]
```

![pipeline stages](results/figures/stages_syn_002_id.jpg)

---

## Quick start

```bash
pip install -r requirements.txt
python demo.py                     # makes 6 harsh-light samples, processes them,
                                   # writes demo/output/report.html
python -m pytest                   # 19 tests, ~10 s
```

### Process your own photos
```bash
python main.py photo.jpg                                  # one image
python main.py data/raw/ --kind id                        # a whole folder
python main.py photo.jpg --manual always                  # click / confirm corners yourself
python main.py photo.jpg --corners 120,80,900,110,880,640,100,600   # headless manual corners
python main.py data/raw/ --clahe-clip 2.0 --clahe-tiles 4 --wb gray_world --sharpen
python main.py data/raw/ --ocr                            # optional, needs Tesseract
```

| Option | Default | Meaning |
|---|---|---|
| `--kind {auto,id,tag}` | auto | `id` forces the ISO/IEC 7810 ID-1 aspect ratio (85.6 × 54 mm) |
| `--manual {never,fallback,always}` | fallback | open the click-4-corners window only if detection fails, always, or never |
| `--corners x1,y1,…,x4,y4` | – | give corners directly (any order) |
| `--wb {shades_of_gray,gray_world,white_patch}` | shades_of_gray | white-balance algorithm |
| `--wb-scope {scene,card}` | scene | estimate the illuminant from the whole photo or from the card only |
| `--clahe-clip`, `--clahe-tiles` | 1.2, 8 | CLAHE clip limit and tile grid (tiles × tiles) |
| `--contrast {stretch,paper}` | stretch | percentile stretch, or paper-white normalisation |
| `--sharpen` | off | mild unsharp mask |
| `--no-wb --no-shading --no-denoise --no-clahe` | – | switch stages off for comparisons |
| `--max-side` | 2000 | downscale photos larger than this |
| `--out` | results/run | output folder |

**Outputs.** Each image gets `<out>/<name>/` containing `detected.jpg`, `rectified.jpg`, `enhanced.jpg` (main result), `binary.png`, every `stage_*.jpg`, `comparison.jpg` (original | rectified | enhanced) and `white_balance_compare.jpg` (before | after). `<out>/report.html` is the **visual processing report**: a batch summary table, then per image the stage gallery, the white-balance comparison and metrics for the original, rectified and enhanced images.

**Manual corner window:** left-click 4 corners in any order; **R** resets, **ENTER** accepts, **ESC** cancels. With `--manual always` the auto-detected corners are shown first, so ENTER just confirms them.

**OCR (optional):** `pip install pytesseract`, plus the Tesseract binary (Ubuntu: `sudo apt install tesseract-ocr`; Windows: the UB-Mannheim installer). Without them `--ocr` prints a warning and everything else still runs.

---

## Results

All numbers below were **measured** by `evaluate.py` on a held-out synthetic test set of 40 images (22 ID cards, 18 tags; seed 123). Detector and ISP settings were tuned only on a separate dev set (seed 7). Full output: [`results/eval_test/summary.md`](results/eval_test/summary.md), with per-image CSVs in the same folder. Real-photo results are **not** included yet; see *Evaluating real photos*.

**Ground truth.** Each synthetic card is rendered *from* its ground-truth text and corner positions, so that ground truth is exact by construction. For real photos, the corners and text are entered by hand with `tools/label_photo.py` and should be double-checked by a second person.

### 1. Corner detection
| | Result |
|---|---|
| Corners returned | 38 / 40 |
| Within 2 % of card diagonal | 35 / 40 |
| Corner error (detected images) | median 0.57 %, mean 0.85 % (8.9 px) |

The 2 failures are cream cards on pale ground with almost no border contrast. In normal use those trigger the manual-corner fallback.

### 2. Rectification quality
Reprojection error (the true corners mapped through the estimated homography, compared with the output rectangle's corners): **median 5.2 px, mean 7.9 px** on outputs about 760–856 px wide.

### 3–5. White balance, contrast and readability: per-stage ablation
Each row adds one stage to the previous one.

| Configuration | Light-field std ↓ | Local contrast ↑ | Text separability ↑ | SSIM vs clean ↑ | ΔE vs clean ↓ | OCR char. acc. ↑ |
|---|---|---|---|---|---|---|
| A. Raw photo (no rectification) | – | – | – | – | – | 3.0 % |
| B. Rectified | 61.8 | 0.119 | 16.8 | 0.763 | 30.2 | 65.9 % |
| C. + white balance | 59.5 | 0.120 | 16.9 | 0.763 | 29.4 | 65.3 % |
| D. + shading correction | 1.9 | 0.092 | 13.3 | 0.686 | 20.0 | 84.3 % |
| E. + denoise + stretch | 2.2 | 0.093 | 16.4 | **0.770** | 19.8 | 86.1 % |
| **F. + CLAHE (default)** | 5.0 | 0.100 | 14.5 | 0.761 | **19.6** | 86.6 % |
| G. + sharpening | 5.0 | 0.103 | 15.5 | 0.759 | 19.6 | **86.9 %** |

**What this shows:**
- **Rectification is the biggest single step:** OCR goes from 3 % on the raw photo to 66 %.
- **Shading correction is the key ISP stage:** lighting non-uniformity drops from 61.8 to 1.9, colour error (ΔE) from 30 to 20, and OCR rises to 84 %.
- **Denoise + stretch** recovers the SSIM and separability that shading correction costs, because dividing out dark shadow amplifies noise.
- **CLAHE and sharpening add little on top** (+0.5 and +0.3 OCR points), and CLAHE slightly lowers SSIM and separability. That is why the default clip is low (1.2) and sharpening is off by default.
- **The two local no-reference metrics do not rise above the rectified baseline.** Local contrast in the rectified image is inflated by the shadow boundary itself, and sunlit tiles were already readable. The gains show up in uniformity, colour accuracy and OCR.

### White balance: algorithm × where the illuminant is estimated (ΔE ↓)
| Method | card crop | whole scene |
|---|---|---|
| none | 30.2 | – |
| gray_world | 33.9 | **27.9** |
| white_patch | 31.2 | 30.2 |
| shades_of_gray | 33.7 | 29.4 |

Estimating the illuminant on the card crop makes colours **worse**: a yellow tag filling the frame breaks the grey-world assumption. Estimating it on the whole scene helps, which is why `--wb-scope scene` is the default. Most of the colour correction actually comes from per-channel shading correction (ΔE 29.4 → 20.0), because the cast varies in space: warm in direct sun, blue in shadow.

### 6. CLAHE parameter sweep
Measured after WB, shading, denoise and stretch. Each cell is local contrast / text separability / SSIM.

| clip \ tiles | 4×4 | 8×8 | 16×16 |
|---|---|---|---|
| 1.0 | 0.100 / 14.6 / 0.762 | 0.099 / 14.7 / 0.762 | 0.098 / 15.0 / 0.761 |
| 1.2 | 0.101 / 14.3 / 0.760 | 0.100 / 14.4 / 0.760 | 0.098 / 14.8 / 0.759 |
| 2.0 | 0.104 / 13.5 / 0.755 | 0.104 / 13.2 / 0.754 | 0.102 / 13.5 / 0.752 |
| 3.0 | 0.108 / 13.0 / 0.749 | 0.108 / 12.2 / 0.747 | 0.105 / 12.4 / 0.744 |
| 4.0 | 0.112 / 12.7 / 0.743 | 0.111 / 11.8 / 0.741 | 0.108 / 11.6 / 0.737 |

A higher clip raises local contrast but lowers separability and SSIM: CLAHE amplifies paper texture and noise along with the text. This is the "over-processing" the brief warns about, so a low clip is the right default.

---

## How it works

### 0. Acquisition and preprocessing — `rectifier/preprocess.py`
- Loads JPEG, PNG, BMP, TIFF, WebP and GIF through Pillow, applying the phone's EXIF rotation; falls back to OpenCV.
- Downscales photos whose longest side exceeds 2000 px.
- Light bilateral denoising before detection.

### 1. Corner detection — `rectifier/detect.py`
Outdoors, textured ground floods Canny with edges, and a hard shadow line is often as strong as the card border.
1. Median + bilateral filtering flattens ground texture but keeps sharp borders.
2. **Edges on log intensity.** Sun and shadow scale the image, so in the log domain a border is equally strong in sun and in shade. Canny thresholds come from the gradient distribution.
3. Probabilistic Hough segments are merged into infinite lines; every combination of two near-parallel line pairs becomes a candidate quad.
4. **Corner-termination score.** Each side scores *edge support along the side* minus *edge support beyond its corners*. A real border stops at the corner; a shadow line or a text baseline keeps going.
5. **Side expansion.** If a strong interior line (such as the bottom of a coloured header band) was picked, each side is pushed outward onto a fainter parallel line that also stops at the corners.
6. Sub-pixel corner refinement, then a contour-based fallback.
7. **Manual fallback** (`rectifier/manual.py`) by clicking, or via `--corners`.

### 2. Homography — `rectifier/geometry.py`
Corners are ordered (TL, TR, BR, BL), passed to `cv2.getPerspectiveTransform`, then warped with `cv2.warpPerspective` using cubic interpolation. ID cards are forced to the ID-1 aspect ratio; tags use the aspect measured from their edges.

### 3–5. ISP correction — `rectifier/isp.py`
| Stage | Method | Why |
|---|---|---|
| White balance | Shades-of-grey, Minkowski p = 6 (also grey-world and white-patch), illuminant estimated from the whole photo | Removes the global sun colour cast |
| Shading correction | Each channel ÷ its own light field (large **median** filter), rescaled to that field's upper level | Removes the shadow step **and** the blue skylight tint inside it. A median keeps the shadow boundary sharp; a Gaussian would smear it into halos |
| Denoise | Non-local means | Brightening dark shadow regions amplified sensor noise |
| Contrast stretch | 1st–99th percentile of L* | Uses the full range after flattening |
| CLAHE | Adjustable clip and tile grid, on L* | Local contrast in previously shadowed and bright regions |
| Sharpening (optional) | Unsharp mask, amount 0.3 | Off by default; adds little and risks halos around text |

Contrast stages work on CIELAB L* so colours stay stable.

### Evaluation — `rectifier/metrics.py`, `evaluate.py`
- **Reference-based:** corner error; homography reprojection error; SSIM against the clean card (on luminance-normalised grey, so it measures structure); CIELAB ΔE against the clean card.
- **No-reference (usable on any photo):** light-field std, local RMS contrast, per-tile text separability (an Otsu Fisher ratio), Laplacian variance.
- **Optional OCR:** Tesseract `--psm 6`, scored as character accuracy = 1 − (Levenshtein distance ÷ ground-truth length) after upper-casing and normalising whitespace.

---

## Reproducing the results
```bash
python tools/make_synthetic.py --n 40 --seed 7   --out data/synthetic/dev
python tools/make_synthetic.py --n 40 --seed 123 --out data/synthetic/test
python evaluate.py --data data/synthetic/test --out results/eval_test           # ~4 min with OCR
python evaluate.py --data data/synthetic/test --out results/eval_test --no-ocr  # core metrics only
python tools/make_figures.py data/synthetic/test/syn_002_id.jpg
```
The generator renders **fictional** cards and tags (random names and numbers), then applies a random perspective, a directional sun gradient, a hard shadow polygon, a warm/blue colour cast, sensor noise and JPEG compression. It saves the true corners, the true text and the clean card for each sample.

### Evaluating real photos
```bash
python tools/label_photo.py data/raw/IMG_0012.jpg --kind tag   # click 4 corners, type the text
python evaluate.py --data data/raw --out results/eval_real
```
Real photos have no `_clean.png`, so SSIM and ΔE are skipped automatically. Corner error, reprojection error, the no-reference metrics and optional OCR still run.

### Capture protocol for the self-captured set
- **Objects:** printed **fictional** cards and tags (the generator's `_clean.png` files print well). Do not photograph real IDs.
- **Lighting:** direct midday sun; card half in hard shadow (a hand, a pole, a person); open shade; backlit.
- **Angle:** 0°, ~20° and ~40° tilt, plus in-plane rotation.
- **Background:** asphalt, light tiles or marble, fabric, a dark surface.
- Aim for about 30 photos per team member.

---

## Limitations
- **Low-contrast borders** (cream card on pale stone) can defeat auto-detection; use `--manual`.
- **Large uniform dark regions** such as a coloured header band are partly treated as "illumination", so light text on them can wash out. Body text is unaffected.
- A thin residual line can remain exactly on a very sharp shadow boundary (visible in the stage figure).
- Colour is improved but not exact (ΔE about 20 against the clean card): the card's true colour is unknown to the algorithm.
- All results so far are on synthetic data.

## Repository structure
```
rectifier/
  preprocess.py   loading (any format, EXIF), resizing, denoising
  detect.py       shadow-aware automatic corner detection
  manual.py       manual corner selection (click window / CLI string)
  geometry.py     corner ordering, homography, warpPerspective
  isp.py          white balance, shading correction, denoise, stretch, CLAHE, sharpen, binarize
  pipeline.py     end-to-end process()
  metrics.py      evaluation metrics (no OCR needed)
  report.py       per-image outputs + HTML processing report
  ocr.py          OPTIONAL Tesseract wrapper + character accuracy
tools/
  make_synthetic.py   synthetic harsh-light dataset with ground truth
  label_photo.py      label real photos (corners + text)
  make_figures.py     stage-by-stage figure for the report
tests/            pytest suite (geometry, ISP, pipeline, CLI, OCR-free operation)
main.py           CLI (single image or folder)
demo.py           self-contained working demo
evaluate.py       benchmark, ablation, WB comparison, CLAHE sweep
results/          eval summary + CSVs, figures
data/raw/         put self-captured photos here
```

## Suggested split (2 people)
- **Person A:** preprocessing, detection, manual fallback, homography, capture protocol, detection and rectification metrics.
- **Person B:** ISP stages, CLAHE/WB studies, report generator, optional OCR, ablation write-up.
