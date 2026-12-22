# Photogrammetric Fruit & Produce Sizer

**CSE381 Computer Vision, Project 8.** Measures the real-world size of fruit and vegetables (tomatoes, dates, apples and similar produce) in **mm or cm** from **one calibrated photo**. The photo must include a reference object of known size: an ArUco marker, an ID card, any rectangle, or a ruler.

It is built as an agricultural quality-grading tool. As a separate stretch goal it also grades ripeness by colour.

![pipeline panel](docs/panel_tomato.jpg)

```bash
pip install -r requirements.txt
python demo.py            # calibrate → measure (batch) → compare Otsu/GrabCut → evaluate, on bundled samples
```

## Pipeline

```
           checkerboard photos ──► calibrate.py ──► K, distortion (.npz, reused)
                                                         │
 photo ──► undistort ──► reference object ──────────────┤
                         ArUco / ID card / clicked       ├─► homography H: image → table plane (mm)
                         rectangle / ruler (scale only)  └─► camera pose (solvePnP) → height, nadir
                                   │
                metric top-down image (warpPerspective)
                                   │
   SEGMENTATION   Otsu on Lab colour distance from the sheet ─┬─► GrabCut refinement (default)
                  morphology: open → close → fill holes      │   (compare: --compare-seg)
                                   │
   MEASUREMENT    contours → back-projection to mm → height (parallax) correction
                  → length/width (Feret), min-area & axis-aligned bounding box,
                    area, equivalent diameter, ellipse, volume, est. mass, size class
                                   │
   OUTPUT         panel (original | mask | contours | measurements), top-down view,
                  mask PNG, JSON, measurements.csv (batch)
 ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
   STRETCH GOAL   fruitsizer/quality: colour ripeness (only with --ripeness)
```

**How pixels become millimetres, and every assumption this needs, is in [docs/MEASUREMENT_MODEL.md](docs/MEASUREMENT_MODEL.md). Read that first.** In short:

1. Lens distortion is removed with the checkerboard calibration.
2. Four reference points give a **homography** from the image to the table plane. This is exact for points *on* the plane, at any camera tilt. A ruler gives only a single px/mm factor, which is valid only for a straight-down shot.
3. The fruit is *not* on the plane: its outline is traced at its widest part, well above the table, so it looks too big. The default correction fits a 3-D **resting spheroid** whose silhouette, seen from the camera position recovered by `solvePnP`, matches the observed outline.

## Results (synthetic benchmark only, not real photos)

All numbers are produced by `evaluate.py`; nothing is estimated by hand. The full tables are in [docs/EVALUATION.md](docs/EVALUATION.md) and the raw files in `results_synthetic/`.

The benchmark is ray-traced 3-D fruit with lens distortion, camera tilt 0–28°, 20 photos per crop, and exact ground-truth sizes and masks. **No evaluation on real photos has been done yet.** The protocol for doing it is in [docs/DATA.md](docs/DATA.md).

| Produce (n) | Method | Length MAE | Width MAE | Seg. IoU |
|---|---|---|---|---|
| Tomato (79) | scale-only (ruler model) | 12.17 mm (18.4 %) | 11.35 mm (18.1 %) | 0.990 |
| | homography, no height corr. | 8.60 mm (13.0 %) | 5.87 mm (9.3 %) | 0.988 |
| | **homography + spheroid (default)** | **0.60 mm (0.9 %)** | **0.62 mm (1.0 %)** | 0.988 |
| Date (108) | homography + spheroid, Otsu | 0.70 mm (1.9 %) | 0.78 mm (3.9 %) | 0.948 |
| | **homography + spheroid, GrabCut** | **0.41 mm (1.1 %)** | **0.35 mm (1.7 %)** | 0.975 |
| Apple (72) | **homography + spheroid** | **0.68 mm (0.9 %)** | **0.60 mm (0.8 %)** | 0.990 |
| Tomato, ID-card reference (37) | homography + spheroid | 0.69 mm (1.1 %) | 0.95 mm (1.6 %) | 0.985 |
| Tomato, ruler reference (38) | scale only (all a ruler allows) | 9.76 mm (15.2 %) | 8.97 mm (14.9 %) | 0.962 |

Ripeness (stretch goal, rule-based): tomato 93.7 %, date 98.1 %, apple 100 % on the synthetic colours. All errors fall between neighbouring stages.

| Before / after height correction | Error vs camera tilt |
|---|---|
| ![](docs/scatter_tomato_none.png) ![](docs/scatter_tomato_spheroid.png) | ![](docs/error_vs_tilt_apple.png) |

## Usage

### 1. Print the targets and calibrate once

```bash
python make_targets.py --out targets/          # ArUco marker (50 mm) + 100 mm check bar + chessboard, A4 PDF
python calibrate.py calib_photos/ --cols 9 --rows 6 --square-mm 25 --out calib/phone.npz
```

Print at **100 %** and check the printout with a ruler. Pass the real sizes with `--marker-mm` and `--square-mm`.

### 2. Measure: one image or a whole folder (batch)

```bash
python measure.py IMG_0101.jpg --calib calib/phone.npz --produce tomato
python measure.py photos/      --calib calib/phone.npz --produce date --units cm --out results/
```

| Reference object | Options |
|---|---|
| ArUco marker (auto) | `--marker-mm 50` (the measured black-square side) |
| ID-1 bank/student card (auto) | `--reference card` |
| Card of another size (auto) | `--reference card --ref-size 100 70` |
| Any rectangle, corners clicked | `--pick rect --ref-size 210 297` (A4), or `--ref-corners x1 y1 … x4 y4` |
| Ruler, two marks clicked | `--pick ruler --ruler-mm 150`, or `--ruler-points x1 y1 x2 y2 --ruler-mm 150` |

| Other options | |
|---|---|
| `--produce tomato\|date\|apple\|generic` | fruit type: size classes, `height_ratio`, density (`config/produce.json`; add your own) |
| `--method otsu\|grabcut`, `--compare-seg` | segmentation method / side-by-side comparison |
| `--geometry homography\|scale` | full plane model vs naive single scale factor |
| `--correction spheroid\|scale\|none` | fruit-height handling |
| `--split-touching` | watershed split of touching fruit |
| `--units mm\|cm` | units for the CSV and the annotations |
| `--ripeness`, `--color-model` | **stretch goal**: colour grading |

**Outputs per photo:**

* `*_panel.jpg`: original | segmentation mask | contours | measurements (before and after);
* `*_annotated.jpg`;
* `*_topdown.jpg`: the metric top-down view with a 10 mm grid, bounding boxes and the corrected footprint;
* `*_mask.png`;
* `*_seg_compare.jpg` (with `--compare-seg`);
* `*_result.json`.

**For the batch:** `measurements.csv`, with one row per fruit giving length, width, both bounding boxes, ellipse axes, area, equivalent diameter, perimeter, volume, estimated mass, size class and the method used.

### 3. Evaluate against ground truth

```bash
python evaluate.py my_photos/ --produce date --calib calib/phone.npz --ablation --data-note "real, 24 photos"
```

Ground truth is `gt.csv`: caliper length and width per fruit, plus optional `*_mask.png` files for segmentation IoU, Dice and boundary F1. The command reports MAE, bias, RMSE, MAPE, max error, the share of fruit within 1 and 2 mm, size-class accuracy and recall. See [docs/DATA.md](docs/DATA.md).

### 4. Reproduce the synthetic benchmark

```bash
python make_synthetic.py --out synthetic --scenes 20 --seed 381
python calibrate.py synthetic/calib --out calib/synthetic_estimated.npz
python evaluate.py synthetic/tomato --produce tomato --calib calib/synthetic_estimated.npz --ablation --out eval
python evaluate.py synthetic/tomato_ruler --produce tomato --calib calib/synthetic_estimated.npz --ablation --out eval/ruler
pytest -q                                   # 15 tests: units + end-to-end on freshly rendered scenes
```

## Repository layout

```
fruitsizer/                 core library
  calibration.py            checkerboard calibration, save/load, undistortion
  reference.py              ArUco / card (metric aspect test) / rectangle / ruler; homography; solvePnP
  segmentation.py           Lab background model, Otsu, morphology, surface-holes, GrabCut, watershed
  measure.py                Feret, bounding boxes, area, eq. diameter, ellipse, resting-spheroid fit
  pipeline.py               measure_image(): the end-to-end core pipeline
  config.py                 produce types + size classes (config/produce.json)
  viz.py                    panels, top-down view, Otsu/GrabCut comparison
  synth.py                  ray-traced synthetic scenes with exact ground truth
  quality/ripeness.py       STRETCH GOAL: colour features, ripeness stagers, k-NN (not imported by the core)
measure.py  calibrate.py  evaluate.py  make_targets.py  make_synthetic.py  train_color.py  demo.py
samples/                    small bundled dataset (+ gt.csv, masks, ruler points, calibration views)
results_synthetic/          raw evaluation outputs behind docs/EVALUATION.md
docs/                       MEASUREMENT_MODEL.md · DATA.md · EVALUATION.md · figures · print_targets_A4.pdf
tests/                      pytest suite
```

## Limitations

* Planar-support assumption: the fruit and the reference must lie on the same flat surface.
* The fruit's vertical size comes from `height_ratio` in the config; it is not measured. Very irregular shapes (pepper, banana) are summarised by a best-fit spheroid.
* Segmentation assumes a plain background that contrasts with the produce. Pale produce on white paper needs a darker sheet.
* A ruler reference cannot correct tilt or fruit height (≈15 % error on the benchmark). Prefer the marker or a card.
* **All results are synthetic so far.** Real-photo accuracy must be measured with the protocol in `docs/DATA.md` before any claim is made about it.
