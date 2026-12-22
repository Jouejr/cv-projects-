# Evaluation results

> **Every number below was produced by running `evaluate.py` on the synthetic benchmark** (see [DATA.md](DATA.md)).
> **No real-photo results are included yet.** Collect real photos with caliper ground truth and run the same command to get them.
> The raw outputs (JSON, per-fruit CSVs, scatter plots) are in [`results_synthetic/`](../results_synthetic).

The benchmark has 20 photos per crop (79 tomatoes, 108 dates, 72 apples), with camera tilt 0–28° and height 330–520 mm. It uses the chessboard calibration estimated from 18 rendered views (RMS 0.023 px).

## Metrics

| Metric | Definition |
|---|---|
| MAE | mean of the absolute errors \|measured − true\| in mm |
| MAPE | mean of the absolute errors as a % of the true value |
| bias | mean signed error (positive = overestimate) |
| Size class | % of fruit placed in the same size class as its ground-truth size |
| IoU / Dice | per fruit, predicted mask vs ground-truth mask in the (undistorted) photo |
| BF1@1mm | boundary F1: share of boundary pixels within 1 mm of the other boundary |
| Recall | matched fruit ÷ ground-truth fruit (matching uses mask overlap) |

## Measurement and segmentation, full ablation (ArUco reference)

### tomato  (synthetic, 20 photos, chessboard-calibrated)

| Geometry | Segmentation | Height corr. | Recall | Length MAE mm (MAPE) | Width MAE mm (MAPE) | Size class | IoU | Dice | BF1@1mm |
|---|---|---|---|---|---|---|---|---|---|
| scale | grabcut | none | 100.0 % | 12.17 (18.4 %) | 11.35 (18.1 %) | 37 % | 0.990 | 0.995 | 1.000 |
| homography | otsu | none | 100.0 % | 8.99 (13.6 %) | 6.19 (9.8 %) | 57 % | 0.979 | 0.989 | 0.984 |
| homography | grabcut | none | 100.0 % | 8.60 (13.0 %) | 5.87 (9.3 %) | 62 % | 0.988 | 0.994 | 1.000 |
| homography | otsu | scale | 100.0 % | 3.69 (5.8 %) | 1.37 (2.3 %) | 89 % | 0.979 | 0.989 | 0.984 |
| homography | grabcut | scale | 100.0 % | 3.35 (5.2 %) | 1.12 (1.9 %) | 90 % | 0.988 | 0.994 | 1.000 |
| homography | otsu | spheroid | 100.0 % | 0.85 (1.4 %) | 0.85 (1.4 %) | 96 % | 0.979 | 0.989 | 0.984 |
| homography | grabcut | spheroid | 100.0 % | 0.60 (0.9 %) | 0.62 (1.0 %) | 97 % | 0.988 | 0.994 | 1.000 |

### date  (synthetic, 20 photos, chessboard-calibrated)

| Geometry | Segmentation | Height corr. | Recall | Length MAE mm (MAPE) | Width MAE mm (MAPE) | Size class | IoU | Dice | BF1@1mm |
|---|---|---|---|---|---|---|---|---|---|
| scale | grabcut | none | 100.0 % | 4.41 (11.6 %) | 2.98 (14.2 %) | 66 % | 0.980 | 0.990 | 1.000 |
| homography | otsu | none | 100.0 % | 2.38 (6.2 %) | 2.32 (11.1 %) | 81 % | 0.948 | 0.973 | 0.995 |
| homography | grabcut | none | 100.0 % | 2.09 (5.4 %) | 1.89 (8.9 %) | 81 % | 0.975 | 0.988 | 1.000 |
| homography | otsu | scale | 100.0 % | 1.29 (3.5 %) | 1.68 (8.2 %) | 91 % | 0.948 | 0.973 | 0.995 |
| homography | grabcut | scale | 100.0 % | 1.02 (2.7 %) | 1.27 (6.2 %) | 93 % | 0.976 | 0.988 | 1.000 |
| homography | otsu | spheroid | 100.0 % | 0.70 (1.9 %) | 0.78 (3.9 %) | 96 % | 0.948 | 0.973 | 0.995 |
| homography | grabcut | spheroid | 100.0 % | 0.41 (1.1 %) | 0.35 (1.7 %) | 97 % | 0.975 | 0.987 | 1.000 |

### apple  (synthetic, 20 photos, chessboard-calibrated)

| Geometry | Segmentation | Height corr. | Recall | Length MAE mm (MAPE) | Width MAE mm (MAPE) | Size class | IoU | Dice | BF1@1mm |
|---|---|---|---|---|---|---|---|---|---|
| scale | grabcut | none | 100.0 % | 21.09 (28.1 %) | 19.70 (27.0 %) | 29 % | 0.992 | 0.996 | 1.000 |
| homography | otsu | none | 100.0 % | 13.52 (18.0 %) | 8.21 (11.2 %) | 33 % | 0.983 | 0.991 | 0.983 |
| homography | grabcut | none | 100.0 % | 13.05 (17.4 %) | 7.94 (10.8 %) | 38 % | 0.990 | 0.995 | 1.000 |
| homography | otsu | scale | 100.0 % | 5.74 (7.8 %) | 1.10 (1.5 %) | 89 % | 0.983 | 0.991 | 0.983 |
| homography | grabcut | scale | 100.0 % | 5.34 (7.2 %) | 0.92 (1.3 %) | 90 % | 0.990 | 0.995 | 0.999 |
| homography | otsu | spheroid | 100.0 % | 0.95 (1.3 %) | 0.73 (1.0 %) | 92 % | 0.983 | 0.991 | 0.983 |
| homography | grabcut | spheroid | 100.0 % | 0.68 (0.9 %) | 0.60 (0.8 %) | 97 % | 0.990 | 0.995 | 1.000 |


### Error detail at the default settings (homography + GrabCut + spheroid)

| Produce | n | Bias L / W (mm) | RMSE L / W (mm) | Max L / W (mm) | Within 1 mm L / W |
|---|---|---|---|---|---|
| tomato | 79 | +0.47 / +0.28 | 0.73 / 0.78 | 1.77 / 2.77 | 84 % / 86 % |
| date | 108 | +0.40 / +0.35 | 0.47 / 0.38 | 1.12 / 0.81 | 96 % / 100 % |
| apple | 72 | +0.53 / +0.36 | 0.82 / 0.72 | 2.50 / 1.49 | 79 % / 81 % |

## Other reference objects (tomatoes, 10 photos each: 37 fruit with the card, 38 with the ruler)

### tomato  (synthetic, ID-1 card reference)

| Geometry | Segmentation | Height corr. | Recall | Length MAE mm (MAPE) | Width MAE mm (MAPE) | Size class | IoU | Dice | BF1@1mm |
|---|---|---|---|---|---|---|---|---|---|
| scale | grabcut | none | 100.0 % | 8.73 (13.7 %) | 8.18 (13.6 %) | 59 % | 0.990 | 0.995 | 0.999 |
| homography | otsu | none | 100.0 % | 8.44 (12.8 %) | 5.82 (9.3 %) | 51 % | 0.979 | 0.989 | 0.989 |
| homography | grabcut | none | 100.0 % | 8.25 (12.5 %) | 5.62 (9.0 %) | 54 % | 0.984 | 0.992 | 0.992 |
| homography | otsu | scale | 100.0 % | 3.20 (4.9 %) | 1.32 (2.2 %) | 81 % | 0.979 | 0.989 | 0.989 |
| homography | grabcut | scale | 100.0 % | 3.02 (4.7 %) | 1.15 (2.0 %) | 81 % | 0.985 | 0.992 | 0.992 |
| homography | otsu | spheroid | 100.0 % | 0.88 (1.4 %) | 1.02 (1.7 %) | 95 % | 0.979 | 0.989 | 0.989 |
| homography | grabcut | spheroid | 100.0 % | 0.69 (1.1 %) | 0.95 (1.6 %) | 95 % | 0.985 | 0.992 | 0.992 |

### tomato  (synthetic, ruler reference (scale only))

| Geometry | Segmentation | Height corr. | Recall | Length MAE mm (MAPE) | Width MAE mm (MAPE) | Size class | IoU | Dice | BF1@1mm |
|---|---|---|---|---|---|---|---|---|---|
| scale | otsu | none | 100.0 % | 10.14 (15.8 %) | 9.41 (15.6 %) | 50 % | 0.952 | 0.973 | 0.963 |
| scale | grabcut | none | 100.0 % | 9.76 (15.2 %) | 8.97 (14.9 %) | 53 % | 0.962 | 0.978 | 0.967 |


A ruler gives only a scale factor (no homography, no pose). It therefore cannot correct perspective or fruit height, which is why its error is about 15 %. See [MEASUREMENT_MODEL.md](MEASUREMENT_MODEL.md) §3.

## Otsu vs GrabCut

* GrabCut gives a higher per-fruit IoU in every set: tomato 0.988 vs 0.979, date 0.975 vs 0.948, apple 0.990 vs 0.983.
* GrabCut also gives 0.2–0.3 mm lower size MAE.
* Runtime for the whole pipeline per 1600×1200 photo on a 2-core cloud VM, averaged over 6 date photos: Otsu 0.38 s, GrabCut 0.52 s.
* Otsu is good enough for high-contrast produce on white paper.
* `measure.py --compare-seg` saves a side-by-side comparison for every photo (`*_seg_compare.jpg`).

## Stretch goal: colour-based ripeness (separate module, `--ripeness`)

| Produce | n | Accuracy | Confusions (true→predicted) |
|---|---|---|---|
| tomato | 79 | 93.7 % | Breaker→Breaker 13, Green 3; Green→Green 15; Light red→Light red 10; Pink→Pink 11; Red→Red 15; Turning→Breaker 2, Turning 10 |
| date | 108 | 98.1 % | Khalal→Khalal 30, Rutab 2; Kimri→Kimri 28; Rutab→Rutab 26; Tamr→Tamr 22 |
| apple | 72 | 100.0 % | Blushed→Blushed 15; Full red→Full red 15; Green→Green 17; Partial blush→Partial blush 25 |

All the errors fall between neighbouring stages, e.g. a Breaker tomato with less than 3 % of its visible surface coloured, read as Green. The staging thresholds are colour rules, and the synthetic colours were chosen by us. Real fruit needs a re-check, and possibly `train_color.py` (k-NN) on labelled real photos.
