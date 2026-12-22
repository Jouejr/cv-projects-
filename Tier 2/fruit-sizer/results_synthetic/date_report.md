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
