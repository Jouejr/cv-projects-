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
