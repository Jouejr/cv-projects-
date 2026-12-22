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
