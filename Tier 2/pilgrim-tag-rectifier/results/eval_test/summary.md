# Evaluation summary

Data: `data/synthetic/test` - 40 images (22 ID cards, 18 tags). OCR: Tesseract 5.3.4.

## 1. Corner detection

- Detector returned corners: **38/40**
- Within 2 % of the card diagonal: **35/40**
- Corner error: median **0.57 %**, mean 0.85 % (8.9 px) over detected images

## 2. Rectification quality

- Reprojection error of true corners: median **5.24 px**, mean 7.88 px (output width matched to reference)

## 3-5. Per-stage ablation (mean over detected images)

Each row adds one stage. Arrows show the better direction.

| Config | Light std ↓ | Local contrast ↑ | Text separability ↑ | SSIM vs clean ↑ | ΔE vs clean ↓ | OCR char. acc. ↑ |
|---|---|---|---|---|---|---|
| A_raw_photo | - | - | - | - | - | 3.0% |
| B_rectified | 61.8 | 0.119 | 16.8 | 0.763 | 30.2 | 65.9% |
| C_+wb | 59.5 | 0.120 | 16.9 | 0.763 | 29.4 | 65.3% |
| D_+shading | 1.9 | 0.092 | 13.3 | 0.686 | 20.0 | 84.3% |
| E_+denoise+stretch | 2.2 | 0.093 | 16.4 | 0.770 | 19.8 | 86.1% |
| F_full(+CLAHE) | 5.0 | 0.100 | 14.5 | 0.761 | 19.6 | 86.6% |
| G_full+sharpen | 5.0 | 0.103 | 15.5 | 0.759 | 19.6 | 86.9% |

OCR by card type:

| Config | ID cards | Tags |
|---|---|---|
| A_raw_photo | 5.4% | 0.0% |
| B_rectified | 61.0% | 71.9% |
| C_+wb | 60.8% | 70.8% |
| D_+shading | 79.8% | 89.9% |
| E_+denoise+stretch | 83.1% | 89.8% |
| F_full(+CLAHE) | 84.1% | 89.8% |
| G_full+sharpen | 84.6% | 89.9% |

## White balance: algorithm × scope (ΔE to clean card ↓)

| Method | card crop | whole scene |
|---|---|---|
| none | 30.2 | - |
| gray_world | 33.9 | 27.9 |
| white_patch | 31.2 | 30.2 |
| shades_of_gray | 33.7 | 29.4 |

## 6. CLAHE parameter sweep (after WB + shading + denoise + stretch)

| clip \ tiles | 4×4 | 8×8 | 16×16 |
|---|---|---|---|
| 1.0 | LC 0.100 / sep 14.6 / SSIM 0.762 | LC 0.099 / sep 14.7 / SSIM 0.762 | LC 0.098 / sep 15.0 / SSIM 0.761 |
| 1.2 | LC 0.101 / sep 14.3 / SSIM 0.760 | LC 0.100 / sep 14.4 / SSIM 0.760 | LC 0.098 / sep 14.8 / SSIM 0.759 |
| 2.0 | LC 0.104 / sep 13.5 / SSIM 0.755 | LC 0.104 / sep 13.2 / SSIM 0.754 | LC 0.102 / sep 13.5 / SSIM 0.752 |
| 3.0 | LC 0.108 / sep 13.0 / SSIM 0.749 | LC 0.108 / sep 12.2 / SSIM 0.747 | LC 0.105 / sep 12.4 / SSIM 0.744 |
| 4.0 | LC 0.112 / sep 12.7 / SSIM 0.743 | LC 0.111 / sep 11.8 / SSIM 0.741 | LC 0.108 / sep 11.6 / SSIM 0.737 |

LC = local contrast, sep = text separability.
