# Capstone Proposal: Automatic Document & ID Scanner

**Student:** Youssef · **Course:** CSE381 / CSE5635 Computer Vision · **Catalog brief #1 (Tier 1)**

## 1. Problem
I want to turn a phone photo of a page or an ID card, taken at an angle, into a flat and readable scan. Students digitize notes this way every day, and the department could reuse the tool to digitize Arabic textbook material. A page is a flat surface, so the tilted photo and the flat scan are related by exactly one homography.

## 2. Pipeline (course tools, in order)
1. Grayscale, morphological closing to erase the text, Gaussian blur 5×5 (L2–L3)
2. Canny edges, with thresholds set from the median and T_high ≈ 2×T_low (L4)
3. Largest convex 4-sided contour gives the rough corners. If that fails, Hough-line intersections are used instead (L4)
4. Each side is refined with a RANSAC line fit, and the sides are intersected to give the corners (L6)
5. Homography from the 4 correspondences, using my own DLT (L6), then `warpPerspective`
6. White balance in linear light, shadow removal by dividing by the paper estimate, adaptive threshold (L6)
7. Batch the scans into a searchable PDF (Tesseract OCR, English + Arabic)

## 3. Data
I will capture 30–50 photos myself, of A4 pages, notebook pages and ID cards. They will cover dark and light desks, daylight, warm and fluorescent light, angles from 0° to 50°, and a few with a finger over a corner. I will label the ground-truth corners by clicking (`scan.py --manual`). There is also a synthetic set with exact corners (`make_samples.py`) for unit tests.

## 4. Difficulty
Tier 1, solo, about 3 weeks.
- **Week 1:** corner detection with contours and Hough, plus the DLT homography and warp.
- **Week 2:** the enhancement stage and the RANSAC refinement, then capturing and labelling the real photos.
- **Week 3:** evaluation, the Gradio demo, the PDF/OCR export and the README.

## 5. Best as
A quick capstone, or bonus work.

## 6. Stretch goal
Automatic corners with no clicks (Hough fallback and RANSAC refinement), and batch processing of a folder into a searchable PDF. Both already work. A further goal is to detect a curled page and warn the user, since one homography cannot flatten it.

## Evaluation
- Detection rate: the share of images whose mean corner error is ≤ 10 px.
- Mean corner error in pixels.
- OCR character accuracy on 5 pages, comparing the raw photo with the scan.
