# Capstone Proposal: Photogrammetric Fruit & Produce Sizer

**Course:** CSE381 / CSE5635 Computer Vision · **Catalog brief #8 (Tier 2)** · **Student:** Youssef

## 1. Problem
Fruit is graded by size, and measuring each piece with calipers is slow. I want to measure tomatoes, dates and apples in millimetres from one photo, using an object of known size in the picture.

## 2. Pipeline
1. Calibrate the camera once with a checkerboard, and remove lens distortion
2. Find the reference object: an ArUco marker, an ID card, a rectangle or a ruler
3. Homography from the photo to the table, in millimetres
4. Separate the fruit from the background with Otsu, then refine with GrabCut
5. Correct for the fruit's height: its widest part is above the table, so it looks too big
6. Report length, width, area, estimated volume and size class

## 3. Data
- **Synthetic:** ray-traced fruit with lens distortion and camera tilt of 0–28°, 20 photos per crop, with exact sizes and masks.
- **My own photos:** real fruit on a plain sheet with a printed marker, with caliper measurements as the ground truth. The steps are in [DATA.md](DATA.md).

## 4. Difficulty
Tier 2.
- **Done already:** the full pipeline, calibration, the synthetic benchmark with an ablation, and 15 tests.
- **Next:** take the real photos, measure the fruit with calipers and run the same evaluation.
- **Last:** report and live demo.

## 5. Best as
Both a course project and a portfolio piece. It turns camera geometry into a real measurement.

## 6. Stretch goal
Ripeness from colour. **Done on synthetic data:** 93.7 % for tomatoes, 98.1 % for dates and 100 % for apples. The synthetic colours were chosen by me, so real fruit needs its own check.

## Evaluation
- Mean error of length and width in mm, and as a percentage.
- Share of fruit put in the right size class.
- Mask quality (IoU, Dice).
- Ablation: one scale factor or homography, Otsu or GrabCut, with and without the height correction.
