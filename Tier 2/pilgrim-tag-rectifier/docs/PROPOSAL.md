# Capstone Proposal: Pilgrim ID & Luggage-Tag Rectifier

**Course:** CSE381 / CSE5635 Computer Vision · **Catalog brief #9 (Tier 2)** · **Student:** Youssef

## 1. Problem
Staff at Hajj and Umrah sites photograph ID cards and luggage tags outdoors, by hand, in strong sun. The photos come out tilted, half in shadow and tinted, so the text is hard to read. I want to turn such a photo into a flat, evenly lit image that a person or an OCR program can read.

## 2. Pipeline
1. Load the photo, fix its rotation, resize it and remove light noise
2. Find the four corners: Canny edges on log intensity, Hough lines, then a score that checks each side stops at its corners. If this fails, the user clicks the corners
3. Homography and `warpPerspective`, with the ID-1 card shape (85.6 × 54 mm) for ID cards
4. White balance, with the light's colour estimated from the whole photo
5. Shading correction: divide each colour channel by its own light field, which removes the shadow
6. Denoise, contrast stretch and CLAHE
7. Optional: OCR with Tesseract

## 3. Data
- **Synthetic:** fictional cards and tags with random perspective, sun, hard shadow, colour cast and noise (`tools/make_synthetic.py`). The true corners and text are known. Tuning uses one set (seed 7) and testing uses another (seed 123).
- **My own photos:** about 30 photos of printed fictional cards, in direct sun, half shadow and open shade, at 0°, 20° and 40° tilt, on different grounds. No real IDs are photographed.

## 4. Difficulty
Tier 2.
- **Done already:** the full pipeline, the manual fallback, the HTML report, the synthetic test set, the evaluation with an ablation, and 19 tests.
- **Next:** take and label the real photos with `tools/label_photo.py`, run the same evaluation on them, and fix what they show, starting with cards that are close in colour to the ground.
- **Last:** report and live demo.

## 5. Best as
Both a course project and a portfolio piece. It joins two parts of the course, geometry and image correction, in one practical use.

## 6. Stretch goal
OCR on the corrected image. **Done on synthetic data:** character accuracy rises from 3.0 % on the raw photo to 65.9 % after flattening and 86.6 % after the full pipeline.

## Evaluation
- Corner error as a share of the card's diagonal, and reprojection error in pixels.
- Evenness of the light, local contrast and text separability.
- SSIM and colour error (ΔE) against the clean card, on synthetic images.
- OCR character accuracy.
- Ablation: one stage added at a time, plus a comparison of white-balance methods and CLAHE settings.
