# Capstone Proposal: Ring-Road Lane & Vehicle-Edge Detector

**Course:** CSE381 / CSE5635 Computer Vision · **Catalog brief #2 (Tier 1)** · **Team:** Youssef (solo)

## 1. Problem
We want a lane-marking detector for Cairo Ring-Road-style dashcam footage that is fully classical and explainable. Every decision is a threshold or a geometric rule that can be printed and checked, so a regulator could audit it line by line. That is not possible with a black-box CNN.

## 2. Pipeline
1. Grayscale + Gaussian blur (with CLAHE, and a white/yellow HLS mask for yellow paint on concrete)
2. Canny edges, thresholds set from the median of the road area
3. Trapezoidal ROI mask
4. HoughLinesP
5. Slope-based left/right separation, then a weighted line fit per side (x = a·y + b)
6. Temporal smoothing across frames: moving average, jump gate, short memory
7. Stretch: lane-departure warning from the distance to the lane centre, in metres

## 3. Data
- Public: 3 Udacity highway clips (MIT), including a hard "challenge" clip with concrete, shadows and a car hood.
- Synthetic: our own generator renders day / shadow / night clips with exact ground truth.
- Own footage: phone-on-dashboard clips of the Ring Road, day and night.

## 4. Difficulty
Tier 1. The brief suggests 2 people for ~4 weeks; I am doing it solo, so the scope stays the same but the work is front-loaded:
- **Done already:** single-frame pipeline, temporal smoothing, synthetic ground-truth generator, departure warning, evaluation on 3 public clips.
- **Week 1:** record Ring Road footage (day and night, phone on the dashboard) and run the full evaluation on it.
- **Week 2:** hand-label ~50 frames for pixel error; tune the ROI and thresholds for Cairo roads (faded paint, missing lines).
- **Week 3:** report and demo video.

## 5. Best as
Both: course project and capstone.

## 6. Stretch goal
A lane-departure warning (distance from the lane centre), and robustness reported across day and night clips. Both already work on synthetic data. Real night footage is the remaining step.

## Evaluation
- Synthetic: detection rate, line position error (px), offset error (m), warning accuracy.
- Real: detection rate, and frame-to-frame jitter with and without smoothing.
- Own footage: the same metrics on ~50 hand-labelled frames.
