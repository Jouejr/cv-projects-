# Ring-Road Lane & Departure Detector

A **classical, explainable** lane-marking detector for dashcam video. It finds the left and right lane lines, smooths them over time, measures how far the car is from the lane centre in metres, and flags a **lane departure**. Every step is a plain image operation that can be checked line by line (a regulator could audit it), unlike a black-box CNN.

Built for Cairo Ring-Road-style driving. It works on any forward dashcam clip.

![demo](docs/demo.webp)
*Left: a real highway clip with a pale concrete bridge, shadows and a car hood (Udacity `challenge.mp4`). Right: a synthetic night clip, where the car has drifted 1 m right and the warning fires.*

## Key results

| Test | Detected | Accuracy |
|------|----------|----------|
| Synthetic clips with ground truth: day, tree shadows, night (750 frames) | **100 %** of frames | lane-centre offset error **3–4 cm**; departure warning right in **96–97 %** of frames |
| Real dashcam clips (3 clips, 1,153 frames) | **100 %** of frames | smoothing cuts frame-to-frame jitter **2–3×** (challenge clip: 19.9 → 5.8 px) |

Full tables and what each number means: [`docs/results.md`](docs/results.md).

## Run it

```bash
pip install -r requirements.txt
python run.py drive.mp4 --roi-bottom 0.90       # -> output/drive_lanes.mp4 + per-frame CSV
python run.py frame.jpg --debug                 # 4-panel view: edges / ROI / Hough / result
python make_clips.py && python evaluate.py      # synthetic clips with ground truth -> metrics
python -m pytest -q                             # 15 tests
```

`--roi-bottom` moves the bottom of the search area up so the car's hood is ignored. Other options: `--roi-top`, `--no-smooth`, `--gray-only`.

To test on the real clips used above:
```bash
git clone --depth 1 https://github.com/udacity/CarND-LaneLines-P1
python evaluate.py --real CarND-LaneLines-P1/test_videos/solidWhiteRight.mp4 \
    CarND-LaneLines-P1/test_videos/solidYellowLeft.mp4 CarND-LaneLines-P1/test_videos/challenge.mp4:0.90
```

## Pipeline

| # | Stage | Technique | Why |
|---|-------|-----------|-----|
| 1 | Grayscale + contrast | Gray → CLAHE; white/yellow paint lifted with an HLS colour mask | Yellow lines on pale concrete have almost no gray contrast; CLAHE helps at night and in shadow |
| 2 | Blur | Gaussian 5×5 | Derivatives amplify noise, so smooth first |
| 3 | Edges | Canny, thresholds from the ROI median (T_high ≈ 2.5 × T_low) | Adapts to day and night brightness automatically |
| 4 | ROI | Trapezoid mask from the bottom of the frame to just below the horizon | Lanes can only be on the road ahead; this removes sky, trees and cars |
| 5 | Segments | Probabilistic Hough (`HoughLinesP`), max gap scaled to frame width | Joins the gaps of dashed markings |
| 6 | Left/right split | Slope sign and side of the image; \|slope\| between 0.45 and 4 | Flat edges (shadows, cracks, car bottoms) are dropped |
| 7 | Fit | Length-weighted least squares of **x = a·y + b**, one outlier-rejection pass | Lanes are near-vertical in the image, where y = m·x + c is unstable |
| 8 | Sanity check | The two lines must not cross inside the lane area | Rejects impossible frames |
| 9 | Temporal smoothing | Moving average (weight 0.4) per side, jump gate of 60 px, 0.5 s memory when a side is lost | Removes flicker from dash gaps and shadows without lagging |
| 10 | Departure | Lane centre vs image centre at the bottom row, scaled by a 3.5 m lane width; warning when the offset exceeds 25 % of the lane width | Camera assumed on the car's centre line |

## Project layout

```
lanes/detect.py     edges, ROI, Hough, slope split, line fit
lanes/track.py      temporal smoothing + lane-departure offset
lanes/pipeline.py   video loop, overlay drawing, CSV log
run.py              command-line tool          make_clips.py  synthetic clips with ground truth
evaluate.py         metrics on synthetic + real clips          tests/
```

## Known limits

- **Straight-line model:** sharp curves bend away from the fitted line near the horizon (error at the bottom row is ~6–8 px on gentle curves). A 2nd-order fit or a bird's-eye warp would fix this.
- **Flat road and centred camera assumed** for the metre offset; hills or an off-centre phone mount add a constant bias. Calibrate once by driving centred.
- **Night is tested only on synthetic clips.** It still needs real night footage from the Ring Road.
- **Faded or missing paint**, common on Cairo roads, gives the detector nothing to see. The tracker holds the last lane for 0.5 s, then gives up honestly instead of guessing.

## Credits

Real test clips: [udacity/CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1) (MIT). They are not included here; clone them as shown above.

## License

MIT
