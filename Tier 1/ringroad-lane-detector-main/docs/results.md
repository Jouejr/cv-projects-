# Results

Reproduce:
```bash
python make_clips.py -o clips
git clone --depth 1 https://github.com/udacity/CarND-LaneLines-P1
V=CarND-LaneLines-P1/test_videos
python evaluate.py --synthetic clips --real $V/solidWhiteRight.mp4 $V/solidYellowLeft.mp4 $V/challenge.mp4:0.90
```

## Synthetic clips (ground truth)

`make_clips.py` renders 10-second clips at 960×540 and 25 fps through a pinhole camera 1.3 m above a flat road. The car drifts ±1 m inside a 3.5 m lane, and the road curves gently, so the true position of every lane line and the true offset are known for each frame.

| Clip | Mode | Both lines found | Line x error, bottom row (px) | Line x error, 75 % height (px) | Offset error (m) | Warning correct |
|------|------|------------------|-------------------------------|--------------------------------|------------------|-----------------|
| Day | raw | 99 % | 5.8 | 2.1 | 0.03 | 96 % |
| Day | smoothed | 100 % | 7.5 | 2.2 | 0.04 | 97 % |
| Tree shadows | raw | 92 % | 7.6 | 2.7 | 0.03 | 94 % |
| Tree shadows | smoothed | 100 % | 7.5 | 2.4 | 0.03 | 97 % |
| Night (headlights, glare, noise) | raw | 98 % | 5.4 | 1.8 | 0.02 | 96 % |
| Night (headlights, glare, noise) | smoothed | 100 % | 7.1 | 2.0 | 0.03 | 96 % |

- The bottom-row error is larger than the mid-height error because the road curves and the model is a straight line.
- Smoothing adds ~1.5 px of lag on this fast-drifting test car, but fills every missed frame.
- Warning errors happen right at the 25 % threshold, where a few centimetres decide the answer.

## Real dashcam clips (no ground truth)

| Clip | Frames | Mode | Both lines found | Jitter (px / frame) |
|------|--------|------|------------------|---------------------|
| solidWhiteRight | 221 | raw | 100 % | 3.4 |
| solidWhiteRight | 221 | smoothed | 100 % | 1.4 |
| solidYellowLeft | 681 | raw | 100 % | 4.5 |
| solidYellowLeft | 681 | smoothed | 100 % | 1.6 |
| challenge (ROI bottom 0.90) | 251 | raw | 95 % | 19.9 |
| challenge (ROI bottom 0.90) | 251 | smoothed | 100 % | 5.8 |

**Jitter** is the mean frame-to-frame change of each line's x position at the bottom row. The car drives steadily in these clips, so jitter is mostly detector noise; lower is better. No departure warnings fired, which is correct: the car stays centred.

## Design decisions the numbers drove

| Change | Before | After |
|--------|--------|-------|
| Wider ROI (bottom corners at the image edges) | Raw detection 85–90 %; the line was lost exactly when the car drifted towards it | 92–99 % |
| Smoothing weight 0.25 → 0.4 | Bottom-row error 12.5 px (lag) | 7.5 px; jitter still cut 2–3× |
| `--roi-bottom 0.90` for the challenge clip | The car hood's edge was picked up as a lane line | Correct lines through the bridge section |

## Still to do

- Real Cairo Ring Road footage, day and night: a phone on the dashboard, 2–3 minutes each.
- Hand-label ~50 frames (two clicks per line) to get pixel error on real footage, not just jitter.
- A 2nd-order (curved) lane model.
