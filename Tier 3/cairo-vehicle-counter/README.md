# Cairo Junction Vehicle Counter & Classifier

CSE381 Computer Vision, Project #16 (Tier 3, Capstone)

This project counts and classifies vehicles (**car / bus / truck / motorcycle**) that cross a virtual line at a Cairo junction. It uses footage from one fixed camera. As a stretch goal it also estimates each vehicle's speed from the calibrated ground plane.

```
frame ─► MOG2 bg-subtraction ─► morphology ─► contours/boxes ─► centroid tracker
                                                                     │
             per-class tallies ◄── line-crossing counter ◄── CNN on crops (majority vote)
                                                                     │
                                              speed = homography(px→m) displacement / Δt
```

| Stage | Course week | File |
|---|---|---|
| MOG2 background subtraction + open/close/dilate cleanup | Week 13 | `src/detector.py` |
| Centroid tracking with IDs | — | `src/tracker.py` |
| Transfer-learned CNN (MobileNetV3-Small, ImageNet) on crops | Week 12 | `src/classifier.py`, `scripts/train_classifier.py` |
| Line-crossing counter, per-class tallies + CSV log | — | `src/counter.py` |
| Speed from ground-plane homography (stretch) | Week 9 | `src/speed.py` |

## Setup
```bash
pip install -r requirements.txt
```
You only need PyTorch to train or use the CNN. If no weights exist, the pipeline uses a geometric (size and aspect) fallback classifier, so you can test everything else first.

## Quick test (no footage needed)
```bash
python scripts/make_demo_video.py --out data/demo.mp4      # synthetic clip, prints ground truth
# set count_line: [[480,130],[480,520]] in config.yaml, then:
python main.py --video data/demo.mp4 --speed
```
Expected: 6 cars, 2 buses, 2 trucks, 2 motorcycles (12/12).

## Full workflow on real footage
1. **Get footage.** Record a junction from a fixed, elevated spot (a bridge or a balcony) with a stable phone for 5–10 min, or use public traffic-cam clips. Save it as `data/junction.mp4`.
2. **Choose the counting line.**
   `python scripts/pick_points.py --video data/junction.mp4` → click 2 points → paste them into `count_line`.
3. **Collect crops.**
   `python scripts/extract_crops.py --video data/junction.mp4 --every 8`
4. **Label them** (aim for a few hundred; buses and trucks are rare, so look for them):
   `python scripts/label_crops.py` → keys `c b t m`, `d` = reject
5. **Train the classifier.**
   `python scripts/train_classifier.py --epochs 15`
   This runs in two stages: head only, then a full fine-tune at 10× lower LR. It uses class-balanced sampling and augmentation (colour jitter, blur). It prints the confusion matrix and saves `models/vehicle_cnn.pt`.
6. **Run.**
   `python main.py --show`
   Outputs: `outputs/annotated.mp4` and `outputs/counts.csv` (frame, time, id, class, direction, speed).
7. **Speed (stretch goal).** Click 4 corners of a road rectangle of known size (lane width × dash spacing). Put them in `speed.image_points` and the real metres in `speed.world_points`, then add `--speed`.

## Design notes
- **Shadows.** MOG2 marks shadow pixels as 127. A threshold at 200 removes them, so the shadow of a car is not merged into the car next to it.
- **Morphology.** *Open* (3×3) removes noise from leaves and dust. *Close* (9×9) and dilation join a vehicle that was split into pieces (windshield or bus windows) back into one blob.
- **Warm-up.** Detection is ignored for the first 60 frames while the background model settles.
- **Counting.** A vehicle is counted when the segment from its last off-line centroid to its current centroid crosses the line. Each track ID is counted once. A centroid that lands exactly on the line is handled; skipping it would miss vehicles.
- **Classification.** The label is a majority vote over the last 5 crop predictions of the track. Predictions with confidence below 0.4 are ignored. This is more stable than classifying a single frame.
- **Speed.** It uses the box's **bottom-centre** (the road contact point), because the centroid is not on the ground plane. The displacement is measured over an 8-frame window and smoothed exponentially.

## Known limitations
- Vehicles that occlude each other in Cairo's dense traffic merge into one blob, which leads to undercounting. Mitigations: an elevated camera angle, and placing the line where traffic is spread out.
- A stopped vehicle (red light or jam) slowly fades into the MOG2 background. Put the line where traffic moves.
- Camera shake from a handheld phone creates false foreground. Use a tripod or a ledge.
- Speed is approximate. Error comes from blob jitter and from vehicle height above the road plane.

## Results
_Fill in after running on your footage:_

| Class | Ground truth (manual) | Counted | Error |
|---|---|---|---|
| Car | | | |
| Bus | | | |
| Truck | | | |
| Motorcycle | | | |
| **Total** | | | |

Classifier validation accuracy: ___ (confusion matrix from `train_classifier.py`)

## Structure
```
├── main.py                 # full pipeline
├── config.yaml             # all parameters
├── src/
│   ├── detector.py         # MOG2 + morphology
│   ├── tracker.py          # centroid tracker
│   ├── classifier.py       # CNN + geometric fallback
│   ├── counter.py          # line crossing + tallies
│   └── speed.py            # homography speed
├── scripts/
│   ├── make_demo_video.py  # synthetic test clip
│   ├── pick_points.py      # click line / calibration points
│   ├── extract_crops.py    # dump crops for labelling
│   ├── label_crops.py      # keyboard labeller
│   └── train_classifier.py # transfer learning
├── data/crops/{bus,car,motorcycle,truck}/
├── models/
└── outputs/
```
