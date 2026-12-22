# Data: sample set, capturing your own photos, ground truth

## 1. Bundled sample data (`samples/`)

`samples/` is a small synthetic set, rendered by `make_synthetic.py --scenes 4 --calib-views 12 --seed 2026`, so that `python demo.py` works straight after cloning.

| Folder | Contents |
|---|---|
| `calib/` | 12 checkerboard views (10×7 squares, 25 mm, so 9×6 inner corners) |
| `tomato/`, `date/`, `apple/` | 4 photos each with an ArUco marker (50 mm), `gt.csv`, `*_mask.png` |
| `tomato_card/` | 4 photos with an ID-1 card as the reference |
| `tomato_ruler/` | 4 photos with a 300 mm ruler; `ruler_points.csv` holds the two "clicked" marks (10 mm and 260 mm) |
| `true_camera.npz` | the real camera parameters used for rendering (for checking calibration) |

**How the renderer works.** It ray-traces real 3-D ellipsoids (true height, Lambert and specular shading, soft cast shadows) resting on a textured sheet. The camera has lens distortion (k1 = −0.11) and sits at a random height of 330–520 mm with a random tilt of 0–28°. Ground truth is exact: length = 2a and width = 2b of each ellipsoid, plus pixel-exact instance masks.

**This is synthetic data.** It checks that the geometry and code are correct. It does **not** replace an evaluation on real fruit.

The larger benchmark used for `results_synthetic/` (20 photos per crop: 79 tomatoes, 108 dates, 72 apples) is regenerated with:

```bash
python make_synthetic.py --out synthetic --scenes 20 --seed 381
python calibrate.py synthetic/calib --out calib/synthetic_estimated.npz
```

## 2. Capturing real photos

**Equipment**
* a phone or camera (fixed zoom, 1× lens);
* the printed targets from `python make_targets.py` (print at **100 %**);
* a plain matte sheet (white A3 paper or card);
* vernier calipers (0.02–0.05 mm) for ground truth.

**Calibration (once per camera and zoom setting)**
1. Tape the chessboard flat onto a rigid board.
2. Take 15–25 photos: tilted 0–45°, at different distances, with the board in the centre, corners and edges of the frame. Keep it in focus and avoid motion blur.
3. Run `python calibrate.py calib_photos/ --cols 9 --rows 6 --square-mm <measured square>`. An RMS below 0.5 px is good.

**Measurement photos**
1. Lay the sheet on a table. Put the cut-out marker (or a card) **on the sheet**, with at least 3 cm of sheet around it.
2. Place the fruit on the sheet:
   * at least 1 cm apart;
   * fully inside the frame;
   * not on the marker's white border;
   * at least 4 cm from a ruler, if you use one.
3. Shoot from about 30–50 cm in diffuse light (near a window, no direct sun or flash). Straight down is best; up to roughly 30° of tilt is handled.
4. Use the same camera settings as in calibration. If the phone has a "lens correction" or "ultra-wide" mode, switch it off.

## 3. Ground truth

### Sizes: `gt.csv`

```
image,item,length_mm,width_mm,stage
IMG_0101.jpg,1,41.22,22.04,Tamr
IMG_0101.jpg,2,38.10,20.96,Rutab
```

* **length**: the longest dimension, with the calipers held parallel to the table;
* **width**: the largest dimension perpendicular to the length, also parallel to the table (the caliper width of the resting fruit);
* measure each value 3 times and use the mean (also report the standard deviation, i.e. your measurement repeatability);
* number the fruit in the order `measure.py` reports them: **left to right along the reference's x-axis** (the marker's top edge). Alternatively, provide masks (below); matching then uses mask overlap;
* `stage` is optional and only needed for the stretch-goal ripeness evaluation.

### Masks (optional, for segmentation quality): `<image stem>_mask.png`

* Same size as the photo. Pixel value = the item number from `gt.csv`, and 0 = background.
* A binary 0/255 mask is also accepted. In that case only image-level IoU and Dice are reported.
* Tools: CVAT, LabelMe or Label Studio. Export polygons and rasterise them with values 1..N.
* Annotate the outline **as it appears in the photo** (the silhouette), not the footprint.

### Ruler reference: `ruler_points.csv` (only when using a ruler)

```
image,x1,y1,x2,y2,mm
IMG_0101.jpg,412.0,880.5,1630.2,902.1,150
```

These are pixel coordinates in the original photo of two ruler marks that are `mm` apart. `--pick ruler` shows them when you click.

## 4. Running the evaluation on real data

```bash
python evaluate.py my_photos/ --produce date --calib calib/phone.npz --ablation \
       --data-note "real, 24 photos, Samsung A54, 40 cm" --out results_real
```

This writes `results_real/date_report.md`, `*.json`, scatter plots and per-fruit error CSVs. Report these numbers next to the synthetic ones, and clearly label which is which.
