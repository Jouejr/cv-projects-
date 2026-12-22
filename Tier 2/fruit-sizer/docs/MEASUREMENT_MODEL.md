# From pixels to millimetres: the measurement model and its assumptions

This document covers four things:

* exactly how a pixel becomes a millimetre in this project;
* what has to be true for that to work;
* when a single scale factor is enough and when a homography is required;
* how large each error source is.

Every number quoted here comes from `results_synthetic/`, produced by `evaluate.py` on the rendered benchmark. Real photos have not been evaluated yet; see [DATA.md](DATA.md).

## 1. The chain of transformations

```
pixel (u,v) in the photo
   │  (1) lens undistortion             K, dist from chessboard calibration
   ▼
pixel (u',v') of an ideal pinhole camera
   │  (2) plane mapping                 homography H (3x3) estimated from the reference object
   ▼
point (X,Y) in mm on the TABLE PLANE    world frame: origin = reference corner, z = 0 on the table
   │  (3) height (parallax) correction  camera centre C from solvePnP + resting-spheroid model
   ▼
true horizontal footprint of the fruit  →  length, width, bounding box, area, equivalent diameter …
```

### (1) Calibration
`calibrate.py` finds the checkerboard corners with sub-pixel accuracy and runs `cv2.calibrateCamera`. That gives the intrinsics **K** (focal lengths fx, fy and principal point cx, cy) and the distortion coefficients (k1, k2, p1, p2, k3). The result is saved to a `.npz` file and reused for every photo taken with the same camera settings.

On the benchmark: 18 views give an RMS reprojection error of **0.023 px**. The recovered focal length is 1349.8 px against a true 1350 px, and k1 is −0.110 against a true −0.11.

### (2) Plane mapping
A reference object of known size lies on the same flat surface as the fruit. There are four supported options.

| Reference | Points | Model | What it can correct |
|---|---|---|---|
| ArUco marker (default, printed by `make_targets.py`) | 4 corners, detected automatically and refined to sub-pixel | homography + pose | perspective, rotation, camera height |
| ID-1 card (85.60 × 53.98 mm) or any card of a size you give with `--ref-size W H` | 4 corners, detected automatically | homography + pose | the same |
| Any rectangle, corners clicked (`--pick rect`) | 4 | homography + pose | the same |
| Ruler, two marks clicked (`--pick ruler`, `--ruler-mm`) | 2 | single scale factor | **only** uniform scale |

Four point correspondences between the image and the plane fix the 8 degrees of freedom of the homography `x_plane ~ H x_image`. A ruler gives only two points, which is enough for one scale factor (px per mm) and nothing more.

**Picking the right card.** A plain aspect-ratio test is fooled by perspective, and it also confuses the card with the A4 or A3 sheet underneath (1.414 against 1.586). The card detector therefore computes each candidate quadrilateral's *metric* aspect ratio from K (Zhang & He whiteboard method):

```
H maps the unit square to the image  ⇒  |K⁻¹h₁| / |K⁻¹h₂| = W / H
```

This is tested in `tests/test_pipeline.py::test_metric_aspect_undoes_perspective`.

### (3) Height correction
The homography is exact **only for points on the plane**. A fruit's outline in the photo is drawn by camera rays that just touch its surface at the widest part, which sits well above the table. When the homography projects those rays down to *z = 0*, they land further out than the fruit's real edge. A point at height *h* is magnified about the camera's nadir *N* by

```
P_plane = N + (P − N) · Z / (Z − h)          Z = camera height (from solvePnP)
```

A tilted camera also stretches the outline along the viewing direction. Two corrections are implemented.

* `--correction scale` undoes the magnification with *h = width/2*. It is good when the camera looks straight down.
* `--correction spheroid` (default) models the fruit as an ellipsoid **resting on the table**. Its horizontal semi-axes are *a, b* and its vertical semi-axis is *c = k·b*, with *k* set by `height_ratio` in `config/produce.json`. With the quadric **Q** and camera centre **C**, the silhouette cone is
  `Kc = (CᵀQC)·Q − (QC)(QC)ᵀ`, and its trace on *z = 0* is a conic. The fit solves for *(cx, cy, a, b, yaw)* with robust least squares on the Sampson distance, so that this conic passes through the observed outline. Length = 2a and width = 2b.

## 2. Assumptions, and what happens when they are broken

| # | Assumption | If it is violated |
|---|---|---|
| A1 | The fruit and the reference lie on **the same flat plane** | Scale error proportional to the height difference. A marker on a book 2 cm higher at 40 cm distance gives about 5 % error. |
| A2 | The reference's real size is known exactly (`--marker-mm`, `--ref-size`, `--ruler-mm`) | The error passes straight through: a 1 % size error gives a 1 % measurement error. Always check the printout with a ruler. |
| A3 | Calibration was done with the same camera, lens, zoom and resolution, and no digital stabilisation or crop | K is wrong and distortion is not removed. Without any calibration file the benchmark error rises from 0.6 to 0.8–1.4 mm (table below). |
| A4 | The fruit is roughly ellipsoidal and rests stably; `height_ratio` ≈ resting height ÷ width | The spheroid footprint is approximate for very irregular shapes (peppers, bananas). Use `--correction scale` or `none` and report the bias. |
| A5 | The whole fruit is visible and is not touching another fruit | Cut-off fruit is rejected automatically. Touching fruit needs `--split-touching` (watershed). |
| A6 | The background is plain and its colour differs from the produce | Segmentation leaks. Use a sheet that contrasts with the produce (e.g. dark cloth for white onions). |
| A7 | Lighting is diffuse | Hard cast shadows can join the mask. The background model down-weights lightness (shadows), which only partly fixes this. |
| A8 | A **ruler** reference also assumes the camera looks straight down | See section 3: the error grows quickly with tilt. |

"Length" means the maximum Feret diameter of the footprint, and "width" the minimum Feret diameter (caliper width). These match what you measure with vernier calipers on the resting fruit, so ground truth should be taken the same way.

## 3. When is a homography necessary?

**A single scale factor (px/mm) is only valid when the image plane is parallel to the table.** Under a tilt θ, the scale varies across the image:

* parts of the table nearer the camera appear larger than parts further away;
* the direction toward the tilt is compressed by about cos θ.

A ruler reference measures the scale at one place only. Every fruit elsewhere in the frame inherits a different and wrong scale.

The benchmark covers random tilts between 0° and 28°. Rows with "none" have no height correction, so only the plane model differs between them.

| Produce | Scale only (ruler model) | Homography | Homography + spheroid |
|---|---|---|---|
| Tomato, length MAE | 12.17 mm (18.4 %) | 8.60 mm (13.0 %) | **0.60 mm (0.9 %)** |
| Date, length MAE | 4.41 mm (11.6 %) | 2.09 mm (5.4 %) | **0.41 mm (1.1 %)** |
| Apple, length MAE | 21.09 mm (28.1 %) | 13.05 mm (17.4 %) | **0.68 mm (0.9 %)** |

![error vs tilt](error_vs_tilt_apple.png)

In the figure, the scale-only error (red) grows steeply with tilt, while the homography removes the perspective part. The remaining roughly 10 % at 0° tilt comes from fruit height (section 1.3), which no plane model can remove; the spheroid correction (blue) does.

**Rule of thumb from these results:**

* Use a homography whenever you cannot guarantee a straight-down shot. In practice that means always: it costs nothing once you have 4 reference points.
* A ruler is acceptable only for flat produce shot from directly above, and even then expect a few percent of error.
* For anything thicker than a few millimetres, the height correction matters more than the plane model.

## 4. Error budget at the default settings (synthetic benchmark)

| Effect | How it is handled | Typical residual |
|---|---|---|
| Pixel quantisation (about 3 px/mm at 40 cm) | sub-pixel contour and outward push of half a pixel | < 0.2 mm |
| Reference corner localisation | ArUco sub-pixel `cornerSubPix` | < 0.1 % scale |
| Lens distortion | calibration | removed |
| Perspective | homography | removed |
| Fruit height | spheroid model | 0.3–0.7 mm MAE |
| Wrong `height_ratio` (true 0.85–0.95 vs 0.9 assumed, tomatoes and apples) | none (config) | part of the above |
| Segmentation boundary | GrabCut refinement | boundary F1 at 1 mm tolerance ≥ 0.98 |

What the benchmark does **not** contain: real cast-shadow softness, stems and calyx, surface texture, motion blur, wet or shiny skins, cluttered backgrounds. Real-photo errors will therefore be larger. Measure them with the protocol in [DATA.md](DATA.md).

### Effect of calibration (grabcut + spheroid)

| Produce | Chessboard calibration | No calibration file (approximate K, no distortion correction) |
|---|---|---|
| Tomato | 0.60 / 0.62 mm | 0.83 / 1.14 mm |
| Date | 0.41 / 0.35 mm | 0.44 / 0.31 mm |
| Apple | 0.68 / 0.60 mm | 1.37 / 1.81 mm |

Values are length MAE / width MAE. The benchmark camera has k1 = −0.11 (moderate barrel distortion). A phone's main camera usually has distortion corrected in software already, so for phones the gap may be smaller. Measure it rather than assume.
