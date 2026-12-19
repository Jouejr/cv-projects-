# Automatic Document & ID Scanner

This tool takes a phone photo of a page or an ID card shot at an angle and turns it into a flat, clean scan (the "CamScanner problem"). It finds the four corners automatically with no clicks, and it can batch-process a whole folder into one **searchable PDF** with English and Arabic OCR.

**Why:** students digitize notes and handouts all the time, and the department wants to digitize Arabic textbook material. A page is a plane, so one homography is enough to map the tilted photo to a flat rectangle (CSE381 Lecture 6).

![demo](docs/demo.webp)
*A real phone photo of an assignment sheet (name and ID pixelated). Left: detected page. Middle: colour scan. Right: black-and-white scan.*

## Key result

- **Synthetic: 30 / 30 detected, mean corner error 0.66 px** at 1600×1200. Every photo has a colour cast, a shadow and noise, and every third one has a corner hidden by a thumb. Reproduce it with `python make_samples.py -n 30 && python evaluate.py`.
- **Real phone photos (first batch of 6): page found in 6 / 6, up from 1 / 6 in v1.** All corners were correct in 3. In the other 3 the page runs off the photo, so only the visible part is scanned. Details and what changed: [`docs/results.md`](docs/results.md).

## Run it

```bash
pip install -r requirements.txt            # OCR also needs the Tesseract program installed
python scan.py photo.jpg --paper a4 --debug          # -> output/photo_scan.png + stage images
python scan.py photos/ --mode bw --pdf notes.pdf --ocr   # whole folder -> searchable PDF
python app.py                               # web demo (Gradio)
python -m pytest -q                         # 18 tests
```

Options: `--mode color|gray|bw`, `--paper auto|a4|id`, `--wb white_patch|gray_world`, `--manual` (click the corners yourself), `--lang eng+ara`.

## Pipeline

| # | Stage | Technique | Why (course link) |
|---|-------|-----------|-------------------|
| 1 | Downscale to 600 px high | `INTER_AREA` resize | Faster and less texture noise. Area resampling avoids aliasing (L3) |
| 2 | Erase text | Morphological closing, 9×9 | The page becomes one bright blob, so only its border gives edges |
| 3 | Edges | Gaussian 5×5 → Canny with median-based thresholds (T_high ≈ 2×T_low) | Derivatives hate noise, so smooth first (L4) |
| 4 | Rough corners | Pad with the border colour → largest 4-sided contour or its convex hull (`approxPolyDP`), checked for area and angles | The padding closes pages cut off by the photo frame; the hull cuts off a hand holding the page |
| 4b | Fallback | Hough lines (ρ, θ), outermost horizontal and vertical lines, then intersect | Voting tolerates gaps and clutter (L4); this is the brief's stretch goal |
| 5 | Refine corners | RANSAC line fit on the middle 70 % of each side, then intersect neighbouring sides | Recovers a corner hidden by a finger. Outliers are outvoted (L6) |
| 6 | Homography | Own normalized DLT with SVD (checked against OpenCV in the tests) | 4 point pairs fix the 8 DoF (L6) |
| 7 | Warp | `warpPerspective` (inverse warping, bicubic). Optional A4 or ID-1 aspect ratio | Edge lengths alone cannot undo foreshortening |
| 8 | Enhance | White balance in **linear light** → divide by the paper estimate → adaptive threshold for `bw` | Light = illuminant × reflectance, so dividing removes casts and shadows (L6) |
| 9 | Export | PIL multi-page PDF, or Tesseract text layer + pypdf | Searchable and copyable text |

## Project layout

```
scanner/geometry.py   corner order, DLT homography, output size, quad checks
scanner/detect.py     edges, contour + Hough detection, RANSAC refinement
scanner/enhance.py    sRGB <-> linear, white balance, shadow removal, threshold
scanner/pipeline.py   scan() = detect -> rectify -> enhance
scanner/export.py     (searchable) PDF
scan.py  app.py  evaluate.py  make_samples.py  tests/
```

## Known limits

- A white page on a white desk has almost no border gradient. Use a darker background, or `--manual`.
- A curled or folded page is not a plane, so one homography cannot flatten it.
- Gray World white balance fails on mostly red or coloured pages (the scene average is not neutral). That is why the default is white patch.
- A finger over a corner is removed from the geometry but still visible in the scan.

## License

MIT
