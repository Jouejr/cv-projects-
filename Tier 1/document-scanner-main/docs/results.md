# Results

## Synthetic set (`python make_samples.py -n 30 -o samples30 && python evaluate.py samples30`)

| Set | Images | Detected (≤ 10 px) | Mean corner error |
|-----|--------|--------------------|-------------------|
| Synthetic: cast + shadow + noise | 30 | 30 (100 %) | 0.66 px |
| of which one corner occluded | 10 | 10 (100 %) | 0.4–3.1 px |

The occluded corners failed (18–20 px error) before step 5, the RANSAC side refinement, was added. That stage is what fixed them.

## Real phone photos (first batch, 6 photos)

Phone photos of one graded assignment sheet, taken from different angles. The raw photos are not in the repo because they show a name and student ID. These results come from checking each photo by eye. Corners have not been labelled by hand yet, so there is no pixel error.

| # | Condition | v1 detector | v2 detector | Notes |
|---|-----------|-------------|-------------|-------|
| 1 | Dark table, small tilt, page nearly fills the photo | found (Hough) | ✅ correct | |
| 2 | Strong tilt (~45°), page runs off the top and right | ❌ not found | ⚠️ partial | 2 corners are outside the photo, so only the visible part is scanned |
| 3 | Straight on, page touches the top and left edges | ❌ not found | ✅ correct | Used as the README demo (name and ID pixelated) |
| 4 | Hand on the left edge, page fills the photo | ❌ not found | ⚠️ partial | Corners at the photo frame; the hand stays in the scan |
| 5 | Dark red background, small tilt | ❌ not found | ✅ correct | |
| 6 | Rotated ~20°, hand holding a corner, table edges in view | ❌ not found | ⚠️ partial | Hand cut out of the outline; bottom corner runs off the photo |

**v1 → v2: page found in 1/6 → 6/6, all corners right in 3/6.**

What the real photos showed, which the synthetic set had missed:
- **The page touching the photo border** was the main failure. In 5 of 6 photos, people framed the page edge to edge, so its outline never closed. Fix: pad the photo with its own border colour before edge detection. Where the page meets the padding there is an edge; where the table meets it there is none.
- **A hand holding the page** joins the page outline, so it stops being 4-sided. Fix: also fit the quadrilateral to the convex hull, with a coarser polygon approximation, which cuts the bump off.

Still to do: more photos (light desk, warm lamp, ID card), and hand-labelled corners for pixel error: `python scan.py img.jpg --manual`, then `python evaluate.py data/real`.
