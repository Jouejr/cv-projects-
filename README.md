# CSE381 Computer Vision Projects

**Student:** Youssef Yasser Salah · **Course:** CSE381 / CSE5635 Computer Vision · CSE Department, Faculty of Engineering, MSA

Ten projects from the course catalog. Seven use classical computer vision only: filtering, edges, the Hough transform, homographies, RANSAC, colour and background models. The three Tier 3 projects combine classical steps with a transfer-learned CNN.

Every project has its own README and proposal. **The first seven are finished and measured. The three Tier 3 projects have working code, but their CNNs are not trained on real data yet**, so they have no accuracy results.

## The projects

| Brief | Project | Tier | What it does | Main result | Tested on |
|---|---|---|---|---|---|
| #1 | [Document & ID Scanner](Tier%201/document-scanner-main) | 1 | Tilted phone photo → flat, clean scan or searchable PDF | 30 / 30 pages found, 0.66 px mean corner error | Synthetic, plus 6 of my photos (page found in 6, all corners right in 3) |
| #2 | [Ring-Road Lane Detector](Tier%201/ringroad-lane-detector-main) | 1 | Finds the lane in dashcam video and warns when the car drifts | Lane found in 100 % of frames, 3–4 cm offset error | Synthetic day, shadow and night clips, plus 3 public highway clips |
| #3 | [Panorama Stitcher](Tier%201/panorama-stitcher-main) | 1 | Joins overlapping photos, given in any order | 0.55 px median alignment error, 10 / 10 orders recovered | Synthetic, plus 3 public photo sets |
| #4 | [Egyptian Coin Counter](Tier%201/egyptian-coin-counter-main) | 1 | Counts coins in one photo and adds up the total in EGP | Total exactly right in 59 / 60 photos | Synthetic, plus 10 of my photos (10 / 10 right) |
| #7 | [Smart Parking Counter](Tier%202/smart-parking-occupancy-main) | 2 | Shows which parking bays are taken, and logs the day | 96.4 % of bay readings right, 99.90 % when nothing is moving | Synthetic only |
| #8 | [Fruit & Produce Sizer](Tier%202/fruit-sizer) | 2 | Measures fruit in mm from one photo with a marker or card in it | About 0.4–0.7 mm mean size error with an ArUco marker | Synthetic only |
| #9 | [Pilgrim ID & Tag Rectifier](Tier%202/pilgrim-tag-rectifier) | 2 | Flattens ID cards and luggage tags shot in harsh sun and shadow | OCR accuracy 3 % → 86.6 % | Synthetic only |

### Tier 3: code ready, CNN not trained yet

| Brief | Project | What it does | What works now | Still needed |
|---|---|---|---|---|
| #13 | [Leaf-Disease Classifier](Tier%203/leaf-disease-classifier) | Names the disease on a tomato leaf; compares kNN with MobileNetV2 | Full pipeline and 15 tests, on synthetic images | Train on PlantVillage, then fill in the results |
| #14 | [Arabic OCR Classifier](Tier%203/arabic-ocr-classifier) | Recognises separated Arabic letters and simple words | Full pipeline and 15 tests, on synthetic data | Train on AHCD, then fill in the results |
| #16 | [Junction Vehicle Counter](Tier%203/cairo-vehicle-counter) | Counts cars, buses, trucks and motorcycles crossing a line | 12 / 12 vehicles counted and named on a synthetic clip, using size rules instead of the CNN | Real footage, labelled crops, CNN training |

"Synthetic" means images or clips drawn by the project's own generator, so the correct answer is known exactly. The offset error in #2 is from those clips, because the public clips have no ground truth.

## Demos

**#1 Document scanner:** detected page, colour scan, black-and-white scan

![Document scanner](Tier%201/document-scanner-main/docs/demo.webp)

**#2 Lane detector:** a real highway clip, and a synthetic night clip with the departure warning on

![Lane detector](Tier%201/ringroad-lane-detector-main/docs/demo.webp)

**#3 Panorama stitcher:** six photos in, one panorama out

![Panorama stitcher](Tier%201/panorama-stitcher-main/docs/demo.webp)

**#4 Coin counter:** one of my own photos, counted as 2.50 EGP

![Coin counter](Tier%201/egyptian-coin-counter-main/docs/real_demo.webp)

**#7 Smart parking:** bays marked taken (red) or free (green), and the log for the day

![Smart parking](Tier%202/smart-parking-occupancy-main/docs/demo.webp)

**#8 Fruit sizer:** photo, mask, outlines and measurements (synthetic scene)

![Fruit sizer](Tier%202/fruit-sizer/docs/panel_tomato.jpg)

**#9 Pilgrim tag rectifier:** each step from the photo to the clean card (the card is fictional)

![Pilgrim tag rectifier](Tier%202/pilgrim-tag-rectifier/results/figures/stages_syn_002_id.jpg)

## Run it

You need **Python 3.12 or newer**.

```bash
git clone https://github.com/Jouejr/cv-projects-.git
cd cv-projects-
pip install -r requirements.txt
python run_tests.py          # runs all 136 tests, about 2 minutes
```

PyTorch is a large download and only the Tier 3 projects need it. To skip it, delete the last block of `requirements.txt`; the Tier 1 and Tier 2 tests still run.

The quickest demo needs no photos. It makes six sample cards, corrects them and writes a report you can open in a browser:

```bash
cd "Tier 2/pilgrim-tag-rectifier"
python demo.py               # then open demo/output/report.html
```

To run any project on your own files, go into its folder first:

| Project | Command |
|---|---|
| #1 Scanner | `python scan.py photo.jpg --paper a4 --debug` |
| #2 Lanes | `python run.py drive.mp4` |
| #3 Panorama | `python run.py my_photos/` |
| #4 Coins | `python run.py photo.jpg` |
| #7 Parking | `python define_bays.py frame.jpg -o bays.json`, then `python run.py carpark.mp4 --bays bays.json` |
| #8 Fruit | `python demo.py` (uses the sample photos in the repo) |
| #9 Tags | `python main.py photo.jpg` |
| #13 Leaf | Train first: see its [README](Tier%203/leaf-disease-classifier/README.md#usage) |
| #14 Arabic OCR | Train first: see its [README](Tier%203/arabic-ocr-classifier/README.md#usage) |
| #16 Junction | See [Quick test](Tier%203/cairo-vehicle-counter/README.md#quick-test-no-footage-needed), which needs no footage |

Reading text (OCR) in #1 and #9 is optional and also needs the [Tesseract](https://github.com/tesseract-ocr/tesseract) program.

## Course topics used

| Topic | #1 | #2 | #3 | #4 | #7 | #8 | #9 | #13 | #14 | #16 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Smoothing and noise removal | ✓ | ✓ | | ✓ | ✓ | | ✓ | | ✓ | ✓ |
| Edges (Canny, gradients) | ✓ | ✓ | | ✓ | ✓ | | ✓ | | | |
| Hough transform (lines or circles) | ✓ | ✓ | | ✓ | | | ✓ | | | |
| Homography and warping | ✓ | | ✓ | ✓ | ✓ | ✓ | ✓ | | | ✓ |
| Camera calibration and pose | | | | | | ✓ | | | | |
| RANSAC | ✓ | | ✓ | | | | | | | |
| Features and matching (SIFT, ORB) | | | ✓ | | | | | | | |
| Colour spaces, white balance | ✓ | ✓ | | ✓ | ✓ | ✓ | ✓ | ✓ | | |
| Contrast and lighting correction | ✓ | ✓ | ✓ | | | | ✓ | | | |
| Segmentation and morphology | ✓ | | | ✓ | | ✓ | | ✓ | ✓ | ✓ |
| Video: tracking, smoothing, background model | | ✓ | | | ✓ | | | | | ✓ |
| Classical classifier (kNN, logistic regression) | | | | | ✓ | | | ✓ | | |
| CNN, transfer learning | | | | | | | | ✓ | ✓ | ✓ |

Some algorithms are written from scratch instead of calling OpenCV: the homography (normalized DLT with SVD) in #1 and #3, RANSAC in #1 and #3, exposure matching and multi-band blending in #3, and logistic regression in #7.

## Where to find everything

| Project | README | Proposal | Full results |
|---|---|---|---|
| #1 Scanner | [README](Tier%201/document-scanner-main/README.md) | [Proposal](Tier%201/document-scanner-main/docs/PROPOSAL.md) | [Results](Tier%201/document-scanner-main/docs/results.md) |
| #2 Lanes | [README](Tier%201/ringroad-lane-detector-main/README.md) | [Proposal](Tier%201/ringroad-lane-detector-main/docs/PROPOSAL.md) | [Results](Tier%201/ringroad-lane-detector-main/docs/results.md) |
| #3 Panorama | [README](Tier%201/panorama-stitcher-main/README.md) | [Proposal](Tier%201/panorama-stitcher-main/docs/PROPOSAL.md) | [Results](Tier%201/panorama-stitcher-main/docs/results.md) |
| #4 Coins | [README](Tier%201/egyptian-coin-counter-main/README.md) | [Proposal](Tier%201/egyptian-coin-counter-main/docs/PROPOSAL.md) | [Results](Tier%201/egyptian-coin-counter-main/docs/results.md) |
| #7 Parking | [README](Tier%202/smart-parking-occupancy-main/README.md) | [Proposal](Tier%202/smart-parking-occupancy-main/docs/PROPOSAL.md) | [Results](Tier%202/smart-parking-occupancy-main/docs/results.md) |
| #8 Fruit | [README](Tier%202/fruit-sizer/README.md) | [Proposal](Tier%202/fruit-sizer/docs/PROPOSAL.md) | [Results](Tier%202/fruit-sizer/docs/EVALUATION.md) |
| #9 Tags | [README](Tier%202/pilgrim-tag-rectifier/README.md) | [Proposal](Tier%202/pilgrim-tag-rectifier/docs/PROPOSAL.md) | [Results](Tier%202/pilgrim-tag-rectifier/results/eval_test/summary.md) |
| #13 Leaf | [README](Tier%203/leaf-disease-classifier/README.md) | [Proposal](Tier%203/leaf-disease-classifier/docs/PROPOSAL.md) | Not trained yet |
| #14 Arabic OCR | [README](Tier%203/arabic-ocr-classifier/README.md) | [Proposal](Tier%203/arabic-ocr-classifier/docs/PROPOSAL.md) | Not trained yet |
| #16 Junction | [README](Tier%203/cairo-vehicle-counter/README.md) | [Proposal](Tier%203/cairo-vehicle-counter/docs/PROPOSAL.md) | Not trained yet |

For the finished projects, the results page or README gives the commands that rebuild its synthetic test set and reproduce its table.

## Known limits

- **Real photos are few.** Only #1 and #4 are tested on my own photos. #2 and #3 use public footage and photos. #7, #8 and #9 have synthetic results only, so their accuracy on real photos is not known yet.
- **#1:** a white page on a white desk is hard to detect, and a curled page cannot be flattened.
- **#2:** the lane is modelled as a straight line, so sharp curves are less accurate.
- **#3:** the camera must turn in place. Walking between shots causes ghosting.
- **#4:** stacked coins and the new 2026 one-pound coin are not supported.
- **#7:** the synthetic cars have no height, so cars hiding other bays is not tested.
- **#8:** the fruit must lie on the same flat surface as the marker, on a plain background.
- **#9:** a cream card on pale ground can be missed. The corners can then be clicked by hand.
- **#13, #14 and #16:** the CNNs still have to be trained and tested. #14 reads separated letters, not joined handwriting.

## Credits

- Real clips for #2: [udacity/CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1) (MIT)
- Real photo sets for #3: [opencv/opencv_extra](https://github.com/opencv/opencv_extra) (Apache 2.0)

## License

[MIT](LICENSE)
