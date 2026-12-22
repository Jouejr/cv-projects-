#!/usr/bin/env python3
"""One-command working demonstration.

  python demo.py              # uses samples/ (bundled), writes demo_output/
  python demo.py --fresh      # re-render the sample set first (~30 s)

What it does
  1. calibrates the camera from samples/calib (checkerboard)  -> demo_output/camera.npz
  2. measures every sample photo in batch (marker, ID-card and ruler references),
     Otsu vs GrabCut comparison, ripeness (stretch goal), panels + CSV
  3. evaluates against the samples' ground truth (sizes + masks)
All numbers printed come from actually running the code on the sample images.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def sh(*args):
    print("\n$ " + " ".join(os.path.relpath(a, HERE) if os.path.isabs(a) else a for a in args))
    r = subprocess.run([PY, *args], cwd=HERE)
    if r.returncode not in (0,):
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default=os.path.join(HERE, "samples"))
    ap.add_argument("--out", default=os.path.join(HERE, "demo_output"))
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    S, O = a.samples, a.out
    if a.fresh or not os.path.isdir(os.path.join(S, "tomato")):
        sh("make_synthetic.py", "--out", S, "--scenes", "4", "--calib-views", "12", "--seed", "2026")
    os.makedirs(O, exist_ok=True)
    cal = os.path.join(O, "camera.npz")

    sh("calibrate.py", os.path.join(S, "calib"), "--cols", "9", "--rows", "6", "--square-mm", "25", "--out", cal)
    for produce in ("tomato", "date", "apple"):
        sh("measure.py", os.path.join(S, produce), "--calib", cal, "--produce", produce,
           "--compare-seg", "--ripeness", "--out", os.path.join(O, produce))
    sh("measure.py", os.path.join(S, "tomato_card"), "--calib", cal, "--produce", "tomato",
       "--reference", "card", "--units", "cm", "--out", os.path.join(O, "tomato_card"))
    # ruler: the two clicked tick marks per photo come from samples/tomato_ruler/ruler_points.csv
    import csv
    with open(os.path.join(S, "tomato_ruler", "ruler_points.csv")) as fh:
        for r in csv.DictReader(fh):
            sh("measure.py", os.path.join(S, "tomato_ruler", r["image"]), "--calib", cal, "--produce", "tomato",
               "--ruler-points", r["x1"], r["y1"], r["x2"], r["y2"], "--ruler-mm", r["mm"],
               "--out", os.path.join(O, "tomato_ruler", os.path.splitext(r["image"])[0]))
    for produce in ("tomato", "date", "apple"):
        sh("evaluate.py", os.path.join(S, produce), "--produce", produce, "--calib", cal, "--ablation",
           "--ripeness", "--data-note", "bundled synthetic samples", "--out", os.path.join(O, "eval"))
    print(f"\nDone. Open {os.path.relpath(O, HERE)}/*/*_panel.jpg, *_seg_compare.jpg, "
          f"measurements.csv and eval/*_report.md")


if __name__ == "__main__":
    main()
