"""Evaluation + ablation for the Pilgrim ID & Luggage-Tag Rectifier.

Runs on any folder where each photo has a ground-truth JSON next to it
(synthetic set from tools/make_synthetic.py, or real photos labelled with
tools/label_photo.py). Writes summary.md, CSVs and figures to --out.

    python evaluate.py --data data/synthetic/test --out results/eval_test
    python evaluate.py --data data/raw --out results/eval_real --no-ocr

What is measured
  1. Corner detection   corner error (px, % of card diagonal), success rate
  2. Rectification      reprojection error of the TRUE corners through the
                        estimated homography; SSIM of the rectified card vs.
                        the clean reference (if a *_clean.png exists)
  3. White balance      CIELAB Delta-E to the clean reference, for 3 algorithms
                        x 2 scopes (card crop vs. whole scene)
  4. Contrast           illumination uniformity and local contrast, per stage
  5. Readability        local text separability and SSIM per stage;
                        OCR character accuracy (optional - only if Tesseract
                        is installed and --no-ocr is not given)
  6. CLAHE sweep        clip limit x tile grid on the no-reference metrics
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

from rectifier import metrics as M
from rectifier.detect import find_document_quad
from rectifier.geometry import rectify, order_points, ID1_ASPECT
from rectifier.isp import correct
from rectifier.preprocess import load_image, denoise
from rectifier.report import strip

OFF = dict(wb=False, flatten=False, denoise=False, contrast=False, use_clahe=False)
ABLATION = {
    "B_rectified": OFF,
    "C_+wb": {**OFF, "wb": True},
    "D_+shading": {**OFF, "wb": True, "flatten": True},
    "E_+denoise+stretch": {**OFF, "wb": True, "flatten": True, "denoise": True, "contrast": True},
    "F_full(+CLAHE)": {},
    "G_full+sharpen": {"sharpen": True},
}
WB_METHODS = ["gray_world", "white_patch", "shades_of_gray"]
CLAHE_CLIPS = [1.0, 1.2, 2.0, 3.0, 4.0]
CLAHE_TILES = [4, 8, 16]


def load_samples(folder):
    out = []
    for jp in sorted(glob.glob(os.path.join(folder, "*.json"))):
        stem = jp[:-5]
        img = next((stem + e for e in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif")
                    if os.path.exists(stem + e)), None)
        if img:
            clean = stem + "_clean.png"
            out.append((img, json.load(open(jp)), clean if os.path.exists(clean) else None))
    return out


def mean(rows, key, sub=None):
    v = [r[key] for r in (sub if sub is not None else rows) if key in r and r[key] is not None]
    return float(np.mean(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/test")
    ap.add_argument("--out", default="results/eval_test")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--no-sweep", action="store_true", help="skip the CLAHE sweep")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    samples = load_samples(a.data)
    if not samples:
        sys.exit(f"no labelled images in {a.data}")

    use_ocr = False
    if not a.no_ocr:
        from rectifier import ocr
        use_ocr = ocr.has_tesseract()
        if not use_ocr:
            print("Tesseract not installed - OCR metrics skipped (core metrics still run)")

    rows, abl_rows, wb_rows, sweep = [], [], [], {}
    examples = []
    t0 = time.time()
    for path, gt, clean_path in samples:
        name = os.path.basename(path)
        img = load_image(path)
        kind = gt.get("kind", "auto")
        quad = find_document_quad(denoise(img, "light"))
        row = {"image": name, "kind": kind, "found": quad is not None}
        g = order_points(gt["corners"]) if "corners" in gt else None
        if quad is None:
            if g is None:
                rows.append(row)
                continue
            quad_used = None
        else:
            quad_used = quad
        if g is not None and quad is not None:
            row["corner_err_px"], row["corner_err_pct"] = [round(v, 3) for v in M.corner_error(quad, g)]
        clean = cv2.imread(clean_path) if clean_path else None
        # Output geometry: match the clean reference if we have it (pixel-aligned comparison)
        if clean is not None:
            ch, cw = clean.shape[:2]
            out_w, aspect = cw, cw / ch
        else:
            out_w, aspect = 1000, (ID1_ASPECT if kind == "id" else None)
        if quad_used is None:  # detection failed: score as failure, skip image metrics
            rows.append(row)
            continue
        warped, H = rectify(img, quad_used, out_w, aspect)
        if g is not None:
            row["reproj_err_px"] = round(M.reprojection_error(H, g, (warped.shape[1], warped.shape[0])), 3)

        # ---- ablation: each stage added in turn
        outs = {}
        for cname, cfg in ABLATION.items():
            cfg = dict(cfg)
            cfg.setdefault("wb_reference", img)
            o = correct(warped, **cfg)[0]
            outs[cname] = o
            ar = {"image": name, "kind": kind, "config": cname,
                  "illumination_std": M.illumination_std(o),
                  "local_contrast": M.local_contrast(o),
                  "text_separability": M.text_separability(o),
                  "sharpness": M.sharpness(o)}
            if clean is not None:
                ar["ssim"] = M.ssim(o, clean)
                ar["delta_e"] = M.delta_e(o, clean)
            if use_ocr and "text" in gt:
                ar["ocr_char_acc"] = ocr.char_accuracy(ocr.run_ocr(o), gt["text"])
            abl_rows.append(ar)
        if use_ocr and "text" in gt:  # OCR straight on the unrectified photo
            abl_rows.append({"image": name, "kind": kind, "config": "A_raw_photo",
                             "ocr_char_acc": ocr.char_accuracy(ocr.run_ocr(img), gt["text"])})

        # ---- white balance: algorithm x scope
        if clean is not None:
            wb_rows.append({"image": name, "method": "none", "scope": "-",
                            "delta_e": M.delta_e(warped, clean)})
            for m in WB_METHODS:
                for scope, ref in (("card", None), ("scene", img)):
                    o = correct(warped, **{**OFF, "wb": True}, wb_method=m, wb_reference=ref)[0]
                    wb_rows.append({"image": name, "method": m, "scope": scope,
                                    "delta_e": M.delta_e(o, clean)})

        # ---- CLAHE sweep (no OCR - fast)
        if not a.no_sweep:
            base = correct(warped, use_clahe=False, wb_reference=img)[0]
            for c in CLAHE_CLIPS:
                for t in CLAHE_TILES:
                    from rectifier.isp import clahe as _clahe
                    L, A, B = cv2.split(cv2.cvtColor(base, cv2.COLOR_BGR2LAB))
                    o = cv2.cvtColor(cv2.merge([_clahe(L, c, t), A, B]), cv2.COLOR_LAB2BGR)
                    d = sweep.setdefault((c, t), {"local_contrast": [], "text_separability": [], "ssim": []})
                    d["local_contrast"].append(M.local_contrast(o))
                    d["text_separability"].append(M.text_separability(o))
                    if clean is not None:
                        d["ssim"].append(M.ssim(o, clean))
        rows.append(row)
        if len(examples) < 4 and row.get("corner_err_pct", 0) < 2:
            examples.append(strip([cv2.resize(img, (int(img.shape[1] * 0.4), int(img.shape[0] * 0.4))),
                                   warped, outs["D_+shading"], outs["F_full(+CLAHE)"]],
                                  ["input", "rectified", "+WB +shading", "full pipeline"], h=240))
        print(f"{name}: found={row['found']} err={row.get('corner_err_pct')}%  ({time.time() - t0:.0f}s)")

    # ------------------------------------------------------------- write CSVs
    def dump(fname, data):
        if not data:
            return
        keys = []
        for r in data:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(a.out, fname), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(data)
    dump("detection.csv", rows)
    dump("ablation.csv", abl_rows)
    dump("white_balance.csv", wb_rows)

    # ------------------------------------------------------------- summary.md
    n = len(rows)
    found = sum(r["found"] for r in rows)
    errs = [r["corner_err_pct"] for r in rows if "corner_err_pct" in r]
    L = ["# Evaluation summary", "",
         f"Data: `{a.data}` - {n} images "
         f"({sum(r['kind'] == 'id' for r in rows)} ID cards, {sum(r['kind'] == 'tag' for r in rows)} tags). "
         f"OCR: {'Tesseract ' + ocr.tesseract_version() if use_ocr else 'not run'}.", "",
         "## 1. Corner detection", "",
         f"- Detector returned corners: **{found}/{n}**",
         f"- Within 2 % of the card diagonal: **{sum(e < 2 for e in errs)}/{n}**",
         f"- Corner error: median **{np.median(errs):.2f} %**, mean {np.mean(errs):.2f} % "
         f"({mean(rows, 'corner_err_px'):.1f} px) over detected images" if errs else "- no corner ground truth",
         "", "## 2. Rectification quality", "",
         f"- Reprojection error of true corners: median **{np.nanmedian([r.get('reproj_err_px', np.nan) for r in rows]):.2f} px**,"
         f" mean {mean(rows, 'reproj_err_px'):.2f} px (output width {1000 if not samples[0][2] else 'matched to reference'})"]
    configs = [c for c in ["A_raw_photo"] + list(ABLATION) if any(r["config"] == c for r in abl_rows)]

    def cell(c, k, fmt, scale=1.0, sub=None):
        v = [r[k] for r in abl_rows if r["config"] == c and k in r and (sub is None or r["kind"] == sub)]
        return (fmt % (scale * np.mean(v))) if v else "-"
    L += ["", "## 3-5. Per-stage ablation (mean over detected images)", "",
          "Each row adds one stage. Arrows show the better direction.", "",
          "| Config | Light std ↓ | Local contrast ↑ | Text separability ↑ | SSIM vs clean ↑ | ΔE vs clean ↓ |"
          + (" OCR char. acc. ↑ |" if use_ocr else ""),
          "|---|---|---|---|---|---|" + ("---|" if use_ocr else "")]
    for c in configs:
        L.append(f"| {c} | {cell(c, 'illumination_std', '%.1f')} | {cell(c, 'local_contrast', '%.3f')} | "
                 f"{cell(c, 'text_separability', '%.1f')} | {cell(c, 'ssim', '%.3f')} | {cell(c, 'delta_e', '%.1f')} |"
                 + (f" {cell(c, 'ocr_char_acc', '%.1f%%', 100)} |" if use_ocr else ""))
    if use_ocr:
        L += ["", "OCR by card type:", "", "| Config | ID cards | Tags |", "|---|---|---|"]
        for c in configs:
            L.append(f"| {c} | {cell(c, 'ocr_char_acc', '%.1f%%', 100, 'id')} | {cell(c, 'ocr_char_acc', '%.1f%%', 100, 'tag')} |")
    if wb_rows:
        L += ["", "## White balance: algorithm × scope (ΔE to clean card ↓)", "",
              "| Method | card crop | whole scene |", "|---|---|---|",
              f"| none | {mean(wb_rows, 'delta_e', [r for r in wb_rows if r['method'] == 'none']):.1f} | - |"]
        for m in WB_METHODS:
            v = {s: mean(wb_rows, "delta_e", [r for r in wb_rows if r["method"] == m and r["scope"] == s])
                 for s in ("card", "scene")}
            L.append(f"| {m} | {v['card']:.1f} | {v['scene']:.1f} |")
    if sweep:
        L += ["", "## 6. CLAHE parameter sweep (after WB + shading + denoise + stretch)", "",
              "| clip \\ tiles | " + " | ".join(f"{t}×{t}" for t in CLAHE_TILES) + " |",
              "|---|" + "---|" * len(CLAHE_TILES)]
        for c in CLAHE_CLIPS:
            L.append(f"| {c} | " + " | ".join(
                f"LC {np.mean(sweep[(c, t)]['local_contrast']):.3f} / sep {np.mean(sweep[(c, t)]['text_separability']):.1f}"
                + (f" / SSIM {np.mean(sweep[(c, t)]['ssim']):.3f}" if sweep[(c, t)]['ssim'] else "")
                for t in CLAHE_TILES) + " |")
        L += ["", "LC = local contrast, sep = text separability."]
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    if examples:
        W = max(e.shape[1] for e in examples)
        cv2.imwrite(os.path.join(a.out, "comparison.jpg"),
                    np.vstack([cv2.copyMakeBorder(e, 0, 8, 0, W - e.shape[1], cv2.BORDER_CONSTANT,
                                                  value=(255, 255, 255)) for e in examples]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("\n".join(L))


if __name__ == "__main__":
    main()
