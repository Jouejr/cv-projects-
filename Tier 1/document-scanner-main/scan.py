"""Command-line scanner.

Examples
  python scan.py photo.jpg                       # -> output/photo_scan.png
  python scan.py photo.jpg --mode bw --paper a4 --debug
  python scan.py photos/ --pdf notes.pdf --ocr   # batch a folder into one PDF
  python scan.py photo.jpg --manual              # click the 4 corners yourself
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from scanner.export import ocr_available, save_pdf
from scanner.pipeline import scan

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def pick_corners(img):
    """Let the user click 4 corners in an OpenCV window (any order)."""
    scale = min(1.0, 900 / max(img.shape[:2]))
    view = cv2.resize(img, None, fx=scale, fy=scale)
    pts = []

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))
            cv2.circle(view, (x, y), 6, (0, 0, 255), -1)
            cv2.imshow(win, view)

    win = "Click 4 corners, then press any key (r = reset)"
    cv2.imshow(win, view)
    cv2.setMouseCallback(win, on_click)
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord("r"):
            return pick_corners(img)
        if len(pts) == 4:
            break
    cv2.destroyAllWindows()
    return np.array(pts, dtype=np.float32)


def collect_inputs(path):
    p = Path(path)
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
    return [p]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Automatic document & ID scanner")
    ap.add_argument("input", help="an image or a folder of images")
    ap.add_argument("-o", "--outdir", default="output")
    ap.add_argument("--mode", choices=["color", "gray", "bw", "none"], default="color")
    ap.add_argument("--paper", choices=["auto", "a4", "id"], default="auto",
                    help="force the real aspect ratio of an A4 page or an ID card")
    ap.add_argument("--wb", choices=["white_patch", "gray_world"], default="white_patch")
    ap.add_argument("--manual", action="store_true", help="click the corners yourself")
    ap.add_argument("--debug", action="store_true", help="save edges / overlay / warp")
    ap.add_argument("--pdf", help="also write all scans into this PDF")
    ap.add_argument("--ocr", action="store_true", help="make the PDF searchable (needs Tesseract)")
    ap.add_argument("--lang", default="eng+ara", help="Tesseract languages, e.g. eng, ara, eng+ara")
    args = ap.parse_args(argv)

    files = collect_inputs(args.input)
    if not files:
        sys.exit(f"No images found in {args.input}")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    scans = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"[skip] cannot read {f}")
            continue
        corners = pick_corners(img) if args.manual else None
        res = scan(img, mode=args.mode, paper=args.paper, corners=corners, wb=args.wb)
        cv2.imwrite(str(out / f"{f.stem}_scan.png"), res.scan)
        if args.debug:
            if "edges" in res.debug:
                cv2.imwrite(str(out / f"{f.stem}_1_edges.png"), res.debug["edges"])
            cv2.imwrite(str(out / f"{f.stem}_2_corners.png"), res.debug["overlay"])
            cv2.imwrite(str(out / f"{f.stem}_3_warped.png"), res.debug["warped"])
        flag = "" if res.method != "none" else "  <-- no page found, kept full frame (try --manual)"
        print(f"{f.name:30s} method={res.method:8s} size={res.scan.shape[1]}x{res.scan.shape[0]}{flag}")
        scans.append(res.scan)

    if args.pdf and scans:
        if args.ocr and not ocr_available():
            print("[warn] Tesseract/pytesseract not found: writing a plain image PDF")
        searchable = save_pdf(scans, args.pdf, ocr=args.ocr, lang=args.lang)
        print(f"PDF written: {args.pdf} ({len(scans)} pages, searchable={searchable})")


if __name__ == "__main__":
    main()
