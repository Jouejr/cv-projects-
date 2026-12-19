"""Pilgrim ID & Luggage-Tag Rectifier - command-line interface.

Examples
    python main.py photo.jpg                          # one image
    python main.py data/raw/ --kind id                # whole folder
    python main.py photo.jpg --manual always          # click/confirm corners
    python main.py photo.jpg --corners 120,80,900,110,880,640,100,600
    python main.py data/raw/ --clahe-clip 2.0 --clahe-tiles 4 --wb gray_world
    python main.py data/raw/ --ocr                    # optional, needs Tesseract

Every run writes <out>/<image>/ (all stages, comparison strip, WB before/after)
and <out>/report.html (visual processing report).
"""
import argparse
import os
import sys

from rectifier.pipeline import process
from rectifier.preprocess import load_image, list_images
from rectifier.manual import parse_corners
from rectifier.report import save_outputs, write_report


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder of images")
    ap.add_argument("--out", default="results/run", help="output folder")
    ap.add_argument("--kind", choices=["auto", "id", "tag"], default="auto",
                    help="'id' forces the ISO ID-1 card aspect ratio")
    ap.add_argument("--width", type=int, default=1000, help="rectified output width (px)")
    ap.add_argument("--max-side", type=int, default=2000, help="downscale inputs larger than this")
    g = ap.add_argument_group("corners")
    g.add_argument("--manual", choices=["never", "fallback", "always"], default="fallback",
                   help="manual corner selection: only on failure (default), always, or never")
    g.add_argument("--corners", help="x1,y1,...,x4,y4 in original pixels (single image only)")
    g = ap.add_argument_group("enhancement")
    g.add_argument("--wb", default="shades_of_gray", choices=["shades_of_gray", "gray_world", "white_patch"])
    g.add_argument("--wb-scope", default="scene", choices=["scene", "card"],
                   help="estimate the illuminant from the whole photo (default) or the card only")
    g.add_argument("--contrast", default="stretch", choices=["stretch", "paper"])
    g.add_argument("--clahe-clip", type=float, default=1.2)
    g.add_argument("--clahe-tiles", type=int, default=8)
    g.add_argument("--sharpen", action="store_true", help="mild unsharp mask (off by default)")
    for stage in ("wb", "shading", "denoise", "clahe"):
        g.add_argument(f"--no-{stage}", action="store_true", help=f"disable the {stage} stage")
    ap.add_argument("--ocr", action="store_true", help="optional: run Tesseract on the enhanced image")
    ap.add_argument("--no-report", action="store_true")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    files = list_images(a.input) if os.path.isdir(a.input) else [a.input]
    if not files:
        sys.exit(f"no images found in {a.input}")
    if a.corners and len(files) > 1:
        sys.exit("--corners only works with a single image")
    corners = parse_corners(a.corners) if a.corners else None
    isp_kwargs = dict(wb=not a.no_wb, flatten=not a.no_shading, denoise=not a.no_denoise,
                      use_clahe=not a.no_clahe, sharpen=a.sharpen, wb_method=a.wb,
                      clahe_clip=a.clahe_clip, clahe_tiles=a.clahe_tiles,
                      wb_scope=a.wb_scope, contrast_mode=a.contrast)
    run_ocr = None
    if a.ocr:
        from rectifier import ocr
        if not ocr.has_tesseract():
            print("[warn] --ocr given but Tesseract is not installed; continuing without OCR")
        else:
            run_ocr = ocr.run_ocr
    os.makedirs(a.out, exist_ok=True)
    records = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            img = load_image(f)
        except (FileNotFoundError, ValueError) as e:
            print(f"[skip] {e}")
            continue
        r = process(img, kind=a.kind, out_width=a.width, corners=corners, manual=a.manual,
                    isp_kwargs=isp_kwargs, max_side=a.max_side)
        text = run_ocr(r["corrected"]) if run_ocr else None
        records.append(save_outputs(name, r, a.out, text))
        print(f"[ok] {name}: corners={r['method']}")
    if records and not a.no_report:
        settings = {k: v for k, v in isp_kwargs.items()}
        settings["kind"] = a.kind
        print("report:", write_report(records, a.out, settings))


if __name__ == "__main__":
    main()
