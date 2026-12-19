"""Visual processing report.

save_outputs()  writes every stage of one image to <out>/<name>/ plus a
                comparison strip (original | rectified | enhanced).
write_report()  builds <out>/report.html: a summary table for the whole batch
                and, per image, the stage gallery, a white-balance before/after
                pair and no-reference metrics for original / rectified / enhanced.
"""
import datetime
import html
import os

import cv2
import numpy as np

from .metrics import no_reference
from .pipeline import draw_quad


def _fit(img, h):
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h),
                      interpolation=cv2.INTER_AREA)


def strip(images, labels, h=320):
    tiles = []
    for im, lab in zip(images, labels):
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        t = _fit(im, h)
        bar = np.full((32, t.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, lab, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
        tiles.append(np.vstack([bar, t]))
        tiles.append(np.full((h + 32, 6, 3), 255, np.uint8))
    return np.hstack(tiles[:-1])


def save_outputs(name, r, out_dir, ocr_text=None):
    """Write all outputs for one image. Returns a record for the report."""
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    files = {
        "detected": draw_quad(r["input"], r["quad"]),
        "rectified": r["warped"],
        "enhanced": r["corrected"],
        "binary": r["binary"],
    }
    for k, v in r["stages"].items():
        files["stage_" + k] = v
    paths = {}
    for k, v in files.items():
        ext = ".png" if k == "binary" else ".jpg"
        p = os.path.join(d, k + ext)
        cv2.imwrite(p, v, [cv2.IMWRITE_JPEG_QUALITY, 92] if ext == ".jpg" else [])
        paths[k] = os.path.relpath(p, out_dir)
    comp = strip([files["detected"], r["warped"], r["corrected"]],
                 ["original + corners", "rectified", "enhanced"])
    cp = os.path.join(d, "comparison.jpg")
    cv2.imwrite(cp, comp, [cv2.IMWRITE_JPEG_QUALITY, 90])
    paths["comparison"] = os.path.relpath(cp, out_dir)
    if "1_white_balance" in r["stages"]:
        wb = strip([r["warped"], r["stages"]["1_white_balance"]], ["before WB", "after WB"])
        wp = os.path.join(d, "white_balance_compare.jpg")
        cv2.imwrite(wp, wb, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths["wb_compare"] = os.path.relpath(wp, out_dir)
    if ocr_text is not None:
        with open(os.path.join(d, "ocr.txt"), "w", encoding="utf-8") as fh:
            fh.write(ocr_text)
    return {"name": name, "method": r["method"], "paths": paths,
            "metrics": {"original": no_reference(r["input"]),
                        "rectified": no_reference(r["warped"]),
                        "enhanced": no_reference(r["corrected"])},
            "ocr": ocr_text}


CSS = """body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:24px;color:#222;max-width:1300px}
h1{margin-bottom:0}.sub{color:#666;margin-top:4px}table{border-collapse:collapse;margin:10px 0}
td,th{border:1px solid #ddd;padding:5px 9px;font-size:14px;text-align:right}th{background:#f3f3f3}
td:first-child,th:first-child{text-align:left}.card{border:1px solid #e3e3e3;border-radius:8px;
padding:14px 18px;margin:22px 0}.gal{display:flex;flex-wrap:wrap;gap:10px}.gal figure{margin:0}
.gal img{height:170px;border:1px solid #ccc}figcaption{font-size:12px;color:#555}
img.wide{max-width:100%;border:1px solid #ccc}.bad{color:#b00}.good{color:#070}pre{background:#f7f7f7;padding:8px}"""

METRIC_HELP = {
    "local_contrast": "mean local RMS contrast of L*, 31 px windows (higher = more detail contrast)",
    "illumination_std": "std of large-scale light field (lower = more even lighting)",
    "text_separability": "Fisher ratio text vs background (higher = more readable)",
    "sharpness": "variance of Laplacian (higher = crisper; very high can mean noise)",
}


def write_report(records, out_dir, settings):
    rows = []
    for r in records:
        m = r["metrics"]
        cls = "good" if r["method"] in ("auto", "manual", "given") else "bad"
        rows.append(
            f"<tr><td><a href='#{html.escape(r['name'])}'>{html.escape(r['name'])}</a></td>"
            f"<td class='{cls}'>{r['method']}</td>"
            f"<td>{m['original']['illumination_std']}</td><td>{m['enhanced']['illumination_std']}</td>"
            f"<td>{m['rectified']['text_separability']}</td><td>{m['enhanced']['text_separability']}</td>"
            f"<td>{m['rectified']['local_contrast']}</td><td>{m['enhanced']['local_contrast']}</td></tr>")
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Processing report</title>"
             f"<style>{CSS}</style></head><body>",
             "<h1>Pilgrim ID &amp; Luggage-Tag Rectifier - processing report</h1>",
             f"<p class='sub'>{len(records)} image(s) - generated {datetime.datetime.now():%Y-%m-%d %H:%M}"
             f" - settings: {html.escape(str(settings))}</p>",
             "<h2>Summary</h2><table><tr><th>Image</th><th>Corners</th>"
             "<th>Light std (orig)</th><th>Light std (enh)</th>"
             "<th>Text sep. (rect)</th><th>Text sep. (enh)</th>"
             "<th>Local contrast (rect)</th><th>Local contrast (enh)</th></tr>",
             *rows, "</table>",
             "<p class='sub'>Corners: <b>auto</b> detected, <b>manual</b> clicked, <b>given</b> from CLI, "
             "<b>full_frame</b> = detection failed and no manual input.</p>"]
    for r in records:
        p = r["paths"]
        gal = "".join(f"<figure><img src='{p[k]}'><figcaption>{k.replace('stage_', '')}</figcaption></figure>"
                      for k in ["detected", "rectified"] + sorted(k for k in p if k.startswith("stage_"))
                      + ["binary"] if k in p)
        mt = "<table><tr><th>Metric</th><th>Original</th><th>Rectified</th><th>Enhanced</th></tr>"
        for k, helptext in METRIC_HELP.items():
            mt += (f"<tr><td title='{helptext}'>{k}</td>"
                   + "".join(f"<td>{r['metrics'][s][k]}</td>" for s in ("original", "rectified", "enhanced"))
                   + "</tr>")
        mt += "</table>"
        wb = (f"<h4>White balance: before / after</h4><img class='wide' src='{p['wb_compare']}'>"
              if "wb_compare" in p else "")
        ocr = (f"<h4>OCR (Tesseract)</h4><pre>{html.escape(r['ocr'])}</pre>" if r.get("ocr") else "")
        parts.append(f"<div class='card' id='{html.escape(r['name'])}'><h3>{html.escape(r['name'])}"
                     f" <small>({r['method']})</small></h3>"
                     f"<img class='wide' src='{p['comparison']}'><h4>All stages</h4>"
                     f"<div class='gal'>{gal}</div>{wb}<h4>Metrics</h4>{mt}{ocr}</div>")
    parts.append("<p class='sub'>Metric definitions: " + "; ".join(
        f"<b>{k}</b> - {v}" for k, v in METRIC_HELP.items()) + "</p></body></html>")
    path = os.path.join(out_dir, "report.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    return path
