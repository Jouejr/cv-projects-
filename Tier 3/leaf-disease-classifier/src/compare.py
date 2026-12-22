"""Step 6 - kNN baseline vs transfer-learned CNN on the SAME test split.

    python -m src.compare
Reads results/<model>_<split>.json + models/<model>_meta.json, writes results/comparison.md
and results/figures/comparison_per_class_f1.png
"""
import argparse
from pathlib import Path

from .config import CropConfig
from .metrics import load_json
from .visualize import plot_model_comparison

MODELS = [("knn", "knn_meta.json"), ("cnn_frozen", "cnn_frozen_meta.json"), ("cnn_finetuned", "cnn_finetuned_meta.json")]


def fmt_s(s):
    return "-" if s is None else (f"{s:.1f} s" if s < 120 else f"{s / 60:.1f} min")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tomato.json")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--models-dir", default="models")
    a = ap.parse_args(argv)
    rd, md = Path(a.results_dir), Path(a.models_dir)
    cfg = CropConfig(a.config)

    res, meta = {}, {}
    for name, mfile in MODELS:
        if (rd / f"{name}_test.json").exists():
            res[name] = load_json(rd / f"{name}_test.json")
            meta[name] = load_json(md / mfile) if (md / mfile).exists() else {}
    if "knn" not in res or len(res) < 2:
        raise SystemExit("Need results/knn_test.json and at least one CNN result. Run src.evaluate first.")

    test_files = {r["n"] for r in res.values()}
    assert len(test_files) == 1, "models were evaluated on different test sets"
    classes = list(res["knn"]["per_class"])
    L = [f"# kNN baseline vs transfer-learned CNN ({cfg.crop})", "",
         f"Same test split for every model: n = {res['knn']['n']} images, {len(classes)} classes "
         "(leaf-grouped split, no leaf shared with training/validation).", "",
         "## Overall metrics (test)", "",
         "| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |",
         "|---|---|---|---|---|---|"]
    for n, r in res.items():
        L.append(f"| {r['model']} | {r['accuracy']:.4f} | {r['precision_macro']:.4f} | {r['recall_macro']:.4f} "
                 f"| {r['f1_macro']:.4f} | {r['f1_weighted']:.4f} |")
    best_cnn = max((n for n in res if n != "knn"), key=lambda n: res[n]["accuracy"])
    d_acc = res[best_cnn]["accuracy"] - res["knn"]["accuracy"]
    d_f1 = res[best_cnn]["f1_macro"] - res["knn"]["f1_macro"]
    L += ["", f"**Accuracy delta ({best_cnn} - kNN): {100 * d_acc:+.2f} percentage points** "
              f"(macro-F1 delta {100 * d_f1:+.2f} pp).", ""]

    L += ["## Cost", "", "| Model | Training time | Trainable params | Inference latency (ms/img, bs=1, end-to-end) "
          "| Throughput (img/s, batched) | Model file |", "|---|---|---|---|---|---|"]
    for n, r in res.items():
        m = meta.get(n, {})
        tt = m.get("train_time_s", {}).get("total")
        tp = m.get("trainable_params", "-" if n != "knn" else "0 (stores training set)")
        lat = r.get("latency", {}).get("ms_per_image_mean")
        L.append(f"| {r['model']} | {fmt_s(tt)} | {tp if isinstance(tp, str) else f'{tp:,}'} | "
                 f"{'-' if lat is None else f'{lat:.1f}'} | {r['throughput_img_per_s']:.1f} | {r['model_size_mb']:.1f} MB |")
    if "cnn_finetuned" in meta and "cnn_frozen" in meta:
        L.append(f"\nFine-tuning time is on top of the frozen stage "
                 f"(total CNN: {fmt_s(meta['cnn_frozen']['train_time_s']['total'] + meta['cnn_finetuned']['train_time_s']['total'])}).")
    dev = {r.get("hardware", {}).get("device", "?") for r in res.values()}
    L += ["", f"Timing hardware: {', '.join(dev)}. CNN training device: "
              f"{', '.join({m.get('device', '?') for k, m in meta.items() if k != 'knn'})}.", ""]

    L += ["## Per-class F1 (test)", "", "| Class | " + " | ".join(res) + " | Delta (best CNN - kNN) |",
          "|---|" + "---|" * (len(res) + 1)]
    gains = []
    for c in classes:
        vals = [res[n]["per_class"][c]["f1"] for n in res]
        dlt = res[best_cnn]["per_class"][c]["f1"] - res["knn"]["per_class"][c]["f1"]
        gains.append((dlt, c))
        L.append(f"| {cfg.display(c)} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {dlt:+.3f} |")

    L += ["", "## Most frequent confusions (test)", ""]
    for n, r in res.items():
        tc = ", ".join(f"{cfg.display(t['true'])} -> {cfg.display(t['pred'])} ({t['count']})" for t in r["top_confusions"][:3])
        L.append(f"- **{n}**: {tc or 'none'}")

    gen = []
    for split in ("local", "external"):
        for n in res:
            f = rd / f"{n}_{split}.json"
            if f.exists():
                g = load_json(f)
                gen.append((split, n, g))
    if gen:
        L += ["", "## Generalization beyond PlantVillage", "",
              "| Test set | Model | n | Accuracy | F1 (macro) | Drop vs PlantVillage test |", "|---|---|---|---|---|---|"]
        for split, n, g in gen:
            L.append(f"| {split} | {n} | {g['n']} | {g['accuracy']:.4f} | {g['f1_macro']:.4f} | "
                     f"{100 * (res[n]['accuracy'] - g['accuracy']):.1f} pp |")
        L += ["", "Small local sets give wide uncertainty - treat these numbers as indicative only."]

    gains.sort()
    L += ["", "## Automatic observations", "",
          f"- Largest CNN gains over kNN: " + ", ".join(f"{cfg.display(c)} ({d:+.2f})" for d, c in gains[::-1][:3]),
          f"- Smallest gains / losses: " + ", ".join(f"{cfg.display(c)} ({d:+.2f})" for d, c in gains[:2]),
          "- See docs/ANALYSIS.md for the explanation of why the two approaches behave differently.", "",
          "> High accuracy on PlantVillage (lab-style photos, one leaf, plain background) is **not** evidence of "
          "reliable real-world diagnosis. This is an educational image-classification tool."]

    md_text = "\n".join(L)
    (rd / "comparison.md").write_text(md_text)
    plot_model_comparison(res, classes, cfg, rd / "figures" / "comparison_per_class_f1.png")
    print(md_text)


if __name__ == "__main__":
    main()
