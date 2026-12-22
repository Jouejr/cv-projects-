"""Word-level evaluation, with segmentation and classification scored SEPARATELY.

For every word image in the benchmark (images/ + labels.csv with file,text
and optionally boxes) this script measures four things:

  A. Segmentation only (classical stage), needs ground-truth boxes:
     glyph precision / recall / F1 at IoU >= 0.5, glyph-count accuracy,
     words perfectly segmented in reading order.
  B. CNN only ("oracle segmentation"): letters are cropped with the
     ground-truth boxes, so segmentation cannot cause errors. Character
     accuracy, precision, recall, F1.
  C. End-to-end: our segmentation + CNN. Character accuracy (unmatched
     letters count as wrong), CER, and the same P/R/F1 on matched glyphs.
  D. Word accuracy: whole word exactly right, for
        oracle segmentation | end-to-end raw | + dot prior | + lexicon

Without a boxes column (e.g. your real photographed words) only C (CER)
and D (except the oracle column) are reported.

Example:
  python eval_words.py --ckpt runs/resnet18/best.pt --bench data/words_synth
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from arabic_ocr.labels import get_label_set, normalize_word
from arabic_ocr.metrics import SegmentationScorer, classification_summary
from arabic_ocr.models import load_checkpoint, pick_device
from arabic_ocr.preprocess import canonicalize, load_gray
from arabic_ocr.reader import WordReader, levenshtein, load_lexicon
from arabic_ocr.segment import segment_word
from arabic_ocr.viz import draw_glyphs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--bench", required=True)
    p.add_argument("--lexicon", default="data/lexicon_ar.txt", help="'' to disable")
    p.add_argument("--binarize", default="sauvola", choices=["otsu", "adaptive", "sauvola"])
    p.add_argument("--denoise", default="median", choices=["none", "median", "gaussian", "bilateral", "nlm"])
    p.add_argument("--split-connected", action="store_true", help="experimental joined-script splitting")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--examples", type=int, default=12, help="annotated images to save")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = pick_device(args.device)
    model, meta = load_checkpoint(args.ckpt, device)
    letters, names = get_label_set(meta["label_set"])
    idx = {c: i for i, c in enumerate(letters)}
    lexicon = load_lexicon(args.lexicon, letters) if args.lexicon else []
    reader = WordReader(model, meta, device, lexicon=lexicon, binarize_method=args.binarize,
                        denoise_method=args.denoise)
    bench = Path(args.bench)
    out = Path(args.out or Path(args.ckpt).parent / f"words_{bench.name}")
    (out / "examples").mkdir(parents=True, exist_ok=True)

    with open(bench / "labels.csv", encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    has_boxes = all(r.get("boxes") for r in items)

    seg = SegmentationScorer(args.iou)
    oracle_t, oracle_p = [], []          # CNN only
    e2e_t, e2e_p = [], []                # matched glyphs, end-to-end (with dot prior)
    e2e_correct = n_letters = 0
    words = {"oracle": 0, "raw": 0, "dot_prior": 0, "lexicon": 0}
    edits = {"raw": 0, "dot_prior": 0, "lexicon": 0}
    rows = []

    for k, r in enumerate(items):
        truth = normalize_word(r["text"], letters)
        gray = load_gray(bench / "images" / r["file"])
        ink = reader.binarize(gray)
        glyphs = segment_word(ink, split_connected=args.split_connected)
        plain = reader.read_glyphs(glyphs, dot_prior=False)
        prior = reader.read_glyphs(glyphs, dot_prior=True)
        n_letters += len(truth)

        for key, pred in (("raw", plain.raw), ("dot_prior", prior.raw), ("lexicon", prior.text)):
            words[key] += pred == truth
            edits[key] += levenshtein(pred, truth)

        oracle_word = ""
        if has_boxes:
            gt = [tuple(b) for b in json.loads(r["boxes"])]
            pairs = seg.add([g.bbox for g in glyphs], gt)
            # B. oracle: crop each ground-truth box from the same binary image
            crops = [canonicalize(ink[y:y + h, x:x + w]) for x, y, w, h in gt]
            o_probs = reader.classify(crops)
            o_pred = o_probs.argmax(1)
            oracle_word = "".join(letters[i] for i in o_pred)
            words["oracle"] += oracle_word == truth
            oracle_t += [idx[c] for c in truth]
            oracle_p += o_pred.tolist()
            # C. end-to-end on matched glyphs
            pred_ids = prior.probs.argmax(1) if len(prior.probs) else []
            for gi, tj, _ in pairs:
                e2e_t.append(idx[truth[tj]])
                e2e_p.append(int(pred_ids[gi]))
                e2e_correct += int(pred_ids[gi]) == idx[truth[tj]]

        rows.append([r["file"], truth, oracle_word, plain.raw, prior.raw, prior.text,
                     len(glyphs), len(truth), f"{prior.confidence:.3f}"])
        if k < args.examples:
            labels = [names[i] for i in prior.probs.argmax(1)]
            cv2.imwrite(str(out / "examples" / r["file"]), draw_glyphs(gray, glyphs, labels))

    n = len(items)
    nc = len(letters)
    report = {
        "words": n,
        "letters": n_letters,
        "mean_word_length": n_letters / n,
        "D_word_accuracy": {
            "oracle_segmentation_cnn_only": words["oracle"] / n if has_boxes else None,
            "end_to_end_raw": words["raw"] / n,
            "end_to_end_dot_prior": words["dot_prior"] / n,
            "end_to_end_dot_prior_lexicon": words["lexicon"] / n if lexicon else None,
        },
        "C_character_error_rate": {k: v / n_letters for k, v in edits.items()},
    }
    if has_boxes:
        oracle = classification_summary(oracle_t, oracle_p, nc)
        report["A_segmentation"] = seg.result()
        report["B_cnn_only_oracle_segmentation"] = oracle
        report["C_end_to_end_characters"] = {
            "char_accuracy_over_all_letters": e2e_correct / n_letters,
            "matched_glyphs": classification_summary(e2e_t, e2e_p, nc),
        }
        # If letters were independent, word accuracy ~ char_acc ** word_length
        lengths = np.array([len(normalize_word(r["text"], letters)) for r in items])
        report["expected_word_acc_from_char_acc"] = float(np.mean(oracle["accuracy"] ** lengths))

    (out / "word_metrics.json").write_text(json.dumps(report, indent=2))
    with open(out / "word_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "truth", "oracle_seg", "raw", "dot_prior", "lexicon",
                    "n_glyphs", "n_letters", "confidence"])
        w.writerows(rows)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"outputs -> {out}")


if __name__ == "__main__":
    main()
