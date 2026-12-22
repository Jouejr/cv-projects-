# Evaluation protocol

The system has two stages that can fail in different ways:

1. **Classical stage:** preprocessing and segmentation. It decides *where* the letters are.
2. **CNN stage:** classification. It decides *which* letter each piece is.

Each stage is measured on its own, then the two are measured together.

## 1. CNN only: `evaluate.py`

The CNN is run on the dataset's own test crops, one clean character per image, so segmentation cannot cause errors.

| Metric | Meaning |
|---|---|
| Accuracy | correct predictions ÷ test images |
| Precision (per class) | of all images predicted as letter *c*, the share that really are *c* |
| Recall (per class) | of all images of letter *c*, the share predicted as *c* |
| F1 (per class) | 2PR / (P + R) |
| Macro P/R/F1 | unweighted mean over classes: every letter counts equally |
| Weighted P/R/F1 | mean weighted by class support |
| Top-3 accuracy | the true letter is among the 3 highest scores |
| Confusion matrix | `confusion_matrix.png`, row-normalised; `top_confusions.txt` lists the worst pairs |
| Per-class | `per_class.csv`, `per_class_f1.png`, `classification_report.txt` |

Run it on the official test split, then again on your own captured letters (`--dataset folder`). The gap between the two numbers is the domain gap between scanned dataset images and phone photos.

## 2. Segmentation only: `eval_words.py`, section A

The synthetic word benchmark (`make_word_benchmark.py`) stores the true box of every letter. The segmenter's boxes are matched one-to-one to the true boxes at IoU ≥ 0.5, and these are reported:

- **Glyph precision:** matched predicted glyphs ÷ all predicted glyphs. Low precision means over-segmentation, such as a dot split off as its own glyph.
- **Glyph recall:** matched true letters ÷ all true letters. Low recall means under-segmentation (merged letters) or lost letters.
- **Glyph F1.**
- **Words with the correct glyph count.**
- **Words perfectly segmented in reading order:** every letter matched, in the right right-to-left position.

No CNN is involved in these numbers.

## 3. CNN with oracle segmentation: section B

Each letter is cropped from the word image with its **true** box and classified. This repeats the CNN-only test in the word setting: the same lighting, noise and binarization as the word images, but perfect segmentation. Accuracy and macro/weighted precision, recall and F1 are reported.

## 4. End to end: section C

The segmenter's glyphs go into the CNN, with the dot prior applied.

- **Character accuracy over all letters:** a letter the segmenter missed counts as wrong.
- **Precision, recall and F1** on the matched glyphs.
- **CER:** character error rate, the edit distance between the predicted word and the truth divided by the number of letters. CER also counts insertions and deletions caused by segmentation errors.

## 5. Word accuracy: section D

A word is correct only if **every** letter is correct and there are no extra or missing letters. Four variants are reported:

| Variant | What it isolates |
|---|---|
| Oracle segmentation + CNN | ceiling set by the classifier alone |
| End-to-end, raw | the real pipeline |
| + dot prior | effect of the segmentation-based dot rule |
| + lexicon | effect of correcting to known words (closed vocabulary) |

## Character-level vs word-level accuracy

These are different numbers and should never be reported as if they were the same.

**Errors compound.** If each letter is right with probability *p* and errors were independent, a word of *L* letters is fully right with probability about *p^L*.

| char acc *p* | L = 3 | L = 4 | L = 5 | L = 6 |
|---|---|---|---|---|
| 0.99 | 0.970 | 0.961 | 0.951 | 0.941 |
| 0.97 | 0.913 | 0.885 | 0.859 | 0.833 |
| 0.95 | 0.857 | 0.815 | 0.774 | 0.735 |
| 0.90 | 0.729 | 0.656 | 0.590 | 0.531 |

`eval_words.py` prints `expected_word_acc_from_char_acc`, which applies this formula to the benchmark's real word lengths, so you can compare it with the measured word accuracy.

**Segmentation adds errors** that the character test never sees. A word with 97% character accuracy and 90% correct segmentation will come out well below 0.97^L.

**A lexicon pushes word accuracy back up**, because it picks the closest known word. That only works for words in the list. Report raw and lexicon numbers separately, and say how big the lexicon is (`lexicon_size`).

**A 97% "character accuracy" does not mean the system reads 97% of words.** On 5-letter words it is closer to 86% even before segmentation errors.

## The real-world test

The synthetic benchmark controls everything except handwriting style. For the report, also photograph about 30–50 words written with separated letters:

1. Put the photos in `data/words_real/images/` and list them in `labels.csv` with the columns `file,text`.
2. Run `eval_words.py --bench data/words_real`.

Without true boxes, only sections C (CER) and D (word accuracy, except the oracle variant) are reported.
