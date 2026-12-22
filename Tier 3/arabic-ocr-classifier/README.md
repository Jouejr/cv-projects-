# Arabic OCR Character & Word Classifier

CSE381 Computer Vision, catalog project #14.

The system recognises **isolated** Arabic characters, handwritten or printed. It combines classical image processing (denoising, binarization, morphology, connected components) with a transfer-learned CNN. On top of that sits a basic **word reader** for words written with separated letters.

> **Scope.** This is a character classifier with a basic word reader, **not a full Arabic OCR system**. It does not read normal joined (cursive) handwriting reliably. `docs/DESIGN.md` explains why and what would be needed.

## Pipeline

```mermaid
flowchart LR
    A[Image] --> B[Grayscale]
    B --> C[Denoise: median / bilateral / NLM]
    C --> D[Binarize: Sauvola / Otsu / adaptive]
    D --> E[Morphology: 2x2 closing]
    E --> F[Remove specks, size-relative]
    F --> G[Lines: projection profile]
    G --> H[Connected components]
    H --> I[Attach dots and hamza to letter bodies]
    I --> J[Order right to left, split words by gaps]
    J --> K[Canonical 32x32 crop]
    K --> L[ResNet-18, ImageNet pretrained, new head]
    L --> M[Dot-position prior]
    M --> N[Letters in reading order]
    N --> O[Optional lexicon correction]
```

## How the design handles the Arabic script

| Challenge | What the code does |
|---|---|
| Dots and hamza are separate components | Small marks, and marks sitting inside a larger body, are grouped with the body they overlap. Speck removal and morphology are tuned so dots survive. |
| Letters that differ only in dots (ب ت ث, ح ج خ, س ش, …) | **Dot-position prior.** Segmentation records whether marks lie above or below the body and down-weights letters that cannot have marks there. Word accuracy is reported with and without it. |
| Letter shape changes with position | The classifier learns letter identity. `--dataset combined` adds Hijja, which contains every positional form under one label. The default reader expects separated letters (close to isolated forms). |
| Letters join inside words | Connected components give parts of words. An **experimental** baseline-cut splitter (`--split-connected`) cuts joined letters, and its limits are documented. |
| Right-to-left reading | Glyphs are ordered right to left, lines top to bottom, and words are split by gap statistics. Output is logical-order Unicode. |
| Diacritics and letter variants | Text is normalised: tashkeel removed, أ إ آ → ا, ة → ه, ى → ي. |

Details: [`docs/DESIGN.md`](docs/DESIGN.md).

## Repository layout

```
arabic_ocr/
  labels.py       28 AHCD / 29 Hijja classes, Arabic text normalisation
  preprocess.py   grayscale, denoise, binarize, morphology, cleanup, canonical 32x32, run_pipeline()
  segment.py      connected components, dot grouping, RTL order, lines, words, cursive splitting
  dots.py         dot-position prior (above / below marks per letter)
  data.py         AHCD / Hijja / combined / npz / folder loaders, stratified split, augmentation
  leakage.py      exact (MD5) and near-duplicate (dHash) checks across splits
  models.py       ResNet-18 / MobileNet-V3 / EfficientNet-B0 transfer models, SmallCNN baseline
  engine.py       training and evaluation loops
  metrics.py      P/R/F1 summaries, IoU box matching, segmentation scorer
  reader.py       WordReader: segmentation -> CNN -> dot prior -> lexicon
  viz.py          curves, confusion matrix, per-class bars, grids, annotated boxes
check_leakage.py        leakage report for train / val / test
train.py                two-stage transfer learning, saves best.pt / last.pt
evaluate.py             CNN-only metrics: accuracy, P/R/F1, confusion matrix, per class
predict.py              batch prediction: class + confidence + processed-image grid + stage figures
read_word.py            demo: read a character, word or page photo
make_word_benchmark.py  word images from held-out test letters, with true boxes
eval_words.py           segmentation vs CNN vs end-to-end vs word accuracy
capture_sheet.py        photo of a handwritten alphabet sheet -> labelled test set
make_printed_dataset.py printed-character dataset from fonts
docs/                   DATASETS.md, DESIGN.md, EVALUATION.md
tests/                  15 unit tests (no download needed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

## Data

| Dataset | Classes | Size | Split | Get it |
|---|---|---|---|---|
| AHCD | 28 | 16,800 (60 adults) | official, writer-disjoint | `kaggle datasets download -d mloey1/ahcd1 -p data/ahcd --unzip` |
| Hijja | 29 (+ hamza) | 47,434 (591 children) | official (writer split not documented) | `CSV.zip` from github.com/israksu/Hijja2 into `data/hijja/` |

Formats, label order, **licensing** and the leakage policy are in [`docs/DATASETS.md`](docs/DATASETS.md). Neither dataset is redistributed here.

## Usage

```bash
# 0. Check the splits for leakage (val is carved from train; test is never touched)
python check_leakage.py --dataset ahcd --data-dir data/ahcd

# 1. Train: head only for 2 epochs, then full fine-tune with backbone LR x0.1
python train.py --dataset ahcd --data-dir data/ahcd --arch resnet18 --epochs 15 --dedup --out runs/resnet18
#    Variants for the comparison table
python train.py --dataset ahcd --data-dir data/ahcd --arch smallcnn --epochs 25 --out runs/smallcnn
python train.py --dataset ahcd --data-dir data/ahcd --arch resnet18 --no-pretrained --out runs/resnet18_scratch
python train.py --dataset combined --data-dir data --arch resnet18 --out runs/resnet18_combined

# 2. CNN-only evaluation on the official test split, then on your own letters
python evaluate.py --ckpt runs/resnet18/best.pt --dataset ahcd --data-dir data/ahcd
python capture_sheet.py --image photos/sheet1.jpg --out data/captured/test --writer youssef
python evaluate.py --ckpt runs/resnet18/best.pt --dataset folder --data-dir data/captured

# 3. Batch prediction with confidence and processed-image visualisation
python predict.py --ckpt runs/resnet18/best.pt --inputs photos/letters/ --topk 3 --stages 3

# 4. Word reader: segmentation, CNN and words evaluated separately
python make_word_benchmark.py --dataset ahcd --data-dir data/ahcd --out data/words_synth
python eval_words.py --ckpt runs/resnet18/best.pt --bench data/words_synth
python eval_words.py --ckpt runs/resnet18/best.pt --bench data/words_real     # your photos

# 5. Demo
python read_word.py --ckpt runs/resnet18/best.pt --image photos/word.jpg
python read_word.py --ckpt runs/resnet18/best.pt --image photos/page.jpg --mode page
```

`train.py` saves `samples.png`, `split.json`, `config.json`, `history.json`, `curves.png`, `best.pt` and `last.pt`.

## Evaluation

The classical stage and the CNN stage are scored **separately**, then together. Full definitions are in [`docs/EVALUATION.md`](docs/EVALUATION.md).

| Section | Script | What it measures |
|---|---|---|
| CNN only | `evaluate.py` | Accuracy, macro and weighted precision, recall and F1, top-3, confusion matrix, per-class table and plot, on clean dataset crops |
| A. Segmentation only | `eval_words.py` | Glyph precision, recall and F1 at IoU ≥ 0.5 against true boxes; correct glyph count; perfect order |
| B. CNN, oracle segmentation | `eval_words.py` | P/R/F1 on letters cropped with true boxes from the word images |
| C. End to end | `eval_words.py` | Character accuracy over all letters, P/R/F1 on matched glyphs, CER |
| D. Word accuracy | `eval_words.py` | Oracle / raw / + dot prior / + lexicon |

**Character-level vs word-level accuracy.** A word is right only if every one of its letters is right and none are missing or extra.

- **Errors compound.** With character accuracy *p*, a word of *L* letters is right with probability about *p^L*. For example, 97% per letter gives about 86% on 5-letter words, before any segmentation errors.
- **Report both numbers.** Character accuracy describes the classifier. Word accuracy describes the reading system.
- **Lexicon numbers are separate.** Words corrected with the lexicon only count for words in the list.

## Results

Fill these in after training on real data. Do not reuse the smoke-test numbers below.

**CNN only (official test split)**

| Model | Pretrained | Accuracy | Macro P | Macro R | Macro F1 | Top-3 | Captured letters acc |
|---|---|---|---|---|---|---|---|
| SmallCNN | no | | | | | | |
| ResNet-18 | no | | | | | | |
| ResNet-18 | ImageNet | | | | | | |
| ResNet-18 (AHCD + Hijja) | ImageNet | | | | | | |

**Word reader (synthetic words from AHCD test letters)**

| Seg. F1 | Perfect seg. | CNN-only char acc | E2E char acc | CER | Word acc: oracle | raw | + dot prior | + lexicon |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

**Pipeline smoke test.** I ran this with a SmallCNN trained for 6 CPU epochs on font-rendered *printed* letters (DejaVu fonts), *not* handwriting. It shows only that the pipeline runs end to end:

- segmentation glyph F1 1.00;
- word accuracy 98.1% raw, 99.0% with the dot prior, 100% with the lexicon (310 words).

## Limitations

- The reader expects letters written separately. Joined handwriting needs `--split-connected`, which is experimental and over-segments letters such as س and ش (see `docs/DESIGN.md`).
- AHCD has isolated forms only. Use `--dataset combined` (with Hijja) if you split joined words.
- Dots that touch the letter body or a neighbouring letter can be grouped wrongly. The dot prior never penalises a missing dot for this reason.
- The validation set shares writers with train (no writer IDs are available), so report **test** numbers.
- A real Arabic OCR system would use a sequence model (CRNN + CTC) trained on word or line datasets such as KHATT or IFN/ENIT.

## Author

Youssef Yasser Salah, CSE Department, Faculty of Engineering, MSA University
