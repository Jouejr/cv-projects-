# Data

Datasets are not committed to this repo (see `.gitignore`). For formats, labels, licensing and the split policy, see [`../docs/DATASETS.md`](../docs/DATASETS.md).

```
data/
  ahcd/                     csvTrainImages 13440x1024.csv, csvTrainLabel 13440x1.csv,
                            csvTestImages 3360x1024.csv,  csvTestLabel 3360x1.csv
  hijja/                    X_train.csv, y_train.csv, X_test.csv, y_test.csv  (from CSV.zip)
  captured/test/<letter>/   your own letter crops (made by capture_sheet.py)
  words_synth/              made by make_word_benchmark.py
  words_real/images/ + labels.csv   your photographed words (file,text)
  lexicon_ar.txt            word list for the lexicon corrector
```

## AHCD

```bash
pip install kaggle               # needs ~/.kaggle/kaggle.json
kaggle datasets download -d mloey1/ahcd1 -p data/ahcd --unzip
```

You can also download it from https://github.com/mloey/Arabic-Handwritten-Characters-Dataset.

## Hijja

Download `CSV.zip` from https://github.com/israksu/Hijja2 and unzip it into `data/hijja/`.

To train on both datasets at once, use `--dataset combined --data-dir data`.

## Lexicon

`lexicon_ar.txt` has one word per line. Add any words you plan to photograph for the demo.
