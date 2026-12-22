# Egyptian Crop Leaf-Disease Classifier 🍅

**CSE381 Computer Vision, Project 13 (Capstone)**

This project classifies common crop leaf diseases from photos. It starts with **tomato**, and the config-driven design lets more Egyptian crops be added later. It compares a **classical colour/texture + kNN baseline** against a **transfer-learned CNN** (MobileNetV2 with a frozen ImageNet backbone and a new head, plus an optional fine-tuning stage), evaluated on the **same leaf-grouped test split**.

> ⚠️ **Disclaimer:** this is an **educational image-classification tool, not a definitive agricultural diagnosis system.** High accuracy on PlantVillage, which consists of lab-style photos of single leaves on plain backgrounds, does not show that it works on real farms. Always confirm a suspected disease with an agronomist or agricultural extension officer.

---

## Pipeline

```
                 PlantVillage (HF, leaf_id)  ──►  prepare_data.py  ──►  train / val / test  (grouped by leaf, stratified,
                 own phone photos (local)  ─┐        │                  leakage check: 0 shared leaves, 0 identical files)
                 PlantDoc field photos ─────┴──► local.csv / external.csv  (test only)
                                                     │
            ┌────────────────────────────────────────┴────────────────────────────────────────┐
   CLASSICAL BASELINE (Week 11)                                         TRANSFER LEARNING (Week 12)
   resize 256 → leaf mask (HSV-S + Otsu)                                resize 256 → crop 224 → ImageNet norm
   colour: HSV hist, Lab stats, green/yellow/brown ratios               MobileNetV2 backbone (FROZEN, BN stats frozen)
   texture: LBP ×2 scales, GLCM                                         + new head: Dropout → Linear(10)
   StandardScaler → kNN (k, weights, metric tuned on val)               stage 2 (optional): fine-tune last N blocks, low LR
            └────────────────────────────────────────┬────────────────────────────────────────┘
                     evaluate.py (same test split, same metrics, same timing)  ──►  compare.py
                     infer.py (single / batch)  ──►  Gradio app on Hugging Face Spaces
```

## Repository structure

```
configs/tomato.json        classes, label-mapping regexes, display names, notes (one file per crop)
src/
  config.py                crop config loader + label normalisation
  data_sources.py          Hugging Face export (leaf_id) / folder scan (dHash groups)
  splits.py                StratifiedGroupKFold split + leakage report
  prepare_data.py          STEP 1: splits, stats, distribution figures
  features.py              colour + texture features (81-D)
  baseline_knn.py          STEP 2: kNN tuning on val, save model
  cnn.py                   backbone/head, freezing, fine-tuning helpers, transforms
  train_cnn.py             STEP 3: frozen stage / fine-tune stage, save weights
  infer.py                 STEP 4: single + batch inference, CSV + image grid
  evaluate.py              STEP 5: metrics, confusion matrix, prediction & error grids, timing
  compare.py               STEP 6: kNN vs CNN report (results/comparison.md)
  visualize.py             all figures
  metrics.py               accuracy, precision, recall, F1, per-class, confusions
app/                       Gradio demo + Hugging Face Space config
scripts/                   run_all.sh, build_space.sh, download_kaggle.sh
tests/                     unit tests + offline end-to-end test (synthetic images)
notebooks/                 colab_quickstart.ipynb (GPU training)
docs/                      DATASET.md · ANALYSIS.md · LOCAL_CAPTURE.md
MODEL_CARD.md
```

## Setup

```bash
git clone https://github.com/<your-user>/leaf-disease-classifier.git
cd leaf-disease-classifier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                                        # 15 tests, offline, ~20 s
```

To train the CNN on a GPU for free, use `notebooks/colab_quickstart.ipynb` (Runtime → GPU).

## Usage

```bash
# 1. Data: downloads PlantVillage from Hugging Face, keeps tomato, splits by leaf
python -m src.prepare_data --config configs/tomato.json --source hf \
       [--local data/local] [--external data/external]

# 2. Classical baseline
python -m src.baseline_knn

# 3. Transfer learning: frozen backbone, then optional fine-tuning
python -m src.train_cnn --arch mobilenet_v2 --epochs 10
python -m src.train_cnn --stage finetune --finetune-blocks 3 --epochs 8

# 4. Evaluate every model on the same test split
python -m src.evaluate --ckpt models/knn.joblib       --name knn
python -m src.evaluate --ckpt models/cnn_frozen.pt    --name cnn_frozen
python -m src.evaluate --ckpt models/cnn_finetuned.pt --name cnn_finetuned
python -m src.evaluate --ckpt models/cnn_finetuned.pt --name cnn_finetuned --split local   # generalization

# 5. Compare
python -m src.compare                       # → results/comparison.md

# 6. Inference on new photos: a single file, a folder or a glob (batch)
python -m src.infer my_leaf.jpg
python -m src.infer photos/ --ckpt models/cnn_finetuned.pt --out results/predictions.csv \
       --grid results/figures/my_predictions.png
```

Or run everything at once: `bash scripts/run_all.sh --finetune`

Alternative data source (the Kaggle folder copy): `bash scripts/download_kaggle.sh`, then
`python -m src.prepare_data --source folder --src "data/raw/plantvillage dataset/color"`.

## Outputs

| File | Content |
|---|---|
| `data/splits/{train,val,test,local,external}.csv`, `dataset_stats.json` | Reproducible splits, class counts, leakage-check result |
| `models/knn.joblib`, `cnn_frozen.pt`, `cnn_finetuned.pt` (+ `*_meta.json`) | Saved models, training times, tuning grid, training history |
| `results/<model>_<split>.json`, `*_per_class.csv` | Accuracy, precision, recall, F1 (macro and weighted), per-class scores, confusion matrix, latency |
| `results/comparison.md` | Side-by-side table, accuracy delta, cost, per-class F1, top confusions, generalization |
| `results/figures/` | Class distribution, sample images, confusion matrices, prediction grids, misclassified examples, training curves, per-class F1 comparison |

## Results

> Fill this in from `results/comparison.md` after training. Don't copy numbers from papers.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Train time | Latency (ms/img) |
|---|---|---|---|---|---|---|
| kNN (colour + texture) | | | | | | |
| MobileNetV2, frozen + head | | | | | | |
| MobileNetV2, fine-tuned | | | | | | |
| **Accuracy delta (best CNN − kNN)** | | | | | | |

| Generalization | kNN | CNN |
|---|---|---|
| PlantVillage test | | |
| Own phone photos (local, n = …) | | |
| PlantDoc field photos (external, n = …) | | |

The explanation of why the CNN behaves differently is in [docs/ANALYSIS.md](docs/ANALYSIS.md). In short: hand-crafted global colour and texture statistics can't separate diseases that all look like "brown spots on green" (early blight, target spot, septoria), while convolutional features keep lesion shape and spatial structure.

## Data and leakage control

Full details are in [docs/DATASET.md](docs/DATASET.md): sources, licences, class distribution, preprocessing, and how to add a crop.
- Splits are grouped by **physical leaf** (`leaf_id`), so no leaf appears in both train and test.
- The run **fails automatically** if any leaf or byte-identical file is shared between splits.
- All tuning uses the validation split, and the test split is used once.
- Pre-augmented "PlantVillage" copies are deliberately avoided, because they leak.

## Hugging Face Spaces demo (stretch goal)

```bash
python app/app.py                 # local test at http://127.0.0.1:7860
bash scripts/build_space.sh       # creates ./space; push it to a free Gradio Space
```
Upload a leaf photo to get the top-3 classes with confidence, a short note on the class, a warning to retake the photo when confidence is low, and the disclaimer.

Live demo: `https://huggingface.co/spaces/<your-user>/leaf-disease-classifier`

## Timeline (2–3 people, ~6–8 weeks)

| Week | Work |
|---|---|
| 8 | Data investigation, `prepare_data`, start capturing local leaves |
| 9–10 | Leaf segmentation and feature engineering |
| 11 | kNN baseline: tuning and evaluation |
| 12 | MobileNetV2 frozen training, then fine-tuning |
| 13 | Comparison, error analysis, local and PlantDoc generalization tests |
| 14 | HF Spaces demo, report, presentation |

## Credits

- PlantVillage: Hughes & Salathé (2015); Mohanty, Hughes & Salathé (2016). CC BY-SA 3.0.
- PlantDoc: Singh et al. (2020). CC BY 4.0.
- MobileNetV2: Sandler et al. (2018), ImageNet weights from torchvision.

Code: MIT licence (see `LICENSE`). Datasets keep their own licences.
