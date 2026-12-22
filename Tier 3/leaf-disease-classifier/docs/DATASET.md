# Dataset: sources, licensing, distribution and leakage control

## 1. Sources investigated

| Source | What it is | Licence | Used for | Notes |
|---|---|---|---|---|
| **PlantVillage on Hugging Face**: `mohanty/PlantVillage` (config `color`) | 54,306 lab-style photos of single leaves, 14 crops, 38 classes (Hughes & Salathé 2015; Mohanty et al. 2016) | CC BY-SA 3.0 | **Primary source** for train/val/test | Includes a `leaf_id` field that identifies the physical leaf, which lets us split by leaf with no leakage. |
| PlantVillage on Kaggle: `abdallahalidev/plantvillage-dataset` | The same images as folders (`color/`, `grayscale/`, `segmented/`) | Check the Kaggle page. The original data is CC BY-SA 3.0. | Alternative source (`--source folder`) | No leaf IDs, so near-duplicates are grouped with a perceptual hash instead (see §4). |
| Kaggle "New Plant Diseases Dataset" and other "augmented PlantVillage" copies | PlantVillage with augmentation applied before release (rotated and flipped copies) | Varies | **Not used** | Augmented copies of the same leaf can end up in both train and test, so they inflate the reported accuracy. |
| **PlantDoc** (Singh et al., 2020, arXiv:1911.10317) | About 2,600 real field and web photos, 13 crops, 30 classes | CC BY 4.0 | Optional **external** test set (`--external`) | Busy backgrounds and several leaves per photo. Good for testing generalization, and a much harder task than PlantVillage. |
| **Our own photos** (`data/local/`) | Tomato leaves photographed with our phones in Egypt | Ours | Optional **local** test set (`--local`) | Never used for training or tuning. See [LOCAL_CAPTURE.md](LOCAL_CAPTURE.md). |

**Licence obligations:** PlantVillage is CC BY-SA 3.0, which requires attribution, and adapted *data* must be shared under the same licence. The repository therefore contains **no images**. Users download the data themselves, and we cite the authors here and in the README. The code is MIT-licensed. Don't redistribute model weights trained on PlantVillage without crediting the dataset.

### Citations
- D. P. Hughes, M. Salathé, *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, arXiv:1511.08060, 2015.
- S. P. Mohanty, D. P. Hughes, M. Salathé, *Using Deep Learning for Image-Based Plant Disease Detection*, Frontiers in Plant Science 7:1419, 2016.
- D. Singh et al., *PlantDoc: A Dataset for Visual Plant Disease Detection*, CODS-COMAD 2020, arXiv:1911.10317.

## 2. Classes (tomato)

There are ten classes, defined in `configs/tomato.json`. Each class has a regex that maps the label names used by every source to one canonical name. For example, PlantVillage's `Tomato___Spider_mites Two-spotted_spider_mite` and PlantDoc's `Tomato leaf` (healthy) both map onto our class names.

| Class | Approx. images in full PlantVillage* |
|---|---|
| Bacterial spot | 2,127 |
| Early blight | 1,000 |
| Late blight | 1,909 |
| Leaf mold | 952 |
| Septoria leaf spot | 1,771 |
| Spider mites | 1,676 |
| Target spot | 1,404 |
| Yellow leaf curl virus | 5,357 |
| Mosaic virus | 373 |
| Healthy | 1,591 |
| **Total** | **≈18,160** |

\*These are reference figures for the original release. `prepare_data.py` writes the **actual** counts to `data/splits/dataset_stats.json` and `results/figures/class_distribution.png`. Paste those into the report.

**Imbalance:** the largest class is about 14 times the smallest (Yellow leaf curl virus vs Mosaic virus). We handle this in four ways:
1. Each class is capped at `max_per_class` (default 1000). The cap samples whole leaves, so leaf groups stay intact.
2. We report **macro**-averaged precision, recall and F1, so small classes count as much as large ones.
3. Splits are stratified, so every class appears in every split.
4. The CNN has an optional `--class-weights` flag.

## 3. Preprocessing

| | Classical kNN | CNN |
|---|---|---|
| Resize | 256×256 (INTER_AREA) | 256 → centre-crop 224 |
| Leaf segmentation | HSV saturation + Otsu threshold, then the largest connected component. Falls back to the full frame if this fails. | None (the network learns where the leaf is) |
| Normalisation | StandardScaler fitted on train+val | ImageNet mean/std |
| Augmentation | None | Random resized crop, flips, ±25° rotation, colour jitter (training only) |

Inference applies **exactly the same** evaluation transform as training. The checkpoint records which model and preprocessing it uses (`src/infer.py`).

## 4. Splitting without leakage

- Proportions are 70 / 15 / 15 (train / val / test). In practice they come out at about 71 / 14 / 14 because whole groups have to stay together.
- **`StratifiedGroupKFold`**: every image belongs to a **group**, and a group never appears in more than one split.
  - With `--source hf`, the group is PlantVillage's `leaf_id` (the physical leaf).
  - With `--source folder`, the group is a 64-bit difference hash (dHash). Identical, re-encoded or resized copies share a hash and are grouped together. This is weaker than true leaf IDs, because rotated copies are *not* caught. That is why the HF source is preferred.
- **Automatic check:** `leakage_report()` stops the run if any group *or any byte-identical file (MD5)* is shared between train, val, test, local or external.
- The test set is used **once**, by `src.evaluate`. All tuning (kNN `k`, distance metric and weighting; CNN early stopping) uses the validation split only.
- The random seed (default 42) is saved in `dataset_stats.json`, so the same splits can be rebuilt.

## 5. Adding another Egyptian crop

Copy `configs/tomato.json` to, for example, `configs/potato.json`. Set `crop` and `crop_keyword` and list its classes with regex patterns. Then run every step with `--config configs/potato.json`. PlantVillage already covers potato, pepper, corn, grape and others. Date palm isn't in PlantVillage, so it needs a separate dataset loaded through `--source folder`.
