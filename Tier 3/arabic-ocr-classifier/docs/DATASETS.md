# Datasets: formats, labels, licensing and splits

## Summary

| | AHCD | Hijja |
|---|---|---|
| Full name | Arabic Handwritten Characters Dataset | Hijja (handwritten Arabic letters, children) |
| Authors | El-Sawy, Loey, El-Bakry (2017) | Altwaijry, Al-Turaiki et al. (2020) |
| Writers | 60 adults, aged 19–40 | 591 school children, aged 7–12 (Riyadh) |
| Samples | 16,800 | 47,434 |
| Official split | 13,440 train / 3,360 test (480 / 120 per class) | 37,933 train / 9,501 test |
| Writer-disjoint split | **Yes** (the authors say train and test writers are exclusive) | Not documented |
| Classes | 28 (alef … yeh) | 29 (alef … yeh, plus hamza ء) |
| Letter forms | Isolated forms only (each writer wrote alef→yeh 10 times) | All positional forms, stored per letter. The CSV labels give only the letter, not the form |
| Image | 32×32 grayscale, white ink on black | 32×32 grayscale |
| Where | Kaggle `mloey1/ahcd1`, GitHub `mloey/Arabic-Handwritten-Characters-Dataset` | GitHub `israksu/Hijja2` (CSV.zip) |
| License | No license on the authors' GitHub page. Some mirrors (e.g. Hugging Face) list ODbL | No license stated |

## File formats and how the loaders read them

### AHCD (`--dataset ahcd`)

```
csvTrainImages 13440x1024.csv   13440 rows x 1024 pixel values (0..255), no header
csvTrainLabel 13440x1.csv       13440 labels, 1..28
csvTestImages 3360x1024.csv
csvTestLabel 3360x1.csv
```

- **Pixel order:** each row is a 32×32 image stored column by column, so `load_ahcd` reshapes it and transposes it.
- **Labels:** labels 1..28 follow alphabetical order (ا ب ت … ي) and become 0..27. `AHCD_LETTERS` in `arabic_ocr/labels.py` gives the mapping.
- **Check before training:** `train.py` writes `samples.png` with one image per class, so you can confirm the orientation and labels.

### Hijja (`--dataset hijja`)

The authors' `CSV.zip` holds `X_train.csv`, `y_train.csv`, `X_test.csv` and `y_test.csv`.

- **Images:** each X row is one image. The loader works out the image size from the number of columns, resizes to 32×32 if needed, and accepts pixel values in 0..1 or 0..255.
- **Labels:** labels 1..29 (alef … yeh, then hamza) become 0..28.
- **Other layouts:** a single `train.csv` / `test.csv` with the label in column 0 also works.
- **Positional forms:** the raw image folders are organised by letter and then by form, but the CSV labels only give the letter. A model trained on Hijja therefore learns that, for example, initial ب and final ب are the same class. That is useful for the word reader (see `docs/DESIGN.md`).

### Combined (`--dataset combined`)

This loads `data/ahcd` and `data/hijja` together with the 29-class label set. AHCD's 28 labels match Hijja's first 28, so the two datasets merge without remapping. You get adult and child handwriting, plus positional forms.

### Your own data

- `--dataset folder` reads `data/captured/<split>/<letter>/*.png`, where the folder name can be an index, a name (`beh`) or the Arabic letter itself.
- `--dataset npz` reads `train.npz` / `test.npz` files (made by `make_printed_dataset.py`).

## Licensing (read this before publishing results or weights)

I checked the official pages when writing this:

- **AHCD.** The authors' GitHub page states no license. Some third-party mirrors list it as ODbL. The authors ask you to cite their papers.
  - In practice: use it for academic work and cite El-Sawy et al. (2017).
  - Do not commit the CSVs to this repo. Point people to Kaggle or GitHub instead.
- **Hijja.** The authors' GitHub page states no license. Without a license, the default is "all rights reserved", even though the paper calls it free and publicly available.
  - In practice: use it for course or research work, cite Altwaijry et al. (2021, *Neural Computing and Applications*), and do not redistribute it.
  - Contact the authors (listed on the repo) if you need commercial use.
- **Trained weights.** These are derived from the datasets. Share them only for academic purposes, with the same citations.

This repo's `.gitignore` excludes `data/*`, so the datasets never get pushed by accident.

## Train / validation / test split without leakage

1. **Test set.** The official test split is used as-is and never touched during training or model selection.
   - For AHCD it is writer-disjoint, so test accuracy measures generalisation to new writers.
   - For Hijja the CSVs contain no writer IDs. Writer overlap between train and test can't be ruled out, so the report should say so.
2. **Validation set.** It is carved out of the **training** split only: a stratified 10% with a fixed seed. `split.json` in each run folder records the exact indices.
   - Early stopping and checkpoint selection use only this validation set.
3. **Duplicate check.** `check_leakage.py` hashes every image (MD5 for exact copies, a 64-bit difference hash for near-copies) and reports:
   - exact copies shared between train, val and test;
   - near-duplicate pairs;
   - duplicates within each split.
4. **Removing duplicates.** `train.py --dedup` removes any training image that is byte-identical to a test image.
5. **Word benchmark.** `make_word_benchmark.py` builds its word images **only from test-split letters**. Word-level numbers are therefore never measured on strokes the CNN trained on.
6. **Limit of the validation set.** Validation shares writers with train (no writer IDs are available), so validation accuracy runs slightly higher than test accuracy. Report the test numbers.

How to read the near-duplicate count:

- In handwritten data, a high count points to repeated scans worth inspecting.
- In printed or font-rendered data it is expected, because the same font draws the same glyph.

## Citations

- A. El-Sawy, M. Loey, H. El-Bakry, "Arabic handwritten characters recognition using convolutional neural network," *WSEAS Transactions on Computer Research*, 5, 11–19, 2017.
- N. Altwaijry, I. Al-Turaiki, "Arabic handwriting recognition system using convolutional neural network," *Neural Computing and Applications*, 33, 2249–2261, 2021.
