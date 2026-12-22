# Protocol for self-captured local leaf photos

The goal is a small, honest test of whether the models work beyond PlantVillage. These photos are **never** used for training or tuning.

## Folder layout
```
data/local/
  Tomato___healthy/            IMG_0012.jpg ...
  Tomato___Early_blight/       ...
  Tomato___Yellow_Leaf_Curl_Virus/ ...
```
Folder names only need to *contain* the disease keywords; `configs/tomato.json` maps them. Classes you can't find locally can simply be left out.

## Capture rules
1. **Aim for 10 to 30 leaves per class you can find**, from at least two locations (home garden, nursery, greenhouse or farm) and on different days.
2. Take **one photo per leaf** for the main test. Extra photos of the same leaf go in a sub-folder and stay in the local set only.
3. Take two versions where you can:
   - *Controlled*: the leaf on a plain sheet of paper in daylight, similar to PlantVillage.
   - *Field*: the leaf still on the plant, with a natural background.
   Evaluating the two separately shows how much of the accuracy drop comes from the background.
4. Use the phone's default camera, without filters or zoom, and keep the leaf filling about 60 to 80% of the frame.
5. **Labels:** if you aren't sure of the disease, leave the photo out. Ideally, ask an agricultural engineer or extension officer to confirm the labels and note who confirmed them. Labels you guessed yourself make the evaluation meaningless.
6. Before sharing any photos, remove location metadata (EXIF GPS).

## Run
```bash
python -m src.prepare_data --source hf --local data/local        # rebuilds local.csv (same seed, same splits)
python -m src.evaluate --ckpt models/knn.joblib       --name knn        --split local
python -m src.evaluate --ckpt models/cnn_finetuned.pt --name cnn_finetuned --split local
python -m src.compare
```
