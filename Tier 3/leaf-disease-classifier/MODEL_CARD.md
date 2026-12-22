# Model card: Egyptian Crop Leaf-Disease Classifier (tomato)

**Intended use:** education and demonstration (CSE381 Computer Vision): comparing classical and deep-learning image classification of leaf photos.

**Not intended for:** real crop-management decisions, pesticide or fungicide choices, or any diagnosis without expert confirmation.

| | |
|---|---|
| Models | (1) kNN on 81 colour and texture features; (2) MobileNetV2 (ImageNet) with a frozen backbone and a new linear head; (3) optionally the same with the last blocks fine-tuned |
| Training data | PlantVillage tomato subset (CC BY-SA 3.0), split by leaf, capped per class |
| Classes | 10: 9 tomato diseases or pests plus healthy |
| Input | An RGB photo of a single leaf |
| Output | Class probabilities. The app flags any prediction below 50% confidence. |
| Metrics | Accuracy and macro precision, recall and F1 on a held-out, leaf-grouped test split, plus local phone photos where available. See `results/comparison.md`. |

## Known limitations
- PlantVillage is lab-style: one detached leaf on a uniform background. Accuracy on it **overstates** field performance.
- The model only knows these 10 classes. Any other disease, crop, nutrient deficiency, or a photo that isn't a leaf, will still be forced into one of the 10 with a possibly high confidence.
- It was trained only on tomato. The images came from US research collections, not Egyptian farms.
- Confidence scores are not calibrated probabilities.

## Ethical note
A wrong "healthy" result could delay treatment, and a wrong disease result could lead to unnecessary chemical use. For that reason the demo shows a disclaimer on every result.
