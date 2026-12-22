# Why the CNN performs differently from the classical baseline

> Write this up against your real numbers in `results/comparison.md`. The reasoning below explains the gap you should expect. Replace "expected" with what you actually measured.

## 1. What each model "sees"

| | kNN on hand-crafted features | Transfer-learned CNN |
|---|---|---|
| Representation | 81 numbers per image: colour histograms, Lab statistics, the share of green/yellow/brown pixels, LBP and GLCM texture | 1,280-D MobileNetV2 embedding learned on 1.2M ImageNet images |
| Spatial information | **None.** Histograms and texture statistics are global, so the arrangement of spots is lost | Kept. Lesion shape, concentric rings, vein-following patterns and leaf curling are all encoded |
| Invariance | Only what we built in (masking, normalisation) | Learned from data plus augmentation (lighting, rotation, scale) |
| Decision rule | Distance to the nearest training images, with every feature weighted equally after scaling | A trained linear head on features that separate the classes |

## 2. Expected outcome on the PlantVillage test split

The CNN should beat the kNN clearly on accuracy and macro-F1. The size of the gap is your *accuracy delta*. The reasons:

1. **Look-alike lesions.** Early blight, Target spot, Septoria leaf spot and Bacterial spot all look like "brown spots on green". Their colour histograms are almost the same, and what separates them is *shape and structure*: concentric rings in early blight and target spot, small spots with grey centres in Septoria, tiny water-soaked spots in bacterial spot. Global features throw that structure away, so **these classes should be the kNN's top confusions** (see "Most frequent confusions" in `comparison.md`). The CNN's convolutional filters respond to local patterns, so it should gain the most on exactly these classes.
2. **Feature quality.** Our 81 features were designed by hand from a few ideas about lesion colour and texture. The CNN's features were learned on millions of images and capture edges, blobs and textures at many scales. A frozen backbone with only a new linear head already transfers well, because the low- and mid-level features are generic.
3. **kNN weaknesses.** It weights all features equally, so irrelevant dimensions add noise, it is sensitive to scale, and it has no notion of which features matter. A linear head *learns* that weighting.
4. **Where kNN does well.** Classes that are mostly about **colour** should be easy for both models: Healthy (uniformly green), Yellow leaf curl virus (yellowing and curling) and Mosaic virus (mottled yellow-green). If the kNN gets close to the CNN there, that supports this explanation.

## 3. Frozen vs fine-tuned

- **Frozen backbone:** few trainable parameters (about 13K), fast to train, hard to overfit. The ImageNet features aren't specialised for leaves, though.
- **Fine-tuning** the last few blocks at a low learning rate adapts the high-level features to leaf textures. You usually gain a few points, at the cost of longer training and more overfitting risk. The ImageNet BatchNorm statistics are kept for any layer that stays frozen (`freeze_bn_stats`).
- Report whether fine-tuning helped. If it didn't, saying so is a valid result.

## 4. Cost trade-off

- The kNN "trains" in seconds. Most of that time goes into feature extraction, and there's no learning step. Inference has to compare against **every** stored training vector, so it gets slower as the dataset grows.
- The CNN takes minutes to train (much faster on a GPU), but its inference cost doesn't depend on the dataset size. MobileNetV2 runs in tens of milliseconds per image on a laptop CPU.
- Report the latency and training-time table from `comparison.md` and say which hardware you used.

## 5. Generalization: high test accuracy ≠ real-world diagnosis

PlantVillage photos were taken in controlled conditions: one detached leaf, a plain background and even lighting. Published models reach over 99% on it, but the background and capture setup are so consistent that models can learn shortcuts. That is why:

- We test on **our own phone photos** (`local`) and optionally on **PlantDoc** field photos (`external`). The models never saw these, and the data comes from a different distribution.
- **Expect a large accuracy drop** for both models. The kNN should suffer more, because its segmentation and colour histograms depend on a clean background and consistent white balance. The CNN should hold up better thanks to colour-jitter and crop augmentation, but it will still drop.
- With a few dozen local images the confidence intervals are wide. Report the numbers as indicative, together with the confusion matrix and the misclassified examples (`results/figures/errors_*_local.png`).
- Possible improvements: train on mixed field data such as PlantDoc, add background augmentation, segment the leaf before the CNN, and calibrate confidence with temperature scaling.

**Conclusion to state in the report:** the system is an educational image classifier. A strong result on a controlled benchmark shows the method works. It doesn't show the system can diagnose crop disease reliably in Egyptian fields, which would need large, expert-labelled field datasets and agronomist validation.
