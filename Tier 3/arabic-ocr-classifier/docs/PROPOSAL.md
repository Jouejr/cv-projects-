# Capstone Proposal: Arabic OCR Character & Word Classifier

**Course:** CSE381 / CSE5635 Computer Vision · **Catalog brief #14 (Tier 3)** · **Student:** Youssef

## 1. Problem
Many Arabic letters differ only by their dots (ب ت ث), and their shape changes with their position in the word. I want to recognise separated Arabic letters, handwritten or printed, and to read simple words written with separated letters.

## 2. Pipeline
1. Grayscale, remove noise, then binarize (Sauvola, Otsu or adaptive)
2. Morphology and removal of specks, tuned so that dots survive
3. Connected components, with dots and hamza attached to their letter
4. Order the letters from right to left and split words by the gaps
5. Classify each letter with ResNet-18 pretrained on ImageNet
6. Use the position of the dots to rule out impossible letters, then optionally correct with a word list

## 3. Data
- **AHCD:** 16,800 handwritten letters in 28 classes, with separate writers in the test set.
- **Hijja:** 47,434 letters written by children, which include the joined forms.
- **My own:** photos of handwritten letters and of 30–50 words.

## 4. Difficulty
Tier 3.
- **Done already:** the full pipeline, training and evaluation scripts, a leakage check and 15 tests. A trial run on printed letters shows the pipeline works from start to end.
- **Next:** train on AHCD and compare a small CNN with ResNet-18.
- **Last:** test on my own handwriting, report and demo.

## 5. Best as
A capstone. It combines classical segmentation with a trained CNN on a problem specific to Arabic.

## 6. Stretch goal
Reading whole words instead of single letters. The word reader is written for separated letters. Cutting joined letters is experimental.

## Evaluation
- **Letters:** accuracy, macro F1, top-3 accuracy and a confusion matrix on the official test set.
- **Segmentation:** precision and recall of the letter boxes.
- **Words:** character error rate and word accuracy, with and without the word list.
