# Capstone Proposal: Egyptian Crop Leaf-Disease Classifier

**Course:** CSE381 / CSE5635 Computer Vision · **Catalog brief #13 (Tier 3)** · **Student:** Youssef

## 1. Problem
Tomato leaf diseases can look alike, and a farmer may not have an expert nearby. I want to classify the disease from a leaf photo, and to measure how much a CNN gains over a classical method. This is a teaching tool, not a diagnosis system.

## 2. Pipeline
1. Prepare the photos and split them by leaf, so no leaf is in both training and test sets
2. **Classical baseline:** leaf mask, 81 colour and texture features, then kNN
3. **CNN:** MobileNetV2 pretrained on ImageNet, with a new last layer
4. Optional fine-tuning of the last blocks at a low learning rate
5. Compare both on the same test set

## 3. Data
- **PlantVillage**, tomato part: 10 classes (9 diseases or pests, plus healthy).
- **My own phone photos** of leaves, for testing only.
- **PlantDoc** field photos, for testing only (optional).

## 4. Difficulty
Tier 3.
- **Done already:** the code for data preparation, both models, evaluation, comparison and a web demo, with 15 tests on synthetic images.
- **Next:** train both models on PlantVillage. The Colab notebook gives a free GPU.
- **Last:** test on my own photos, error analysis, report and demo.

## 5. Best as
A capstone. It covers the full path from data to a trained model and a demo.

## 6. Stretch goal
A public web demo on Hugging Face Spaces. The app is written, and it needs the trained model.

## Evaluation
- Accuracy, and macro precision, recall and F1, on the same test set for both models.
- Accuracy gain of the CNN over kNN.
- Confusion matrix and the most confused diseases.
- Training time and time per image.
- The drop in accuracy on real phone photos.
