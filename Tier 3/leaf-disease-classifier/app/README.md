---
title: Egyptian Crop Leaf-Disease Classifier
emoji: 🍅
colorFrom: green
colorTo: yellow
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

Upload a tomato leaf photo and get the predicted disease class with a confidence score.

Model: MobileNetV2 pretrained on ImageNet (frozen backbone, optional fine-tuning) with a new classification head, trained on PlantVillage tomato images. CSE381 Computer Vision student project.

**Educational image-classification tool, not an agricultural diagnosis.** It performs well on lab-style photos, but that has not been shown to carry over to real field conditions.
