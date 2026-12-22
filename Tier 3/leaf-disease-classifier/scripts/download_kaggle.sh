#!/usr/bin/env bash
# Alternative to the default Hugging Face source: Kaggle folder copy of PlantVillage.
# Needs ~/.kaggle/kaggle.json (kaggle.com -> Settings -> API -> Create New Token).
set -e
pip install -q kaggle
mkdir -p data/raw
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data/raw --unzip
echo 'Then: python -m src.prepare_data --source folder --src "data/raw/plantvillage dataset/color"'
