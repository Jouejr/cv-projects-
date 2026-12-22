#!/usr/bin/env bash
# Full pipeline on the Hugging Face PlantVillage copy (leaf-grouped splits).
# Usage: bash scripts/run_all.sh [--finetune]
set -e
CFG=configs/tomato.json
EXTRA=""
[ -d data/local ] && EXTRA="$EXTRA --local data/local"
[ -d data/external ] && EXTRA="$EXTRA --external data/external"

python -m src.prepare_data --config $CFG --source hf $EXTRA
python -m src.baseline_knn --config $CFG
python -m src.train_cnn   --config $CFG --arch mobilenet_v2 --epochs 10
[ "$1" == "--finetune" ] && python -m src.train_cnn --config $CFG --stage finetune --finetune-blocks 3 --epochs 8

MODELS="knn:models/knn.joblib cnn_frozen:models/cnn_frozen.pt"
[ -f models/cnn_finetuned.pt ] && MODELS="$MODELS cnn_finetuned:models/cnn_finetuned.pt"
for m in $MODELS; do
  name=${m%%:*}; ck=${m#*:}
  for split in test local external; do
    [ -f data/splits/$split.csv ] && python -m src.evaluate --ckpt $ck --name $name --split $split
  done
done
python -m src.compare --config $CFG
