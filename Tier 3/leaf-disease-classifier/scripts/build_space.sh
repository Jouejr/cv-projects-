#!/usr/bin/env bash
# Builds a self-contained Hugging Face Space in ./space (stretch goal).
set -e
CKPT=models/cnn_finetuned.pt; [ -f $CKPT ] || CKPT=models/cnn_frozen.pt
rm -rf space && mkdir -p space/models space/examples
cp app/app.py app/requirements.txt app/README.md space/
mkdir space/src && cp src/*.py space/src/
cp $CKPT space/models/
# a few example photos (own photos preferred - PlantVillage images are CC BY-SA, credit them if used)
find data/local -name '*.jpg' 2>/dev/null | head -n 6 | xargs -r -I{} cp {} space/examples/
cat <<MSG
Space ready in ./space. To publish (free CPU Space):
  1. Create a Space at https://huggingface.co/new-space  (SDK: Gradio)
  2. cd space && git init && git lfs install && git lfs track "*.pt"
  3. git remote add origin https://huggingface.co/spaces/<your-user>/leaf-disease-classifier
  4. git add . && git commit -m "Leaf disease demo" && git push -u origin main
MSG
