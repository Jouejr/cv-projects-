"""Hugging Face Spaces demo (stretch goal): upload a leaf photo -> predicted class + confidence.

Local:   python app/app.py            (uses models/cnn_finetuned.pt or models/cnn_frozen.pt)
Spaces:  bash scripts/build_space.sh  then push the generated space/ folder
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").exists() else HERE.parent      # flat Space folder or repo
sys.path.insert(0, str(ROOT))

import gradio as gr

from src.config import CropConfig
from src.infer import LOW_CONF, CNNPredictor, topk

CKPT = next(p for p in (ROOT / "models/cnn_finetuned.pt", ROOT / "models/cnn_frozen.pt") if p.exists())
pred = CNNPredictor(str(CKPT), device="cpu")
cfg = CropConfig(pred.config)

DISCLAIMER = ("**Educational image-classification tool - not an agricultural diagnosis.** "
              "The model was trained mostly on lab-style PlantVillage photos and can be wrong on real field photos. "
              "Confirm any suspected disease with an agronomist or agricultural extension officer.")


def diagnose(img):
    if img is None:
        return {}, "Upload a photo first."
    probs = pred.predict_proba([img])[0]
    tk = topk(probs, pred.classes, len(pred.classes))
    name, conf = tk[0]
    text = f"### {cfg.display(name)} - {conf:.0%} confidence\n\n{cfg.note(name)}"
    if conf < LOW_CONF:
        text += ("\n\n⚠️ **Low confidence.** Retake the photo: a single leaf filling the frame, "
                 "plain background, daylight without harsh shadows.")
    return {cfg.display(n): p for n, p in tk}, text + "\n\n---\n" + DISCLAIMER


examples = sorted(str(p) for p in (ROOT / "examples").glob("*.jpg"))
demo = gr.Interface(
    fn=diagnose,
    inputs=gr.Image(type="pil", label=f"{cfg.crop} leaf photo"),
    outputs=[gr.Label(num_top_classes=3, label="Prediction"), gr.Markdown()],
    title="Egyptian Crop Leaf-Disease Classifier",
    description=f"CSE381 Computer Vision project. Model: {pred.name}. " + DISCLAIMER,
    examples=examples or None,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
