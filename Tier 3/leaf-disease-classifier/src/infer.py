"""Step 4 - inference on new leaf photographs (single image or batch), with either model.

    python -m src.infer leaf.jpg                                   # default: best available CNN
    python -m src.infer photos/ more/*.jpg --ckpt models/knn.joblib --out results/predictions.csv
    python -m src.infer photos/ --grid results/figures/my_predictions.png

The correct preprocessing is applied automatically: the checkpoint says which model it is,
and each predictor uses exactly the transform it was trained with.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LOW_CONF = 0.5


class KNNPredictor:
    def __init__(self, ckpt):
        import joblib
        d = joblib.load(ckpt)
        self.model, self.classes, self.config = d["model"], d["classes"], d.get("config")
        self.name = "kNN"

    def predict_proba(self, images, n_jobs=1):
        """images: list of paths or PIL images -> (N, C) probabilities."""
        import cv2
        from joblib import Parallel, delayed
        from .features import extract, extract_from_bgr

        def one(im):
            if isinstance(im, (str, Path)):
                return extract(im)
            return extract_from_bgr(cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR))

        X = np.stack(Parallel(n_jobs=n_jobs)(delayed(one)(im) for im in images)) if n_jobs != 1 \
            else np.stack([one(im) for im in images])
        P = np.zeros((len(X), len(self.classes)), dtype=np.float32)
        P[:, self.model.classes_] = self.model.predict_proba(X)      # align if a class was absent
        return P


class CNNPredictor:
    def __init__(self, ckpt, device=None):
        import torch
        from .cnn import eval_tf, load_checkpoint
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net, ck = load_checkpoint(ckpt, self.device)
        self.classes, self.config = ck["classes"], ck.get("config")
        self.tf = eval_tf(ck.get("img_size", 224))
        self.name = f"CNN-{ck['arch']}-{ck.get('stage', '')}"

    def predict_proba(self, images, batch_size=32, n_jobs=None):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(images), batch_size):
                chunk = images[i:i + batch_size]
                x = self.torch.stack([self.tf((Image.open(im) if isinstance(im, (str, Path)) else im).convert("RGB"))
                                      for im in chunk]).to(self.device)
                out.append(self.net(x).softmax(1).cpu().numpy())
        return np.concatenate(out)


def load_predictor(ckpt=None):
    if ckpt is None:
        ckpt = next((p for p in ("models/cnn_finetuned.pt", "models/cnn_frozen.pt", "models/knn.joblib")
                     if Path(p).exists()), None)
        if ckpt is None:
            raise SystemExit("No trained model found in models/.")
    return KNNPredictor(ckpt) if str(ckpt).endswith(".joblib") else CNNPredictor(ckpt)


def topk(probs, classes, k=3):
    order = np.argsort(probs)[::-1][:k]
    return [(classes[i], float(probs[i])) for i in order]


def expand_inputs(items):
    paths = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            paths += sorted(str(f) for f in p.rglob("*") if f.suffix.lower() in IMG_EXT)
        elif any(ch in it for ch in "*?["):
            paths += sorted(glob.glob(it, recursive=True))
        elif p.exists():
            paths.append(str(p))
        else:
            print(f"[warn] not found: {it}")
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="image files, folders or glob patterns")
    ap.add_argument("--ckpt", default=None, help="models/cnn_finetuned.pt | cnn_frozen.pt | knn.joblib")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", default=None, help="CSV with all predictions")
    ap.add_argument("--grid", default=None, help="save a figure of inputs + predicted labels")
    a = ap.parse_args(argv)

    pred = load_predictor(a.ckpt)
    paths = expand_inputs(a.inputs)
    if not paths:
        raise SystemExit("No images to classify.")
    P = pred.predict_proba(paths, batch_size=a.bs) if isinstance(pred, CNNPredictor) else pred.predict_proba(paths, n_jobs=-1)

    disp = _display_fn(pred.config)
    rows = []
    print(f"Model: {pred.name}\n")
    for path, p in zip(paths, P):
        tk = topk(p, pred.classes, a.topk)
        flag = "  [low confidence - retake photo]" if tk[0][1] < LOW_CONF else ""
        print(f"{Path(path).name:<40} -> {disp(tk[0][0])} ({tk[0][1]:.1%}){flag}")
        for name, conf in tk[1:]:
            print(f"{'':<44}{disp(name)} ({conf:.1%})")
        rows.append({"path": path, "prediction": tk[0][0], "confidence": tk[0][1],
                     **{f"top{i + 1}": f"{n} ({c:.3f})" for i, (n, c) in enumerate(tk)}})
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"\nSaved {a.out}")
    if a.grid:
        from .visualize import prediction_grid
        cfg = _cfg_obj(pred.config)
        n = min(len(paths), 24)
        prediction_grid(paths[:n], [r["prediction"] for r in rows[:n]], [r["confidence"] for r in rows[:n]],
                        cfg, a.grid, title=pred.name)
        print(f"Saved {a.grid}")
    print("\nEducational tool only - not a definitive agricultural diagnosis.")


def _cfg_obj(raw):
    from .config import CropConfig
    return CropConfig(raw) if raw else None


def _display_fn(raw):
    cfg = _cfg_obj(raw)
    return cfg.display if cfg else (lambda n: n)


if __name__ == "__main__":
    main()
