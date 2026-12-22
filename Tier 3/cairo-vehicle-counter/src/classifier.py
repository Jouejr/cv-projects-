"""Vehicle crop classifier.

CNNClassifier  : transfer-learned MobileNetV3-Small (trained by scripts/train_classifier.py)
GeometricClassifier : size/aspect fallback so the pipeline still runs before training.
"""
import os
import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


class CNNClassifier:
    def __init__(self, weights, classes, input_size=224, device=None):
        import torch
        from torchvision import models
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(weights, map_location=self.device)
        self.classes = ckpt.get("classes", classes)
        self.size = ckpt.get("input_size", input_size)
        net = models.mobilenet_v3_small(weights=None)
        net.classifier[3] = torch.nn.Linear(net.classifier[3].in_features, len(self.classes))
        net.load_state_dict(ckpt["state_dict"])
        self.net = net.eval().to(self.device)

    def predict(self, crop_bgr):
        img = cv2.resize(crop_bgr, (self.size, self.size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        x = self.torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            p = self.torch.softmax(self.net(x), 1)[0].cpu().numpy()
        i = int(p.argmax())
        return self.classes[i], float(p[i])


class GeometricClassifier:
    """Rough rule-based stand-in: uses box area relative to frame and aspect ratio.
    Only meant for testing the pipeline before the CNN is trained."""

    def __init__(self, frame_area):
        self.frame_area = frame_area

    def predict_box(self, box):
        x, y, w, h = box
        rel = (w * h) / self.frame_area
        aspect = w / max(h, 1)
        if rel < 0.003 or aspect < 0.9:
            return "motorcycle", 0.5
        if rel > 0.015:
            return ("bus" if aspect > 2.6 else "truck"), 0.5
        return "car", 0.5


def build_classifier(cfg, frame_area):
    c = cfg["classifier"]
    if c.get("weights") and os.path.exists(c["weights"]):
        try:
            print(f"[classifier] loading CNN from {c['weights']}")
            return CNNClassifier(c["weights"], c["classes"], c["input_size"])
        except ImportError:
            print("[classifier] torch not installed -> geometric fallback")
    else:
        print("[classifier] no weights found -> geometric fallback (train with scripts/train_classifier.py)")
    return GeometricClassifier(frame_area)
