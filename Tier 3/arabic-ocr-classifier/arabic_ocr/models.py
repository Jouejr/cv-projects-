"""Transfer-learned CNN classifiers (plus a small from-scratch baseline).

The ImageNet backbones expect 3-channel normalized input. Our characters are
1-channel in [0, 1], so a tiny adapter repeats the channel and applies the
ImageNet mean/std inside the model. That keeps the data pipeline simple and
makes checkpoints self-contained.
"""
import warnings

import torch
import torch.nn as nn
import torchvision.models as tvm

ARCHS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0", "smallcnn"]


class InputAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std


class SmallCNN(nn.Module):
    """From-scratch baseline used to show what transfer learning adds."""

    def __init__(self, num_classes):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.fc(self.features(x))


class TransferNet(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.adapter = InputAdapter()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        return self.head(self.backbone(self.adapter(x)))


def _weights(enum, pretrained):
    return enum.DEFAULT if pretrained else None


def build_model(arch, num_classes, pretrained=True):
    if arch == "smallcnn":
        return SmallCNN(num_classes)

    def make(fn, enum):
        try:
            return fn(weights=_weights(enum, pretrained))
        except Exception as e:  # offline, blocked download, etc.
            warnings.warn(f"Could not load pretrained weights for {arch} ({e}); using random init.")
            return fn(weights=None)

    if arch == "resnet18":
        bb = make(tvm.resnet18, tvm.ResNet18_Weights)
        bb.maxpool = nn.Identity()        # keep spatial detail on small 64px inputs
        feat = bb.fc.in_features
        bb.fc = nn.Identity()
    elif arch == "mobilenet_v3_small":
        bb = make(tvm.mobilenet_v3_small, tvm.MobileNet_V3_Small_Weights)
        feat = bb.classifier[0].in_features
        bb.classifier = nn.Identity()
    elif arch == "efficientnet_b0":
        bb = make(tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights)
        feat = bb.classifier[1].in_features
        bb.classifier = nn.Identity()
    else:
        raise ValueError(f"Unknown arch '{arch}'. Options: {ARCHS}")

    head = nn.Sequential(nn.Dropout(0.3), nn.Linear(feat, num_classes))
    return TransferNet(bb, head)


def set_backbone_trainable(model, trainable):
    """Freeze/unfreeze the pretrained backbone (no-op for SmallCNN)."""
    if isinstance(model, TransferNet):
        for p in model.backbone.parameters():
            p.requires_grad = trainable


def param_groups(model, lr, backbone_lr_mult=0.1, weight_decay=1e-4):
    """Discriminative learning rates: smaller LR for pretrained layers."""
    if not isinstance(model, TransferNet):
        return [{"params": model.parameters(), "lr": lr, "weight_decay": weight_decay}]
    return [
        {"params": [p for p in model.backbone.parameters() if p.requires_grad],
         "lr": lr * backbone_lr_mult, "weight_decay": weight_decay},
        {"params": model.head.parameters(), "lr": lr, "weight_decay": weight_decay},
    ]


def save_checkpoint(path, model, meta):
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
