"""Transfer-learning model: pretrained ImageNet backbone (frozen) + new classification head.

Default backbone: MobileNetV2 (3.5M params, phone-friendly). Others for experiments.
"""
import torch
import torch.nn as nn
from torchvision import models, transforms

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

ARCHS = {
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V2),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
}


def build_model(arch, n_classes, pretrained=True, dropout=0.3):
    fn, w = ARCHS[arch]
    net = fn(weights=w if pretrained else None)
    for p in net.parameters():                       # freeze the entire backbone
        p.requires_grad = False
    head = lambda f: nn.Sequential(nn.Dropout(dropout), nn.Linear(f, n_classes))   # new head (trainable)
    if arch == "resnet50":
        net.fc = head(net.fc.in_features)
    else:
        net.classifier[-1] = head(net.classifier[-1].in_features)
    return net


def backbone_blocks(net, arch):
    """Ordered list of backbone stages, from input to output."""
    if arch == "resnet50":
        return [nn.Sequential(net.conv1, net.bn1), net.layer1, net.layer2, net.layer3, net.layer4]
    return list(net.features)


def unfreeze_last(net, arch, n_blocks):
    """Fine-tuning stage: make the last n backbone blocks trainable."""
    for blk in backbone_blocks(net, arch)[-n_blocks:]:
        for p in blk.parameters():
            p.requires_grad = True


def trainable(net):
    return [p for p in net.parameters() if p.requires_grad]


def head_and_backbone_params(net, arch):
    head = net.fc if arch == "resnet50" else net.classifier
    head_ids = {id(p) for p in head.parameters()}
    hp = [p for p in head.parameters() if p.requires_grad]
    bp = [p for p in net.parameters() if p.requires_grad and id(p) not in head_ids]
    return hp, bp


def freeze_bn_stats(net):
    """BatchNorm layers whose weights are frozen must also keep their ImageNet running stats,
    otherwise 'frozen' layers still change during training. Call after net.train()."""
    for m in net.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def train_tf(size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(0.3, 0.3, 0.2, 0.03),    # phone-camera lighting / white-balance variation
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_tf(size=224):
    """The ONLY preprocessing used at validation, test and inference time."""
    return transforms.Compose([
        transforms.Resize(int(size * 256 / 224)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def save_checkpoint(path, net, arch, classes, img_size, config, stage):
    torch.save({"type": "cnn", "arch": arch, "classes": classes, "img_size": img_size,
                "config": config, "stage": stage, "state_dict": net.state_dict()}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = build_model(ck["arch"], len(ck["classes"]), pretrained=False)
    net.load_state_dict(ck["state_dict"])
    return net.eval().to(device), ck
