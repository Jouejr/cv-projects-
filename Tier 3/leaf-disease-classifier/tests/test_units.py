import numpy as np
import pandas as pd
import pytest

from src.config import CropConfig
from src.features import N_FEATURES, extract, leaf_mask
from src.metrics import compute
from src.splits import grouped_split, leakage_report

CFG = CropConfig("configs/tomato.json")


@pytest.mark.parametrize("src,expected", [
    ("Tomato___Bacterial_spot", "Tomato___Bacterial_spot"),                         # PlantVillage
    ("Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Spider_mites"),
    ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Yellow_Leaf_Curl_Virus"),
    ("Tomato___Tomato_mosaic_virus", "Tomato___Mosaic_virus"),
    ("Tomato Septoria leaf spot", "Tomato___Septoria_leaf_spot"),                   # PlantDoc
    ("Tomato leaf", "Tomato___healthy"),                                            # PlantDoc healthy
    ("Tomato mold leaf", "Tomato___Leaf_Mold"),
    ("Potato___Early_blight", None),                                                # other crop
])
def test_label_mapping(src, expected):
    assert CFG.canonical(src) == expected


def test_features_fixed_length_and_finite(synth):
    f = extract(synth / "raw/Tomato___healthy/1.jpg")
    assert f.shape == (N_FEATURES,) and np.isfinite(f).all()


def test_leaf_mask_finds_leaf(synth):
    import cv2
    m = leaf_mask(cv2.resize(cv2.imread(str(synth / "raw/Tomato___healthy/1.jpg")), (256, 256)))
    assert 0.1 < (m > 0).mean() < 0.95


def test_grouped_split_has_no_group_leakage():
    rng = np.random.default_rng(1)
    rows = [(f"img{i}", f"c{g % 3}", f"leaf{g}") for g in range(120) for i in range(rng.integers(1, 5))]
    df = pd.DataFrame(rows, columns=["path", "label", "group"])
    tr, va, te = grouped_split(df, 0.15, 0.15, seed=0)
    assert len(tr) + len(va) + len(te) == len(df)
    assert not (set(tr.group) & set(te.group)) and not (set(tr.group) & set(va.group)) and not (set(va.group) & set(te.group))
    assert set(te.label) == {"c0", "c1", "c2"}
    leakage_report({"train": tr, "val": va, "test": te}, check_md5=False)


def test_leakage_report_raises():
    a = pd.DataFrame({"path": ["x"], "label": ["c"], "group": ["g1"]})
    with pytest.raises(RuntimeError):
        leakage_report({"train": a, "test": a.copy()}, check_md5=False)


def test_metrics():
    r = compute([0, 0, 1, 1, 2, 2], [0, 0, 1, 2, 2, 2], ["a", "b", "c"])
    assert r["accuracy"] == pytest.approx(5 / 6)
    assert r["per_class"]["b"]["recall"] == 0.5 and r["per_class"]["c"]["precision"] == pytest.approx(2 / 3)
    assert r["top_confusions"][0] == {"true": "b", "pred": "c", "count": 1}


def test_cnn_frozen_backbone_and_finetune():
    torch = pytest.importorskip("torch")
    from src.cnn import build_model, freeze_bn_stats, trainable, unfreeze_last
    net = build_model("mobilenet_v2", 10, pretrained=False)
    n_head = sum(p.numel() for p in trainable(net))
    assert n_head == 1280 * 10 + 10                      # only the new Linear head is trainable
    net.train(); freeze_bn_stats(net)
    assert all(not m.training for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d))
    unfreeze_last(net, "mobilenet_v2", 3)
    assert sum(p.numel() for p in trainable(net)) > n_head
    assert net(torch.randn(2, 3, 224, 224)).shape == (2, 10)
