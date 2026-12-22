"""End-to-end: prepare -> kNN -> CNN (frozen + finetune) -> evaluate -> compare -> infer.
Uses --no-pretrained so it runs offline; checks that everything is produced, not accuracy."""
import json
import os

import pandas as pd
import pytest


def test_full_pipeline(synth, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.chdir(synth)
    from src import baseline_knn, compare, evaluate, infer, prepare_data, train_cnn

    prepare_data.main(["--source", "folder", "--src", "raw", "--local", "local", "--max-per-class", "0"])
    classes = json.load(open("data/splits/classes.json"))
    assert len(classes) == 3                                         # pepper ignored
    tr, te = pd.read_csv("data/splits/train.csv"), pd.read_csv("data/splits/test.csv")
    dup = {"raw/Tomato___healthy/0.jpg", "raw/Tomato___healthy/dup_of_0.jpg"}
    assert not (dup & set(tr.path) and dup & set(te.path))          # duplicates kept together
    assert os.path.exists("results/figures/class_distribution.png")

    baseline_knn.main(["--jobs", "1"])
    train_cnn.main(["--no-pretrained", "--epochs", "1", "--workers", "0", "--bs", "16"])
    train_cnn.main(["--stage", "finetune", "--epochs", "1", "--workers", "0", "--bs", "16"])

    for name, ck in (("knn", "models/knn.joblib"), ("cnn_frozen", "models/cnn_frozen.pt"),
                     ("cnn_finetuned", "models/cnn_finetuned.pt")):
        for split in ("test", "local"):
            evaluate.main(["--ckpt", ck, "--name", name, "--split", split, "--latency-n", "3"])
    r = json.load(open("results/knn_test.json"))
    for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "confusion_matrix", "per_class", "latency"):
        assert k in r
    assert r["accuracy"] > 0.8                                       # synthetic classes are easy for colour features

    compare.main([])
    assert "Accuracy delta" in open("results/comparison.md").read()

    infer.main(["local", "--ckpt", "models/knn.joblib", "--out", "results/pred.csv", "--grid", "results/grid.png"])
    p = pd.read_csv("results/pred.csv")
    assert len(p) == 12 and p.confidence.between(0, 1).all()
