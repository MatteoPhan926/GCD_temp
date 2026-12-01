"""Kiểm tra tập chia, điểm ghép cặp và hồ sơ của lần chạy độc lập."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import t
from sklearn.datasets import load_digits

from rq1 import metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
REPLAY = DATA / "kiem_chung"
KEYS = ["All", "Old", "New", "Macro"]
METHODS = ["visual_only", "random_text", "pretrained_text"]


def read(name):
    return json.loads((DATA / name).read_text())


def check_digits():
    digits = load_digits()
    truth = digits.target
    observed = {}
    for split in read("rq1_splits.json"):
        key = (split["seed"], split["rho"])
        assert key not in observed
        order = np.array(split["class_order"])
        assert sorted(order) == list(range(10))
        lab, unlab = split["labelled_indices"], split["unlabelled_indices"]
        assert len(set(lab)) == 100 and len(set(unlab)) == 400 and set(lab).isdisjoint(unlab)
        assert min(lab + unlab) >= 0 and max(lab + unlab) < len(truth)
        np.testing.assert_array_equal(truth[lab], np.repeat(order[:5], 20))
        observed[key] = np.argsort(order)[truth[unlab]]
        np.testing.assert_array_equal(observed[key], np.repeat(np.arange(10), split["counts"]))
    assert set(observed) == {(s, r) for s in range(10) for r in [1, 5, 10, 20]}
    runs = pd.read_csv(DATA / "rq1_runs.csv").set_index(["seed", "rho", "method"], verify_integrity=True)
    predictions = read("rq1_predictions.json")
    assert len(predictions) == len(runs) == 160
    expected = {(s, r, m) for s, r in observed for m in ["free", "hard_uniform", "soft_uniform", "soft_oracle"]}
    assert set(runs.index) == expected == {(p["seed"], p["rho"], p["method"]) for p in predictions}
    for p in predictions:
        np.testing.assert_array_equal(p["truth"], observed[p["seed"], p["rho"]])
    for rho, interval in read("rq1_paired_ci.json").items():
        scores = runs.xs(int(rho), level="rho").All.unstack()
        paired = scores.hard_uniform - scores.free
        half = t.ppf(.975, len(paired)-1) * paired.sem()
        np.testing.assert_allclose(interval, [paired.mean(), paired.mean()-half, paired.mean()+half])


def check_cifar():
    split = read("rq2_data_protocol.json")
    l_ids, u_ids = split["L_indices"], split["U_indices"]
    assert len(l_ids) == len(set(l_ids)) == 50 and len(u_ids) == len(set(u_ids)) == 200
    assert set(l_ids).isdisjoint(u_ids) and all(0 <= i < 50000 for i in l_ids + u_ids)
    cache_path = ROOT / "cache/cifar10_features.pt"
    with cache_path.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == read("rq2_cache_manifest.json")["features_sha256"]
    cache = torch.load(cache_path, weights_only=True)
    assert tuple(cache["features"].shape) == (250, 2, 512)
    mask = cache["is_labelled"].numpy()
    np.testing.assert_array_equal(mask, np.arange(250) < 50)
    np.testing.assert_array_equal(cache["labels"][mask].numpy(), np.repeat(np.arange(5), 10))
    y = cache["labels"][~mask].numpy()
    np.testing.assert_array_equal(y, np.repeat(np.arange(10), 20))
    for directory in [DATA, REPLAY]:
        runs = pd.read_csv(directory / "rq2_runs.csv").set_index(["seed", "method"], verify_integrity=True)
        assert set(runs.index) == {(s, m) for s in range(3) for m in METHODS}
        for (seed, method), row in runs.iterrows():
            pred = np.load(directory / f"rq2_predictions_{seed}_{method}.npy")
            assert pred.shape == y.shape and np.all((pred >= 0) & (pred < 10))
            result = metrics(y, pred, range(5))
            np.testing.assert_allclose(row[KEYS], [result[k] for k in KEYS])
    extra = pd.read_csv(DATA / "rq2_stabilite_visuelle.csv").set_index("seed", verify_integrity=True)
    with np.load(DATA / "rq2_stabilite_visuelle.npz") as archive:
        np.testing.assert_array_equal(archive["seeds"], np.arange(3, 15))
        assert set(extra.index) == set(archive["seeds"]) and archive["predictions"].shape == (12, 200)
        for seed, pred in zip(archive["seeds"], archive["predictions"], strict=True):
            result = metrics(y, pred, range(5))
            np.testing.assert_allclose(extra.loc[seed, KEYS], [result[k] for k in KEYS])


if __name__ == "__main__":
    check_digits()
    check_cifar()
    print("Đạt kiểm tra tập chia, khoảng ghép cặp, dự đoán gốc, lần chạy lại và 12 lượt bổ sung.")
