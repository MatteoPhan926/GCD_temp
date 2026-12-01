"""Kết xuất số liệu và ảnh minh họa của trang đồ án từ kết quả đã lưu."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_digits

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "docs/assets"


def digit_plate(split):
    dataset = load_digits()
    order = split["class_order"]
    ids = np.array(split["unlabelled_indices"])
    tile, gap = 64, 10
    plate = Image.new("RGB", (5 * tile + 4 * gap, 2 * tile + gap), "#133a36")
    for position, digit in enumerate(order):
        index = ids[dataset.target[ids] == digit][0]
        values = dataset.images[index] / 16
        light = np.array([177, 233, 210] if position < 5 else [255, 185, 125])
        dark = np.array([27, 68, 62])
        pixels = dark + values[:, :, None] * (light - dark)
        image = Image.fromarray(pixels.astype("uint8")).resize((tile, tile), Image.Resampling.NEAREST)
        plate.paste(image, ((position % 5) * (tile + gap), (position // 5) * (tile + gap)))
    plate.save(ASSETS / "chu-so.png")


def main():
    splits = json.loads((RESULTS / "rq1_splits.json").read_text())
    r1 = pd.read_csv(RESULTS / "rq1_runs.csv")
    r2 = pd.read_csv(RESULTS / "rq2_runs.csv")
    extra = pd.read_csv(RESULTS / "rq1_prior_uoc_luong.csv")
    replay = pd.read_csv(RESULTS / "kiem_chung/rq2_runs.csv")
    intervals = json.loads((RESULTS / "rq1_paired_ci.json").read_text())
    cache = torch.load(ROOT / "cache/cifar10_features.pt", weights_only=True)
    truth = cache["labels"][~cache["is_labelled"]].numpy()
    data = {"digits": {}, "cifar": {}}
    for split in [s for s in splits if s["seed"] == 0]:
        rho = split["rho"]
        scores = r1[r1.rho == rho].groupby("method").All.mean()
        data["digits"][rho] = dict(counts=split["counts"][:5],
            free=scores.free, quota=scores.hard_uniform, interval=intervals[str(rho)],
            ceiling=extra[extra.rho == rho].quota_ceiling.mean())
    for version, directory, table in [("goc", RESULTS, r2), ("lap", RESULTS / "kiem_chung", replay)]:
        for row in table.itertuples():
            pred = np.load(directory / f"rq2_predictions_{row.seed}_{row.method}.npy")
            counts = np.zeros((10, 10), dtype=int)
            np.add.at(counts, (pred, truth), 1)
            cluster, label = linear_sum_assignment(-counts)
            aligned = counts[cluster[np.argsort(label)]].T
            data["cifar"][f"{version}_{row.seed}_{row.method}"] = dict(
                matrix=aligned.tolist(), all=row.All, new=row.New, old=row.Old,
                occupied=int(np.unique(pred).size), misdirected=int(aligned[5:, :5].sum()))
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "so-lieu.js").write_text("const duLieu = " + json.dumps(data, allow_nan=False) + ";\n")
    digit_plate(splits[0])


if __name__ == "__main__":
    main()
