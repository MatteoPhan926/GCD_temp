"""Kiểm tra độ ổn định của nhánh thị giác với 12 lần khởi tạo bổ sung."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rq2 import stage2

ROOT = Path(__file__).resolve().parents[1]


def main():
    cache = torch.load(ROOT / "cache/cifar10_features.pt", weights_only=True)
    rows = []
    predictions = []
    for seed in range(3, 15):
        result, pred = stage2(cache["features"], None, cache["labels"],
                              cache["is_labelled"], seed, epochs=100)
        rows.append({"seed": seed, **{k: result[k] for k in ("All", "Old", "New", "Macro")}})
        predictions.append(pred)
    pd.DataFrame(rows).to_csv(ROOT / "results/rq2_stabilite_visuelle.csv", index=False)
    np.savez_compressed(ROOT / "results/rq2_stabilite_visuelle.npz",
                        seeds=np.arange(3, 15), predictions=np.stack(predictions))


if __name__ == "__main__":
    main()
