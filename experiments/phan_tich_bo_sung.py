"""Phân tích bổ sung về phân phối lớp và cấu trúc cụm."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from rq1 import metrics, sinkhorn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"


def analyse_prior():
    """Đối chiếu tần suất ước lượng từ điểm với hai biên đối chứng."""
    rows = []
    for split in json.loads((DATA / "rq1_splits.json").read_text()):
        seed, rho = split["seed"], split["rho"]
        counts = np.array(split["counts"])
        truth = np.repeat(np.arange(len(counts)), counts)
        rng = np.random.default_rng(seed + 901)
        scores = np.eye(len(counts))[truth] + rng.normal(0, .3, (len(truth), len(counts)))
        raw = scores.argmax(axis=1)
        # Một quan sát giả mỗi cụm giữ mọi phần tử của phân phối biên dương.
        estimated = np.bincount(raw, minlength=len(counts)) + 1
        prior = estimated / estimated.sum()
        predicted = sinkhorn(scores, prior).argmax(axis=1)
        rows.append(dict(seed=seed, rho=rho, **metrics(truth, predicted, range(5)),
                         raw_all=metrics(truth, raw, range(5))["All"],
                         prior_tv=.5 * abs(prior - counts / len(truth)).sum(),
                         quota_ceiling=100 * np.minimum(counts, len(truth) / len(counts)).sum() / len(truth)))
    extra = pd.DataFrame(rows)
    extra.to_csv(DATA / "rq1_prior_uoc_luong.csv", index=False)
    scores = pd.read_csv(DATA / "rq1_runs.csv").pivot_table(
        index="rho", columns="method", values="All")
    lines = [r"\begin{tabular}{rrrrr}\toprule",
             r"$\rho$ & Gán thẳng & Biên đều & Biên ước lượng & Biên thực\\\midrule"]
    for rho, group in extra.groupby("rho"):
        values = [group.raw_all.mean(), scores.loc[rho, "soft_uniform"],
                  group.All.mean(), scores.loc[rho, "soft_oracle"]]
        cells = [f"{v:.3f}".replace(".", ",") for v in values]
        lines.append(" & ".join([str(rho), *cells]) + r"\\")
    lines.append(r"\bottomrule\end{tabular}")
    (DATA / "rq1_extension_table.tex").write_text("\n".join(lines))


def analyse_clusters():
    """Phân biệt độ thuần cấu trúc của lớp mới với điểm sau ghép toàn cục."""
    cache = torch.load(ROOT / "cache/cifar10_features.pt", weights_only=True)
    truth = cache["labels"][~cache["is_labelled"]].numpy()
    observations = []
    for run in pd.read_csv(DATA / "rq2_runs.csv").itertuples():
        pred = np.load(DATA / f"rq2_predictions_{run.seed}_{run.method}.npy")
        matrix = np.zeros((10, 10), dtype=int)
        np.add.at(matrix, (pred, truth), 1)
        clusters, classes = linear_sum_assignment(-matrix)
        mapped = classes[np.argsort(clusters)][pred]
        new = truth >= 5
        observations.append(dict(seed=run.seed, method=run.method,
            occupied=int(np.unique(pred).size), new_occupied=int(np.unique(pred[new]).size),
            new_to_old_pct=100 * np.mean(mapped[new] < 5),
            new_ari=adjusted_rand_score(truth[new], pred[new]),
            new_accuracy=100 * np.mean(mapped[new] == truth[new])))
    pd.DataFrame(observations).to_csv(DATA / "rq2_cau_truc_cum.csv", index=False)


if __name__ == "__main__":
    analyse_prior()
    analyse_clusters()
