"""M5 歧义/简并审计。

三项检查：
1. T-B：梯形斜率（0.2–0.4）与分类准确率的关系——量化 diamond↔trapezoid 近简并；
2. T-A/T-B：测试集曲线空间的最近邻分析——不同形状之间的图案相似度；
3. T-C：d_eff 相对偏差对 W 估计的系统性影响——量化 W–d_eff 简并。

输出：reports/M5_ambiguity.json、reports/figs/M5_ambiguity.png
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from jjml.data.torch_data import JJTaskDataset, load_task_dataset
from jjml.models.cnn1d import build_classifier, build_regressor
from jjml.physics.constants import PHI0
from jjml.physics.forward import ic_curve_fine
from jjml.train import _predict

SHAPES = ["rect", "ellipse", "diamond", "trapezoid"]


def main() -> None:
    with open("configs/taskB.yaml", encoding="utf-8") as fh:
        cfg_b = yaml.safe_load(fh)
    with open("configs/taskC.yaml", encoding="utf-8") as fh:
        cfg_c = yaml.safe_load(fh)
    with h5py.File(cfg_b["dataset"], "r") as f:
        split = f["meta/split"][:]
        shape_all = f["meta/shape_id"][:]
        slope_all = f["meta/slope"][:]
    test_mask = split == 2

    # ---- 1. T-B slope analysis ----
    ds_b = JJTaskDataset(cfg_b["dataset"], "B", 2)
    with open("runs/taskB/config.yaml", encoding="utf-8") as fh:
        run_b = yaml.safe_load(fh)
    model_b = build_classifier(run_b.get("model", {}))
    model_b.load_state_dict(torch.load("runs/taskB/best.pt", map_location="cpu"))
    model_b.eval()
    pred_b = _predict(model_b, ds_b.x).argmax(axis=1)
    correct_b = pred_b == ds_b.shape

    slope = slope_all[test_mask]
    shape = shape_all[test_mask]
    bins = [0.2, 0.25, 0.3, 0.35, 0.4]
    trap_slope_accuracy = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (shape == 3) & (slope >= lo) & (slope < hi)
        if mask.sum() == 0:
            continue
        trap_slope_accuracy.append({
            "bin": [lo, hi],
            "n": int(mask.sum()),
            "accuracy": float(np.mean(correct_b[mask])),
        })
    trap_to_diamond = int(np.sum((shape == 3) & (pred_b == 2)))

    # ---- 2. nearest-neighbour curve similarity ----
    ds_a = JJTaskDataset(cfg_b["dataset"], "B", 2)
    rng = np.random.default_rng(0)
    pick = []
    for sid in range(4):
        pool = np.where(ds_a.shape == sid)[0]
        pick.extend(rng.choice(pool, size=min(100, pool.size), replace=False).tolist())
    pick = np.sort(np.array(pick))
    curves = ds_a.clean[pick]
    labels = ds_a.shape[pick]
    norms = np.linalg.norm(curves, axis=1)
    d2 = norms[:, None] ** 2 + norms[None, :] ** 2 - 2.0 * (curves @ curves.T)
    d2 = np.maximum(d2, 0.0)
    dist = np.sqrt(d2) / (0.5 * (norms[:, None] + norms[None, :]))
    np.fill_diagonal(dist, np.inf)
    pair_distances = {}
    nn_dist_by_shape = {s: [] for s in range(4)}
    for i in range(pick.size):
        mask_other = labels != labels[i]
        j = np.where(mask_other)[0][np.argmin(dist[i, mask_other])]
        key = tuple(sorted((int(labels[i]), int(labels[j]))))
        pair_distances.setdefault(key, []).append(float(dist[i, j]))
        nn_dist_by_shape[int(labels[i])].append(float(dist[i, j]))
    pair_summary = {
        f"{SHAPES[a]}-{SHAPES[b]}": {
            "n": len(v),
            "median": float(np.median(v)),
        }
        for (a, b), v in sorted(pair_distances.items())
    }

    # ---- 3. T-C d_eff sensitivity ----
    ds_c = load_task_dataset("C", cfg_c["dataset"], 2)
    with open("runs/taskC/config.yaml", encoding="utf-8") as fh:
        run_c = yaml.safe_load(fh)
    model_c = build_regressor(run_c.get("model", {}))
    model_c.load_state_dict(torch.load("runs/taskC/best.pt", map_location="cpu"))
    model_c.eval()
    ratios = [0.90, 0.95, 1.00, 1.05, 1.10]
    deff_results = []
    B_c = ds_c.B.astype(float)
    v_c = np.linspace(-0.5, 0.5, ds_c.rho.shape[1])
    for ratio in ratios:
        curves = np.empty_like(ds_c.clean)
        for i in range(len(ds_c)):
            u_curve = (B_c * 1e-3) * (ds_c.W[i] * ds_c.d_eff * ratio / PHI0)
            curves[i] = ic_curve_fine(u_curve, ds_c.rho[i], v_c)
        pred = _predict(model_c, ds_c.build_x(curves)) * 10.0
        rel = pred / (ds_c.W * 1e6) - 1.0
        deff_results.append({
            "d_eff_ratio": ratio,
            "median_signed_bias": float(np.median(rel)),
            "median_abs_error": float(np.median(np.abs(rel))),
        })

    result = {
        "trap_slope_accuracy": trap_slope_accuracy,
        "trapezoid_to_diamond_misclassified": trap_to_diamond,
        "nn_curve_distance_by_pair": pair_summary,
        "nn_curve_distance_median_by_true_shape": {
            SHAPES[s]: float(np.median(v)) for s, v in nn_dist_by_shape.items() if v
        },
        "deff_sensitivity": deff_results,
    }
    Path("reports/M5_ambiguity.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.8))
    ax = axes[0]
    labels_x = [f"{b['bin'][0]:.2f}-{b['bin'][1]:.2f}" for b in trap_slope_accuracy]
    ax.bar(labels_x, [b["accuracy"] for b in trap_slope_accuracy], color="C3", alpha=0.85)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("trapezoid slope")
    ax.set_ylabel("accuracy")
    ax.set_title("T-B accuracy vs trapezoid slope")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    pairs = list(pair_summary.keys())
    ax.bar(pairs, [pair_summary[p]["median"] for p in pairs], color="C0", alpha=0.85)
    ax.set_ylabel("median NN curve distance")
    ax.set_title("Pattern-space nearest neighbours")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    ax.plot([d["d_eff_ratio"] for d in deff_results],
            [100 * d["median_signed_bias"] for d in deff_results], "o-", color="C2")
    ax.set_xlabel("assumed d_eff / true d_eff")
    ax.set_ylabel("median W bias (%)")
    ax.set_title("T-C W-d_eff degeneracy")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig_path = Path("reports/figs/M5_ambiguity.png")
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("figure:", fig_path.resolve())


if __name__ == "__main__":
    main()
