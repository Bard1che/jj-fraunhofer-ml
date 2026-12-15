"""M5 鲁棒性阶梯：噪声幅度 / B 轴标定误差对三任务的影响。

用法：
    python scripts/evaluate_robustness.py --task A --config configs/taskA.yaml --run runs/taskA
    （B / C 同理；默认读取该 run 的 config.yaml 快照）

输出：
    reports/M5_robustness_{task}.json
    reports/figs/M5_robustness_{task}.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from jjml.data.torch_data import build_input, load_task_dataset
from jjml.models.cnn1d import build_classifier, build_ic_inverter, build_regressor
from jjml.train import _predict, _rel_l2

BUILDERS = {"A": build_ic_inverter, "B": build_classifier, "C": build_regressor}
NOISE_LEVELS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.10]
CALIB_LEVELS = [0.98, 1.00, 1.02, 1.05, 1.10]


def _metrics(task: str, pred: np.ndarray, ds: JJTaskDataset) -> dict:
    if task == "A":
        rel = _rel_l2(pred, ds.rho)
        return {"median": float(np.median(rel)), "mean": float(np.mean(rel)),
                "frac_within_5pct": float(np.mean(rel <= 0.05))}
    if task == "B":
        return {"accuracy": float(np.mean(pred.argmax(axis=1) == ds.shape))}
    err = np.abs(pred * 10.0 - ds.W * 1e6) / (ds.W * 1e6)
    return {"median": float(np.median(err)), "frac_within_5pct": float(np.mean(err <= 0.05))}


def _main_metric(task: str, m: dict) -> float:
    if task == "B":
        return m["accuracy"]
    return m["median"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["A", "B", "C"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()

    task = args.task.upper()
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    run_dir = Path(args.run)
    with open(run_dir / "config.yaml", encoding="utf-8") as fh:
        run_cfg = yaml.safe_load(fh)
    model = BUILDERS[task](run_cfg.get("model", {}))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.eval()

    ds = load_task_dataset(task, cfg["dataset"], 2)
    if task == "C":
        B = ds.B.astype(float)

        def make_x(ic: np.ndarray) -> np.ndarray:
            return ds.build_x(ic)

        def warp(ic: np.ndarray, alpha: float) -> np.ndarray:
            return np.stack([np.interp(B / alpha, B, c) for c in ic])
    else:
        u = ds.u

        def make_x(ic: np.ndarray) -> np.ndarray:
            return build_input(task, u, ic, ds.shape, ds.W, ds.d_eff)

        def warp(ic: np.ndarray, alpha: float) -> np.ndarray:
            return np.stack([np.interp(u / alpha, u, c) for c in ic])

    clean = ds.clean

    noise_results = []
    for idx, sigma in enumerate(NOISE_LEVELS):
        rng = np.random.default_rng(1000 + idx)
        ic = clean * (1.0 + sigma * rng.standard_normal(clean.shape))
        ic = np.clip(ic, 0.0, None)
        metrics = _metrics(task, _predict(model, make_x(ic)), ds)
        metrics["sigma"] = sigma
        noise_results.append(metrics)

    calib_results = []
    for alpha in CALIB_LEVELS:
        ic = warp(clean, alpha)
        metrics = _metrics(task, _predict(model, make_x(ic)), ds)
        metrics["alpha"] = alpha
        calib_results.append(metrics)

    result = {"task": task, "run": str(run_dir), "noise": noise_results, "calibration": calib_results}
    out_json = Path("reports") / f"M5_robustness_{task}.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ax = axes[0]
    ax.plot([r["sigma"] * 100 for r in noise_results],
            [_main_metric(task, r) for r in noise_results], "o-")
    ax.set_xlabel("multiplicative noise sigma (%)")
    ax.set_ylabel("accuracy" if task == "B" else "median relative error")
    ax.set_title("Noise robustness")
    ax.grid(alpha=0.3)
    if task == "B":
        ax.axhline(0.9, color="gray", ls="--", lw=1, label="target 90%")
        ax.legend(fontsize=8)
    else:
        ax.axhline(0.05, color="gray", ls="--", lw=1, label="target 5%")
        ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(CALIB_LEVELS, [_main_metric(task, r) for r in calib_results], "s-", color="C1")
    ax.set_xlabel("B-axis scale error alpha")
    ax.set_ylabel("accuracy" if task == "B" else "median relative error")
    ax.set_title("B-axis calibration robustness")
    ax.grid(alpha=0.3)
    fig.suptitle(f"Task {task} robustness (single model: {run_dir.name})")
    fig.tight_layout()
    fig_path = Path("reports") / "figs" / f"M5_robustness_{task}.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("figure:", fig_path.resolve())


if __name__ == "__main__":
    main()
