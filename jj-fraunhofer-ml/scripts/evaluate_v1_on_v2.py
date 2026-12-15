"""M6 评估：把 v1 训练好的模型放到 v2（Clem 屏蔽修正）数据上，量跨物理退化。

用法：
    # v1 模型（3-seed 集成）在 v1.1（对照）与 v2（跨模型）上的表现
    python scripts/evaluate_v1_on_v2.py --task A --runs runs/taskA runs/taskA_s1 runs/taskA_s2 \
        --dataset data/v2/dataset.h5 --control data/v1_1/dataset.h5 --tag v1onv2_A

    # v2 上重训的模型（对照：证明 v2 物理本身可学）
    python scripts/evaluate_v1_on_v2.py --task A --runs runs/taskA_v2 --dataset data/v2/dataset.h5 \
        --control data/v1_1/dataset.h5 --tag v2trained_A

输出：reports/M6_<tag>.json（指标）+ reports/figs/M6_<tag>.png（图）。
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

from jjml.data.torch_data import load_task_dataset
from jjml.models.cnn1d import build_classifier, build_ic_inverter
from jjml.train import SHAPE_NAMES, _macro_f1, _predict, _rel_l2

BUILDERS = {"A": build_ic_inverter, "B": build_classifier}
LAMBDA_BINS = [0.1, 0.2, 0.35, 0.6, 1.0, 2.01]


def _load_models(task: str, runs: list[str]) -> list[torch.nn.Module]:
    models = []
    for run in runs:
        run_dir = Path(run)
        with open(run_dir / "config.yaml", encoding="utf-8") as fh:
            run_cfg = yaml.safe_load(fh)
        model = BUILDERS[task](run_cfg.get("model", {}))
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
        model.eval()
        models.append(model)
    return models


def _predict_ensemble(task: str, models, x: np.ndarray) -> np.ndarray:
    preds = [_predict(m, x) for m in models]
    if task == "A":
        return np.mean(preds, axis=0)
    probs = [torch.softmax(torch.from_numpy(p), dim=1).numpy() for p in preds]
    return np.mean(probs, axis=0)


def _metrics(task: str, ds, models) -> tuple[dict, np.ndarray]:
    """返回 (指标 dict, 每样本误差数组)。"""
    pred = _predict_ensemble(task, models, ds.x)
    pred_clean = _predict_ensemble(task, models, ds.x_clean)
    if task == "A":
        rel = _rel_l2(pred, ds.rho)
        rel_clean = _rel_l2(pred_clean, ds.rho)
        return {
            "n": int(len(rel)),
            "rel_l2_noisy_median": float(np.median(rel)),
            "rel_l2_noisy_mean": float(np.mean(rel)),
            "rel_l2_clean_median": float(np.median(rel_clean)),
            "rel_l2_clean_mean": float(np.mean(rel_clean)),
            "frac_within_5pct_clean": float(np.mean(rel_clean <= 0.05)),
        }, rel_clean
    y_pred = pred.argmax(axis=1)
    y_pred_clean = pred_clean.argmax(axis=1)
    acc = (y_pred == ds.shape).astype(float)
    return {
        "n": int(len(acc)),
        "accuracy": float(np.mean(acc)),
        "macro_f1": _macro_f1(ds.shape, y_pred, 4),
        "accuracy_clean": float(np.mean(y_pred_clean == ds.shape)),
        "macro_f1_clean": _macro_f1(ds.shape, y_pred_clean, 4),
        "confusion": _confusion(ds.shape, y_pred).tolist(),
    }, 1.0 - acc


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def _binned(l_over_w: np.ndarray, err: np.ndarray, task: str) -> list[dict]:
    out = []
    for lo, hi in zip(LAMBDA_BINS[:-1], LAMBDA_BINS[1:]):
        mask = (l_over_w >= lo) & (l_over_w < hi)
        if not mask.any():
            continue
        row = {
            "lambda": [lo, hi],
            "n": int(mask.sum()),
            "median_err": float(np.median(err[mask])),
            "mean_err": float(np.mean(err[mask])),
        }
        if task == "B":
            row["accuracy"] = float(np.mean(err[mask] == 0.0))
        out.append(row)
    return out


def _by_shape(l_over_w: np.ndarray, err: np.ndarray, shape: np.ndarray) -> dict:
    out = {}
    for sid, name in enumerate(SHAPE_NAMES):
        mask = shape == sid
        if mask.any():
            out[name] = {
                "n": int(mask.sum()),
                "median_err": float(np.median(err[mask])),
                "mean_lambda": float(np.mean(l_over_w[mask])),
            }
    return out


def _plot(task: str, l_over_w: np.ndarray, err: np.ndarray, tag: str) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.scatter(l_over_w, err, s=8, alpha=0.35, label="per-sample")
    centres, stats = [], []
    for lo, hi in zip(LAMBDA_BINS[:-1], LAMBDA_BINS[1:]):
        mask = (l_over_w >= lo) & (l_over_w < hi)
        if mask.any():
            centres.append(float(np.mean(l_over_w[mask])))
            stats.append(float(np.median(err[mask])))
    ax.plot(centres, stats, "o-", color="C3", label="median per λ bin")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\lambda = L/W$")
    ax.set_ylabel("relative L2 error" if task == "A" else "error rate (1-acc)")
    ax.set_title(f"M6 {tag}: degradation vs L/W")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path("reports") / "figs" / f"M6_{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


_RUNS: list[str] = []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["A", "B"])
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--dataset", default="data/v2/dataset.h5")
    parser.add_argument("--control", default="data/v1_1/dataset.h5")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    global _RUNS
    _RUNS = list(args.runs)
    task = args.task.upper()
    tag = args.tag or f"v1onv2_{task}"

    result: dict = {"task": task, "runs": _RUNS, "dataset": args.dataset}
    models = _load_models(task, _RUNS)
    own = load_task_dataset(task, args.dataset, 2)
    own_metrics, own_err = _metrics(task, own, models)
    result["on_eval_dataset"] = own_metrics
    result["by_lambda"] = _binned(own.l_over_w, own_err, task)
    result["by_shape"] = _by_shape(own.l_over_w, own_err, own.shape)

    if args.control and Path(args.control).exists():
        ctrl = load_task_dataset(task, args.control, 2)
        ctrl_metrics, _ = _metrics(task, ctrl, models)
        result["on_control_v1_1"] = ctrl_metrics

    if not args.no_plot:
        result["figure"] = _plot(task, own.l_over_w, own_err, tag)

    out = Path("reports") / f"M6_{tag}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
