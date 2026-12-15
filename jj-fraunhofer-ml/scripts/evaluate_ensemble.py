"""对同一任务的多随机种子 checkpoint 做集成评估。

用法：
    python scripts/evaluate_ensemble.py --task B --config configs/taskB.yaml \
        --runs runs/taskB runs/taskB_s1 runs/taskB_s2

集成方式：T-A 平均剖面；T-B 平均 softmax 概率；T-C 平均尺寸预测。
输出：runs/taskX_ensemble/metrics.json + 与单模型一致的可视化。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from jjml.data.torch_data import load_task_dataset
from jjml.models.cnn1d import build_classifier, build_ic_inverter, build_regressor
from jjml.train import (
    SHAPE_NAMES,
    _macro_f1,
    _plot_confusion,
    _plot_profiles,
    _plot_size,
    _predict,
    _rel_l2,
)

BUILDERS = {"A": build_ic_inverter, "B": build_classifier, "C": build_regressor}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["A", "B", "C"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    task = args.task.upper()
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    ds = load_task_dataset(task, cfg["dataset"], 2)
    out_dir = Path(args.output or f"runs/task{task}_ensemble")
    out_dir.mkdir(parents=True, exist_ok=True)

    preds, preds_clean = [], []
    for run in args.runs:
        run_dir = Path(run)
        with open(run_dir / "config.yaml", encoding="utf-8") as fh:
            run_cfg = yaml.safe_load(fh)
        model = BUILDERS[task](run_cfg.get("model", {}))
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
        preds.append(_predict(model, ds.x))
        preds_clean.append(_predict(model, ds.x_clean))

    if task == "A":
        pred = np.mean(preds, axis=0)
        pred_clean = np.mean(preds_clean, axis=0)
        rel = _rel_l2(pred, ds.rho)
        rel_clean = _rel_l2(pred_clean, ds.rho)
        metrics = {
            "task": task,
            "n_models": len(args.runs),
            "rel_l2_noisy_median": float(np.median(rel)),
            "rel_l2_noisy_mean": float(np.mean(rel)),
            "rel_l2_clean_median": float(np.median(rel_clean)),
            "rel_l2_clean_mean": float(np.mean(rel_clean)),
            "frac_within_5pct_clean": float(np.mean(rel_clean <= 0.05)),
        }
        _plot_profiles(ds, pred, out_dir / "example_profiles.png")
    elif task == "B":
        probs = np.mean([torch.softmax(torch.from_numpy(p), dim=1).numpy() for p in preds], axis=0)
        probs_clean = np.mean(
            [torch.softmax(torch.from_numpy(p), dim=1).numpy() for p in preds_clean], axis=0
        )
        y_pred = probs.argmax(axis=1)
        y_pred_clean = probs_clean.argmax(axis=1)
        metrics = {
            "task": task,
            "n_models": len(args.runs),
            "accuracy": float(np.mean(y_pred == ds.shape)),
            "macro_f1": _macro_f1(ds.shape, y_pred, len(SHAPE_NAMES)),
            "accuracy_clean": float(np.mean(y_pred_clean == ds.shape)),
            "macro_f1_clean": _macro_f1(ds.shape, y_pred_clean, len(SHAPE_NAMES)),
        }
        _plot_confusion(ds.shape, y_pred, out_dir / "confusion.png")
    else:
        pred = np.mean(preds, axis=0)
        w_true = ds.W * 1e6
        w_pred = pred * 10.0
        err = np.abs(w_pred - w_true) / w_true
        by_shape = {}
        for sid, name in enumerate(SHAPE_NAMES):
            mask = ds.shape == sid
            if mask.any():
                by_shape[name] = float(np.median(err[mask]))
        metrics = {
            "task": task,
            "n_models": len(args.runs),
            "rel_err_median": float(np.median(err)),
            "rel_err_mean": float(np.mean(err)),
            "frac_within_5pct": float(np.mean(err <= 0.05)),
            "rel_err_median_by_shape": by_shape,
        }
        _plot_size(ds, pred, out_dir / "size_scatter.png")

    metrics["runs"] = [str(r) for r in args.runs]
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
