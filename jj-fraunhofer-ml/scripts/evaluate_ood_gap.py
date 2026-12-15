"""M5 OOD 对照：对每个 OOD 模型，分别在同分布子集与 OOD 子集上评估。

输出：reports/M5_ood_gap.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from jjml.data.torch_data import load_task_dataset
from jjml.models.cnn1d import build_classifier, build_ic_inverter, build_regressor
from jjml.models.torch_forward import ICForward
from jjml.train import _evaluate

BUILDERS = {"A": build_ic_inverter, "B": build_classifier, "C": build_regressor}

CASES = [
    {
        "name": "family_A",
        "task": "A",
        "run": "runs/ood_family_taskA",
        "in_domain": {"families": [0]},
        "ood": {"families": [1]},
        "label": "Fourier -> GMM",
    },
    {
        "name": "family_B",
        "task": "B",
        "run": "runs/ood_family_taskB",
        "in_domain": {"families": [0]},
        "ood": {"families": [1]},
        "label": "Fourier -> GMM",
    },
    {
        "name": "family_C",
        "task": "C",
        "run": "runs/ood_family_taskC",
        "in_domain": {"families": [0]},
        "ood": {"families": [1]},
        "label": "Fourier -> GMM",
    },
    {
        "name": "wextrap_A",
        "task": "A",
        "run": "runs/ood_wextrap_taskA",
        "in_domain": {"max_w_um": 8.0},
        "ood": {"min_w_um": 8.0},
        "label": "W<=8 -> W>8 um",
    },
    {
        "name": "wextrap_C",
        "task": "C",
        "run": "runs/ood_wextrap_taskC",
        "in_domain": {"max_w_um": 8.0},
        "ood": {"min_w_um": 8.0},
        "label": "W<=8 -> W>8 um",
    },
    {
        "name": "shape_C",
        "task": "C",
        "run": "runs/ood_shape_taskC",
        "in_domain": {"exclude_shape": 3},
        "ood": {"only_shape": 3},
        "label": "no-trapezoid -> trapezoid",
    },
]


def _short(metrics: dict, task: str) -> dict:
    if task == "A":
        return {
            "n": metrics["n"],
            "rel_l2_clean_median": metrics["rel_l2_clean_median"],
            "rel_l2_clean_mean": metrics["rel_l2_clean_mean"],
        }
    if task == "B":
        return {"n": metrics["n"], "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]}
    return {
        "n": metrics["n"],
        "rel_err_median": metrics["rel_err_median"],
        "rel_err_mean": metrics["rel_err_mean"],
        "frac_within_5pct": metrics["frac_within_5pct"],
    }


def main() -> None:
    results = {}
    for case in CASES:
        task = case["task"]
        run = Path(case["run"])
        with open(run / "config.yaml", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        model = BUILDERS[task](cfg.get("model", {}))
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
        model.eval()
        entry = {"task": task, "label": case["label"], "run": str(run)}
        for kind in ("in_domain", "ood"):
            ds = load_task_dataset(task, cfg["dataset"], 2, **case[kind])
            fwd = ICForward(ds.u, ds.v) if task == "A" else None
            entry[kind] = _short(_evaluate(model, ds, task, fwd), task)
        results[case["name"]] = entry
        print(case["name"], json.dumps(entry, ensure_ascii=False)[:220], flush=True)

    Path("reports/M5_ood_gap.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    err_cases = [k for k, v in results.items() if v["task"] in ("A", "C")]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0))
    ax = axes[0]
    labels = [
        f"{results[k]['task']}: {results[k]['label']}" for k in err_cases
    ]
    x = np.arange(len(err_cases))
    width = 0.36
    in_vals = [
        results[k]["in_domain"]["rel_l2_clean_median"] if results[k]["task"] == "A"
        else results[k]["in_domain"]["rel_err_median"]
        for k in err_cases
    ]
    ood_vals = [
        results[k]["ood"]["rel_l2_clean_median"] if results[k]["task"] == "A"
        else results[k]["ood"]["rel_err_median"]
        for k in err_cases
    ]
    ax.bar(x - width / 2, in_vals, width, label="in-domain")
    ax.bar(x + width / 2, ood_vals, width, label="OOD")
    ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("median relative error")
    ax.set_title("T-A / T-C: in-domain vs OOD")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    acc_in = results["family_B"]["in_domain"]["accuracy"]
    acc_ood = results["family_B"]["ood"]["accuracy"]
    ax.bar(["in-domain", "OOD"], [acc_in, acc_ood], color=["C0", "C1"], alpha=0.85)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy")
    ax.set_title("T-B: Fourier-trained -> GMM test")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig_path = Path("reports/figs/M5_ood_gap.png")
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print("written reports/M5_ood_gap.json and figure")


if __name__ == "__main__":
    main()
