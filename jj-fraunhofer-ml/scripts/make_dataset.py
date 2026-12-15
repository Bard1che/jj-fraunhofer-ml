"""生成模拟数据集。用法见 PLAN_v2.md §5。

    python scripts/make_dataset.py --config configs/dataset_v1.yaml
    python scripts/make_dataset.py --config configs/dataset_v1.yaml --n-samples 100 --output data/v1/smoke_100.h5

QC 图保存到 reports/figs/。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import yaml

from jjml.data.generate import generate_dataset, summarize_dataset
from jjml.viz import plot_dataset_qc


def _load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    forward_path = Path(cfg.pop("forward_config"))
    with open(forward_path, encoding="utf-8") as fh:
        cfg["forward"] = yaml.safe_load(fh)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="生成数据集 v1")
    parser.add_argument("--config", default="configs/dataset_v1.yaml")
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-qc", action="store_true")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    if args.n_samples is not None:
        cfg["n_samples"] = args.n_samples
    if args.output is not None:
        cfg["output"] = args.output

    t0 = time.perf_counter()
    path = generate_dataset(cfg)
    total = time.perf_counter() - t0

    summary = summarize_dataset(path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"total wall time: {total:.1f}s")

    if not args.no_qc:
        data_tag = Path(path).parent.name
        qc_path = Path("reports") / "figs" / f"{data_tag}_{Path(path).stem}_qc.png"
        qc_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"qc figure: {plot_dataset_qc(path, str(qc_path))}")


if __name__ == "__main__":
    main()
