"""生成 v2 数据集（M6：Clem 2010 有限条带屏蔽修正）。

    python scripts/make_dataset_v2.py --config configs/dataset_v2.yaml
    python scripts/make_dataset_v2.py --config configs/dataset_v2.yaml --n-samples 100 --output data/v2/smoke_100.h5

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

from jjml.data.generate_v2 import generate_dataset_v2, summarize_dataset_v2
from jjml.viz import plot_dataset_qc


def _load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    forward_path = Path(cfg.pop("forward_config"))
    with open(forward_path, encoding="utf-8") as fh:
        cfg["forward"] = yaml.safe_load(fh)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="生成数据集 v2（Clem 屏蔽修正）")
    parser.add_argument("--config", default="configs/dataset_v2.yaml")
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-qc", action="store_true")
    parser.add_argument(
        "--lambda-fixed",
        type=float,
        default=None,
        help="固定 λ=L/W（用于 λ→0 的管道自检；缺省按配置对数均匀采样）",
    )
    args = parser.parse_args()

    cfg = _load_config(args.config)
    if args.n_samples is not None:
        cfg["n_samples"] = args.n_samples
    if args.output is not None:
        cfg["output"] = args.output
    if args.lambda_fixed is not None:
        cfg["geometry"]["L_over_W_fixed"] = float(args.lambda_fixed)

    t0 = time.perf_counter()
    path = generate_dataset_v2(cfg)
    total = time.perf_counter() - t0

    summary = summarize_dataset_v2(path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"total wall time: {total:.1f}s")

    if not args.no_qc:
        data_tag = Path(path).parent.name
        qc_path = Path("reports") / "figs" / f"{data_tag}_{Path(path).stem}_qc.png"
        qc_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"qc figure: {plot_dataset_qc(path, str(qc_path))}")


if __name__ == "__main__":
    main()
