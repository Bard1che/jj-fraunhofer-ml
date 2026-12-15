"""生成 v3 数据集（M9）。

    # 全量（configs/dataset_v3.yaml：5000 样本，CPU ~40 s）
    python scripts/make_dataset_v3.py --config configs/dataset_v3.yaml

    # 冒烟测试 / 小样本
    python scripts/make_dataset_v3.py --n-samples 200 --output data/v3/smoke.h5 --no-qc

    # 真实数据式固定 B 轴（需同时把 geometry.W_um 收窄，见配置头说明）
    python scripts/make_dataset_v3.py --axis B --n-samples 1000 --output data/v3/dataset_B.h5 \
        --w-max-um 3

    # 只看先验 + 适用域（不生成曲线，~0.1 s）
    python scripts/make_dataset_v3.py --prior-summary
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from jjml.data.generate_v3 import generate_dataset_v3, summarize_v3, v3_prior_summary


def _load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = path
    return cfg


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="生成数据集 v3（M9）")
    parser.add_argument("--config", default="configs/dataset_v3.yaml")
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--axis", choices=["u", "B"], default=None, help="磁通轴类型")
    parser.add_argument("--points", type=int, default=None, help="网格点数")
    parser.add_argument("--w-max-um", type=float, default=None, help="W 采样上限（μm）")
    parser.add_argument("--no-noise", action="store_true", help="关闭噪声（调试用）")
    parser.add_argument("--sweep-points", type=int, default=None, help="V(I) 扫描点数（0=解析）")
    parser.add_argument("--no-qc", action="store_true", help="不打印摘要")
    parser.add_argument("--prior-summary", action="store_true", help="只统计先验与适用域")
    parser.add_argument("--json-out", default=None, help="把摘要写到 JSON")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    if args.n_samples is not None:
        cfg["n_samples"] = args.n_samples
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.output is not None:
        cfg["output"] = args.output
    if args.axis is not None:
        cfg["grid"]["axis"] = args.axis
    if args.points is not None:
        cfg["grid"]["n_points"] = args.points
    if args.w_max_um is not None:
        cfg["geometry"]["W_um"]["hi"] = float(args.w_max_um)
    if args.no_noise:
        cfg["noise"]["enabled"] = False
    if args.sweep_points is not None:
        cfg["noise"]["sweep_points"] = int(args.sweep_points)

    if args.prior_summary:
        summary = v3_prior_summary(cfg, n=int(cfg["n_samples"]), seed=int(cfg["seed"]))
        text = json.dumps(summary, indent=2, ensure_ascii=False)
        print(text, flush=True)
        if args.json_out:
            Path(args.json_out).write_text(text, encoding="utf-8")
        return

    path = generate_dataset_v3(cfg)
    summary = summarize_v3(path)
    if not args.no_qc:
        text = json.dumps(summary, indent=2, ensure_ascii=False)
        print(text, flush=True)
        if args.json_out:
            Path(args.json_out).write_text(text, encoding="utf-8")
    print(f"[done] {path} in {summary['generation_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
