"""生成现实性 holdout 数据集（M8）。

    # 全部 tier（8 个，每个 1000 样本，CPU ~40 s）
    python scripts/make_reality_holdout.py --config configs/reality_prior.yaml

    # 单个 tier / 冒烟测试
    python scripts/make_reality_holdout.py --tiers T0_ideal --n-samples 50 --no-qc
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from jjml.data.generate_reality import generate_reality_holdout, summarize_reality


def _load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    forward_path = Path(cfg.pop("forward_config"))
    with open(forward_path, encoding="utf-8") as fh:
        cfg["forward"] = yaml.safe_load(fh)
    return cfg


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="生成现实性 holdout（M8）")
    parser.add_argument("--config", default="configs/reality_prior.yaml")
    parser.add_argument("--tiers", nargs="+", default=None, help="缺省生成全部 tier")
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-qc", action="store_true", help="不打印每个 tier 的摘要")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    tiers = args.tiers or list(cfg["tiers"])

    t0 = time.perf_counter()
    summaries = []
    for tier in tiers:
        path = generate_reality_holdout(cfg, tier, n_samples=args.n_samples, seed=args.seed)
        if not args.no_qc:
            summary = summarize_reality(path)
            summaries.append(summary)
            print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"[done] {len(tiers)} tiers in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
