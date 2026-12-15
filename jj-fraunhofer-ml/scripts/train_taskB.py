"""T-B 训练入口（M4）。用法见 PLAN_v2.md §5。

    python scripts/train_taskB.py --config configs/taskB.yaml
"""

from __future__ import annotations

import argparse
import json

from jjml.train import train_task


def main() -> None:
    parser = argparse.ArgumentParser(description="T-B：形状分类训练")
    parser.add_argument("--config", default="configs/taskB.yaml")
    args = parser.parse_args()
    metrics = train_task(args.config)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
