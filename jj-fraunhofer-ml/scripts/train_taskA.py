"""T-A 训练入口（M4）。用法见 PLAN_v2.md §5。

    python scripts/train_taskA.py --config configs/taskA.yaml
"""

from __future__ import annotations

import argparse
import json

from jjml.train import train_task


def main() -> None:
    parser = argparse.ArgumentParser(description="T-A：剖面反演训练")
    parser.add_argument("--config", default="configs/taskA.yaml")
    args = parser.parse_args()
    metrics = train_task(args.config)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
