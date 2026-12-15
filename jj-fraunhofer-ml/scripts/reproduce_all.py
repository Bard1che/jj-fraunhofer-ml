"""一键复现入口（M7）：按顺序跑完「数据 → 基线 → 训练 → 集成 → 分析」。

默认单种子训练（各任务 config 已含 seed=0 与 output 目录）；3-seed 完整复现见
`../HANDOVER.md` §6（改 config 的 seed/output 后多跑几遍再 `evaluate_ensemble`）。

用法：
    python scripts/reproduce_all.py              # 全流程（单种子）
    python scripts/reproduce_all.py --dry-run    # 只打印将执行的命令，不运行
    python scripts/reproduce_all.py --only data  # 只跑数据生成（data|baselines|train|analysis）
"""

from __future__ import annotations

import subprocess
import sys
from typing import Sequence

# 每步：(步骤名, 命令行参数表)。脚本一律用当前解释器（.venv 的 python）执行。
STEPS: dict[str, Sequence[Sequence[str]]] = {
    "data": [
        ("生成训练主数据 v1.1", ["scripts/make_dataset.py", "--config", "configs/dataset_v1_1.yaml"]),
        ("生成 T-C 固定 B 轴数据 v1.2-tc", ["scripts/make_dataset_tc.py", "--config", "configs/dataset_tc.yaml"]),
        ("生成 v2（Clem 屏蔽修正）数据（M6）", ["scripts/make_dataset_v2.py", "--config", "configs/dataset_v2.yaml"]),
        ("生成现实性 holdout（M8，8 tier×1000）", ["scripts/make_reality_holdout.py", "--config", "configs/reality_prior.yaml"]),
        # M9：物理 v3 数据集（5000 样本，固定 u；~4 s）
        ("生成 v3（物理 v3：η/d_eff(T)/CPR/非对称/V(I)）数据（M9）", ["scripts/make_dataset_v3.py", "--config", "configs/dataset_v3.yaml"]),
        # M9：真实数据式固定 B 轴变体（1000 样本，2049 点，W≤3 μm；~9 s）
        (
            "生成 v3 固定 B 轴变体（M9）",
            [
                "scripts/make_dataset_v3.py", "--config", "configs/dataset_v3.yaml",
                "--axis", "B", "--n-samples", "1000", "--points", "2049",
                "--w-max-um", "3", "--output", "data/v3/dataset_B.h5",
            ],
        ),
    ],
    "baselines": [
        ("经典基线（参数拟合 / GS-HIO / 零点间距）", ["scripts/evaluate_baselines.py", "--config", "configs/baselines_v1_1.yaml"]),
    ],
    "train": [
        ("训练 T-A 剖面反演", ["scripts/train_taskA.py", "--config", "configs/taskA.yaml"]),
        ("训练 T-B 形状分类", ["scripts/train_taskB.py", "--config", "configs/taskB.yaml"]),
        ("训练 T-C 尺寸回归", ["scripts/train_taskC.py", "--config", "configs/taskC.yaml"]),
    ],
    "analysis": [
        ("T-A 鲁棒性", ["scripts/evaluate_robustness.py", "--task", "A", "--config", "configs/taskA.yaml", "--run", "runs/taskA"]),
        ("T-B 鲁棒性", ["scripts/evaluate_robustness.py", "--task", "B", "--config", "configs/taskB.yaml", "--run", "runs/taskB"]),
        ("T-C 鲁棒性", ["scripts/evaluate_robustness.py", "--task", "C", "--config", "configs/taskC.yaml", "--run", "runs/taskC"]),
        ("OOD 泛化差距", ["scripts/evaluate_ood_gap.py"]),
        ("歧义 / 简并审计", ["scripts/audit_ambiguity.py"]),
        ("文献曲线对照", ["scripts/literature_comparison.py"]),
        # M6：报告里的数字用 3-seed 集成（tag=v1onv2_{A,B}）；这里单种子跑一份 s1 后缀的副本，
        # 避免覆盖报告引用的 JSON。3-seed 命令见 reports/M6_clem_screening.md §9。
        ("M6 跨物理评估：v1 模型 → v2 数据（单种子）", ["scripts/evaluate_v1_on_v2.py", "--task", "A", "--runs", "runs/taskA", "--tag", "v1onv2_A_seed0"]),
        ("M6 跨物理评估：v1 模型 → v2 数据（T-B，单种子）", ["scripts/evaluate_v1_on_v2.py", "--task", "B", "--runs", "runs/taskB", "--tag", "v1onv2_B_seed0"]),
        ("M6 λ=L/W 可辨识性", ["scripts/audit_lambda_identifiability.py"]),
        ("M6 报告用图", ["scripts/make_figs_m6.py"]),
        # M8：现实性审计（参数溯源表 + 适用域 + holdout 重评 + d_eff 扫描，CPU ~3 min）。
        # 只读 runs/ 里已有的检查点，不重训。
        ("M8 现实性审计（参数表 / 适用域 / holdout / d_eff）", ["scripts/audit_reality.py"]),
        # M9：物理 v3 审计（先验适用域 / η·d_eff 简并 / 节点抬升 / 测量误差 / 数据集 QC + 5 张图，~40 s）
        ("M9 物理 v3 审计（适用域 / 简并 / 节点 / 测量）", ["scripts/audit_v3.py"]),
    ],
}

_ORDER = ("data", "baselines", "train", "analysis")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    parser.add_argument(
        "--only",
        choices=list(_ORDER),
        default=None,
        help="只跑某一阶段（data|baselines|train|analysis）",
    )
    args = parser.parse_args()

    phases = (args.only,) if args.only else _ORDER
    for phase in phases:
        for label, argv in STEPS[phase]:
            cmd = [sys.executable] + list(argv)
            print(f"\n=== [{phase}] {label} ===\n  {' '.join(cmd)}", flush=True)
            if args.dry_run:
                continue
            rc = subprocess.call(cmd)
            if rc != 0:
                print(f"\n[失败] {label} 退出码 {rc}，中止。", file=sys.stderr)
                return rc
    print("\n复现流程结束。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
