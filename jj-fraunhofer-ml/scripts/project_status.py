"""项目状态快照：把"仓库里到底有什么"变成一条命令（2026-11-04 整理时新增）。

为什么需要它
------------
新会话最贵的一步不是写代码，而是**重建事实**：读 50 KB 的 HANDOVER、翻 `data/`、
猜 `runs/` 里有没有检查点、记不清哪个报告是权威。文档会过时，文件不会。
本脚本只做**观察**，不做判断：

- 代码/文档是否齐全（`--check` 会因此返回非零）；
- `data/` 里每个 HDF5 的样本数/网格/版本（直接读 attrs，不读数据体）；
- `runs/` 里哪些目录有 `best.pt` / `metrics.json`；
- `reports/` 清单与一句话用途（`--write-index` 重新生成 `reports/INDEX.md`）；
- `tests/` 文件数与 `def test_` 计数（**真实结果请跑 pytest**，脚本不替它）。

用法
----
    python scripts/project_status.py            # 完整（~1 s）
    python scripts/project_status.py --brief    # 40 行以内，新会话推荐
    python scripts/project_status.py --write-index   # 重新生成 reports/INDEX.md
    python scripts/project_status.py --check    # 代码/文档缺失 → 退出码 1

设计约束：只依赖标准库 + h5py（项目已有）；不联网、不写数据、不改任何文件（`--write-index` 除外）。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

# 代码/文档：缺失说明仓库坏了（这些都在 git 里）
CODE_REQUIRED = (
    "src/jjml/physics/forward.py",
    "src/jjml/physics/forward_v2.py",
    "src/jjml/physics/forward_v3.py",
    "src/jjml/physics/applicability.py",
    "src/jjml/data/measure.py",
    "src/jjml/data/generate_v3.py",
    "src/jjml/data/devices.py",
    "configs/devices.yaml",
    "configs/dataset_v3.yaml",
    "scripts/project_status.py",
    "scripts/audit_v3.py",
    "reports/M9_physics_v3.md",
    "reports/M8_reality_audit.md",
    "reports/M7_final_report.md",
    "../START_HERE.md",
    "../HANDOVER.md",
    "../PLAN_v3.md",
)

# 数据/训练产物：换机器要重新生成（不入库，`--check` 只提示不报错）
DATA_REGENERABLE = (
    ("data/v1_1/dataset.h5", "scripts/make_dataset.py --config configs/dataset_v1_1.yaml"),
    ("data/v1_1_tc/dataset.h5", "scripts/make_dataset_tc.py --config configs/dataset_tc.yaml"),
    ("data/v2/dataset.h5", "scripts/make_dataset_v2.py --config configs/dataset_v2.yaml"),
    ("data/v3/dataset.h5", "scripts/make_dataset_v3.py --config configs/dataset_v3.yaml"),
    ("data/v3/dataset_B.h5", "scripts/make_dataset_v3.py --config configs/dataset_v3.yaml --axis B "
                             "--n-samples 1000 --points 2049 --w-max-um 3 --output data/v3/dataset_B.h5"),
    ("runs/taskA/best.pt", "scripts/train_taskA.py --config configs/taskA.yaml"),
    ("runs/taskB/best.pt", "scripts/train_taskB.py --config configs/taskB.yaml"),
    ("runs/taskC/best.pt", "scripts/train_taskC.py --config configs/taskC.yaml"),
)

# `--brief` 只列"当前会用到"的主数据集；其余折叠成一行（`--full` 看全部）
PRIMARY_DATA = (
    "data/v1_1/dataset.h5",
    "data/v1_1_tc/dataset.h5",
    "data/v2/dataset.h5",
    "data/v3/dataset.h5",
    "data/v3/dataset_B.h5",
)

# 报告的"一句话用途"（人工维护；新增报告忘了写会退回标题）
REPORT_PURPOSE = {
    "M1_forward_v1.md": "M1 正演 v1 与解析极限",
    "M2_dataset_v1.md": "M2 数据集 v1（10k 样本）",
    "M3_baselines.md": "M3 经典基线（参数拟合 / GS-HIO / 零点间距）",
    "M4_models.md": "M4 三任务 CNN 与 headline 指标",
    "M5_robustness_ood_audit.md": "M5 鲁棒性 / OOD / 歧义 / 文献对照",
    "M6_clem_screening.md": "M6 Clem 屏蔽修正（v2）与跨物理泛化",
    "M7_final_report.md": "M7 结题报告（M0–M7 总结，引用旧指标看这里）",
    "M8_reality_audit.md": "M8 参数溯源 + 适用域 + 现实性 holdout（适用域权威）",
    "M8_parameter_provenance.md": "M8 参数溯源表（16 项，带 grade/source）",
    "M9_physics_v3.md": "**M9 物理 v3 权威结论**（η/d_eff/CPR/非对称/测量 + 可辨识性 + 给 M10 的输入）",
    "M10_real_data.md": "M10 真实数据：数字化、绝对 B 轴拟合、模型比较（2026-11-25 按 M12 修正似然后重算）",
    "M12_parameter_channels.md": "**M12 参数通道**：参数→通道→秩贡献→可辨识性判据（回应「参数再多点」）",
    "M12_prep_parameter_channels.md": "M12 前置探针（历史）：秩表 + 残差结构与似然 bug 的发现过程",
    "M13_correlated_noise.md": "**M13 相关噪声**：AR(1)/GP 相关似然的实现、合成 coverage 42%→83%，以及真实残差非平稳的负结果",
    "M14_discrepancy_diagnosis.md": "**M14 失配诊断**：残差是器件级模型失配（跨栅压相关 0.34–0.80、留一 R² 0.28–0.70）；给出分层失配模型与实施计划",
}


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def _fmt_kb(n: float) -> str:
    return f"{n / 1024:,.0f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:,.1f} MB"


def _h5_summary(path: Path) -> dict[str, Any]:
    """只读 attrs 与 shape，不加载数据体。"""
    out: dict[str, Any] = {"path": _rel(path), "size": path.stat().st_size}
    try:
        import h5py  # 延迟导入：--check 时不需要

        with h5py.File(path, "r") as f:
            ic = f["Ic"] if "Ic" in f else None
            out["n"] = int(ic.shape[0]) if ic is not None else -1
            out["n_pts"] = int(ic.shape[1]) if ic is not None else -1
            attrs = f.attrs
            out["version"] = str(attrs.get("version", "?"))
            out["model"] = str(attrs.get("forward_model", "?"))
            out["axis"] = str(attrs.get("axis", "u"))
            out["extra"] = ", ".join(sorted(k for k in f.keys() if k not in ("u", "Ic", "rho", "meta")))
    except Exception as exc:  # 文件损坏/占用：如实报告，不崩
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _git_info() -> str:
    def run(*args: str) -> str:
        try:
            r = subprocess.run(
                ["git", *args], cwd=REPO, capture_output=True, text=True, timeout=5
            )
            return r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""

    branch = run("symbolic-ref", "--short", "HEAD") or run("rev-parse", "--abbrev-ref", "HEAD") or "?"
    head = run("rev-parse", "--short", "HEAD")
    if not head:
        return f"分支 {branch}，**无提交**（2026-10-21 用户选择暂不提交）"
    dirty = "（有未提交改动）" if run("status", "--short") else "（干净）"
    return f"分支 {branch} @ {head}{dirty}"


def _count_tests() -> tuple[int, int]:
    files = sorted((REPO / "tests").glob("test_*.py"))
    n = sum(
        1 for f in files for line in f.read_text(encoding="utf-8").splitlines()
        if line.lstrip().startswith("def test_")
    )
    return len(files), n


def _report_rows() -> list[dict[str, Any]]:
    rows = []
    for p in sorted((REPO / "reports").glob("*.md")):
        if p.name == "INDEX.md":  # 清单本身不进清单
            continue
        title = ""
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        rows.append(
            {
                "name": p.name,
                "size": p.stat().st_size,
                "title": title or p.stem,
                "purpose": REPORT_PURPOSE.get(p.name, title or p.stem),
            }
        )
    return rows


def write_index() -> Path:
    """把 reports/ 清单写成 reports/INDEX.md（新会话挑报告用）。"""
    rows = _report_rows()
    lines = [
        "# 报告索引（自动生成）",
        "",
        "> 由 `python scripts/project_status.py --write-index` 生成，**不要手改**。",
        "> 挑报告时看「用途」一列；`*.json` 是对应报告的数字底稿，一般不用读。",
        "",
        "| 报告 | 大小 | 用途 |",
        "|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| `{r['name']}` | {_fmt_kb(float(r['size']))} | {r['purpose']} |")
    lines += [
        "",
        "## 图（`reports/figs/`）",
        "",
        "| 前缀 | 里程碑 | 说明 |",
        "|---|---|---|",
        "| `M3_*` / `M5_*` / `M6_*` | M3/M5/M6 | 基线与对照、鲁棒性/OOD、Clem 屏蔽 |",
        "| `M8_*` | M8 | 适用域、现实性落差、`d_eff` 审计 |",
        "| `M9_*` | M9 | v3 对比、节点抬升、先验适用域、测量误差、η·d_eff 简并 |",
        "| `M14b_*` | M14b | T0→T2 残差、失配场后验均值、判据汇总、θ |",
        "| `M14c_*` | M14c | Suominen/Kim 单曲线、Kim 点清理、coverage 的 z 分布 |",
        "| `M15_ghatak.png` | M15 | 按刻度重标热图、通道干涉与分块留出预测 |",
        "| `M16_readout.png` | M16 | 多电压判据、遮挡与固定偏压增量电压差 |",
        "| `M17_profiles.png` | M17 | 展宽、背景电阻、跨栅压比例和隐藏峰外推 |",
        "| `v1_*_qc.png` / `v2_dataset_qc.png` | M2/M6 | 数据集 QC |",
        "",
        "> 看图用单张（低分辨率），**不要一次读整套**；读图很贵。",
        "",
    ]
    out = REPO / "reports" / "INDEX.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="项目状态快照")
    ap.add_argument("--brief", action="store_true", help="40 行以内（新会话推荐）")
    ap.add_argument("--write-index", action="store_true", help="重新生成 reports/INDEX.md")
    ap.add_argument("--check", action="store_true", help="代码/文档缺失则退出码 1")
    args = ap.parse_args()

    missing_code = [p for p in CODE_REQUIRED if not (REPO / p).exists()]
    if args.check:
        # 纯断言：只报结论，不打印全量清单（供 CI / 新会话第一步用）
        if missing_code:
            print("[FAIL] 缺少代码/文档：", file=sys.stderr)
            for p in missing_code:
                print(f"  - {p}", file=sys.stderr)
            return 1
        gone = [p for p, _ in DATA_REGENERABLE if not (REPO / p).exists()]
        print(f"[ok] 代码/文档齐全（{len(CODE_REQUIRED)} 项）")
        if gone:
            print(f"[note] {len(gone)} 项数据/训练产物缺失（换机器正常）：{', '.join(gone)}")
        return 0

    print("=" * 78)
    print("项目状态快照（观察值；文档会过时，文件不会）")
    print("=" * 78)
    print(f"仓库   : {REPO}")
    print(f"Git    : {_git_info()}")

    # ---- 数据集 ----
    data_files = sorted((REPO / "data").rglob("*.h5")) if (REPO / "data").exists() else []
    total_bytes = sum(p.stat().st_size for p in data_files)
    shown = data_files
    if args.brief:
        prim = {str((REPO / p).resolve()) for p in PRIMARY_DATA}
        shown = [p for p in data_files if str(p.resolve()) in prim]
    print(f"\n[数据集] data/ 下 {len(data_files)} 个 HDF5，共 {_fmt_kb(float(total_bytes))}")
    for p in shown:
        s = _h5_summary(p)
        if "error" in s:
            print(f"  {s['path']:<34} {_fmt_kb(float(s['size'])):>9}  ⚠ {s['error']}")
            continue
        print(
            f"  {s['path']:<34} {_fmt_kb(float(s['size'])):>9}  "
            f"n={s['n']:<6} pts={s['n_pts']:<5} v{s['version']:<6} axis={s['axis']:<2} {s['model']}"
        )
    if len(shown) < len(data_files):
        print(f"  …另有 {len(data_files) - len(shown)} 个（reality holdout / deff 扫描等，--full 看全部）")

    # ---- 训练产物 ----
    runs_dir = REPO / "runs"
    run_dirs = sorted(d for d in runs_dir.iterdir() if d.is_dir()) if runs_dir.exists() else []
    if run_dirs:
        have = [d.name + ("✓" if (d / "best.pt").exists() else "✗") for d in run_dirs]
        print(f"\n[训练产物] runs/ 下 {len(run_dirs)} 个目录（✓=有 best.pt，✗=只有日志）")
        print("  " + "  ".join(have))

    # ---- 报告 ----
    rows = _report_rows()
    print(f"\n[报告] reports/ 下 {len(rows)} 个 .md → 清单见 reports/INDEX.md")
    if not args.brief:
        for r in rows:
            print(f"  {r['name']:<32} {_fmt_kb(float(r['size'])):>8}  {r['purpose']}")
    n_figs = len(list((REPO / "reports" / "figs").glob("*.png"))) if (REPO / "reports" / "figs").exists() else 0
    print(f"  （另有 {n_figs} 张图在 reports/figs/，按需单张看）")

    # ---- 测试 ----
    n_files, n_defs = _count_tests()
    print(f"\n[测试] tests/ 下 {n_files} 个文件、{n_defs} 个 `def test_`（参数化会展开更多）")
    if (REPO / "_sandbox_pytest_runner.py").exists():
        print("  真实结果请跑：& .\\.venv\\Scripts\\python .\\_sandbox_pytest_runner.py "
              "-p no:cacheprovider --basetemp .\\.tmp_pytest -q")
    else:
        print("  真实结果请跑：& .\\.venv\\Scripts\\python -m pytest -q（需 .[dev,ml]）")

    # ---- 缺失项 ----
    gone = [(p, cmd) for p, cmd in DATA_REGENERABLE if not (REPO / p).exists()]
    if gone:
        print(f"\n[缺失] {len(gone)} 项数据/训练产物（换机器正常，按命令重生成即可）")
        for p, cmd in gone:
            print(f"  {p:<28} → {cmd}")
    if missing_code:
        print("\n[警告] 缺少代码/文档（--check 会失败）：")
        for p in missing_code:
            print(f"  - {p}")

    if args.write_index:
        out = write_index()
        print(f"\n[已写] {_rel(out)}")

    print("\n下一步：读 ../START_HERE.md §3 的「按任务查文件」，按表只读 1–3 个文件即可开工。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
