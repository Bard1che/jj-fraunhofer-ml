# jj-fraunhofer-ml

小尺寸约瑟夫森结夫琅禾费干涉的机器学习反演（课程研究项目，CPU-only）。

> 这是代码、测试与报告子目录。**项目总览、关键结果与文档导航见仓库根 [`README.md`](../README.md)**。
> 冷启动建议先读 [`../START_HERE.md`](../START_HERE.md)（一页：现状 / 下一步 / 文件地图）。

## 快速开始

环境：Python ≥ 3.10；主要开发环境为 Windows / PowerShell。

```powershell
python -m venv .venv
& .\.venv\Scripts\python -m pip install -e ".[dev,ml]"
& .\.venv\Scripts\python -m pytest -q          # 187 passed, 1 skipped
& .\.venv\Scripts\python scripts\fit_ghatak_readout.py  # M17，直接使用偏压剖面 CSV
& .\.venv\Scripts\python scripts\make_figs_m17.py
& .\.venv\Scripts\python scripts\analyze_ghatak_lobes.py  # M15，两器件热图对比和整段留出
```

> `tests/test_models.py` 依赖 torch，完整测试请安装 `.[dev,ml]`；仅 `.[dev]`（无 torch）时模型测试会在收集阶段失败。

测试中唯一的 skip 是 L4 自场（sine-Gordon）占位；`forward_v3.solve_self_field()` 目前显式抛
`NotImplementedError`，自场只通过 `meta/self_field_flag` 标记。

## 项目在做什么

从约瑟夫森结的夫琅禾费干涉图案 $I_c(B)$ 反推电流空间分布与器件参数。正向模型已从 v1 演进到 v3：

- **v1**：理想平面结，$I_c(u)=|\int \rho(v)e^{i2\pi uv}dv|$，$u=BWd_{\mathrm{eff}}/\Phi_0$；
- **v2**：Clem 有限条带屏蔽修正（$u_2$ 与 $G(v;L/W)$）；
- **v3（当前）**：磁通聚焦 $\eta$、$d_{\mathrm{eff}}(T)=L_j+\lambda_{L1}(T)+\lambda_{L2}(T)$、CPR 谐波、非对称剖面、完整 $V(I)$ 测量模拟。

M8 之后项目从"理想模型下的 ML benchmark"重定位为**面向真实器件的物理推断与可辨识性**：ML 用于后验推断 / 代理正演 / 初始化，主线是参数可辨识性、误差模型与模型失配。M0–M7 的 T-A/T-B/T-C 指标是条件指标，引用时须带前提，详见 [`../PLAN_v3.md`](../PLAN_v3.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `src/jjml/physics/` | `forward`(v1) / `forward_v2`(Clem) / `forward_v3` / `applicability` / `profiles` / `constants` |
| `src/jjml/data/` | 数据生成（v1/v2/v3/reality）、测量模拟、器件注册表、现实先验、真实数据 |
| `src/jjml/models/` | 1D-CNN、可微正演；`npe.py` 为 M11 占位（尚未实现） |
| `src/jjml/baselines/` | 参数拟合、相位恢复、尺寸 FFT |
| `scripts/` | 每里程碑的生成、拟合、审计与绘图脚本 |
| `tests/` | 16 个测试文件（187 passed, 1 skipped） |
| `configs/` | 器件参数出处、数据集、先验与拟合配置 |
| `reports/` | 中文报告、`figs/` 图件与数字 JSON；索引见 [`reports/INDEX.md`](reports/INDEX.md) |
| `literature/` | Ghatak 2018 数字化曲线 |
| `data/real/` | 7 条真实曲线、元数据与拟合结果（小数据，入库） |

生成的 HDF5（`data/`，约 217 MB）与训练产物（`runs/`，22 个目录）不入库；`data/real/` 是例外。

## 常用命令

```powershell
# 现状检查 / 测试
& .\.venv\Scripts\python scripts/project_status.py --brief
& .\.venv\Scripts\python -m pytest -q

# 真实数据主结果（M14b/M14c；data/real 已提供）。单曲线/coverage 必须带 --out/--fig，避免覆盖 M14b
& .\.venv\Scripts\python scripts/fit_hierarchical.py
& .\.venv\Scripts\python scripts/fit_hierarchical.py --block suominen2017 --out reports/M14c_suominen.json --fig reports/figs/M14c_suominen.png
& .\.venv\Scripts\python scripts/fit_hierarchical.py --block kim2025 --out reports/M14c_kim.json --fig reports/figs/M14c_kim.png
& .\.venv\Scripts\python scripts/coverage_hierarchical.py --out reports/M14c_coverage.json   # 约 7 分钟

# 生成数据（按需）
& .\.venv\Scripts\python scripts/make_dataset_v3.py --config configs/dataset_v3.yaml
& .\.venv\Scripts\python scripts/make_dataset_v3.py --config configs/dataset_v3.yaml --axis B --n-samples 1000 --points 2049 --w-max-um 3 --output data/v3/dataset_B.h5

# 其他审计 / 拟合
& .\.venv\Scripts\python scripts/audit_param_rank.py
& .\.venv\Scripts\python scripts/fit_real_data.py
```

完整命令（数据 → 基线 → 训练 → 评估 → 各里程碑审计）见 [`AGENTS.md`](AGENTS.md) 与 [`../HANDOVER.md`](../HANDOVER.md) §6。

## 当前状态

- ✅ **M0–M7**：骨架、v1 正演、数据集、基线、1D-CNN 三任务、鲁棒性/OOD/歧义审计、Clem v2、结题报告。
- ✅ **M8**：参数溯源（16 项）、$\Lambda/\ell/\lambda_J$ 适用域、8 层现实性 holdout。
- ✅ **M9**：物理 v3（$\eta$ / $d_{\mathrm{eff}}(T)$ / CPR / 非对称 / 完整 $V(I)$）、数据集 v3、可辨识性结论。
- ✅ **M10 / M12**：7 条真实曲线、绝对 B 轴、模型比较；参数通道（13 旋钮 → 4 条清晰通道；1% 下有效秩 6、3% 下 3 条）与似然修正。
- ✅ **M13 / M14**：相关噪声负结果；残差被诊断为器件级模型失配。
- ✅ **M14b / M14c**：分层失配（$f(u)$ 共享 + $g_c(u)$ 每曲线 + 白噪声）、单曲线扩展与真实残差 coverage。
- ✅ **[M15](reports/M15_ghatak.md)**：修正 Ghatak 场轴、对比两器件的低偏压热图与通道干涉预测。旧版 Ghatak 拟合仅作历史复现。
- ✅ **[M16](reports/M16_readout.md)**：在遮挡下约束多电压交点与固定偏压段电压差，检验 RSJ 相容性。
- ✅ **[M17](reports/M17_profiles.md)**：比较热相位扩散与慢偏流涨落，用偏压留出区分背景、反转和完整图案迁移。
- 🔲 **M11（暂缓）**：先区分超流重分配、相位变化与测量展宽，见 [`reports/M11_plan.md`](reports/M11_plan.md)。

核心结论、关键数字与图见仓库根 [`README.md`](../README.md) 和 `reports/`。

## 文档

- [`../START_HERE.md`](../START_HERE.md) — 一页速览：现状 / 下一步 / 按任务查文件 / 硬约束
- [`AGENTS.md`](AGENTS.md) — 代码约定、20 条项目不变量、测试与数据规范
- [`reports/INDEX.md`](reports/INDEX.md) — 报告清单
- [`../HANDOVER.md`](../HANDOVER.md) — 完整交接（§2 已到 M14c；其余多为 M9 快照）
- [`../PLAN_v3.md`](../PLAN_v3.md) — M8+ 物理现实化方案
- [`../PLAN_v2.md`](../PLAN_v2.md) — M0–M7 历史方案

## 引用与许可

MIT License，见 [`../LICENSE`](../LICENSE)。如用于研究或课程展示，请注明来源并链接本仓库。
