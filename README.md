<div align="center">

# 小尺寸约瑟夫森结夫琅禾费干涉的机器学习反演

**Machine-learning inversion of Fraunhofer interference in small Josephson junctions**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-187%20passed%2C%201%20skipped-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-M17%20bias%20profiles-blue)

物理正演 · 参数可辨识性 · 测量误差模型 · 分层模型失配 · 真实数据推断

</div>

> **一句话**：从超导约瑟夫森结的夫琅禾费干涉图案 $I_c(B)$ 中，用物理正演 + 机器学习反推电流空间分布与器件参数，并回答"哪些参数能定住、误差棒是否可信、模型还差在哪里"。
>
> 课程研究项目 · 纯仿真 + 公开文献真实曲线 · CPU-only · 中文文档

![M17 展宽、耗散背景与峰位预测](jj-fraunhofer-ml/reports/figs/M17_profiles.png)

**[M17：为什么反转不等于超流重分配](jj-fraunhofer-ml/reports/M17_profiles.md)**。允许背景电阻随磁场变化，即使不让超流强弱交换，也能预测低偏压反转。但高偏压排除了一个训练最优解；直接复用较高栅压的三窗比例，又错估了 −60 V 的电阻峰位。

*[M15](jj-fraunhofer-ml/reports/M15_ghatak.md)：不用作者拟合线，在 Ghatak 热图上看到相邻场窗的低阻对比度排序随栅压反转。局域通道可产生选择性相消，但尚不能可靠预测反转幅度或确定通道位置。*

**[M16：开关判据与遮挡](jj-fraunhofer-ml/reports/M16_readout.md)**。在 10–20 nA 段不设开关阈值，两个场窗的增量电压差仍随栅压变号。但从图像积分反推的判据电流对遮挡敏感，不能据此认定真实临界电流消失。

---

## 项目简介

小尺寸约瑟夫森结的夫琅禾费干涉图案携带结区电流空间分布的信息。忽略屏蔽时，理想正向模型是一个傅里叶变换：

$$
I_c(u) = \left|\int_{-1/2}^{1/2} \rho(v)\,e^{i2\pi u v}\,dv\right|,
\qquad
u = \frac{B\,W\,d_{\mathrm{eff}}}{\Phi_0},
$$

其中 $\rho(v)$ 是沿结边缘的归一化电流密度，$W$ 是结宽，$d_{\mathrm{eff}}$ 是有效磁厚度，$\Phi_0$ 是磁通量子。测量只给出 $|I_c|$，因此反演本质上是**带物理约束的相位恢复 / 参数推断**问题。

项目最初（M0–M7）是"理想模型下的 ML 反演 benchmark"：用 1D-CNN 做 T-A 电流剖面反演、T-B 形状分类、T-C 尺寸回归，并系统评估基线、鲁棒性、OOD 与歧义性。M8 之后按导师意见**重定位**：

- **主线**是面向真实器件的物理推断与可辨识性——给定器件几何/材料，从 $I_c(B)$ 能推断什么、不能推断什么、还需要什么测量；
- **ML 降为工具**：后验推断（NPE/SBC）、代理正演、初始化与模型比较，而不是替代物理；
- M0–M7 的三个 CNN headline（T-A 4.25%、T-B 91.1%、T-C 3.63%）是**条件指标**，依赖 `d_eff` 固定 100 nm、镜像对称先验、4 类理想形状、乘性高斯噪声等假设，不能当作真实器件性能。

当前物理模型已从 v1 演进到 v3：加入磁通聚焦参数 $\eta$、材料/温度相关的 $d_{\mathrm{eff}}(T)=L_j+\lambda_{L1}(T)+\lambda_{L2}(T)$、CPR 谐波、非对称电流剖面，以及完整的 $V(I)$ 测量模拟。v3 的磁通坐标统一为边缘相位差 $u\equiv\Delta\gamma(W/2)/\pi$；所有 B 轴换算只走 `forward_v3.flux_per_u / u_from_B / B_from_u`。

## 关键结果

> **M15 勘误**：Fig.3 的 16 mT 刻度不在右框，−80 V 还有大段数字化补值。以下 M10–M14c 中 Ghatak 的绝对场参数、误差棒和模型分数仅作历史复现，不再用作器件测量结论或 M11 训练依据。

- **可辨识性（M9 / M12）**：$\eta\cdot d_{\mathrm{eff}}$ 在单曲线上**严格简并**（只依赖乘积）；13 个参数旋钮只有 4 条清晰通道（1% 统计噪声下有效秩 6；3% 模型误差下只剩 3 条），`c2` 在矩形结上结构性为零。结论是"**加参数必须加通道**"，不能靠多拟合参数改善。
- **现实性审计（M8）**：参数逐项溯源（grade/source）、$\Lambda/\ell/\lambda_J$ 适用域判据与 8 层现实性 holdout；实测 Al 器件的 $\Lambda/\min(L_s,W)\approx 0.03$，与 Clem 弱屏蔽条件差约两个数量级。先验中 65% 的样本超过自场阈值，L4 自场只标记、未求解。
- **真实数据（M10 / M12）**：从公开论文图数字化 7 条真实曲线（Ghatak 2018、Suominen 2017、Kim 2025），用**绝对 B 轴**拟合，比较 6 个模型（BIC/Laplace 证据）、留一栅压与 MaxEnt $j(x)$；同时修正了似然中的尺度与 $\sum\log\sigma$ 问题。Ghatak 三条主栅压给出 $\theta=\eta d_{\mathrm{eff}}\approx 529\text{–}539$ nm（含作者标注 $I_c$ 不可靠的 −80 V 为 528–539 nm），$\eta\approx 5.2\text{–}5.3$。
- **失配诊断（M13 / M14）**：相关噪声似然能把合成 coverage 从 42% 修到 83%，但真实残差非平稳（$\chi^2_Q/\mathrm{dof}$ 0.79–2.52）；跨栅压残差相关 0.34–0.80、留一 $R^2$ 0.28–0.70，说明残差主要是**器件级模型失配**，而不是平稳噪声。
- **分层失配（M14b）**：用"共享 $f(u)$ + 每曲线 $g_c(u)$ + 白噪声"建模失配。Ghatak 4 条上 $\chi^2_Q/\mathrm{dof}$ 从 **6.01（T0）→ 2.28（T1）→ 1.00（T2）**，$\theta = 532.3\pm4.4$ nm，T1→T2 移动 1.0σ，$\Delta\mathrm{BIC}(\mathrm{T2}-\mathrm{T1})=-610$。

  ![M14b 分层失配模型](jj-fraunhofer-ml/reports/figs/M14b_hierarchical.png)

- **覆盖率与单曲线（M14c）**：用 T2 的真实残差结构做 12 次合成 coverage，T2 的 1σ 覆盖 **67%**（名义 68% ✓），但 `mean z = −1.00`、`rms z = 1.62`，2σ 仅 **75%**（名义 95% ✗）——尾部偏窄且约有 2 nm 负偏；因此引用 $\theta$ 误差棒需膨胀约 **1.5–1.6×**。T0 对照的 rms $z=5.17$、1σ 覆盖 0%，确认 iid 误差棒严重过信。单曲线 block 能复现点估计（Suominen $\theta=1286.2\pm10.0$ nm；清理 6 个数字化污染点后的 Kim Ic− $\theta=259.5\pm2.4$ nm），但 $f$ 与 $g$ 不可分辨，**单曲线不足以给误差棒**。

> 完整推导、验收数字与局限见 [`reports/M14b_hierarchical_discrepancy.md`](jj-fraunhofer-ml/reports/M14b_hierarchical_discrepancy.md)、[`reports/M14c_single_curve_and_coverage.md`](jj-fraunhofer-ml/reports/M14c_single_curve_and_coverage.md) 与 [`reports/M9_physics_v3.md`](jj-fraunhofer-ml/reports/M9_physics_v3.md)。

## 仓库结构

```text
.
├── README.md                     # 本页
├── LICENSE                       # MIT
├── START_HERE.md                 # 一页速览：现状 / 下一步 / 按任务查文件
├── HANDOVER.md                   # 完整交接（§2 已到 M14c；其余多为 M9 快照；最新状态看 START_HERE 与 reports）
├── PLAN_v2.md                    # M0–M7 历史方案
├── PLAN_v3.md                    # M8+ 物理现实化方案（当前权威）
└── jj-fraunhofer-ml/             # 代码、报告与真实数据
    ├── pyproject.toml            # 依赖与 pytest 配置
    ├── README.md                 # 代码包说明与完整命令
    ├── AGENTS.md                 # 代码约定、项目不变量与复现命令
    ├── src/jjml/
    │   ├── physics/              # forward v1 / v2（Clem）/ v3、适用域、剖面、常数
    │   ├── data/                 # 数据生成、测量模拟、器件参数、先验
    │   ├── models/               # 1D-CNN、可微正演；npe.py 为 M11 占位（尚未实现）
    │   └── baselines/            # 参数拟合 / 相位恢复 / 零点间距
    ├── scripts/                  # 每里程碑的生成、拟合、审计与绘图脚本
    ├── tests/                    # 16 个测试文件；187 passed, 1 skipped
    ├── configs/                  # 器件参数出处、数据集与拟合配置
    ├── reports/                  # 中文报告、图表（reports/figs/）与数字 JSON
    ├── literature/               # Ghatak 2018 数字化曲线
    └── data/real/                # 7 条真实曲线、元数据与拟合结果（小数据，入库）
```

**未纳入本次版本库**：`.venv/`（约 1.1 GB）、`data/` 下生成的 HDF5（21 个，约 217 MB）、`runs/`（22 个训练目录）、`presentation/`（约 75 MB，多份 PPT 与讲稿，含姓名/学号）、`attic/`、`Plan.docx`、缓存与临时文件。`data/real/` 体积小且是 M10–M14 的复现输入，因此随仓库提供；生成数据与训练产物可按下方命令重建。

## 快速开始

环境：Python ≥ 3.10，CPU 即可；主要开发与测试环境为 Windows / PowerShell。私有仓库克隆前需先配置 GitHub 登录或 SSH。

```powershell
git clone https://github.com/Bard1che/jj-fraunhofer-ml.git ml-physics
cd ml-physics\jj-fraunhofer-ml

python -m venv .venv
& .\.venv\Scripts\python -m pip install -e ".[dev,ml]"
& .\.venv\Scripts\python -m pytest -q     # 期望：187 passed, 1 skipped（skip = L4 自场占位）
& .\.venv\Scripts\python scripts\fit_ghatak_readout.py   # M17：从已入库偏压剖面比较展宽、背景与比例
& .\.venv\Scripts\python scripts\make_figs_m17.py
& .\.venv\Scripts\python scripts\analyze_ghatak_lobes.py  # M15：从已入库对比度重做留出预测
```

> `.[ml]` 安装 torch（CNN / 训练也需要）；`tests/test_models.py` 依赖 torch，所以**完整测试请用 `.[dev,ml]`**。只装 `.[dev]` 时不含 torch，模型测试会在收集阶段失败。

macOS / Linux 把虚拟环境激活方式换成 `source .venv/bin/activate`，其余命令相同（项目脚本以 PowerShell 示例为主）。日常检查项目现状：

```powershell
& .\.venv\Scripts\python scripts/project_status.py --brief
```

### 复现真实数据主结果

`data/real/` 已随仓库提供，可直接重跑 M14b/M14c（图表与 JSON 会写回 `reports/`；coverage 约 7 分钟）。单曲线与 coverage 务必带上 `--out/--fig`，否则会覆盖 M14b 的主结果：

```powershell
# M14b：Ghatak 4 条 → reports/M14b_hierarchical_probe.json + reports/figs/M14b_hierarchical.png
& .\.venv\Scripts\python scripts/fit_hierarchical.py
# M14c：单曲线（各约 2 s）
& .\.venv\Scripts\python scripts/fit_hierarchical.py --block suominen2017 --out reports/M14c_suominen.json --fig reports/figs/M14c_suominen.png
& .\.venv\Scripts\python scripts/fit_hierarchical.py --block kim2025 --out reports/M14c_kim.json --fig reports/figs/M14c_kim.png
# M14c：真实残差结构 coverage（约 7 分钟）
& .\.venv\Scripts\python scripts/coverage_hierarchical.py --out reports/M14c_coverage.json
```

其余生成 / 训练 / 审计命令见 [`jj-fraunhofer-ml/README.md`](jj-fraunhofer-ml/README.md) 与 [`AGENTS.md`](jj-fraunhofer-ml/AGENTS.md)。

## 数据与复现说明

- **真实数据**：`data/real/` 含 7 条文献数字化曲线（Ghatak 4 条、Suominen 1 条、Kim Ic+ / Ic− 2 条）及其 `curve.json` 元数据；`literature/` 保存 Ghatak 2018 的两个数字化 CSV（fig3a 的 $I_c$ 与 fig3f 的 $j(x)$），完整 7 条曲线数据在 `data/real/`。所有 B 轴使用绝对场值，不用观测 $\Delta B$ 归一化后冒充一致。文献曲线由公开论文图数字化而来，仅用于学术复现，原始论文与图件版权归原作者，不在本项目 MIT 许可范围内。
- **仿真数据**：`data/v1_1`、`data/v1_1_tc`、`data/v2`、`data/v3` 等 21 个 HDF5 共约 217 MB，未入库。生成入口主要是 `scripts/make_dataset*.py`（`data/reality/` 由 `make_reality_holdout.py` 生成，deff 扫描由 `audit_reality.py` 生成），配置在 `configs/`。按项目规范 HDF5 应带 `version / seed / git_hash / u_grid_spec` attrs；历史文件 `v1_1_tc/dataset.h5` 与 `reality/deff_*.h5` 缺其中部分字段（详见 `AGENTS.md`）。
- **训练产物**：`runs/` 下 22 个目录（含 3-seed 集成）未入库；`reports/*.json` 保存了用于报告的指标与拟合结果。M0–M7 的训练/评估命令见 `AGENTS.md`，不要重训已有检查点。
- **当前局限**：L4 自场（sine-Gordon）未实现，`W/\lambda_J>0.5` 的样本仅打 `self_field_flag` 标记；先验中约 65% 超过阈值，因此 headline 必须限定 `self_field_flag==0` 或显式声明模型误差。单曲线失配模型不可辨识；真实残差 2σ 覆盖不足；真实数据仅 3 篇文献 7 条曲线。

## 文档导航

| 文档 | 用途 |
|---|---|
| [`START_HERE.md`](START_HERE.md) | **冷启动先读**：项目现状、下一步、按任务查文件、十条硬约束 |
| [`jj-fraunhofer-ml/reports/INDEX.md`](jj-fraunhofer-ml/reports/INDEX.md) | 报告清单（每份报告一句话用途）与图件索引 |
| [`jj-fraunhofer-ml/reports/M9_physics_v3.md`](jj-fraunhofer-ml/reports/M9_physics_v3.md) | 物理 v3 权威结论：$\eta$ / $d_{\mathrm{eff}}$ / CPR / 测量 / 可辨识性 |
| [`jj-fraunhofer-ml/reports/M10_real_data.md`](jj-fraunhofer-ml/reports/M10_real_data.md) | 真实数据数字化、绝对 B 轴拟合、模型比较（含 M12 似然修正） |
| [`jj-fraunhofer-ml/reports/M12_parameter_channels.md`](jj-fraunhofer-ml/reports/M12_parameter_channels.md) | 参数 → 通道 → 秩贡献 → 可辨识性判据 |
| [`jj-fraunhofer-ml/reports/M14b_hierarchical_discrepancy.md`](jj-fraunhofer-ml/reports/M14b_hierarchical_discrepancy.md) | 分层失配模型与 Ghatak 4 条主结果 |
| [`jj-fraunhofer-ml/reports/M14c_single_curve_and_coverage.md`](jj-fraunhofer-ml/reports/M14c_single_curve_and_coverage.md) | 单曲线扩展、Kim 数据清理、真实残差 coverage |
| [`jj-fraunhofer-ml/reports/M15_ghatak.md`](jj-fraunhofer-ml/reports/M15_ghatak.md) | 栅压与选择性缺瓣：刻度勘误、两器件热图、全场块留出 |
| [`jj-fraunhofer-ml/reports/M16_readout.md`](jj-fraunhofer-ml/reports/M16_readout.md) | 交点与增量电压的允许范围、RSJ 相容性和独立实验预测 |
| [`jj-fraunhofer-ml/reports/M17_profiles.md`](jj-fraunhofer-ml/reports/M17_profiles.md) | 热相位扩散、偏流涨落、耗散背景与偏压预测 |
| [`jj-fraunhofer-ml/reports/M11_plan.md`](jj-fraunhofer-ml/reports/M11_plan.md) | 暂缓的 M11：NPE / SBC 的原设计 |
| [`jj-fraunhofer-ml/AGENTS.md`](jj-fraunhofer-ml/AGENTS.md) | 代码约定、20 条项目不变量、测试/数据规范 |
| [`HANDOVER.md`](HANDOVER.md) | 完整交接（§2 已到 M14c；其余多为 M9 快照，最新状态以 START_HERE 与 reports 为准） |
| [`PLAN_v3.md`](PLAN_v3.md) | M8+ 物理现实化方案（当前权威方案） |
| [`PLAN_v2.md`](PLAN_v2.md) | M0–M7 历史方案（已完成工作的权威记录） |

## 当前状态与下一步

**当前主线：选择性缺瓣的物理机制。** 下一步用双向输运核对低偏压反转、B/C 峰距和 A 窗高偏压，独立限制背景与展宽，再做空间解释。暂缓 M11。

另有一个可选的物理缺口：**L4 自场（sine-Gordon）**——先验中 65% 的样本超阈值，是当前最大的物理未建模项。

## 许可证

本项目采用 [MIT License](LICENSE)。Copyright © 2026 Yang Zerui.

## 致谢

感谢课程与导师在阶段汇报中给出的意见——它们直接促成了 M8 之后从"ML benchmark"到"面向真实器件的物理推断"的重定位。
