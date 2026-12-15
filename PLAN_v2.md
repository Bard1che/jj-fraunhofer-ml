# 小尺寸约瑟夫森结夫琅禾费干涉的机器学习反演 — 执行方案 v2

> **2026-11-03 注记**：本文件对应的 M0–M7 已完成；**M8+ 物理现实化改进见 `PLAN_v3.md`**
> （教师意见后新增，当前新工作的权威方案）。本文件保留为已完成工作的权威记录，不再作为新工作的默认指南。

> - 版本：v2.0（2026-10-09）
> - 性质：单学期课程项目 / 纯仿真 / CPU-only
> - 原文档：`Plan.docx`。**本文件是原方案的可执行细化版，冲突之处以本文件为准。**
> - 配套仓库：`jj-fraunhofer-ml/`（结构与命令见 §5）

---

## 0. 设计决策与相对原方案的修正

### 0.1 已确定的设计决策

| 决策项 | 选择 |
|---|---|
| 数据来源 | 纯仿真 + 文献真实曲线数字化定性对照 |
| 正演模型 | 两步走：v1 理想解析模型 → v2 Clem 屏蔽修正（可裁剪） |
| 反演任务 | 三任务分训分评：T-A 剖面反演、T-B 形状分类、T-C 尺寸回归 |
| 电流分布参数化 | 傅里叶级数（K≤8）+ 高斯混合（2–4 个凸起） |
| 交付物 | 课程项目（16 周）：代码、数据集、报告、demo |
| 算力 | CPU-only（Windows 笔记本） |

### 0.2 相对原方案的关键修正

| # | 原方案问题 | 修正 |
|---|---|---|
| 1 | `gamma_rect()` 代码是占位符，且 Clem 文献标题有误 | 正确出处：J. R. Clem, PRB **81**, 144515 (2010)。v1 不使用该公式；v2 阶段先转录原文公式再实现 |
| 2 | "DGNDA" 方法 | 中英文检索均无此方法（疑似虚构），已删除；噪声模型改为自定参数化（见 §3.2） |
| 3 | "椭圆结 I_c ∝ 2J₁(x)/x" | 该式属于**圆形结**（圆盘边缘剖面为半圆，其傅里叶变换给出 J₁）；椭圆无此闭式解 |
| 4 | 同时自由反演 j(y) 与几何 | **简并**：无屏蔽时几何仅通过边缘剖面 ρ(v) 进入。改为三任务分训（§2） |
| 5 | W、L 的可辨识性 | u = B·W·d_eff/Φ₀ 是唯一可观测组合：**W 与 d_eff 简并**（v1 固定 d_eff = 100 nm）；**L 在 v1 完全不可辨识**（仅 v2 屏蔽修正使 L 进入）。这构成 v2 的科学动机 |
| 6 | 稀释制冷机实验部分 | 本项目无实验条件，改为文献真实曲线数字化对照（定性验证） |
| 7 | 缺少经典基线 | 增加：参数族最小二乘拟合、Gerchberg–Saxton/HIO 相位恢复；对照 Ghatak et al. (2018) 的 MaxEnt+MC 思路 |

---

## 1. 物理框架（v1 理想模型）

### 1.1 归约定理（需在报告中给出推导）

平面结、面内磁场 B（沿 x），相位梯度沿 y，无屏蔽时：

```
I_c(u) / I_c(0) = | ∫_{-1/2}^{1/2} ρ(v) · exp(i·2π·u·v) dv |
```

```
u = Φ / Φ₀ = B · W · d_eff / Φ₀
v = y / W
d_eff = d_barrier + λ₁ + λ₂
```

其中 ρ(v) 为归一化边缘剖面（电流密度沿 y 方向的边际分布，对 x 积分后归一）。

**推论：**
1. 任意 2D 形状只通过其沿 y 的 marginal 剖面进入图案；沿 B 方向的尺寸 L 不出现；
2. "形状"与"j(y)"本质同源，不能同时自由反演 → 三任务分离（§2）；
3. I_c(B) 只给出傅里叶模值，反演 ρ 是 **1D 相位恢复问题**（相位信息丢失）。

### 1.2 四类形状的边缘剖面与解析极限（M1 单测依据）

| 形状类 | ρ₀(v)（未归一化） | 均匀极限 I_c/I_c0 | 第一零点 |
|---|---|---|---|
| 矩形 rect | 1 | \|sinc(πu)\| | u = 1 |
| 椭圆/圆 ellipse | √(1 − 4v²) | \|2J₁(πu)/(πu)\| | u ≈ 1.2197 |
| 菱形 diamond | 1 − 2\|v\| | sinc²(πu/2) | u = 2 |
| 梯形 trapezoid | min(1, (1/2 − \|v\|)/s)，s ∈ [0.2, 0.4] | 数值 | — |

梯形约束 s ∈ [0.2, 0.4]：s→0 退化为矩形、s→0.5 退化为菱形，必须避免近简并。

### 1.3 电流调制族（必须保证正性）

- **傅里叶族**：j_mod(v) = exp( Σ_{k=1..K} [a_k·cos(2πkv) + b_k·sin(2πkv)] )，K ≤ 8，Σ(|a_k|+|b_k|) ≤ 0.5
- **高斯混合族**：j_mod(v) = 1 + Σ_m A_m·exp(−(v−v_m)²/(2σ_m²))，2–4 个凸起；
  σ/W ∈ [0.03, 0.15]，A ∈ [−0.9, 1.5]，输出后 clip 至 ≥ ε 保证正性

最终剖面：ρ(v) ∝ ρ₀(v) · j_mod(v)

### 1.4 典型量级（写入报告参数表）

d_eff = 100 nm，Φ₀ = 2.067833848×10⁻¹⁵ Wb：

| W | B₀ = Φ₀/(W·d_eff) | u = 8 对应 B |
|---|---|---|
| 0.5 μm | 41.4 mT | 331 mT |
| 2 μm | 10.3 mT | 82.7 mT |
| 10 μm | 2.07 mT | 16.5 mT |

采样：u ∈ [−8, +8]，N = 257（矩形结约 8 个完整瓣，含多个零点与高阶瓣）。

---

## 2. 三个任务的精确定义

| | T-A 反演剖面 | T-B 形状分类 | T-C 尺寸回归 |
|---|---|---|---|
| 输入 | I_c(u)，257 点（+已知形状类、W） | I_c(u)，归一化 | I_c(B)，B 轴 mT，d_eff 固定 |
| 输出 | ρ(v)，J = 64 点 | 4 类 | W |
| 模型 | 1D CNN/UNet（含可微正演一致性损失） | 小 CNN 分类头 | 回归头（独立评估） |
| 基线 | 参数族 least_squares（上界）；GS/HIO（下界） | 逻辑回归/随机森林 | FFT 零点间距 + sinc 拟合 |
| 指标 | 相对 L2 误差、峰位误差、dB 域 RMSE | acc、macro-F1、混淆矩阵 | 中位相对误差 |
| 成功标准 | clean ≤ 5% 相对 L2，且优于 GS | ≥ 90%（内插） | ≤ 5%（内插） |
| 附加实验 | **自由形 ρ（J=64）测试集**：参数族基线失效，考察模型泛化 | 近简并对（梯形↔矩形）单独分析 | 外推 W 区间单独报告 |

**数据划分**：70/15/15 分层抽样；另设外推集（未见 W 区间、未见形状、未见调制幅度）。所有结论按"内插 / 外推"分开报。

**说明**：v1 中 L 不可辨识，T-C 只回归 W，且必须在"d_eff 已知"的前提下声明结论。

**M5 修正**：T-C 输入改为**固定 B 轴**（v1.2-tc，`configs/dataset_tc.yaml`）——
原"固定 u 网格"会让 B 轴范围 ∝ 1/W，模型可直接读出 W（数据表示泄漏）；
固定 B 轴下由 u = B·W·d_eff/Φ₀ 计算曲线，需用 `physics.forward.ic_curve_fine` 保证高 u 精度。

---

## 3. 数据集规格（v1）

### 3.1 采样

- 拉丁超立方（LHS）覆盖：形状类（4 类均衡）× W ∈ [0.5, 10] μm × 调制族参数
- **自 v1.1 起采用镜像对称先验**（`symmetry: mirror`，配置 `configs/dataset_v1_1.yaml`）：
  Fourier 仅保留余弦项、GMM 凸起成对/居中——解决 M3 审计发现的镜像简并
- 每个样本在 u ∈ [−8, 8]、N = 257 上计算 I_c
- 全流程固定 seed，HDF5 attrs 记录生成器版本与 git hash

### 3.2 噪声 / 畸变模型（训练时随机注入，评估时按阶梯测试）

| 项 | 形式 | 范围 |
|---|---|---|
| 乘性噪声 | I·(1+ε)，ε~N(0, σ²) | σ = 0.5–5%（每样本随机） |
| 基线偏移 | +ε_off | ±2%·I_c0 |
| B 轴标定 | u′ = α·u + β（曲线按 I_c((u−β)/α) 插值） | α ∈ [0.98, 1.02]，β ∈ [−0.05, 0.05] |
| 非对称 | +λ·tanh(u/2) | λ 幅度，默认 0（关闭） |

### 3.3 HDF5 schema

```
dataset.h5
├── u                          (N, 257)  float32   无量纲磁通网格（全样本共享）
├── Ic                         (N, 257)  float32   含噪归一化临界电流
├── rho                        (N, 64)   float32   剖面标签（T-A 目标）
├── meta/
│   ├── shape_id               (N,)      uint8     0=rect 1=ellipse 2=diamond 3=trapezoid
│   ├── W                      (N,)      float32   m
│   ├── d_eff                  scalar    float64   1e-7 m（v1 固定）
│   ├── j_family               (N,)      uint8     0=fourier 1=gmm
│   ├── j_params               (N, 17)   float32   fourier:[K,a1,b1,..,a8,b8]；gmm:[M,A1..A4,m1..m4,s1..s4,0,0,0,0]
│   ├── slope                  (N,)      float32   梯形斜坡（非梯形为 0）〔M2 增补〕
│   ├── noise_params           (N, 5)    float32   sigma/offset/alpha/beta/asym〔M2 增补〕
│   └── split                  (N,)      uint8     0/1/2 = train/val/test
└── attrs: version, seed, git_hash, u_grid_spec, rho_grid_spec,
          generator, j_params_layout, noise_enabled, generation_seconds
```

---

## 4. 里程碑与时间表（16 周，含 Go/No-Go）

| 周 | 里程碑 | 交付物 | 验收标准 |
|---|---|---|---|
| W1 | M0 环境 + 仓库 + 文献 | 可跑通仓库骨架、参考文献表、AGENTS.md | `pytest` 全绿（占位） |
| W2–3 | M1 正演 v1 + 单测 | forward.py、profiles.py、测试 | 与 sinc/J₁ 解析解偏差 < 1e-10 / < 1e-8；对称性、Parseval、收敛测试通过 |
| W4–5 | M2 数据集 10k | dataset_v1.h5 + 生成脚本 + QC 图 | QC 全过；CPU 生成 < 30 min |
| W6–7 | M3 经典基线 | 参数拟合、GS/HIO 实现与报告 | 参数族 clean < 2%；GS/HIO clean < 15% |
| W8–10 | M4 T-A 模型 | 训练脚本、指标、对比表 | clean ≤ 5% 相对 L2 且优于 GS |
| W11 | M4′ T-B / T-C | 分类 / 回归模型与混淆矩阵 | acc ≥ 90%；W 误差 ≤ 5%（内插） |
| W12–13 | M5 鲁棒性 + 文献对照 | 噪声阶梯、OOD、歧义审计；2–3 篇论文曲线数字化对照 | 3% 噪声下退化 < 2×；歧义集合量化 |
| W14 | M6（可裁剪）Clem v2 | 屏蔽修正样本 500–1k + 跨模型泛化测试 | 转录公式通过量纲 / 极限检查 |
| — | **M6 已实现（2026-11-03）** | `physics/forward_v2.py` + `data/v2`（1000 样本）+ `reports/M6_clem_screening.md` | 13 项极限测试全绿；v2 的天然磁通坐标为 `u₂=(16/π³)S(λ)·B·W²/Φ₀`（与 v1 的 u 相差 5–50 倍，不可互换）；λ=L/W 首次进入图案，oracle 反演 0.53 %（clean） |
| W15–16 | M7 交付 | 报告、demo notebook、复现说明 | 一键复现命令可跑通 |

---

## 5. 仓库结构与开发环境

```
jj-fraunhofer-ml/
├── AGENTS.md            # 给 AI Agent 的开发约定（必读）
├── README.md
├── pyproject.toml
├── .gitignore
├── configs/             # forward_v1 / dataset_v1 / taskA / taskB / taskC
├── src/jjml/
│   ├── physics/         # constants, profiles, forward
│   ├── data/            # sampling, generate, noise
│   ├── baselines/       # param_fit, phase_retrieval
│   ├── models/          # cnn1d（torch 延迟导入）
│   ├── train.py
│   ├── evaluate.py
│   └── viz.py
├── scripts/             # make_dataset / train_taskA / train_taskB / train_taskC
├── tests/               # 解析极限、噪声、schema（M1 起逐个启用）
├── notebooks/           # 01_forward_check / 02_dataset_qc / 03_results
├── data/                # HDF5（不入库）
└── reports/             # 每周一页中文小结 + QC 摘要
```

- 环境：Python 3.13 + numpy / scipy / h5py / matplotlib / PyYAML / pytest；ML 阶段再加 **CPU 版 torch**（`pip install -e ".[ml]"`）
- 全部参数走 `configs/*.yaml`；禁止硬编码；随机性必须显式 seed
- 常用命令（PowerShell）：

```powershell
python -m venv .venv
& .\.venv\Scripts\python -m pip install -e ".[dev]"
& .\.venv\Scripts\python -m pytest -q
& .\.venv\Scripts\python scripts/make_dataset.py --config configs/dataset_v1.yaml
```

---

## 6. 验证测试清单（M1 必做）

1. 矩形均匀 → 与 `|sinc(πu)|` 数值偏差 < 1e-10，零点在整数 u；
2. 圆盘均匀 → 与 `|2J₁(πu)/(πu)|` 一致（< 1e-8），第一零点 u = 1.2197；
3. 采样收敛性（N = 129/257/513 差异 < 1%）；
4. I_c(u) = I_c(−u) 对称性；
5. HDF5 schema 与切分无泄漏；
6. 噪声注入统计量校验。

---

## 7. 主要风险与应对

| 风险 | 应对 |
|---|---|
| W–d_eff 简并 | v1 固定 d_eff = 100 nm 并在报告声明；T-C 结论限定在"已知材料 d_eff"前提 |
| 相位 / 剖面歧义 | 非负 + 光滑 +（可选）对称先验；M5 数值搜索"不同 ρ 同 I_c"的歧义对并量化 |
| **镜像简并（M3 审计新增）** | \|FT\| 对 ρ(v) 与 ρ(−v) 完全相同（数值验证 8.9×10⁻¹⁶；60/60 测试样本非对称），plain 误差被镜像翻转主导。M4 前二选一：**A** 对称先验重建数据集 v1.1；**B** 标签取向规范（如质心符号）+ up-to-mirror 评估 |
| 形状↔剖面简并（梯形→矩形） | 约束梯形斜坡 s ∈ [0.2, 0.4]；报告明确 v1 只能辨识"剖面族"；混淆矩阵专门分析 |
| CPU 算力 | 10k 样本、小 CNN、向量化正演、早停、3 seeds；M6 可裁剪 |
| Clem 原文不可得 | 主干不受影响；v2 降级为 Suominen et al. (2017) 的 flux-focusing 一阶有效场因子 |
| 文献曲线数字化误差 | 仅作定性对照，不报定量指标 |

---

## 8. 交付物清单

1. 可复现代码仓库（含 AGENTS.md、tests、configs）
2. dataset_v1.h5 + 生成脚本
3. 中文结题报告（含物理归约推导、基线对比、消融、局限）
4. 答辩 demo notebook
5. 文献对照结果图

---

## 9. 立即可执行清单（第 1–3 天）

1. 建仓库骨架 + 环境 + AGENTS.md ✅（本文件同批完成）
2. 实现 `physics/profiles.py` + `physics/forward.py` + §6 六个单测
3. 生成 100 样本，跑通"采样 → 正演 → HDF5 → QC 可视化"，确认量级后放大到 10k

---

## 10. 参考文献（已核实）

1. J. R. Clem, "Josephson junctions in thin and narrow rectangular superconducting strips," Phys. Rev. B **81**, 144515 (2010). DOI: 10.1103/PhysRevB.81.144515
2. H. J. Suominen et al., "Anomalous Fraunhofer interference in epitaxial superconductor-semiconductor Josephson junctions," Phys. Rev. B **95**, 035307 (2017). arXiv:1611.00190
3. S. Ghatak et al., "Anomalous Fraunhofer patterns in gated Josephson junctions based on the bulk-insulating topological insulator BiSbTeSe₂," Nano Lett. (2018). DOI: 10.1021/acs.nanolett.8b02029；arXiv:1803.09976（MaxEnt + Monte Carlo 反演基线）
4. R.-H. Kim et al., "Anomalous Fraunhofer patterns in Cd₃As₂ Josephson junctions," arXiv:2510.03736 (2025)（非对称超流导致 node lifting）
5. （可选）J. Ha, S. Shon, "Perturbation analysis and neural network-based initial condition estimation for the sine-Gordon equation," arXiv:2504.00386 (2025)
6. （可选）J.-S. Kao, "Simulation-based inference of Ginzburg–Landau parameters in type-1.5 superconductors," arXiv:2512.02411 (2025)

**未采用 / 已剔除：**
- "DGNDA（Dynamic Gaussian Noise Data Augmentation）"：检索无此方法，疑似虚构，已删除
- COMSOL Al/Al₂O₃/Al 夫琅禾费模拟：未核实到可靠出处，且与 CPU-only 约束冲突，不采用
- `drgulevich/mitmojco`（微观隧穿 I-V 模型）、`basnijholt/supercurrent-majorana-nanowire`（Majorana 纳米线超流）：仓库真实存在，但与本题（平面结夫琅禾费反演）关系较远，仅作为代码组织参考，不作为物理依据

---

## 附录：符号表

| 符号 | 含义 | 取值 / 单位 |
|---|---|---|
| v | 归一化横向坐标 y/W | [−0.5, 0.5] |
| u | 归一化磁通 Φ/Φ₀ | [−8, 8] |
| ρ(v) | 归一化边缘剖面 | — |
| W | 结宽（相位梯度方向） | 0.5–10 μm |
| L | 结长（沿 B 方向） | v1 不影响结果 |
| d_eff | 磁有效厚度 d + λ₁ + λ₂ | v1 固定 100 nm |
| Φ₀ | 磁通量子 | 2.067833848×10⁻¹⁵ Wb |
| B₀ | 单周期场 Φ₀/(W·d_eff) | mT |
