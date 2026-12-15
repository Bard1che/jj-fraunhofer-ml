# 项目交接文档 — 小尺寸约瑟夫森结夫琅禾费干涉的机器学习反演

> **2026-12-15 仓库整理注记**：§2 已补到 M14c（测试 165 passed, 1 skipped）；§3–§11 仍主要是 M9 时期的详细快照（含旧测试数、旧命令与 M10 计划），引用时请注意时效。最新进展、验收数字、状态与命令以 [`START_HERE.md`](START_HERE.md)、[`jj-fraunhofer-ml/reports/INDEX.md`](jj-fraunhofer-ml/reports/INDEX.md) 和根 [`README.md`](README.md) 为准。仓库已整理为单一 Git 仓库并推送至私有 GitHub 仓库。

> ## 🔎 冷启动请先读 `START_HERE.md`（一页，约 8 KB）
>
> 本文件是**完整交接**（52 KB）。**不要从第一行读到末尾**——按下表只读需要的节，
> 细节都在对应的 `reports/Mx_*.md` 里。
>
> | 节 | 内容 | 什么时候读 |
> |---|---|---|
> | §2 | 当前状态总览（里程碑表、测试数、Git） | 想知道做到哪了 |
> | §3 | 目录与关键文件（含 M9 新文件） | 找文件 |
> | §4 | **19 条不可违反的约定**（含 M9 新增 16–19） | 改代码前必读 |
> | §5 | 历史结果（M0–M9 逐个里程碑的数字） | 只引用数字时读对应小节 |
> | §6 | 复现命令 | 要跑东西 |
> | §7 | 已知局限与风险 | 写报告/答辩前 |
> | §8 | 下一步（P0''' = M10） | 开工前 |
> | §9 | PPT 模板坑 | 做汇报 |
> | §11 | 交接自检清单（5 分钟） | 新会话的 checklist |
>
> 事实核对：`cd jj-fraunhofer-ml; python scripts/project_status.py --brief`（1 s，观察值）。

> 交接日期：2026-11-04（M9 完成后第四次维护：物理 v3 落地 + 数据集 v3 + 可辨识性结论）
> 当前阶段：**M0–M9 全部完成**；**下一步 M10 真实数据**（`PLAN_v3.md` §7.1 / M9 报告 §10.1）。
> 用途：在新会话中继续本项目时，**先读 `START_HERE.md`**，再按需查本文件的节；不要重读旧对话历史与大图。
>
> **变更记录**
> - 2026-11-03 第一次维护：M6 完成；M0–M7 状态汇总。
> - 2026-11-03 第二次维护：第二次汇报后教师意见；新增 `PLAN_v3.md`；任务/参数/评价重定位；
>   M8+ 规划（先做现实性审计，不先写 v3 代码）。
> - 2026-11-03 第三次维护：**M8 现实性审计完成**（参数溯源 16 项 / 适用域 / 8 层现实性 holdout /
>   `d_eff` 定义定案）。核心结论见 §5「M8 现实性审计」。M9 的入口在
>   `jj-fraunhofer-ml/reports/M8_reality_audit.md` §9。
> - 2026-11-04 第四次维护：**M9 物理 v3 完成**（`forward_v3.py` + `measure.py` + `data/v3/` +
>   55 项新测试 + 5 张审计图）。新增两条硬结论：**`η` 与 `d_eff` 严格简并**、
>   **节点填充主要来自非对称剖面而不是 CPR**；先验里 90 % 强屏蔽、65 % 自场超阈值。
>   权威结论见 `reports/M9_physics_v3.md`。**L4 自场仍未实现**（只标记）。

---

## 0. 新会话怎么开始（省 token，重要）

**旧做法（已废弃，代价 100 KB / 3 万 token）**：把 HANDOVER + PLAN_v3 + PLAN_v2 全读一遍。
**新做法（2 万 token → 2 千 token）**：只读 `START_HERE.md`（一页），按它的 §3 表按需读 1–3 个文件。

把下面这段作为新会话的第一条消息：

```text
请先读 <repo-root>\START_HERE.md（只需要这一页），
然后按它的 §0 跑 scripts/project_status.py --brief 核对现状，再按 §3 的「按任务查文件」表
只读需要的那 1–3 个文件。不要读旧对话历史、PPT、整套图；不要重训 runs/ 里已有的检查点。
所有命令在 jj-fraunhofer-ml 目录下用 .venv 运行。下一步是 M10（见 START_HERE.md §2）。
```

- 早期会话曾累计 **1.82 亿 token**（97.8% 为 cache_read）导致上下文过载；因此增量工作一律
  **新开会话**。`HANDOVER.md`/`PLAN_v3.md` 仍完整保留，但它们是**按节查阅**的参考，
  不是冷启动读物。
- 需要看 PPT/图片时，优先读 `reports/*.md` 的文字结论与 `reports/figs/` 的**单张**图，
  不要一次读整套幻灯片；视觉 QA 用低分辨率总览 + 一次性批量修改。
- **事实以文件为准**：`scripts/project_status.py` 直接观察 `data/`、`runs/`、`reports/`、`tests/`，
  文档过时也不会误导。

---

## 1. 项目一句话与目标

小尺寸超导隧道结的夫琅禾费干涉图案携带电流空间分布信息。项目用**物理正演 + 模拟数据集 +
1D-CNN** 建立“干涉图案 → 电流剖面 / 几何参数”的反演映射。

核心公式（v1 理想模型，无屏蔽、面内场）：

```text
I_c(u) = |∫_{-1/2}^{1/2} ρ(v) exp(i·2π·u·v) dv|
u = Φ/Φ0 = B·W·d_eff/Φ0
```

三个任务（**独立训练、独立评估**）：
- **T-A**：已知几何，反演归一化剖面 ρ(v)（J=64，主线；指标：相对 L2）
- **T-B**：4 类形状分类（rect / ellipse / diamond / trapezoid；指标：accuracy）
- **T-C**：由 I_c(B) 回归 W（d_eff 固定；指标：相对误差）

数据来源：**纯仿真 + 文献真实曲线定性对照**。

> **2026-11-03 重定位（M8+）**：从"理想模型下的 ML 反演 benchmark"转向"面向真实器件的物理推断"。
> 详见 `PLAN_v3.md`。M0–M7 的结论仍有效，但它们是**条件结论**——依赖 `d_eff` 固定 100 nm、
> 镜像对称先验、4 类理想形状、乘性高斯噪声等假设；v1 模型在 v2 数据上退化到 15.94 % / 40.7 %，
> 说明这些假设在做主要工作。

---

## 2. 当前状态总览

| 里程碑 | 状态 | 产物 |
|---|---|---|
| M0 骨架/环境 | ✅ | 仓库、AGENTS.md、41 项测试 |
| M1 正演 v1 | ✅ | `physics/profiles.py`、`forward.py`、解析极限测试 |
| M2 数据集 v1 | ✅ | 10k 样本、HDF5、QC、生成脚本 |
| M3 经典基线 | ✅ | 参数拟合 / GS-HIO / 零点间距 + 镜像审计 |
| M4 三任务模型 | ✅ | 1D-CNN、训练/集成/评估、三任务全部达标 |
| M5 鲁棒性/OOD/审计/文献 | ✅ | 鲁棒性阶梯、OOD、歧义审计、Ghatak 2018 对照 |
| M6 Clem 屏蔽修正 | ✅ 2026-11-03 | `physics/forward_v2.py` + `data/v2/dataset.h5`（1000 样本）+ `reports/M6_clem_screening.md` |
| M7 结题报告/复现打包 | ✅ | `reports/M7_final_report.md` + `scripts/reproduce_all.py` + README「完整复现」节（git 提交：用户选择暂不提交） |
| **M8 现实性审计** | ✅ **2026-11-03** | `physics/applicability.py`、`data/{devices,realistic_prior,generate_reality}.py`、`configs/{devices,parameter_provenance,reality_prior}.yaml`、`data/reality/`（8 tier×1000）、`reports/M8_reality_audit.md` + 4 张图；**80 passed** |
| **M9 物理 v3** | ✅ **2026-11-04** | `physics/forward_v3.py`、`data/measure.py`、`data/generate_v3.py`、`configs/dataset_v3.yaml`、`data/v3/{dataset.h5,dataset_B.h5}`、`scripts/{make_dataset_v3,audit_v3}.py`、`reports/M9_physics_v3.md` + JSON + 5 张图；**135 passed, 1 skipped** |
| **M10 真实数据** | ✅ **2026-11-18**（数字 11-25 重算） | `data/real/`、`scripts/{digitize_real_data,fit_real_data}.py`、`reports/M10_real_data.md`；7 条曲线 / 3 篇论文，**绝对 B 轴** |
| **M12 参数通道** | ✅ **2026-11-25** | `scripts/audit_param_rank.py`、`reports/M12_parameter_channels.md`；**同时修了 M10 的两处似然 bug**（缺 `Σ log σ`、尺度应为 `I_peak`），M10 全部数字重算 |
| **M13 相关噪声** | ✅ **2026-12-02（负结果）** | `fit_real_data.py --corr`（`C=SRS` 白化 + GLS + ℓ 矩估计）、`reports/M13_correlated_noise.md`；合成 coverage 42 %→83 %，但真实残差**非平稳**（χ²_Q/dof 0.79–2.5）⇒ 不采用其 ℓ |
| **M14 失配诊断** | ✅ **2026-12-02** | `scripts/audit_discrepancy.py`、`reports/M14_discrepancy_diagnosis.md`：残差是**器件级模型失配**（跨栅压相关 0.34–0.80、留一 R² 0.28–0.70），不是噪声 |
| **M14b 分层失配模型** | ✅ **2026-12-02** | `scripts/fit_hierarchical.py`（共享 `f(u)`+每曲线 `g_c(u)`+白噪声；`--noise dd\|digit`、`--hyper mom\|ml`）+ `tests/test_hierarchical.py` + `reports/M14b_hierarchical_discrepancy.md` + 图；Ghatak 4 条：χ²_Q/dof 6.01→2.28→**1.00**、θ=532.3±4.4 nm、ΔBIC(T2−T1)=−610 |
| **M14c 单曲线 + coverage** | ✅ **2026-12-02** | 单曲线 block（T2 自动降为 T1，f≡g 只留一项）+ Kim Ic− 数字化缺陷点清理；`scripts/coverage_hierarchical.py`、`make_figs_m14c.py`、`reports/M14c_single_curve_and_coverage.md`；Suominen θ=1286±10 nm / Kim θ=259.5±2.4 nm（均与 M10 相容，但单曲线不可辨识）；coverage：T2 1σ=67 % ✓、2σ=75 % ✗（误差棒需膨胀 1.5–1.6×），T0 对照 |z|<1=0 % |
| **M11 后验推断** | 🔲 **下一步** | NPE / SBC；入口 **`reports/M11_plan.md`**（生成器/SBC 协议/验收；目标 `(ln θ, a2_c, |b1_c|)`） |

**测试**：`pytest -q` → **165 passed, 1 skipped**（M8 时 80；M9 时 135；M12 后 148；M13 后 153；M14b 后 161；M14c 后 165）。
在 `jj-fraunhofer-ml` 下用 `.venv`；DSH 沙箱内用 §6 的 `_sandbox_pytest_runner.py` 规避。
**Git**：2026-12-15 已整理为单一仓库根（`main` 分支初始提交）并推送至私有 GitHub 仓库 `Bard1che/jj-fraunhofer-ml`；`data/real/` 入库，其余 `data/` 与 `runs/` 不入库。历史记录：2026-10-21 用户曾选择暂不提交。

**汇报材料**：
- 第一次汇报 PPT：`presentation/项目进度汇报.pptx`（17 页，M0–M2）
- 第二次汇报 PPT：`presentation/项目进度汇报2.pptx`（20 页，M3–M5，含 T-C 修正）
- 演讲稿/答辩准备：`presentation/演讲稿与答辩准备.md`
- 用户已有一份以姓名/学号命名的 PPTX：
  `presentation/杨择瑞251870055小尺寸约瑟夫森结夫琅禾费干涉的机器学习反演.pptx`
  —— **不要覆盖**，这是用户自己的版本。

---

## 3. 目录与关键文件

工作目录：`<repo-root>`（本机原为 `ML Physics/`）

```text
<repo-root>/
├── Plan.docx                  # 原始方案（旧）
├── PLAN_v2.md                 # 历史方案（M0–M7 已完成；含 M5 T-C 修正注记）
├── PLAN_v3.md                 # **M8+ 新权威方案**（物理现实化改进；教师意见后新增）
├── HANDOVER.md                # 本文件
├── presentation/
│   ├── 南京大学模板-25.pptx
│   ├── 项目进度汇报.pptx        # 第一次（17 页）
│   ├── 项目进度汇报2.pptx       # 第二次（20 页）
│   ├── 演讲稿与答辩准备.md
│   ├── build_ppt.py / build_ppt2.py
│   ├── make_figs2.py
│   ├── figs/                  # 第一次汇报图（fig01–fig07）
│   ├── figs2/                 # 第二次汇报图 + LaTeX 公式 PNG
│   └── mathematica/figures.wls
└── jj-fraunhofer-ml/
    ├── AGENTS.md              # AI Agent 开发约定（必读）
    ├── README.md
    ├── configs/               # 所有配置（M8：devices / parameter_provenance / reality_prior）
    ├── src/jjml/
    │   ├── physics/           # constants / profiles / forward（含 ic_curve_fine）/
    │   │                      # forward_v2（Clem, M6）/ applicability（Λ,ℓ,λ_J 判据, M8）
    │   │                      # forward_v3（η / d_eff(T) / CPR / 非对称, M9）
    │   ├── data/              # sampling / generate / noise / torch_data / fixed_b / generate_v2
    │   │                      # M8: devices（器件注册表）/ realistic_prior / generate_reality
    │   │                      # M9: measure（完整 V(I)）/ generate_v3
    │   ├── baselines/         # param_fit / phase_retrieval / size_fft
    │   ├── models/            # cnn1d / torch_forward（可微正演）/ npe（M11，未实现）
    │   ├── train.py           # 训练/评估主流程
    │   ├── evaluate.py        # 预留
    │   └── viz.py
    ├── scripts/               # 生成/训练/评估/审计/文献 + 一键复现（reproduce_all.py）
    │                          # M6: make_dataset_v2 / evaluate_v1_on_v2 / audit_lambda_identifiability / make_figs_m6
    │                          # M8: make_reality_holdout / audit_reality
    │                          # M9: make_dataset_v3 / audit_v3
    ├── tests/                 # 11 个测试文件，136 项（135 passed + 1 skip=L4）
    ├── data/                  # 本地数据（gitignore）
    │   ├── v1/dataset.h5          # 历史：非对称，仅用于 M3 镜像审计
    │   ├── v1_1/dataset.h5        # 训练主数据（镜像对称）
    │   ├── v1_1_tc/dataset.h5     # T-C 固定 B 轴数据（v1.2-tc）
    │   ├── v1_1_small/dataset.h5  # M6 数据量匹配对照（1000 样本，v1 物理）
    │   ├── v2/dataset.h5          # M6 主数据（1000 样本，Clem v2，λ=L/W∈[0.1,2]）
    │   ├── v2_l0/dataset.h5       # M6 管道自检（λ→2e-4，应回落 v1）
    │   ├── reality/               # M8：8 个 holdout tier（各 1000）+ deff_*nm.h5（4 个 d_eff 单元）
    │   └── v3/                    # M9：dataset.h5（5000，固定 u）+ dataset_B.h5（1000，固定 B，W≤3μm）
    ├── runs/                  # 本地训练产物（gitignore）
    ├── reports/               # M1–M9 报告 + JSON + figs（M7_final_report.md = 结题报告；
    │                          # M6_clem_screening.md = M6；M8_reality_audit.md = M8 权威结论；
    │                          # M9_physics_v3.md = M9 权威结论）
    └── literature/            # Ghatak 2018 数字化 CSV + README（入库）
```

> **M9 已实现的新文件**（2026-11-04）：`physics/forward_v3.py`、`data/measure.py`、`data/generate_v3.py`、
> `configs/dataset_v3.yaml`、`scripts/{make_dataset_v3,audit_v3}.py`、`tests/{test_forward_v3,test_measure,test_generate_v3}.py`、
> `data/v3/{dataset.h5,dataset_B.h5}`、`reports/M9_physics_v3.md`、`reports/M9_{audit_v3,dataset_v3_qc,dataset_v3B_qc}.json`、
> `reports/figs/M9_{v3_vs_v1,node_lifting,prior_applicability,measurement,deff_eta}.png`。
> **M10 计划的文件**（尚未实现）：`data/real/`、`scripts/fit_real_data.py`、`reports/M10_real_data.md`；
> **M11**：`models/npe.py`、`reports/M11_inference.md`。在实现之前，不要把计划文件当成已有产物。

### 关键数据文件
- `data/v1_1/dataset.h5`：10k 样本，镜像对称先验；split 7000/1500/1500；4 形状各 2500；
  `max_asymmetry = 0.0`；u∈[-8,8]、N=257；ρ 64 点。
- `data/v1_1_tc/dataset.h5`：T-C 专用；固定 B ∈[-150,150] mT、N=2049；含 `Ic`、`Ic_clean`、
  `rho`、`meta/*`；生成 25 s；122.9 MB。
- `data/v1/dataset.h5`：非对称历史数据，**不要用于训练**；仅复现 M3 镜像审计。
- `data/v2/dataset.h5`（M6）：1000 样本，Clem v2 正演；`u`=u₂∈[-8,8]、N=257；λ=L/W 对数均匀
  ∈[0.1,2]；含 `Ic`、`Ic_clean`、`rho`、`meta/{W,L,L_over_W,b_per_u2_mT,noise_params,...}`；
  2.2 MB；生成 0.5 s。**v2 的磁通坐标与 v1 不可互换**（见 §4.11）。
- `data/v1_1_small/dataset.h5`（M6）：与 v2 共用同一批 ρ/几何参数的 1000 样本 **v1 物理**数据，
  用于"数据量匹配对照"（700 训练样本）。
- `data/v3/dataset.h5`（M9）：**5000 样本**，物理 v3（η、`d_eff(T)`、CPR c2/c3、非对称、V(I) 测量、
  自场标记）；固定 u∈[-8,8]、N=257、ρ 64 点；15.9 MB；生成 **3.7 s**（10k≈7.4 s，单样本 0.74 ms）。
  额外字段：`B`（=u·`meta/b_per_u_T`）、`theta`(7 列，见 attrs)、`meta/{material_id,d_sc,lambda_L1/2,
  d_eff,eta,T,T_over_Tc,j_c,c_n,b_per_u_T,noise_params(6),ratio_pearl,ratio_self_field,ratio_ell,
  self_field_flag,split,ood}`；split 2724/583/1693（其中 OOD 1110）。
  **`d_eff` 由材料算出（中位 427 nm），不是 100 nm**；`meta/b_per_u_T` 中位 0.71 mT。
- `data/v3/dataset_B.h5`（M9）：**1000 样本**，真实数据式的**固定 B 轴**（±10 mT、2049 点、W≤3 μm、
  `points_per_period=47`）；22.7 MB；生成 8.7 s。给 M10 的绝对 B 轴拟合做预演。

### 关键训练产物（`runs/`，本机存在，不入库）
- `taskA/`、`taskA_s1/`、`taskA_s2/`、`taskA_ensemble/`
- `taskB/`、`taskB_s1/`、`taskB_s2/`、`taskB_ensemble/`（**T-B 训练集开启动态噪声增强**）
- `taskC/`、`taskC_s1/`、`taskC_s2/`、`taskC_ensemble/`（固定 B 轴，2049 点）
- OOD：`ood_family_taskA/B/C/`、`ood_wextrap_taskA/C/`、`ood_shape_taskC/`
- M6：`taskA_v2/`、`taskB_v2/`（v2 物理重训）、`taskA_v1small/`、`taskB_v1small/`（700 样本对照）
- 每个目录含 `best.pt`、`metrics.json`、`config.yaml`、训练曲线与任务图。

---

## 4. 关键决策与不可违反的约定

1. **镜像对称先验（v1.1）**：|FT[ρ]| 对 ρ(v) 与 ρ(−v) 完全相同（数值差 8.9×10⁻¹⁶；
   v1 测试样本 60/60 非对称）。因此 T-A 目标在 v1 下不可辨识；已按方案 A 重建**镜像对称**
   数据集 v1.1（Fourier 只留余弦项、GMM 凸起成对/居中）。**训练一律用 v1.1**。
2. **d_eff 固定 100 nm**：W 与 d_eff 在图案中只以乘积出现，无法单独辨识；所有 T-C 结论
   必须声明“d_eff 已知”的前提。d_eff ±10% → W 偏差 ∓10.6%（M5 审计）。
3. **L 在 v1 不可辨识**：理想模型下沿 B 方向尺寸 L 不进入图案；只有 v2 Clem 屏蔽修正才进入。
   这是 M6 的科学动机，不要误把 L 作为 v1 的回归目标。
4. **T-C 必须使用固定 B 轴表示（v1.2-tc）**：旧“固定 u 网格”会让 B 轴范围 ∝ 1/W，
   模型可直接从 B 轴读出 W（M5 审计发现：打乱曲线后预测不变，误差仍 0.68%）。
   固定 B 后曲线打乱 → 误差 50.9%，才是真正依赖图案。**不要回退**。
   生成入口：`scripts/make_dataset_tc.py`；配置 `configs/dataset_tc.yaml`。
5. **形状 ↔ 剖面简并**：无屏蔽时几何只通过边缘剖面 ρ(v) 进入；所以三个任务分开训练/评估，
   不要做一个“同时输出形状和自由 ρ”的模型。
6. **网格与输入约定**：
   - u∈[-8,8]、N=257；ρ：J=64（`N_RHO`）。
   - T-A 输入 7 通道：`Ic, log10(Ic), 形状 one-hot(4), W/10μm`。
   - T-B 输入 2 通道：`Ic, log10(Ic)`；目标 4 类。
   - T-C 输入 3 通道：`B/150mT, Ic(B), log10(Ic)`；目标 W/10μm。
   - T-A 输出 softplus + 梯形归一化（ρ≥0、∫ρ=1）；T-C 输出 softplus。
7. **损失**：T-A = MSE + 0.1×可微正演一致性（`models/torch_forward.ICForward`）；
   T-B 交叉熵；T-C MSE。
8. **噪声模型**（数据生成与训练增强）：乘性 σ=0.5–5%、基线偏移 ±2%、B 轴标定 α∈[0.98,1.02]、
   β=±0.05 周期；T-B 训练时动态重新注入噪声（对含噪准确率关键，+1.5 pp）。
9. **随机种子**：所有实验显式 seed；已有 3 seeds/任务与集成结果。不要无种子重跑。
10. **数据/运行产物不入库（`data/real/` 真实曲线小数据例外入库）**；换机器需重新生成（命令见 §6）。
11. **v2（Clem）有自己的磁通坐标**（M6 新增）：`u₂ = (16/π³)·S(λ)·B·W²/Φ₀`，与 v1 的
    `u = B·W·d_eff/Φ₀` 相差 κ ≈ 0.54·W/d_eff（本项目参数下 5–50 倍）。**不要把 v2 曲线按
    v1 的 u 换算**——257 点网格上一个周期只剩 ~1.5 个点，纯欠采样。v2 数据一律存成
    `u₂∈[-8,8]`；v2 中 d_eff 不参与（磁通标度由 W,L 决定），`meta/d_eff` 只是 v1 工具链兼容字段。
    λ=L/W 是可辨识的（clean 0.5 %），但 **≳1.5 后饱和**，且含噪时误差 16 %。
12. **M8+ 现实化原则（2026-11-03 新增，见 `PLAN_v3.md`）**：
    - 参数必须有器件/材料/测量出处，不用占位符参数做 headline；
    - 先检查模型适用域（`Λ=2λ_L²/d`、`ℓ=Φ0/(4πμ0λ_L²j_c)`、`λ_J`），再谈反演；
      **Clem v2 只在 `Λ≫min(L,W)`、`W≪ℓ` 时可用**，不能无条件套真实器件；
    - 真实数据拟合必须用**绝对 B 轴**，不得用观测 ΔB 归一化后再宣称一致；
    - ML 降为工具（NPE/代理/初始化），主线是物理参数推断与模型比较；
    - **不要在 v1.1 上继续刷 L2，不要加更多 CNN 消融**；先把参数和适用域弄清楚。
13. **`d_eff` 的定义定案（M8）**：`u = B·W·d_eff/Φ₀` 两种几何共用同一公式，但内容不同——
    **垂直膜面场**（三篇文献的实际几何）`d_eff = L_j + λ1 + λ2`，量级 0.10–2 μm；
    **面内场** `d_eff = d_barrier + λ1 + λ2`，量级 30–400 nm。
    `PLAN_v2.md` §1.1 写"面内场"、`forward_v2.py` 与 M6 报告写"垂直场"，两者混用过；
    **公式没错，文档与参数错了**。v1 固定 100 nm 只对 `L_j≈70 nm` 的小结偶然成立
    （Ghatak 恰好 102 nm），对 Suominen 差 4.7×、对 2 μm 结长差 20×。
    M9 起 `d_eff` 由 `(L_j, 材料 λ_L(T))` 算出（`physics/applicability.py::magnetic_thickness`）。
14. **适用域结论（M8，实测器件不在 v1/v2 的适用域内）**：Ghatak（`Λ=10.2 nm`、`W=2.9 μm`、
    `L_s=0.4 μm`）与 Suominen（`Λ=51.2 nm`、`W=1.5 μm`、`L_s=10 μm`）的
    `Λ/min(L_s,W) = 0.026 / 0.034`，而 Clem 要求 ≥10 → **差 300–400 倍**。
    v1（无屏蔽）与 v2（弱屏蔽）都不适用；Nb/NbN 角落的 `W/λ_J ≈ 2–3` 说明自场也不能忽略。
    判据阈值写在 `physics/applicability.py` 的模块常数里（10 / 3 / 0.5 / 0.3）。
15. **`meta/shape_id` ≠ `meta/geom_id`（M8 起）**：前者是模型输入用的版图类别
    （`rounded_rect → 0`），后者是几何真值（4 = 圆角矩形）；评估必须用 `geom_id`。
    器件/材料参数只在 `configs/devices.yaml` 登记（每项带 grade/source），
    **grade C/D 的参数不得用于 headline**。
16. **v3 的磁通坐标只有一种（M9 起）**：`u ≡ Δγ(W/2)/π`（边缘相位/π）。
    `screening="none"` 时 `u = B_eff·W·d_eff/Φ0`（= v1 的 u）；`screening="clem"` 时
    = v2 的 `u₂`。**一切 B 轴换算只走 `forward_v3.flux_per_u` / `u_from_B` / `B_from_u`**，
    不要在别处手写 `B = u·Φ0/(W·d_eff)`（M6 里两套 u 混用就是这么出的错）。
    `u∈[-8,8]` 对三个模型都是"8 个瓣"，旧网格约定继续可用。
17. **`η·d_eff` 简并是硬约束（M9）**：图案只依赖乘积，单曲线**无法**分开 `η` 与 `d_eff`
    （残差 0.0，测试 `test_eta_deff_degeneracy_is_exact`）。任何"拟合出 η"的说法都必须同时
    说明 `d_eff` 用了什么先验；`σ_η/η` 的下限由 `d_eff` 先验决定（1.9–10.6 %）。
    v3 里 `d_eff` **禁止**独立采样（由 `L_j + λ1(T) + λ2(T)` 派生）。
18. **测量误差模型（M9 起，M11 必须照此建模）**：
    - 判据偏差 `I_meas = sqrt(I_c²+I_n²)`，`I_n = V_c/(R_n·I_c0)` 是**系统性正值**，近节点相对偏差发散；
    - `I_c` 观测被 **clip 到 ≥0**（真实读不到负电流）⇒ 近节点噪声分布是**单边截断**的；
    - B 标定 `α、β` 按 **cooldown 块共享**（不是逐样本随机）；
    - 从 `V(I)` 读交点**用 RSJ 反解 `V²=I²−I_c²`**，不要用"首个超阈点线性插值"
      （后者有 O(ΔI) 负偏差，200 点扫描 ~3e-3）。
19. **L4 自场只标记不求解（M9）**：`meta/self_field_flag=1` 的样本（`W/λ_J>0.5`，先验里 65 %）
    的图案会被自场扭曲而 v3 当普通 Fraunhofer 处理。**headline 必须限定
    `self_field_flag==0` 或显式声明模型误差**；`solve_self_field()` 会抛 `NotImplementedError`，
    不要以为它已经能用。

---

## 5. 当前结果（供报告/答辩直接引用）

> ⚠️ **这些是条件指标**：依赖 `d_eff` 固定 100 nm、镜像对称先验、4 类理想形状、乘性高斯噪声等假设。
> **M8 已经把参数换成现实先验并重评**（结果见本节末「M8 现实性审计」）；引用时务必带上前提，
> 不要说成“真实器件上的精度”。
> 建议引用格式：`T-A 4.25 % 是在 d_eff=100 nm 已知、镜像对称、4 类理想形状、乘性噪声下的插值误差；
> 现实先验下为 5.95–12.83 %。`

### T-A / T-B / T-C（test 1500，3-seed 集成）
| 任务 | 指标 | 结果 | 验收 | 对照 |
|---|---|---|---|---|
| T-A | clean 相对 L2（中位） | **4.25%** | ≤5% | HIO 15–26%；oracle 参数拟合 ~1e-5–1e-4 |
| T-B | accuracy（含噪） | **91.1%**（clean 92.7%） | ≥90% | — |
| T-C | 相对误差（中位，固定 B） | **3.63%** | ≤5% | 零点间距：椭圆 11%、菱形 49%、梯形 38% |

- T-A 单种子：4.39 / 4.43 / 4.46%；T-B 单种子：91.0 / 91.3 / 91.0%；
  T-C 单种子：3.54 / 3.71 / 4.20%；T-C 分形状中位：rect 2.32、ellipse 3.55、diamond 4.25、trapezoid 5.20%。
- T-B 消融：基线 84.9% → 加宽/kernel 15 89.5% → 动态噪声增强 **91.0%**。
- 混淆矩阵：rect 99.7%、ellipse 97.4%、diamond 85.4%、trapezoid 81.9%；剩余错误集中在
  **diamond ↔ trapezoid**（slope→0.4 接近三角形）。

### 基线（v1.1）
- 参数族拟合（oracle）：Fourier 中位 1.3×10⁻⁵、GMM 1.6×10⁻⁴（上界）。
- GS/HIO：Fourier 15.4%、GMM 19.6%（下界）。
- T-C 零点间距（含噪）：rect ~0%、ellipse 11.1%、diamond 49.2%、trapezoid 38.5%。

### M5 鲁棒性 / OOD / 歧义 / 文献
- 鲁棒性（单模型）：
  - T-A：σ 0→10% 误差 4.46→4.61%；α=1.02/1.05/1.10 → 4.80/6.18/9.15%。
  - T-B：σ 0→10% 准确率 ~92%；α=1.02/1.05/1.10 → 89.5/**43.8**/**36.6%**。
  - T-C：σ 0→10% 误差 2.77→5.26%；α=1.02/1.05/1.10 → 2.95/4.97/9.08%。
  - 结论：乘性噪声不敏感；**B 轴标定是主导系统误差**。
- OOD（同模型分布内→OOD）：
  - 调制族留出：T-A 5.11→9.77%；T-B 96.1→77.8%；T-C 3.92→5.66%。
  - W 外推（≤8→>8 μm）：T-A 4.48→5.24%；T-C 4.65→9.40%。
  - 跨形状（留出梯形）：T-C 3.91→6.46%。
- 歧义审计：
  - 梯形 slope 分箱准确率 86.1/89.5/82.5/**70.4%**（0.2–0.25/…/0.35–0.4）；61 个判成菱形。
  - 曲线最近邻：diamond–trapezoid 0.051（最小）；rect 0.131。
  - d_eff 0.90/0.95/1.00/1.05/1.10 → W 偏差 −10.6/−5.8/−0.8/+4.1/+8.9%。
- 文献对照（Ghatak 2018, Fig.3(a,f), Vg=40V, W=2.9μm）：
  - 数字化 `literature/ghatak2018_fig3a_ic.csv`、`..._fig3f_jx.csv`；
  - 前向自洽 RMSE（前 8 周期）**5.6%**；与论文 MaxEnt j(x) 相关 0.52（镜像 0.53）；
  - **定性对照**，差异来源：3D TI / flux focusing / 非对称 j(x) vs 理想平面结 + 对称先验。
  - ⚠️ 该对照用观测 `ΔB=1.44 mT` 归一化，**没有检验绝对周期**；M8+ 将其降级为“形状相似性”，
    见下方「M8+ 规划结论」与 `PLAN_v3.md` §1.5。

### M6 Clem 屏蔽修正（v2，2026-11-03 完成）
公式：Clem 2010 Eq.(11)/(15) 转录为 `Δγ(v)=π·u₂·g(v;λ)`、`g(v;λ)=P(v;λ)/P(1/2;λ)`，
`P(v;λ)=Σ(-1)ⁿT_n sin((2n+1)πv)/(2n+1)³`、`T_n=tanh[(2n+1)πλ/4]`，λ=L/W。13 项测试全绿。

- **极限检查**：λ→∞ 系数 1.7051（Eq.12 = 1.70526）；λ≪1 系数 (π/2)λ（Eq.13）；渐近周期 = Eq.16
  （rtol 5e-5）；λ→0 严格退回 v1。**原文 Eq.14 只是双渐近插值，与级数最大差 8.2 %**（不要当精确解）。
- **磁通标度**：v2 用 B·W²/Φ₀，与 v1 的 B·W·d_eff/Φ₀ 相差 κ≈0.54·W/d_eff（5–50 倍）。
- **v1 模型 → v2 数据**（3-seed 集成，v2 test 150）：T-A 中位 4.25 %→**15.94 %**；T-B 91.1 %→**40.7 %**。
  按 λ 分箱（T-A）：[0.1,0.2) 4.83 / [0.2,0.35) 8.56 / [0.35,0.6) 15.4 / [0.6,1) 23.95 / [1,2] 28.69 %；
  逐样本 Spearman ρ_s(λ,误差)=0.90，四类形状内部均单调恶化（排除形状混杂）。
  T-B 混淆：rect 全对，ellipse/trapezoid 大量判成 rect/ellipse。**λ→0 自检集上 4.35 %/90.7 %**（管道无错）。
- **v2 重训（700 样本）**：T-A 9.64 %、T-B 76.0 %；**数据量匹配对照（v1 物理 700 样本）**：7.96 % / 86.7 %。
  反向迁移（v2→v1.1）：11.89 % / 42.0 %。⇒ 换物理的代价小于样本量代价；两种物理的模型互不通用。
- **L/W 可辨识性**（oracle ρ）：干净曲线 0.53 %（p90 0.95 %）；含噪 16.2 %（p90 53.7 %）。
  λ 在 ≳1.5 后饱和（λ=1.5 vs 2.0 曲线差 1.6 %）。L 的效果 ≈ 形状差异的 2/3（0.209 vs 0.327）。
- **文献自洽**：Ghatak W=2.9 μm 实测 ΔB=1.44 mT、几何预期 5.28 mT；v2 取 λ≈0.38–0.40 给 1.38–1.44 mT
  ⇒ **仅用 L/W 几何修正即可给出 3.7 倍周期压缩的数值匹配**（自洽性，非预测：λ 未独立标定）。
  ⚠️ **2026-11-03 重评**：Clem 的弱屏蔽条件 `Λ≫min(L,W)` 在 Ghatak（Al 电极，`Λ≈5–10 nm`，
  `W=2.9 μm`）很可能不成立；该条只能算“待检验假设”，不能算物理解释。详见下方 M8+ 与 `PLAN_v3.md` §1.6。
- 报告：`reports/M6_clem_screening.md`；JSON `reports/M6_*.json`；图 `reports/figs/M6_*.png`。

### M8+ 规划结论（2026-11-03，尚无新实验；详见 `PLAN_v3.md`）

教师意见：项目对物理现实帮助不够；参数设计不够贴近现实；纯 ML 部分偏多。

诊断（写进新报告时要保留）：

- 三个 headline 指标（4.25 % / 91.1 % / 3.63 %）是**条件指标**：依赖 `d_eff` 固定 100 nm、
  W 均匀 0.5–10 μm、镜像对称先验、4 类理想形状、乘性高斯噪声；v1→v2 退化到 15.94 % / 40.7 %
  已经说明假设在做主要工作。
- 真实数据对照是**循环的**：`literature_comparison.py` 用观测 `ΔB=1.44 mT` 把 B 归一化，
  模型没有预测绝对周期；M6 再用 `λ≈0.38` 去匹配 1.44 mT，属于单参数拟合。
- **Clem v2 的适用域未核对**：Clem 2010 是垂直场 + in-line 结 + 弱屏蔽（`Λ≫min(L,W)`）；
  Ghatak 用 Al 电极，`λ_L≈16 nm`，按膜厚 50–100 nm 估算 `Λ≈5–10 nm`，而 `W=2.9 μm`，
  `Λ/W≈2–3×10⁻³`，按估算弱屏蔽不成立。因此 M6 的“仅用 L/W 解释 3.7 倍周期压缩”只能算
  **待检验假设**，不能算物理解释。
- **场方向/几何自洽性**：`PLAN_v2.md` 说“面内磁场”，`forward_v2.py` 注释与 M6 报告说“垂直磁场”；
  两者不是同一几何。把 v2 用于真实器件前，先统一坐标/场方向，并说明 Clem 解对应哪一种。
- T-B 的形状、T-C 的 W 在真实器件里都是已知量；T-A 的 64 点自由剖面是欠定表示。

计划：M8 现实性审计（参数溯源 + `Λ/ℓ/λ_J` 适用域 + 现实性 holdout）→ M9 物理 v3
（非对称、测量模拟、`d_eff/λ_L`、`η`、CPR）→ M10 真实数据（≥5 条曲线、绝对 B 轴、模型比较）
→ M11 后验推断（NPE + SBC）→ M12 可辨识性/实验设计 → M13 报告/PPT。

### M8 现实性审计（✅ 2026-11-03 完成；**权威结论见 `reports/M8_reality_audit.md`**）

一句话：**M8 没有让指标变差，它让指标变得有条件。**

- **参数溯源**：16 项，每项带"现值 / 真实范围 / 出处 / 采样方式 / 等级(A–D) / 后果"
  （`configs/parameter_provenance.yaml` → `reports/M8_parameter_provenance.md`）。
  `d_eff` 是唯一的 **D 级**（无出处却进观测模型）。
- **适用域**（`physics/applicability.py`，判据阈值写死在代码里）：
  实测 Ghatak `Λ=10.2 nm`、Suominen `Λ=51.2 nm`，`Λ/min(L_s,W)=0.026 / 0.034`，
  Clem 要求 ≥10 → **差 300–400 倍**；v1 与 v2 都不在适用域内。
  Nb/NbN 角落 `W/λ_J≈2–3`（自场不可忽略），NbN 还 `W/ℓ≈0.61`（序参量抑制）——
  `PLAN_v3` §3.3 的 NbN "✅" 应改为"临界"。
- **`d_eff` 定义定案**（见 §4 决策 13）：垂直膜面场 `d_eff = L_j+λ1+λ2`（0.10–2 μm），
  面内场才是 `d_barrier+λ1+λ2`（30–400 nm）。v1 的 100 nm 是**占位符**。
- **现实性 holdout**（8 tier × 1000 样本，`data/reality/`，每层只改一件事）：
  | 指标 | headline | 现实先验下 |
  |---|---|---|
  | T-A clean 中位 | 4.25 % | 控制 4.70 % → 温和 **5.95 %** / 大幅非对称 **12.83 %**（p90 40 %） |
  | T-B acc（含噪） | 91.1 % | 同几何换测量代理 → **82.4 %**（−7.7 pp）；换现实几何 95–100 % 但**任务退化** |
  | T-C W 误差 | 3.63 % | 6.8 %（W≤3 μm 子集）/ `d_eff`=200/400 nm 时 **99.6 % / 297.1 %** |
  - **T-A 已到对称先验的顶**：T3/T6 的误差（11.4 %/12.8 %）只比"任何对称输出模型"的理论下界
    （9.8 %/10.3 %）高 1.6–2.5 pp。**再改网络回不到 4 %**，必须换先验（PLAN_v3 §3.6）。
  - **T-C 的 3.63 % 是大结撑起来的**：按 W 分箱 `W<0.8 μm` 误差 **54.8 %**、`W>5 μm` 2.77 %
    （后者占 811/1500 样本）。项目标题是"小尺寸结"，这个 headline 恰好不覆盖小尺寸。
  - **v2 模型在现实先验下 8.55 %**（它自己 test 9.64 %）——v2 的问题不是"学不会"，
    是"学了一个不适用于这些器件的模型"。
- **Ghatak 周期压缩逐模型对账**：观测 1.44 mT；v1 给 6.99 mT（4.85×，论文自己的几何预期
  5.29 mT → 3.67×）；Clem 用**真实** `λ=L_s/W=0.138` 给 3.70 mT（只解释一半）；
  要让 Clem 落到 1.44 mT 需 `λ=0.381`，即 `L_s=1.11 μm`，是实测电极 400 nm 的 **2.8 倍**
  ⇒ **M6 的"自洽"必须降级为单参数拟合**。`η≈3.7–4.9` 落在实测磁通聚焦范围内，
  假设优先级更高，但 Gu 标度在该长宽比下高估 4 倍，仍只能算"待检验假设"。
- 复现：`scripts/make_reality_holdout.py` + `scripts/audit_reality.py`（全套 CPU ~3 min）；
  图 `reports/figs/M8_{applicability,reality_drop,ta_shift,deff_audit}.png`。
- **未达标项**：验收要求 ≥3 个实测器件，实际只有 2 个有完整几何（Kim 2025 只有 Δ=1.10 meV、
  τ=0.77，几何缺；arXiv 无 HTML、PDF 不可取、ACS SI 403）。Nb/NbN 两行是 C 级 archetype。
**先做 M8，不要先写 v3 代码。**

### M9 物理 v3（✅ 2026-11-04 完成；**权威结论见 `reports/M9_physics_v3.md`**）

一句话：**M9 没有让任何一个旧指标变好，它让"旧模型为什么不能用"变成了可执行的代码。**

- **四项新物理都可单独关掉**：`η`（磁通聚焦，`B_eff=ηB`）、`d_eff(T)=L_j+λ1(T)+λ2(T)`、
  CPR 谐波 `c2,c3`、非对称 `j(v)`；关掉后**严格**退回旧模型（v1 差 1e-32，v2 差 0.0）。
- **统一磁通坐标**：v3 一律用 `u ≡ Δγ(W/2)/π`。`screening="none"` 时 `u = B_eff·W·d_eff/Φ0`
  （逐字等于 v1）；`screening="clem"` 时等于 v2 的 `u₂`。**B 轴换算只有一个入口**
  `forward_v3.flux_per_u`，不再有"M6 里两个 u 混用"那类事故。
- **硬结论 1：`η` 与 `d_eff` 严格简并**（残差 0.0）——图案只依赖乘积 `η·d_eff`。
  乘积能定到 `σ_ln(ηd_eff)≈1.6 %`（1 % 噪声），但**分开两者只能靠 `d_eff` 的先验**
  （L_j 版图 + 材料 λ_L）：`σ_η/η` 从 **1.9 %**（长结 Al）到 **10.6 %**（NbN，λ_L≫L_j）。
  ⇒ M8 的"`d_eff` 是占位符"在 v3 里**没有被消除**，而是被换成了"可辨识的乘积 + 靠先验拆开"。
- **硬结论 2：先验级适用域更严厉**（4000 样本）：`Λ/min(L_s,W)` 中位 **0.0226**，
  **强屏蔽 90.3 %**、临界 5.2 %、弱屏蔽 **4.5 %**；`W/λ_J` 中位 **1.03**，
  **65.2 % 超 0.5 阈值**（自场不可忽略）；`W/ℓ` 达标 85.2 %。`d_eff` 中位 **436 nm**、
  `B/u` 中位 **0.69 mT**（v1 的 Ghatak 类器件是 6.99 mT/u，差 10 倍）。
- **硬结论 3：节点抬升主要来自非对称剖面，不是 CPR**。第一个节点处（`I_c(0)=1`）：
  非对称 `b=0.2` 填到 **8.5 %**（`|FT|²=|FT_sym|²+|FT_odd|²`，与 `c2` 无关，手算 `4b/(3π)`）；
  椭圆 + `c2=0.3` 只到 **1.2 %**（`= |c2·Z2|`）；**矩形结的整数节点不会被 `c2` 抬起**
  （sinc 各阶同时为零）；圆角矩形 1.3e-4。⇒ M10 的 node lifting 先试非对称，CPR 次选。
- **测量误差被量化**（`data/measure.py`，完整 `V(I)`）：判据 `I_n=V_c/R_n` 在近节点给
  **+1462 %** 相对偏差（Ghatak 参数 → `I_n=2.76 %`）；朴素插值 `V(I)` 有 O(ΔI) **负**偏差
  （200 点 3.2e-3），而 **RSJ 反解 `V²=I²−I_c²` 是精确的**（7e-18，与步长无关）；
  电压噪声给负偏差（−2.1e-3 @ σ_V=20 %）。
- **数据集 v3**：5000 样本 **3.7 s**（10k≈7.4 s，单样本 0.74 ms），`d_eff` 中位 427 nm，
  自场标记 64.6 %，OOD 1110（`nbti` 与 `W>15 μm` 强制进 test）；另有固定 B 轴变体 1000 样本。
- **未做**：L4 自场（sine-Gordon）**未实现**，只做判据 + 标记 + 可选剔除
  （`solve_self_field()` 显式抛 `NotImplementedError`）；NPE 留给 M11；真实数据留给 M10；
  `η(B)` 主数据集用 constant。
- 复现：`scripts/make_dataset_v3.py` + `scripts/audit_v3.py`（全套 CPU ~11 s）；
  图 `reports/figs/M9_{v3_vs_v1,node_lifting,prior_applicability,measurement,deff_eta}.png`。
- **测试**：135 passed, 1 skipped（新增 56：正演 25 + L4 跳过 1 + 测量 18 + 数据集 12）。

---

## 6. 复现/继续开发的命令

环境：`jj-fraunhofer-ml/.venv`（Python 3.13.9 + numpy/scipy/h5py/matplotlib/pytest + torch 2.14.1+cpu）。
以下命令均在 `jj-fraunhofer-ml` 目录下运行：

> **DSH 沙箱下跑 pytest 的注意**：DSH 的 AppContainer 令牌无法访问 `mode=0o700` 的目录，
> 而 pytest 建临时目录正是 0o700 → 报 `PermissionError`。对策（仅沙箱内需要；普通机器直接 `pytest -q`）：
> 用 `_sandbox_pytest_runner.py`（把 0o700 强制为 0o755）+ 关缓存 + 指定新 basetemp：
> ```powershell
> & .\.venv\Scripts\python .\_sandbox_pytest_runner.py -p no:cacheprovider --basetemp .\.tmp_pytest
> ```
> `_sandbox_pytest_runner.py` 与 `.tmp*/` 已在 `.gitignore`（本机 DSH 辅助，不入库）。

```powershell
# 环境（已存在；换机器时）
python -m venv .venv
& .\.venv\Scripts\python -m pip install -e ".[dev]"
& .\.venv\Scripts\python -m pip install -e ".[ml]"
& .\.venv\Scripts\python -m pytest -q

# 数据（本地已有；换机器时）
& .\.venv\Scripts\python scripts\make_dataset.py --config configs\dataset_v1_1.yaml
& .\.venv\Scripts\python scripts\make_dataset_tc.py --config configs\dataset_tc.yaml

# 基线
& .\.venv\Scripts\python scripts\evaluate_baselines.py --config configs\baselines_v1_1.yaml

# 训练（检查点已存在；重跑单种子）
& .\.venv\Scripts\python scripts\train_taskA.py --config configs\taskA.yaml
& .\.venv\Scripts\python scripts\train_taskB.py --config configs\taskB.yaml
& .\.venv\Scripts\python scripts\train_taskC.py --config configs\taskC.yaml

# 3-seed 集成
& .\.venv\Scripts\python scripts\evaluate_ensemble.py --task A --config configs\taskA.yaml --runs runs/taskA runs/taskA_s1 runs/taskA_s2
& .\.venv\Scripts\python scripts\evaluate_ensemble.py --task B --config configs\taskB.yaml --runs runs/taskB runs/taskB_s1 runs/taskB_s2
& .\.venv\Scripts\python scripts\evaluate_ensemble.py --task C --config configs\taskC.yaml --runs runs/taskC runs/taskC_s1 runs/taskC_s2

# 鲁棒性 / OOD / 歧义 / 文献
& .\.venv\Scripts\python scripts\evaluate_robustness.py --task A --config configs\taskA.yaml --run runs/taskA
& .\.venv\Scripts\python scripts\evaluate_ood_gap.py
& .\.venv\Scripts\python scripts\audit_ambiguity.py
& .\.venv\Scripts\python scripts\literature_comparison.py

# M6（Clem v2）：数据（0.5 s）→ 重训（15–25 s）→ 跨物理评估 → 可辨识性 → 图
& .\.venv\Scripts\python scripts\make_dataset_v2.py --config configs\dataset_v2.yaml
& .\.venv\Scripts\python scripts\make_dataset_v2.py --config configs\dataset_v2.yaml --n-samples 1000 --lambda-fixed 0.0002 --output data\v2_l0\dataset.h5 --no-qc
& .\.venv\Scripts\python scripts\make_dataset.py --config configs\dataset_v1_1_small.yaml --no-qc
& .\.venv\Scripts\python scripts\train_taskA.py --config configs\taskA_v2.yaml
& .\.venv\Scripts\python scripts\train_taskB.py --config configs\taskB_v2.yaml
& .\.venv\Scripts\python scripts\train_taskA.py --config configs\taskA_v1small.yaml
& .\.venv\Scripts\python scripts\train_taskB.py --config configs\taskB_v1small.yaml
& .\.venv\Scripts\python scripts\evaluate_v1_on_v2.py --task A --runs runs/taskA runs/taskA_s1 runs/taskA_s2 --tag v1onv2_A
& .\.venv\Scripts\python scripts\evaluate_v1_on_v2.py --task B --runs runs/taskB runs/taskB_s1 runs/taskB_s2 --tag v1onv2_B
& .\.venv\Scripts\python scripts\audit_lambda_identifiability.py
& .\.venv\Scripts\python scripts\make_figs_m6.py

# M8（现实性审计）：holdout（8 tier×1000，~3 s）→ 全套审计（表+图+重评+d_eff 扫描，~3 min）
& .\.venv\Scripts\python scripts\make_reality_holdout.py --config configs\reality_prior.yaml
& .\.venv\Scripts\python scripts\audit_reality.py
& .\.venv\Scripts\python scripts\audit_reality.py --skip-holdout        # 只做参数表+适用域+d_eff
& .\.venv\Scripts\python scripts\audit_reality.py --tiers T0_ideal T5_real_mild --skip-deff

# M9（物理 v3）：数据集（5000 样本，~4 s）→ 固定 B 轴变体（~9 s）→ 审计（~11 s，出 5 张图）
& .\.venv\Scripts\python scripts\make_dataset_v3.py --config configs\dataset_v3.yaml --json-out reports\M9_dataset_v3_qc.json
& .\.venv\Scripts\python scripts\make_dataset_v3.py --config configs\dataset_v3.yaml --axis B --n-samples 1000 --points 2049 --w-max-um 3 --output data\v3\dataset_B.h5 --json-out reports\M9_dataset_v3B_qc.json
& .\.venv\Scripts\python scripts\make_dataset_v3.py --prior-summary      # 只看先验+适用域（0.1 s）
& .\.venv\Scripts\python scripts\audit_v3.py                            # 数字 + 5 张图
& .\.venv\Scripts\python scripts\audit_v3.py --no-figs --skip-dataset    # 只算数字

# 第二次汇报 PPT（公式+大字号图）
cd ..\presentation
& ..\jj-fraunhofer-ml\.venv\Scripts\python.exe make_figs2.py
& ..\jj-fraunhofer-ml\.venv\Scripts\python.exe build_ppt2.py
```

运行时间参考（CPU）：T-A ~63 s/seed；T-B ~200 s/seed（含增强）；T-C ~585 s/seed（固定 B、2049 点）。
**如果 `runs/` 存在就不要重训**；直接读 `metrics.json` 或跑评估/集成。
**一键复现**：`scripts/reproduce_all.py`（`--dry-run` 打印命令、`--only data|baselines|train|analysis` 分阶段）；README 已有「完整复现」节。

---

## 7. 已知局限与风险（写报告时要主动声明）

- **理想平面结**：无屏蔽、无磁通聚焦；与真实 3D TI/薄膜器件有差距（文献对照只做定性）。
- **对称先验**：v1.1 强制镜像对称；真实非对称 j(x) 无法表示（文献对照相关只有 0.52）。
- **W–d_eff 简并**、**L 在 v1 不可辨识**、**形状↔剖面简并**、**diamond↔trapezoid 近简并**。
- **T-C 插值好、外推差**（W>8 μm 误差 ~9.4%）；**B 轴标定误差按 ~1:1 传递**（T-B 尤其敏感）。
- **T-A 对陡峭调制峰有平滑**（中位 4.25%，但尾部误差仍可到 ~10%）。
- **M6/v2 的局限**：仍假设矩形条带、弱屏蔽（Λ≫min(L,W)）、忽略自场；形状只通过 ρ(v) 进入，
  条带几何一律按同宽同长矩形算（Fermin 2023 表明非矩形条带中间 λ 的形状因子会变）；
  v2 的磁通标度与 v1 差 5–50 倍，两者 B 轴不可直接比较；**λ 是从 ΔB 反推的、未独立标定**
  （Ghatak 对照是自洽性而非预测）；v2 重训只 1 个种子、700 样本，T-B 76 % 未达 90 % 验收线；
  **v2 下 T-C 未做**（周期 ∝1/(S(λ)W²)，W 的 10 倍动态范围对应 ~100 倍周期变化，固定 B 轴不可行）。
- **M8+ 诊断新增（2026-11-03，写新报告必须声明）**：
  - **参数是占位符**：`d_eff` 固定 100 nm、W 均匀 0.5–10 μm、`L/W` 与 W 独立、4 类理想形状、
    镜像对称先验；这些不是从器件/材料/测量来的。
  - **真实数据对照是循环的**：用观测 `ΔB` 归一化，模型未预测绝对周期；不能据此宣称“解释”了器件。
  - **Clem v2 的适用域未核对**：Ghatak 的 Al 电极 `Λ≈5–10 nm ≪ W=2.9 μm`，弱屏蔽不成立；
    M6 的 `λ≈0.38` 是单参数拟合，不是物理解释。
  - **任务与测量脱节**：T-B 的形状、T-C 的 W 在真实器件里是已知量；T-A 的 64 点自由剖面是欠定表示。
  - **噪声模型偏乐观**：真实 `I_c` 从 `V(I)` 提取，误差异方差、近节点偏差大；B 标定是系统性误差。
- **M8 新增（2026-11-03，写新报告必须声明；详见 `reports/M8_reality_audit.md` §8）**：
  - **实测器件不在 v1/v2 的适用域内**：`Λ/min(L_s,W)=0.026/0.034` vs 要求 ≥10（差 300–400×）。
  - **T-A 已顶到对称先验的天花板**：现实非对称剖面下 11.4–12.8 %，理论下界 9.8–10.3 %；
    再改网络无用。
  - **T-B 在现实几何下退化成"是不是矩形"**，98–100 % 没有信息量；可比数字是
    "同几何、换测量噪声"的 90.1 % → 82.4 %。
  - **T-C headline 不覆盖小尺寸**：`W<0.8 μm` 误差 54.8 %；且只在 `d_eff=100 nm 已知`时成立。
  - **只有 2 个实测器件有完整几何**（Kim 2025 几何缺）；Nb/NbN 是 C 级 archetype。
  - **测量代理不是完整 `V(I)` 模拟器**；圆角矩形结果混了 `J=64` 的表示误差。
- **M9 新增（2026-11-04，写新报告必须声明；详见 `reports/M9_physics_v3.md` §9）**：
  - **`η·d_eff` 严格简并**（残差 0.0）：单条曲线定不出 `η` 与 `d_eff` 各自的值。
    乘积能定到 ~1.6 %（1 % 噪声），分开两者只能靠 `d_eff` 先验 ⇒ `σ_η/η` 1.9–10.6 %
    （取决于 λ_L/d_eff）。**不要把"拟合出的 η"当成独立的物理测量**。
  - **90 % 的先验在强屏蔽区**，v3 的 `η` 是**唯象**参数（能拟合、不能预测）；从几何算 η 需要
    2D London/FEM，本轮没有。不能据此宣称"磁通聚焦解释了 Ghatak"。
  - **L4 自场未实现**：65 % 的样本 `W/λ_J>0.5`，这些图案会被自场扭曲而 v3 当普通 Fraunhofer 处理。
    `meta/self_field_flag` 就是为此存在；headline 必须限定 `self_field_flag==0` 的子集或加模型误差。
  - **主数据集的 `η(B)` 是常数**：真实器件的 η 随场下降（Suominen 3→1）；`meissner` 模型已实现但
    只有 Suominen 一个 A 级 `B_f` 出处，没进主数据集。
  - **正演只给归一化曲线**（无绝对 `I_c` 安培数）；`j_c` 只进 λ_J/ℓ 判据，不进图案。
  - **测量模型是过阻尼单支 RSJ**、单一 `R_n`、稳定 `V_c`；真实器件可能欠阻尼多支。
  - **`clip(≥0)` 让近节点噪声分布单边**（截断正态，数据集中 1.35 % 的点被压到 0）；
    M11 的 likelihood 必须照此建模，否则 coverage 会偏。
  - **温度只进 `λ_L(T)`**：没建模 `I_c(T)` 幅度、`j_c(T)`、`Tc` 不均匀 ⇒ 可能低估温度序列的信息量。
- **Git 无提交**：用户 2026-10-21 明确选择暂不提交（如后续需入库，待用户重新同意）。
- 汇报材料：第一份 PPT 是 M0–M2；第二份是 M3–M5，含 T-C 修正页；用户已有姓名/学号命名的副本，勿覆盖。

---

## 8. 下一步（建议优先级）

> ⚠️ 本节是 M9–M10 时期的历史计划，**已过期**。当前里程碑状态与下一步只看
> `../START_HERE.md` §2（2026-12-02：M14c 已完成，下一步是 **M11 / NPE+SBC**，
> 入口 `reports/M11_plan.md`）。

### P0''' — M10 真实数据（**下一步**；入口 = `reports/M9_physics_v3.md` §10.1）

M9 已经把正演、测量模拟、数据集和审计都做完了，M10 只剩"拿真实曲线做模型比较"：

1. **数字化 ≥5 条曲线（≥2 篇论文）**：Ghatak 2018 多门电压（现在只有 Vg=40 V 一条）、
   Suominen 2017、Kim 2025。每条要带 `B_mT, Ic_norm, sigma_Ic, source, figure, device, Vg, T`
   （`PLAN_v3` §5.2）。优先原始数据/SI，其次数字化。
2. **绝对 B 轴拟合**（**不要**再用观测 ΔB 归一化）：
   ```text
   模型：I_c(B) = ic_curve_v3(u = B·η·W·d_eff/Φ0; screening="none", c2, 非对称)
   参数：θ = (η·d_eff, c2, b_k)  ——3–4 维，其余用先验（L_j 版图、λ_L 材料）
   候选：M0=v1 / M1=+η / M2=screening="clem" / M3=+非对称 / M4=+CPR   ← 同一份代码的特例
   ```
3. **模型比较**：evidence/后验（MCMC 或 nested sampling，CPU 可行），报告"数据需要哪几项"；
   `η·d_eff` 的简并（M9 §6）必须写进结论：只能说乘积+不确定度。
4. **节点填充先按非对称解释**（M9 §7：8.5 % vs 1.2 %），CPR 作为次选。
5. **M10 前置**（可与 M10 并行）：Ghatak/Suominen/Kim 的原始 PDF/SI（补 Al 膜厚、Kim 的几何）、
   多门电压曲线。

时间表（`PLAN_v3` §7.1）：M9 ✅ → M10 2 周 → M11 2 周 → M12/M13 各 1 周。
**最低限度**（若只有 2 周）：用绝对 B 轴重做 Ghatak 对照 + `η vs λ` 的模型比较
（M9 已经把 `ic_curve_v3` / `flux_per_u` / 测量 `i_noise` 都准备好了，M10 只需要数字化 + 拟合）。

**若要补 M9 的缺口**（可选，按性价比排序）：
1. **L4 自场**（sine-Gordon）：65 % 的样本超阈值，这是目前最大的物理缺口；
2. `η(B)` 的 meissner 模型进主数据集（只缺第二个 `B_f` 出处）；
3. 温度序列的正演（`I_c(T)` 幅度、`j_c(T)`），为 M12 的实验设计铺路。

### P0''（历史）— M9 物理 v3（✅ 已完成 2026-11-04；见 §5「M9 物理 v3」）
1. ✅ `forward_v3.py`：η、`d_eff(T)`、CPR 谐波、非对称、Clem 分支、自场判据。
2. ✅ `data/measure.py`：完整 `V(I)` + 电压判据（解析与扫描两条路径）。
3. ✅ 数据集 v3（`configs/dataset_v3.yaml` + `data/v3/`）与 `tests/`（55 项）。
4. ✅ `scripts/audit_v3.py` + 5 张图 + `reports/M9_physics_v3.md`。
5. 🔲 L4 自场**未实现**（只标记）——留作 M10 之后的可选补齐。

### P0'（历史）— M8+ 规划（✅ M8 已完成 2026-11-03）
1. ✅ **M8 现实性审计**：参数溯源 16 项；`Λ/ℓ/λ_J` 适用域（2 实测 + 2 archetype + 1 占位）；
   8 层现实性 holdout 重评 v1/v2；`d_eff` 定义定案；Ghatak 周期压缩逐模型对账。
2. 🔲 M9 物理 v3 → 见上方 P0''。

### P0（历史）— M7 结题与复现（✅ 已完成 2026-10-21）
1. ✅ 写最终报告：`reports/M7_final_report.md`（Markdown；课程若需 Word/PDF 可后续用 pandoc/python-docx 转换）。
2. ✅ 复现打包：pytest 41 全绿；README/AGENTS 命令可跑；新增 `scripts/reproduce_all.py` 一键复现
   + README「完整复现」节。git 初始提交：**用户 2026-10-21 选择暂不提交**。
3. （可选）若还要汇报：使用 `项目进度汇报2.pptx`，把封面的“主讲人 XXX / 2026年X月”换成真实信息。

### P1（历史）— M6（✅ 已完成 2026-11-03）
- 已读并转录 Clem 2010（PRB 81, 144515；arXiv:1003.0839）Eq. 11/15，实现在
  `physics/forward_v2.py`（新增 13 项极限/量纲测试）；
- 生成 1000 个 v2 样本（`data/v2/dataset.h5`，λ=L/W∈[0.1,2]），并做了 λ→0 自检集与
  数据量匹配对照集（`data/v1_1_small`）；
- 跨模型泛化：v1 模型在 v2 上 T-A 15.94 %、T-B 40.7 %；v2 重训后 9.64 % / 76.0 %；
- L 首次进入图案：oracle λ 反演 0.53 %（clean）/16.2 %（noisy）；λ≳1.5 饱和；
- 文献自洽：v2 取 λ≈0.4 可给出 Ghatak 器件 3.7 倍周期压缩的数值匹配
  （⚠️ 2026-11-03 重评：Clem 弱屏蔽条件在该器件很可能不成立，此条**降级为待检验假设**，
  见 §5「M8+ 规划结论」与 `PLAN_v3.md` §1.6）；
- 报告 `reports/M6_clem_screening.md`。**未做**：v2 下的 T-C（见 §7 说明）。

### P2 — 旧的增量想法（部分被 PLAN_v3 取代；保留作参考）
- ⚠️ 以下条目是 2026-11-03 之前的想法；其中“v2 下补 T-C”“加 λ 条件输入”仍可作为 M9/M10 的子实验，
  但**不再作为主线**。主线以 `PLAN_v3.md` 为准。
- **v2 下补 T-C**：限定 W∈[2,4] μm、固定 B 窗 ±5 mT、2049 点，验证 W–L 耦合
  （ΔB=π³Φ₀/(16S(λ)W²)，λ≈0.4 时 δW/W≈0.44·δλ/λ）。
- **给 T-A/T-B 加 λ 作为条件输入**（"已知几何"版本），量化"知道 L 能挽回多少"。
- **非对称先验 / 取向规范**：对真实数据迁移很关键（当前对称先验是最大限制）。
- 把动态噪声增强扩展到 T-A/T-C（T-B 已证明 +1.5 pp）。
- 剖面分辨率 J=64→129；或更高 B 采样（T-C 2049 点已较重）。
- 多数字化 1–2 条文献曲线（Ghatak 其他 gate / Suominen 2017），增强对照。
- 若要继续做 PPT：**新会话**、只带 HANDOVER/PLAN/图片路径；渲染-QA 批量化。
- 若要把 M6 写进结题报告/PPT：`reports/M6_clem_screening.md` §0 一页结论 + §7 文献自洽
  可直接搬；图用 `reports/figs/M6_*.png`（建议 3 张：phase_profiles、flux_scale、v1onv2_A）。

---

## 9. 汇报材料与模板坑（改 PPT 时必看）

- 第一份：`presentation/项目进度汇报.pptx`（17 页，M0–M2）；
  生成脚本 `build_ppt.py`，图在 `presentation/figs/`。
- 第二份：`presentation/项目进度汇报2.pptx`（20 页，M3–M5）；
  生成脚本 `build_ppt2.py` + `make_figs2.py`，图/公式在 `presentation/figs2/`。
- 公式：Matplotlib mathtext（Computer Modern）渲染的透明 PNG（`figs2/eq_*.png`）。
- **模板坑（已解决，勿重复踩）**：
  1. 模板装饰组里的 `p:custDataLst` 会让复制页导致 PowerPoint 拒开文件；
     `dupe_slide()` 已自动剥离；
  2. 组合形状里有隐藏提示文字“点击输入标题内容”，复制时已自动清空；
  3. 删页/重排靠 `sldIdLst`，见 `delete_slides` / `reorder_slides`。
- 用户命名副本：`杨择瑞251870055...pptx` 不要覆盖。
- 做 PPT/看图很烧 token：**新会话**；低分辨率总览一次；批量修；最终只验收一次。

---

## 10. 关键文献（已核实）

1. J. R. Clem, “Josephson junctions in thin and narrow rectangular superconducting strips,”
   Phys. Rev. B **81**, 144515 (2010).
2. H. J. Suominen et al., “Anomalous Fraunhofer interference in epitaxial
   superconductor-semiconductor Josephson junctions,” Phys. Rev. B **95**, 035307 (2017).
3. S. Ghatak et al., “Anomalous Fraunhofer patterns in gated Josephson junctions based on the
   bulk-insulating topological insulator BiSbTeSe₂,” Nano Lett. (2018),
   DOI: 10.1021/acs.nanolett.8b02029；arXiv:1803.09976.
4. R.-H. Kim et al., “Anomalous Fraunhofer patterns in Cd₃As₂ Josephson junctions,”
   arXiv:2510.03736 (2025).

---

## 11. 交接自检清单（新会话 5 分钟）

> **历史清单（M9 时期）**：本节的测试数、下一步（M10）与"计划文件"判断已过时；最新状态以 [`START_HERE.md`](START_HERE.md) 与 `reports/` 为准。

- [ ] **先读 `START_HERE.md`（一页）**，跑 `python scripts/project_status.py --brief` 核对现状
      （`--check` 会校验代码/文档是否齐全；数据缺失只是提示，按提示命令重生成）
- [ ] `pytest -q` → **135 passed, 1 skipped**（skip 是 L4 自场占位；
      **DSH 沙箱下**用 §6 的 `_sandbox_pytest_runner.py` 规避法）
- [ ] `data/v1_1/dataset.h5`、`data/v1_1_tc/dataset.h5`、`data/v2/dataset.h5`、`data/reality/`（8 tier + 4 个 deff 文件）、
      `data/v3/{dataset.h5,dataset_B.h5}`、`runs/taskA/B/C`、`runs/task{A,B}_v2` 存在
      （**不用手查**：`project_status.py` 会全部列出来）
- [ ] 按 `START_HERE.md` §3 的「按任务查文件」表，只读需要的那 1–3 个文件；
      要引用 M9 结论时读 `reports/M9_physics_v3.md`（§0 一页结论 + §10 给 M10/M11 的输入），
      查适用域时读 `reports/M8_reality_audit.md` §4
- [ ] 确认下一步：**M0–M9 已完成；下一步 M10 真实数据**（`PLAN_v3.md` §7.1 + M9 报告 §10.1）。
      做的是"数字化 + 绝对 B 轴拟合 + 模型比较"，**不是**再训练 CNN；`ic_curve_v3`/`flux_per_u`/
      `measure.i_noise_frac_from_device` 都已就绪。git 提交用户已选暂不提交
- [ ] 新会话不读旧历史；不重复训练已有检查点；不逐页读幻灯片；报告只读需要的节
- [ ] 注意：`PLAN_v3.md` 中的 `data/real/`、`scripts/fit_real_data.py`、`models/npe.py`、
      `reports/M10–M12_*.md` 仍是**计划文件**，尚未实现；不要假设它们存在。
      `physics/forward_v3.py`、`data/measure.py`、`data/generate_v3.py`、`data/v3/` **已实现**（2026-11-04）。

祝顺利。M0–M8 把"指标"还原成了"条件"；M9 把"条件"写成了代码——
`η·d_eff` 简并、90 % 强屏蔽、65 % 自场超阈值、节点填充来自非对称而不是 CPR。
M10 的重点不是再刷一个数字，而是拿**真实曲线**在这套分层模型的**同一份代码**上做模型比较，
并把"分不清的参数"如实写成可辨识性结论。再见 👋
