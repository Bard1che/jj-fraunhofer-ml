# START HERE — 冷启动只读这一页

> **仓库**：本目录为仓库根；`jj-fraunhofer-ml/` 为代码、测试与报告子目录，根目录放方案与交接文档。
> **最后整理**：2026-12-15（M17 偏压剖面；M11 暂缓）。
> 本页与事实冲突时，**以 `python scripts/project_status.py` 的输出为准**——那是观察值，本页是索引。
>
> **GitHub 仓库说明（2026-12-15）**：仓库根对应原 `ML Physics/` 外层。本机 `presentation/`、`attic/`、`Plan.docx` 未纳入仓库；`data/real/`（真实曲线小数据）已入库，其余生成数据与训练产物仍不入库。
>
> **不要读**：旧对话历史、`presentation/*.pptx`、`reports/figs/*.png`（要看就单张）、`attic/`、
> `runs/`（读 `metrics.json` 就够）、`.venv/`。

---

## 0. 三步开工（约 10 分钟）

```powershell
cd jj-fraunhofer-ml
# 1) 看仓库现状（1 s，观察值，含数据/训练产物/报告清单）
& .\.venv\Scripts\python scripts\project_status.py --brief

# 2) 确认能跑（完整测试需已安装 .[dev,ml]，见根 README）
& .\.venv\Scripts\python -m pytest -q
#    期望：187 passed, 1 skipped   （skip 是 L4 自场占位）

# 3) 按 §3 的表读 1–3 个文件，开工
```

> 本机 DSH 沙箱若仍受限，可改用 `_sandbox_pytest_runner.py`（该文件只在本机、不入库，见 `HANDOVER.md` §6）；普通克隆环境直接用上面的 `pytest -q`。

---

## 1. 项目是什么（三行）

小尺寸约瑟夫森结的**夫琅禾费干涉图案 `I_c(B)`** 携带电流空间分布的信息；本项目用
**物理正演 + 模拟数据 + 1D-CNN** 建立"图案 → 电流剖面 / 物理参数"的反演。

```text
核心：I_c(u) = |∫ ρ(v)·e^{iπ·u·G(v)} dv|,   u = 边缘相位/π
  v1  : G=2v,        u = B·W·d_eff/Φ0           （理想平面结）
  v2  : G=g(v;L/W),  u 是 Clem 的 u₂            （弱屏蔽修正）
  v3  : 当前主线 = v1 + η(B_eff=ηB) + d_eff(T)=L_j+λ1(T)+λ2(T) + CPR 谐波 + 非对称 j(v)
```

数据是**纯仿真 + 文献曲线定性/定量对照**；ML 是工具（后验推断/代理/初始化），
**主线是物理参数推断与可辨识性**——这是 M8 后教师意见带来的重定位（`PLAN_v3.md` §1）。

---

## 2. 现在做到哪 / 下一步

| 里程碑 | 状态 | 一句话 |
|---|---|---|
| M0–M7 骨架/正演/数据/基线/CNN/鲁棒性/Clem/结题 | ✅ | 见 `reports/M7_final_report.md`；三个 headline 是**条件指标** |
| M8 现实性审计 | ✅ | 参数溯源 16 项、适用域、8 层 holdout（**适用域权威**） |
| M9 物理 v3 | ✅ | η / d_eff(T) / CPR / 非对称 / 完整 `V(I)` + `data/v3/` |
| M10 真实数据 | ✅ | 7 条曲线 / 3 篇论文；绝对 B 轴；6 模型 BIC；留一门电压；`data/real/` |
| **M12 参数通道** | ✅ 2026-11-25 | 13 个旋钮 → 4 条通道（3 % 误差下 3 条）；**M10 似然 bug 已修**、数字重算 |
| **M13 相关噪声** | ✅ 2026-12-02（负结果） | 相关似然；合成 coverage 42→83 %，但真实残差非平稳（χ²_Q/dof 0.79–2.5）⇒ 不采用其 ℓ |
| **M14 失配诊断** | ✅ 2026-12-02 | **残差是器件级模型失配**：跨栅压相关 0.34–0.80、留一 R² 0.28–0.70；不是标定/谐波 |
| M14b/c | ✅ | 分层失配、单曲线与覆盖率；旧 Ghatak 数字只作历史复现 |
| M14d–16 | ✅ | 重标热图；10–20 nA 段电压差反转，判据电流受遮挡影响 |
| M17 | ✅ | 变背景能模拟反转，但不能仅凭此确定超流通道 |
| M11 | 暂缓 | 旧四曲线不再适合作训练基准 |

### 下一步：区分超流重分配、空间相位和读出展宽

见 [M17](jj-fraunhofer-ml/reports/M17_profiles.md) §5。优先核对 B/C 峰距与 A 窗高偏压。
旧 Fig.3 把右框误当成 16 mT，−80 V 含大段补值；不沿用 M14b 的 θ 作真值。

---

## 3. 按任务查文件 ⭐（最重要的表）

| 我要… | 先读（只读这些） | 再动 |
|---|---|---|
| 栅压与缺瓣 | `reports/M15_ghatak.md` | `scripts/analyze_ghatak_lobes.py`；重取颜色用 `scripts/ghatak_contrast.py` |
| 多判据 | `reports/M16_readout.md` | `scripts/ghatak_readout.py`（需 Fig.3） |
| 偏压剖面 | `reports/M17_profiles.md` | `scripts/fit_ghatak_readout.py`、`scripts/make_figs_m17.py` |
| **M14b/c 已完成：理解/扩展分层失配模型** | `M14b_hierarchical_discrepancy.md` §0+§2+§3（两个前提）；`M14c_single_curve_and_coverage.md` §0+§3（Kim 清理）+§4（coverage） | `scripts/fit_hierarchical.py`（`--block`、单曲线自动 T2→T1）、`scripts/coverage_hierarchical.py`；测试 `tests/test_hierarchical.py` |
| **处理/讨论残差相关性** | `reports/M13_correlated_noise.md` §0 + §5（负结果，别照搬它的 ℓ）→ `M14_discrepancy_diagnosis.md`（为什么失败）→ `M14b` §3（正确的做法） | `fit_real_data.py --corr --kernel exp` |
| **回应"参数再加点" / 讲可辨识性** | `reports/M12_parameter_channels.md`（§0 结论 + §2 四列表 + §4 该加什么） | `scripts/audit_param_rank.py`（`param_channels` / `rank_table` / `residual_structure`） |
| **复现/扩展 M10 真实数据拟合** | `reports/M10_real_data.md` §1（数字化）与 §2（拟合设置，含 2.1 似然修正） | 跑 `scripts/digitize_real_data.py` + `scripts/fit_real_data.py`；`data/real/` 自带 `curve.json` 元数据 |
| 改正演物理 / 加 L4 自场 | `src/jjml/physics/forward_v3.py` 的**模块 docstring**（全部公式与约定）+ M9 报告 §2–§3（极限表） | 加函数 → 加进 `tests/test_forward_v3.py` 极限表 → 同步报告 §3 |
| 改数据先验 / 重生成 v3 | `configs/dataset_v3.yaml`（注释带出处）+ `src/jjml/data/generate_v3.py` 模块 docstring | 改配置 → `make_dataset_v3.py` → 更新 M9 报告 §5.3 表 |
| 改测量模拟 | `src/jjml/data/measure.py` 模块 docstring（三种误差 + RSJ 反解） | 改 → `tests/test_measure.py` |
| 查某个器件/材料参数的出处 | `configs/devices.yaml`（每项带 grade/source）→ `reports/M8_parameter_provenance.md` | 新器件**先登记再引用**（AGENTS 约定 15） |
| 查适用域（能不能用这个模型） | `src/jjml/physics/applicability.py`（阈值在代码里）+ M8 报告 §4 | 改阈值要连带改 M8 §4.1 |
| 复现 M0–M7 的旧数字 | `reports/M7_final_report.md`（总结）+ `reports/INDEX.md` | `scripts/reproduce_all.py --only data\|baselines\|train\|analysis` |
| 做 PPT / 汇报 | `presentation/`（本机，未入库）+ `HANDOVER.md` §9（模板坑） | 新建构建脚本，**别覆盖**用户姓名/学号命名的副本 |
| 想理解"为什么现在不刷 CNN" | `reports/M9_physics_v3.md` §0 + `PLAN_v3.md` §1（教师意见与诊断） | — |

> 读报告的原则：**只读需要的那一节**（M9/M8 都有 §0）；不要整篇读、整套读图。
>
> 测试命令：普通环境用 `pytest -q`；本机的 `_sandbox_pytest_runner.py` 只用于 DSH 沙箱，不入库。

---

## 4. 十条硬约束（违反会白干）

1. **磁通坐标只有一个**：`u ≡ 边缘相位/π`。B 轴换算只走 `forward_v3.flux_per_u / u_from_B / B_from_u`，
   不要在别处手写 `B = u·Φ0/(W·d_eff)`（M6 里两套 u 混用出过错）。
2. **`d_eff` 必须算出来**：垂直场 `d_eff = L_j + λ_L1(T) + λ_L2(T)`，**不得固定 100 nm、不得独立采样**。
3. **`η·d_eff` 严格简并**（残差 0.0）：单条曲线只能定乘积；任何"拟合出 η"的说法都要交代 `d_eff` 的先验。
4. **自场**：`W/λ_J > 0.5`（先验 65 %）的样本会被自场扭曲，L4 **未实现**；headline 必须限定
   `self_field_flag==0` 或显式声明模型误差。
5. **`meta/shape_id` ≠ `meta/geom_id`**：前者是模型输入用的版图类别，后者是几何真值；评估用 `geom_id`。
6. **真实数据用绝对 B 轴**，不得用观测 `ΔB` 归一化后再宣称一致。
7. **不再做**：在 v1.1 上刷 L2、加 CNN 消融、重训 `runs/`（读 `metrics.json`）。
8. **一切随机性显式 seed**（配置里的 `seed` 字段），禁止全局隐式随机。
9. **测试全绿才算完成**；每个物理模块必须有解析极限单测，容差写死在断言里。
10. `data/` 生成数据与 `runs/` 不入库（`data/real/` 真实曲线小数据例外入库）；**不要覆盖** `presentation/` 里用户命名的 PPT。

---

## 5. 文件地图（什么是什么 / 什么别碰）

| 路径 | 是什么 | 读法 |
|---|---|---|
| `src/jjml/physics/` | 正演：`forward`(v1) / `forward_v2`(Clem) / **`forward_v3`(当前)** / `applicability`(Λ,ℓ,λ_J 判据) / `profiles` / `constants` | **模块 docstring 就是公式说明** |
| `src/jjml/data/` | 生成与测量：`generate{,_v2,_v3,_reality}` / **`measure`(完整 V(I))** / `devices` / `realistic_prior` / `sampling` / `noise` / `torch_data` | 同上 |
| `src/jjml/models/`、`train.py` | CNN 与训练流程（M4 遗产）；`npe.py` 为 M11 占位、尚未实现 | 需要时再读 |
| `src/jjml/baselines/` | 经典基线（M3） | 需要时再读 |
| `configs/` | 优先 `devices.yaml`（参数出处）与 `dataset_v3.yaml`（当前先验） | 其余按名找 |
| `scripts/` | 每里程碑一对"生成/审计"；`project_status.py` 看现状；M14b/c = `fit_hierarchical.py` / `coverage_hierarchical.py` | 先 `--help` |
| `tests/` | 物理、模型、测量与真实数据诊断 | 改哪读哪 |
| `data/` | 21 个 HDF5（约 217 MB）+ **`real/`（M10 的 7 条真实曲线，小、可读）** | HDF5 **别读** |
| `runs/` | 22 个训练目录 | **别重训**，读 `metrics.json` |
| `reports/` | 清单见 **`reports/INDEX.md`** | 按需读一节 |
| `literature/` | Ghatak 2018 数字化 CSV；真实曲线元数据在 `data/real/*/curve.json` | 做 M10/M11 时读 |
| **仓库根** | `START_HERE.md` / `HANDOVER.md` / `PLAN_v2.md`(历史) / `PLAN_v3.md`(M8+ 权威) / `presentation/`（本机，未入库；勿覆盖用户副本）/ `attic/`（未入库） | 按 §7 |

---

## 6. 命令速查

```powershell
& .\.venv\Scripts\python scripts\project_status.py --brief|--check   # 现状 / 自检（1 s）
& .\.venv\Scripts\python -m pytest -q                                 # 需 .[dev,ml]
& .\.venv\Scripts\python scripts\analyze_ghatak_lobes.py              # M15，无需 PDF
& .\.venv\Scripts\python scripts\audit_discrepancy.py                 # M14 残差诊断（~20 s）
& .\.venv\Scripts\python scripts\fit_hierarchical.py                  # M14b 主结果（~2 min，出 JSON+图）
& .\.venv\Scripts\python scripts\fit_hierarchical.py --block suominen2017 --out reports\M14c_suominen.json --fig reports\figs\M14c_suominen.png
& .\.venv\Scripts\python scripts\fit_hierarchical.py --block kim2025 --out reports\M14c_kim.json --fig reports\figs\M14c_kim.png
& .\.venv\Scripts\python scripts\coverage_hierarchical.py --out reports\M14c_coverage.json   # ~7 min
& .\.venv\Scripts\python scripts\audit_param_rank.py                  # M12 秩/通道/残差（~2 min）
```

其余命令见 `AGENTS.md`「环境与常用命令」；真实数据拟合见 `reports/M10_real_data.md` §7。

---

## 7. 文档分工（防止重复读）

| 文档 | 用途 | 怎么读 |
|---|---|---|
| **`START_HERE.md`（本页）** | 入口 + 索引 + 硬约束 | 冷启动读一遍（≈10 KB） |
| `HANDOVER.md` | 完整交接：状态、决策、结果、风险、下一阶段细节 | **按 TOC 只读需要的节**（别从头读） |
| `PLAN_v3.md` | M8+ 物理方案与验收标准（权威） | 做规划/验收时读对应 § |
| `reports/INDEX.md` | 报告清单 + 一句话用途 | 挑报告时读 |
| `reports/M9_physics_v3.md` | **M9 权威结论** + 给 M10/M11 的输入 | 做 M9 之后的工作时读 |
| `reports/M8_reality_audit.md` | 参数溯源 + 适用域 + 现实性 holdout | 查"能不能用"时读 §4 |
| `AGENTS.md` | 代码约定（会被 Agent 自动加载） | 改代码前扫一眼 |

---

## 8. 本页怎么维护

每完成一个里程碑，**只改 §2/§3**，细节写进 `reports/Mx_*.md`；同时跑
`project_status.py --write-index`。**本页 ≤12 KB**（细节进 `reports/`）。
