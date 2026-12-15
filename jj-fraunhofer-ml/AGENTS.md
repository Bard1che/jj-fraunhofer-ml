# AGENTS.md — AI Agent 开发约定

> 🔎 **冷启动先读 `../START_HERE.md`（一页 ≈11 KB）**：它包含项目现状、下一步、按任务查文件表、
> 十条硬约束。本文件只讲**代码约定**，不要从头读到尾。
> 事实核对（1 s）：`& .\.venv\Scripts\python scripts\project_status.py --brief`。

本仓库是课程项目：**小尺寸约瑟夫森结夫琅禾费干涉的机器学习反演**。

- **权威方案文档**：M0–M7 以 `../PLAN_v2.md` 为准；**M8+ 新工作以 `../PLAN_v3.md` 为准**
  （任何设计冲突先改文档再改代码；不要再按 v2 的“三任务 headline”继续加 ML）
- 里程碑状态与"下一步做什么"只看 `../START_HERE.md` §2（本文件不再重复维护状态）
- 语言约定：代码标识符用英文；注释、文档、报告、commit message 用中文

## 环境与常用命令（Windows / PowerShell）

```powershell
python -m venv .venv
& .\.venv\Scripts\python -m pip install -e ".[dev]"     # 核心依赖（CPU）
& .\.venv\Scripts\python -m pip install -e ".[ml]"      # ML 阶段追加 CPU 版 torch
& .\.venv\Scripts\python -m pytest -q                   # 测试
& .\.venv\Scripts\python scripts/make_dataset.py --config configs/dataset_v1_1.yaml
& .\.venv\Scripts\python scripts/make_dataset_tc.py --config configs/dataset_tc.yaml
& .\.venv\Scripts\python scripts/evaluate_baselines.py --config configs/baselines_v1_1.yaml
& .\.venv\Scripts\python scripts/train_taskA.py --config configs/taskA.yaml
& .\.venv\Scripts\python scripts/train_taskB.py --config configs/taskB.yaml
& .\.venv\Scripts\python scripts/train_taskC.py --config configs/taskC.yaml
& .\.venv\Scripts\python scripts/evaluate_robustness.py --task A --config configs/taskA.yaml --run runs/taskA
& .\.venv\Scripts\python scripts/audit_ambiguity.py
& .\.venv\Scripts\python scripts/literature_comparison.py
# M6（Clem 屏蔽修正 / v2）
& .\.venv\Scripts\python scripts/make_dataset_v2.py --config configs/dataset_v2.yaml
& .\.venv\Scripts\python scripts/evaluate_v1_on_v2.py --task A --runs runs/taskA runs/taskA_s1 runs/taskA_s2
& .\.venv\Scripts\python scripts/audit_lambda_identifiability.py
& .\.venv\Scripts\python scripts/make_figs_m6.py
# M8（现实性审计：参数溯源 / 适用域 / 现实性 holdout）
& .\.venv\Scripts\python scripts/make_reality_holdout.py --config configs/reality_prior.yaml
& .\.venv\Scripts\python scripts/audit_reality.py
# M9（物理 v3：η / d_eff(T) / CPR / 非对称 / 完整 V(I)）
& .\.venv\Scripts\python scripts/make_dataset_v3.py --config configs/dataset_v3.yaml
& .\.venv\Scripts\python scripts/make_dataset_v3.py --config configs/dataset_v3.yaml --axis B `
    --n-samples 1000 --points 2049 --w-max-um 3 --output data/v3/dataset_B.h5
& .\.venv\Scripts\python scripts/make_dataset_v3.py --prior-summary    # 只看先验+适用域
& .\.venv\Scripts\python scripts/audit_v3.py                          # 数字 + 5 张图
```

> 完整测试（`tests/test_models.py`）需要 torch：请安装 `.[dev,ml]`。仅装 `.[dev]` 时模型测试会在收集阶段缺 torch；`pytest -q` 的 165 passed / 1 skipped 是含 torch 的结果。

实现进度说明：M0–M7 已完成；M6（Clem 2010 有限条带屏蔽修正，`physics/forward_v2.py`）已实现。
**M8 现实性审计已完成（2026-11-03）**：`physics/applicability.py`（Λ/ℓ/λ_J 判据）、
`data/{devices,realistic_prior,generate_reality}.py`、`configs/{devices,parameter_provenance,reality_prior}.yaml`
+ `reports/M8_reality_audit.md`；纳入 `pytest`。
**M9 物理 v3 已完成（2026-11-04）**：`physics/forward_v3.py`（η / `d_eff(T)` / CPR 谐波 / 非对称 /
Clem 分支 / 自场判据）、`data/measure.py`（完整 `V(I)`）、`data/generate_v3.py` +
`configs/dataset_v3.yaml` → `data/v3/{dataset.h5,dataset_B.h5}`、`scripts/{make_dataset_v3,audit_v3}.py`
+ `reports/M9_physics_v3.md`；`pytest` **135 passed, 1 skipped**（skip = L4 自场占位）。
**M10 真实数据已完成（2026-11-18）**：`scripts/digitize_real_data.py`（7 条真实曲线 / 3 篇论文 →
`data/real/`）、`scripts/fit_real_data.py`（**绝对 B 轴**拟合 + M0–M5 模型比较 BIC/Laplace 证据 +
留一门电压 + MaxEnt `j(x)` 对比）、`tests/test_fit_real_data.py` + `reports/M10_real_data.md`；
`pytest` **143 passed, 1 skipped**。
**M12 参数通道（2026-11-25）**：`scripts/audit_param_rank.py`（`rank_table` / `param_channels` /
`residual_structure`）+ `reports/M12_parameter_channels.md`；**同时修了 M10 的两处似然 bug**，
M10 全部数字重算。`pytest` **148 passed, 1 skipped**。
**M12 的三条硬结论**：
① 13 个旋钮只张成 4 条通道（3 % 模型误差下 3 条）；`eta, L_j, λ_L1, λ_L2, T` 严格共线
（相关 0.99999999），只通过 `η·d_eff` 进入——**加参数必须加通道**；
② `c2` 在矩形结上的灵敏度 2e–15（结构性零），不是数据不够；
③ 残差强相关（ρ₁=0.93–0.98、N_eff 7–18），M11 不处理相关性，SBC coverage 必错。
**M10 的似然修正**（写 M11 时不要忘记）：`σ_eff² = σ_digit² + (jitter·I_peak)²`、
目标是完整 NLL（含 `Σ log σ`）——旧版用局部 `|Ic|` 当尺度且缺 `Σ log σ`，jitter 全部顶在 0.5，
由此得出的"剖面形状不能跨栅压迁移（χ²/dof 6–21）"**已撤回**。
**M13 相关噪声（2026-12-02，负结果）**：`fit_real_data.py` 的 `--corr`、`--kernel exp|se`、
`--ell-method mom|mle`；`C=SRS` 白化 + GLS 幅度 + ℓ 矩估计；
`reports/M13_correlated_noise.md`；**153 passed, 1 skipped**。
**M13 的三条结论**：
① 机制正确——合成 AR(1) 数据上 coverage 从 42 %（iid）修到 83 %（相关似然），rms z 4.15→0.97；
② 真实曲线 ℓ≈0.3–1.1 mT、τ=4–54、N_eff 7–20，与 M12 一致；平方指数核被数据彻底否掉；
③ **但平稳单一核不够**：χ²_Q/dof 0.79–2.52、ℓ_MLE/ℓ_MoM=2–7、jitter 撞下界 ⇒ 残差里有
结构性失配。**M11 不要照搬 M13 的 ℓ**；稳妥做法是按 `√τ` 膨胀 iid 误差棒并声明为上限。
**M14 失配诊断（2026-12-02）**：`scripts/audit_discrepancy.py` + `reports/M14_discrepancy_diagnosis.md`。
**查清了 M13 为什么失败：残差主要是"器件级模型失配"，不是噪声。** 三条证据：
① 不是 B 标定/幅度/少拟合谐波（`corr(r,dM/dB)` ≤0.36、谐波子空间 R² ≤0.34、扣除后 ρ₁ 仍 0.96）；
② **跨栅压共享**：四条 Ghatak 曲线在 u 空间的残差两两相关 **0.34–0.80**，留一 R² **0.28–0.70**；
③ 解释：Ghatak 的数据是作者 MaxEnt j(x) 的拟合线，两参数剖面表达不了它。
**M14b 分层失配模型（2026-12-02）**：`scripts/fit_hierarchical.py`（共享 `f(u)` + 每曲线
`g_c(u)` + 白噪声；块对角 + 秩 M Woodbury 的边际似然，`--noise dd|digit`、
`--hyper mom|ml`）+ `tests/test_hierarchical.py`（M14b 时 7 项；M14c 后 12 项）+ `reports/M14b_hierarchical_discrepancy.md`
+ `reports/figs/M14b_hierarchical.png`（`pytest` **161 passed, 1 skipped**）。**Ghatak 4 条验收：χ²_Q/dof 6.01（T0）→2.28（T1）→
1.00（T2）；无残留正相关（ρ₁ −0.41…−0.29，负值是后验均值略过平滑）；jitter 0.1–1.3 % 内点；
θ=532.3±4.4 nm，T1→T2 移动 −4.3 nm（1.0σ）；ΔBIC(T2−T1)=−610。**
**两条必须记住的前提**：① 用**数据点间白噪声**（三阶差分，Ghatak 0.36–1.61 %），M10 的
数字化 σ 是 red/dark 系统差、保守 2–3 倍——用它会把 χ²/dof 压到 0.4；② 超参**必须**用 T0
残差矩估计后固定（经验贝叶斯）；把超参与物理参数一起做最大边际似然会滑进 θ=329 nm 的假盆地
或把 λ_f 顶到上界 3 u（M13 的"长 ℓ 吸收"病）。
**M14c 单曲线扩展 + 真实残差 coverage（2026-12-02）**：`fit_hierarchical.py` 支持单曲线
block（`n_curves==1` 时 T2 自动降为 T1，`f≡g` 只留一项）与 Kim Ic− 的数字化缺陷点清理；
`scripts/coverage_hierarchical.py`（用 T2 的 f̂/ĝ 当真值重采样 + z 覆盖）+
`scripts/make_figs_m14c.py`；报告 `reports/M14c_single_curve_and_coverage.md`。数字：
* **Suominen（N=81）**：T1 θ=1286.2±10.0 nm（M10 独立拟合 1289）；但 χ²/dof=0.37、
  jitter 撞下界、ΔBIC 偏 T0 ⇒ **单曲线不可辨识**（f/g 不可分 ⇒ 退化成 M13 的单曲线 GP，
  把白噪声也吸收）。网格 M=40…240 上 θ 只动 2 nm，但 ΔBIC 从 +163 翻到 −6。
* **Kim Ic−**：发现 6 个跨支路数字化污染点（M10 只记录了 Ic+），→ σ_ddd 从 4.9 % 虚高；
  清理后 N=350、σ_dd=0.54 %；T1 θ=259.5±2.4 nm（M10 260）、χ²/dof=1.00、jitter 0.25 % 内点、
  ρ₁=−0.31。
* **coverage（12 次，θ*=532.3 nm）**：T2 mean z=−1.00、rms z=1.62、|z|<1=**67 %**（名义 68 % ✓）、
  |z|<2=75 %（名义 95 % ✗）；T0 对照 rms z=5.17、|z|<1=0 %。**引用 θ 误差棒要膨胀 1.5–1.6×**。
`pytest` **165 passed, 1 skipped**。
**下一步是 M11（NPE/SBC）**：入口 **`reports/M11_plan.md`**；生成器复用 M14c 验证过的分层
失配 simulator；SBC 必须把超参不确定性抽进去（否则重复 M14c 的 2σ 不足）；目标向量
`(ln θ, a2_c, |b1_c|)`（b1 符号不可辨识），不要用 M9 §10.2 的 4 维。M11 只在 Ghatak 4 条上做。

## 项目不变量（改代码前必读）

1. 无量纲坐标 `u = Φ/Φ₀ = B·W·d_eff/Φ₀`；数据一律以 u 存储（任务 C 除外）。
2. v1 固定 `d_eff = 1e-7 m`。W 与 d_eff 简并：不要试图单独“学” d_eff。
3. 理想模型下几何只通过边缘剖面 ρ(v) 进入；沿 B 方向尺寸 L 在 v1 不可辨识。
4. ρ 必须保证正性：傅里叶族用 exp(...)；GMM 族输出后 clip 到 ≥ 1e-6。
5. 网格约定：u ∈ [−8, 8]，N = 257；ρ 网格 J = 64。
6. 一切随机性显式走 seed（config 的 seed 字段），禁止全局隐式随机。
7. 物理常量统一放 `src/jjml/physics/constants.py`。
8. 训练数据：T-A/T-B 用 v1.1（`data/v1_1/dataset.h5`，镜像对称先验）；T-C 用固定 B 轴表示 v1.2-tc（`data/v1_1_tc/dataset.h5`）。v1 仅用于复现 M3 镜像审计。
9. **T-C 不得回退到固定 u 网格**：那会让 B 轴范围 ∝ 1/W，模型可直接读出 W（M5 审计发现的泄漏）；固定 B 表示的生成入口是 `scripts/make_dataset_tc.py`。
10. **v2（Clem）有自己的磁通坐标**：`u₂ = Δγ(W/2)/π = (16/π³)·S(λ)·B·W²/Φ₀`，与 v1 的 `u = B·W·d_eff/Φ₀` 相差 κ≈0.54·W/d_eff（5–50 倍）。**不要把 v2 曲线按 v1 的 u 换算**（257 点上一个周期只剩 ~1.5 点，纯欠采样）；v2 数据一律用 `u₂∈[-8,8]` 表示。v2 中 d_eff 不参与，磁通标度由 (W, L) 决定。
11. **M8+ 现实化原则（2026-11-03 新增，见 `../PLAN_v3.md`）**：
    - 参数必须有器件/材料/测量出处；不要用占位符参数做 headline；
    - 先检查适用域（`Λ=2λ_L²/d_film`、`ℓ=Φ0/(4πμ0λ_L²j_c)`、`λ_J`），再谈反演；
      **Clem v2 只在 `Λ≫min(L,W)`、`W≪ℓ` 时可用**，不能无条件套真实器件；
    - 真实数据拟合用**绝对 B 轴**，不得用观测 ΔB 归一化后再宣称一致；
    - ML 降为工具（NPE/代理/初始化）；主线是物理参数推断与模型比较；
    - 不要在 v1.1 上继续刷 L2，不要加更多 CNN 消融。
12. **`d_eff` 的定义（M8 定案，不要再写混）**：`u = B·W·d_eff/Φ0` 两种几何共用同一公式，
    但 `d_eff` 内容不同——
    - **垂直膜面场**（三篇参考文献的实际几何）：`d_eff = L_j + λ1 + λ2`，量级 0.10–2 μm；
    - **面内场**：`d_eff = d_barrier + λ1 + λ2`，量级 30–400 nm。
    从 M9 起 `d_eff` 必须由 `(L_j, 材料 λ_L(T))` **算出**，不得独立采样或固定成 100 nm
    （见 `physics/applicability.py::magnetic_thickness`）。
13. **适用域阈值写在代码里，不写在报告里**：`physics/applicability.py` 的
    `CLEM_WEAK_SCREENING_MIN=10`、`CLEM_MARGINAL_MIN=3`、
    `SELF_FIELD_MAX_W_OVER_LAMBDA_J=0.5`、`ORDER_PARAMETER_MAX_W_OVER_ELL=0.3`；
    改阈值要连带改 `reports/M8_reality_audit.md` §4.1。实测 Al 器件 `Λ/min(L_s,W)≈0.03`，
    与任何合理阈值差 2 个数量级，**结论对阈值不敏感**。
14. **`meta/shape_id` 与 `meta/geom_id` 不是一个东西**（M8 起）：`shape_id` 是模型输入用的
    版图类别（`rounded_rect → 0`，因为版图上它就是矩形）；`geom_id` 是几何真值（4=圆角矩形）。
    评估必须用 `geom_id`，否则"圆角矩形"会被算成一次成功。
15. **真实器件注册表是唯一材料参数来源**：`configs/devices.yaml`（每个数带 grade/source）。
    新器件先登记再引用；grade C/D 的参数不得用于 headline 结论。
16. **v3 的磁通坐标只有一种（M9 起）**：`u ≡ Δγ(W/2)/π`（结边缘的相位差除以 π）。
    `screening="none"` 时 `u = B_eff·W·d_eff/Φ0`（逐字等于 v1 的 u）；`screening="clem"` 时
    等于 v2 的 `u₂`。**一切 B 轴换算只走** `forward_v3.flux_per_u / u_from_B / B_from_u`，
    不要在别处手写 `B = u·Φ0/(W·d_eff)`（M6 里两套 u 混用就是这么出的错）。
    `u∈[-8,8]` 对 v1/v2/v3 都是"8 个瓣"，旧网格约定继续可用。
17. **`η·d_eff` 简并是硬约束（M9）**：图案只依赖乘积，单条曲线**无法**分开 `η` 与 `d_eff`
    （残差 0.0，测试 `test_eta_deff_degeneracy_is_exact`）。任何"拟合出 η"的说法都必须同时
    说明 `d_eff` 用了什么先验；`σ_η/η` 的下限由 `d_eff` 先验决定（1.9–10.6 %）。
    v3 里 `d_eff` **禁止**独立采样（由 `L_j + λ1(T) + λ2(T)` 派生）。
18. **测量误差模型（M9 起，M11 必须照此建模）**：
    - 判据偏差 `I_meas = sqrt(I_c²+I_n²)`，`I_n = V_c/(R_n·I_c0)` 是**系统性正值**，
      近节点相对偏差发散（Ghatak 参数给 2.76 %·I_c0）；
    - `I_c` 观测被 **clip 到 ≥0**（真实读不到负电流）⇒ 近节点噪声分布是**单边截断**正态；
    - B 标定 `α、β` 按 **cooldown 块共享**，不是逐样本随机；
    - 从 `V(I)` 读交点**用 RSJ 反解 `V²=I²−I_c²`**，不要用"首个超阈点线性插值"
      （后者有 O(ΔI) 负偏差：200 点扫描 ~3e-3）。
19. **L4 自场只标记不求解（M9）**：`meta/self_field_flag=1` 的样本（`W/λ_J>0.5`，先验里 65 %）
    的图案会被自场扭曲，而 v3 仍按普通 Fraunhofer 处理。**headline 必须限定
    `self_field_flag==0` 或显式声明模型误差**。`forward_v3.solve_self_field()` 会抛
    `NotImplementedError`——不要以为它已经能用。
20. **残差是"器件级模型失配"，不是平稳噪声（M14，2026-12-02）**：同一 paper 的多条曲线在
    u 空间的残差两两相关 **0.34–0.80**、留一预测 R² **0.28–0.70**。因此
    **禁止**再用"每曲线独立的平稳 GP"（M13）当 inference 模型——`data/real/fit_results_corr/`
    里的 ℓ 与由它得到的误差棒**不得用于结论**。要建模就建分层失配
    `f(u) 共享 + g_c(u) 每曲线 + 白噪声`（M14 §6）。诊断入口 `scripts/audit_discrepancy.py`。

## 目录地图

| 路径 | 用途 | 状态 |
|---|---|---|
| `src/jjml/physics/` | constants / profiles / forward / **forward_v2（Clem）** / **applicability（Λ,ℓ,λ_J 判据）** / **forward_v3（η/d_eff(T)/CPR/非对称）** | 完成（M1/M6/M8/M9） |
| `src/jjml/data/` | sampling / generate / noise / fixed_b / generate_v2 / **devices** / **realistic_prior** / **generate_reality** / **measure（完整 V(I)）** / **generate_v3** | 完成（M2/M5/M6/M8/M9） |
| `src/jjml/baselines/` | param_fit / phase_retrieval / size_fft | 完成（M3） |
| `src/jjml/models/` | cnn1d + torch_forward（可微正演）；`npe.py` 未实现（M11） | M4 完成 |
| `tests/` | 解析极限 / 噪声 / schema / 基线 / 模型 / v2 正演 / **适用域 / 现实先验 / v3 正演 / 测量 / 数据集 v3 / 真实数据拟合（M10，含似然与相关噪声回归）/ 分层失配（M14b/M14c）** | **165 passed, 1 skipped** |
| `configs/` | 所有可调参数（M8：`devices.yaml`、`parameter_provenance.yaml`、`reality_prior.yaml`；M9：`dataset_v3.yaml`） | — |

## 测试规范

- 每个物理模块必须有解析极限单测（见 PLAN_v2.md §6），容差写死在断言里；
- 新功能先写测试再实现；占位测试用 `@pytest.mark.skip(reason="Mx: ...")`；
- 合并前必须 `pytest -q` 全绿。

## 数据规范

- `data/` 生成数据与 `runs/` 不入库（`data/real/` 小数据例外入库）；HDF5 必带 attrs：version / seed / git_hash / u_grid_spec（历史遗留：`data/v1_1_tc/dataset.h5` 与 `data/reality/deff_*.h5` 缺其中部分字段，新文件不得沿用）；
- 生成后必须在 `reports/` 留一页 QC 摘要（分布图 + 随机样本曲线 + 零点间距检查）。

## Definition of Done（每个里程碑）

代码 + 测试 + `reports/Mx_*.md` 一页中文小结（做了什么、验收数字、遗留问题）。

## 关键文献（已核实）

1. Clem, PRB **81**, 144515 (2010)
2. Suominen et al., PRB **95**, 035307 (2017)
3. Ghatak et al., Nano Lett. (2018), DOI 10.1021/acs.nanolett.8b02029
4. Kim et al., arXiv:2510.03736 (2025)
