# M3 小结 — 经典基线

日期：2026-10-09 ｜ 状态：✅ 完成（`pytest`：30 passed）

## 做了什么

- `baselines/param_fit.py`：参数族最小二乘（oracle 形状 + 调制族）。
  Fourier 族 K=8 多起点；GMM 族 M∈{2,3,4} 逐 M 多起点取最优。
- `baselines/phase_retrieval.py`：Gerchberg–Saxton / Fienup HIO。
  实空间窗口 L=16、512 点网格（与观测 u 间隔 1/16 精确对齐）；约束 = 实值 + 支撑集 [-0.5,0.5] + 非负；HIO 2500 次 + ER 300 次精修；6 个随机初值取曲线残差最小。
- `baselines/size_fft.py`：T-C 零点间距基线（对称平均降噪 → Savitzky–Golay 平滑 → 极小值间距中位数；失败时依次退回自相关 / FFT 周期）。
- `scripts/evaluate_baselines.py` + `configs/baselines.yaml`：test 集分层抽样 60 个样本（每形状 15 个）统一评估。
- `tests/test_baselines.py`：8 项测试（含镜像不变性验证）。

## 验收数字（test 集，60 样本，clean 曲线）

### T-A 反演（相对 L2 误差，中位数）

| 方法 | Fourier 族（36） | GMM 族（24） | 验收线 |
|---|---|---|---|
| 参数拟合（plain） | 5.4% | 22.5% | < 2% |
| **参数拟合（up to mirror）** | **1.5%** | **0.45%** | **< 2% ✅** |
| HIO（plain） | 16.6% | 29.8% | < 15% |
| HIO（up to mirror） | 15.2% | 17.0% | ≈ 边界 |

- 参数拟合在"直至镜像"意义下达到验收线，且接近完美——**上界基线成立**；
  plain 误差主要来自镜像解（见下）。
- HIO 在 15–17% 附近平台化，略高于验收线：这是经典相位恢复在带限观测 + 锐利特征下的能力边界，正是学习式先验的价值所在。示例见 `reports/figs/M3_baselines.png` 左上（HIO 对边缘有平滑）。

### T-C 尺寸回归（|W_est/W_true − 1|，含噪 test 集，中位数）

| 形状 | clean | noisy |
|---|---|---|
| rect | ~0% | ~0% |
| ellipse | 3.2% | 6.7% |
| diamond | 50.8% | 52.9% |
| trapezoid | 33.3% | 30.4% |

- 零点间距（假设"每 Φ₀ 一个零点"）对矩形完美、椭圆尚可；菱形零点间隔为 2Φ₀，基线系统性低估约 1/2；梯形介于两者之间。→ **形状无关的经典基线无法满足 5% 目标，T-C 学习模型有明确提升空间**。

## 关键发现：镜像简并是真实的、且是当前任务的主要误差来源

- **数值验证**：对随机剖面，`max|I_c(ρ) − I_c(ρ_mirror)| = 8.9×10⁻¹⁶`（机器精度）。
  这是 1D 相位恢复的基本简并：|FT[ρ]| 是偶函数，ρ(v) 与 ρ(−v) 不可区分。
- **数据现状**：60/60 个测试样本均为非对称剖面（Fourier 含正弦项、GMM 凸起偏心），
  因此 plain 指标中"镜像翻转"贡献了主要误差（参数拟合 GMM：plain 22.5% → mirror 0.45%）。
- 示范：`M3_baselines.png` 右上，参数拟合恰好收敛到镜像解，曲线残差 ~1e-10。

**结论**：在进入 M4 训练之前，必须把镜像自由度显式处理掉，否则"曲线→剖面"不是函数，
任何模型都无法同时拟合一对镜像样本。两个候选方案（待决策）：

- **方案 A（推荐）**：采用"电流分布镜像对称"先验重建数据集 v1.1
  （Fourier 仅余弦项、GMM 凸起成对/居中）。任务良定、与文献常用假设一致；
  需重新生成数据、更新 fig04 示例与 M2 小结（数据规模/划分不变）。
- **方案 B**：保留非对称数据，对标签做"取向规范"（如质心符号 ≤ 0），
  训练目标变为"canonical 剖面"，评估继续报告 up-to-mirror。
  保留更多真实情形，但模型需要额外学习一个任意取向约定。

## 方案 A 落地：数据集 v1.1 与基线复评

按方案 A 重建镜像对称数据集（`configs/dataset_v1_1.yaml` → `data/v1_1/dataset.h5`）：
除 `symmetry: mirror` 外与 v1 配置完全相同；实测 `max_asymmetry = 0.0`，10,000 样本，生成 1.9 s。
基线在 v1.1 test 集（60 样本）上复评（`configs/baselines_v1_1.yaml`，
结果 `reports/figs/M3_baselines_v1_1.png`、`reports/M3_baselines_v1_1_summary.json`）：

| 方法 | Fourier 族（32） | GMM 族（28） |
|---|---|---|
| 参数拟合（中位相对 L2） | 1.3×10⁻⁵ | 1.6×10⁻⁴ |
| HIO（中位相对 L2） | 15.4% | 19.6% |

- 参数拟合同形状中位误差 2×10⁻⁵ ~ 9×10⁻⁵（个别 GMM 多起点落入局部极小，均值 1–3%）——上界基线在对称数据上接近完美；
- HIO 按形状中位：rect 14.3%、ellipse 19.4%、diamond 26.2%、trapezoid 15.2%——**经典相位恢复的能力边界清晰，学习式模型有明确改进空间**；
- T-C 零点间距基线（含噪中位）：rect ~0%、ellipse 11.1%、diamond 49.2%、trapezoid 38.5%。

## 交付物

- 代码：`src/jjml/baselines/{param_fit,phase_retrieval,size_fft}.py`
- 评估：`scripts/evaluate_baselines.py`、`configs/baselines.yaml`
- 结果：`reports/M3_baselines_summary.json`、`reports/figs/M3_baselines.png`
- 测试：30 项全绿

## 下一步（M4）

1. ~~确定镜像自由度处理方案~~ → 已采纳方案 A，数据集 v1.1 已生成；
2. 搭 1D CNN 三任务训练与评估（T-A 主任务，T-B/T-C 独立头）；
3. 目标：T-A 相对误差 ≤ 5%（clean）、T-B acc ≥ 90%、T-C 中位误差 ≤ 5%；
4. 与 M3 基线对比（参数拟合为上界、HIO 为下界，基于 v1.1 的复评数字）。
