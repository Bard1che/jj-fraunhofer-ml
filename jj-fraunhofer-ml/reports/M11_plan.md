# M11 计划：NPE / SBC（似然接口与实施步骤）

> **2026-12-15 暂缓**：[M15](M15_ghatak.md) 发现 Ghatak 场轴与补值问题。下文为原设计，旧四曲线结果不再满足推断前置条件。

> 状态：**计划（2026-12-02，M14c 完成后整理）**。本文不是实现，是 M11 的设计与验收契约；
> 实现前应先让 M14b/M14c 的结论冻结。入口相关代码：
> `scripts/fit_hierarchical.py`（正演 + 分层失配 + 边际似然）、`src/jjml/models/npe.py`（空）、
> `data/v3/`、`reports/M10_real_data.md` §8、`reports/M12_parameter_channels.md` §6。

## 0. 为什么要 NPE，以及它卡在哪

M10/M12 的结论是"13 个旋钮只张成 4 条通道"；M14 又说"残差是器件级模型失配"。于是 M11 的
NPE 不是要做"CNN 反演"的替代，而是**在物理参数只有 1+2n 个（Ghatak 4 条：θ 共享 + 每曲线
a2、b1）且似然已知（M14b）的前提下，给出后验与可辨识性**。SBC 是验收工具，不是装饰。

**前置条件（已完成）**：
* M14b：分层失配模型（共享 f + 每曲线 g + 白噪声）在 Ghatak 4 条上 χ²_Q/dof=1.00、
  θ=532.3±4.4 nm、T1→T2 1.0σ（`M14b_hierarchical_discrepancy.md`）。
* M14c：真实残差结构 coverage：T2 的 1σ 覆盖 67 %（名义 68 %）但 2σ 只有 75 %；
  T0（iid）rms z=5.17 ⇒ **任何 NPE 都必须带失配模型/膨胀后的似然**，否则 SBC 必失败
  （`M14c_single_curve_and_coverage.md`）。
* M12：不要把 η、L_j、λ_L1、λ_L2、T 当独立目标（严格共线，σ_lnθ/θ 下有 1.9–10.6 % 的
  d_eff 先验下限）；b1 符号不可辨识（M10 测试 `test_b1_sign_is_not_identifiable`）。

## 1. 目标向量与先验（建议）

| 量 | 维度 | 先验 | 备注 |
|---|---|---|---|
| `ln θ`（共享，θ=η·d_eff） | 1 | η∈[0.5,10] log-uniform ⇒ ln θ ∈ ln(0.5 d_eff)…ln(10 d_eff) | d_eff 由器件参数算出，不独立采样（AGENTS 约定 12/17） |
| `a2_c`（每曲线边缘增强） | n | U(−0.45, 0.45) | M10/M14b 同先验 |
| `|b1_c|`（非对称幅度） | n | U(0, 0.45) | **符号不可辨识**，只学绝对值 |
| `jitter_c`（白噪声） | n（可选） | log-U(1e-4, 2e-2) | 若固定为 dd+iid 噪声估计则不用学 |

多曲线 Ghatak block n=4 ⇒ 9 维（含 jitter 则 13 维）。**不要**用 M9 §10.2 的 4 维
`(η,d_eff,c2,非对称)`——那是单曲线 + 物理先验的旧表述。

## 2. 生成器（simulator）规格

```text
θ ~ prior;  shapes ~ prior;  jitter ~ prior
f(u)  ~ GP(0, α_f² exp(−|Δu|/λ_f))       // 器件级共享失配
g_c(u)~ GP(0, α_g² exp(−|Δu|/λ_g))       // 每曲线残余
y_c   = a_c·m_c(B; θ, a2_c, b1_c) + f + g_c + ε_c,   ε_c~N(0, σ_dd,c² + jitter_c²)
```
实现上直接复用 `fit_hierarchical`：
* `BlockData(curves, n_grid=160, noise="dd")` 提供 B 网格 / W 插值 / 白噪声估计；
* `exp_kernel` + `interp_matrix` 采 GP 实现（M14c 的 `_build_sim_block` 已验证）；
* 正演用 `fit_real_data.model_ic`（内部走 `forward_v3`，u 的唯一换算入口）。

**超参不要固定在 EB 点值**：M14c 的 coverage 已经显示固定超参会低估 2σ 误差。SBC 时从
`(α_f,λ_f,α_g,λ_g)` 的 EB 估计 ± 50 % 的 log-normal 扰动里抽（或等价地给层级先验），
把"失配模型不确定性"传播进去。这是 M11 与"M14b+Laplace"的关键区别。

## 3. 观测与压缩

* 观测：Ghatak 4 条曲线（`data/real/ghatak2018/*.csv`，绝对 B 轴，按峰值归一化）。
* 直接输入 4 条曲线约 1.5k 维（清洗后实际 1546 点；早期按 4×389 估算为 1556 维）对 NPE 不友好。建议压缩到 **16–32 维**：
  * 物理统计量：每曲线前 3–4 个零点位置（∝1/θ）、瓣高比、峰位偏移、节点抬升量；
  * 或 PCA（在生成器训练集上拟合，白化），保留 16–24 个主成分；
  * **压缩必须与似然对拍**：同一压缩下，用 `BlockData.nll` 的 Laplace 后验 vs NPE 后验应
    在合成数据上一致（§5 的 M11a）。
* 观测噪声：没有直接似然计算时（NPE 只吃 x），压缩器要能吃"观测 = 真实曲线 + 我们的
  失配模型先验"；失配结构已经体现在训练分布里，不要在压缩器里再扣残差。

## 4. NPE 架构与训练

* `src/jjml/models/npe.py`（现有空文件）：条件归一化流（spline NSF / MAF）。
  参数 9–13 维、输入 16–32 维、训练集 10⁴–10⁵ 量级（CPU 可行，模型很小）。
* 训练：`(x, θ) ~ generator`，NLL 最小化；早停用验证集；每 epoch 记录 SBC 用的 rank 校准
  （用小验证集跑一遍，避免只看 train loss）。
* 推理：`sample_posterior(x_obs, n=1000)` 返回后验样本；`log_prob` 用于与 Laplace 对拍。
* 可复现：所有随机性显式 seed（AGENTS 约定 6）；训练产物写 `runs/npe_*/`（不入库）。

## 5. 验收（M11 分四步，逐段交付）

| 步 | 交付 | 验收判据 |
|---|---|---|
| **M11a** 接口与对拍 | `npe.py` 的 simulator/compress/posterior 接口；小规模合成 | 与 `BlockData.nll` 的 Laplace 后验在 1–2 维玩具问题上一致（均值差 <0.2σ，σ 比 0.8–1.25） |
| **M11b** SBC（Ghatak 4 条，先固定真值数据） | rank 直方图、coverage 表 | rank 近似均匀（KS p>0.05 或 coverage 68 %±10 %）；|z|>2 的比例 ≤10 % |
| **M11c** 真数据后验 | 真实 Ghatak 数据的后验 | θ 中位数与 M14b 的 532.3±4.4 nm 相容（差 <2σ）；a2_c 与 M14b 点估计同量级 |
| **M11d** 与 M14b 的似然对拍 + 误差棒修正 | 报告 | NPE 的 θ 区间与 M14c 覆盖结果换算的区间一致（1σ 膨胀 1.5–1.6 后） |

**SBC 的通过标准要按 M14c 的教训写**：如果用固定超参的生成器，SBC 会在 2σ 处失败；
M11b 必须用 §2 的层级先验。若仍 2σ 不足，就把失配模型不确定性显式加进 μ/σ（NPE 输出
9 维 + 一个 `ln σ_extra` 或直接做"稳健化"训练）。

## 6. 建议的接口签名（占位，实现时再定）

```python
# src/jjml/models/npe.py
def build_simulator(paper="ghatak2018", n_grid=160, seed=0) -> Simulator: ...
class Simulator:
    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:  # (theta, x_obs)
    def block_from_theta(self, theta: dict) -> BlockData: ...  # 调试/对拍用

def fit_npe(simulator, n_train=50000, seed=0) -> NPE: ...
class NPE:
    def sample_posterior(self, x_obs, n=1000) -> np.ndarray
    def log_prob(self, theta, x_obs) -> np.ndarray

def compress(curves, compressor="pca", n_components=24) -> np.ndarray: ...
def sbc(npe, simulator, n_sim=500) -> dict: ...   # rank stats / coverage
```

与 M14b 的衔接最小化：**不要改 `fit_hierarchical.py` 的似然代码**，只在需要时 import
`BlockData` / `exp_kernel` / `interp_matrix` 做生成器；对拍时用 `BlockData.nll`。

## 7. 风险与已知坑

1. **θ–失配简并（M14b §9 / M14c coverage）**：NPE 若直接用 EB 超参点值，会重复"2σ 偏窄"；
   必须让生成器覆盖超参不确定性。
2. **b1 符号不可辨识**：目标里只用 |b1|；否则 SBC 的 rank 会被人为的镜像简并破坏。
3. **L4 自场未实现（M9）**：Ghatak 器件 `W/λ_J ≫ 0.5`，所有结论都要带"自场作为模型误差"
   的声明；NPE 的合成数据也没有自场 ⇒ sim-to-real gap 的一部分来自这里。
4. **Kim/Suominen 单曲线不可辨识（M14c）**：M11 只在 Ghatak 4 条上做；Suominen/Kim 只做
   外部一致性检查（用 M14b 单曲线 T1 的点估计）。
5. **网格 M 敏感性（M14c）**：NPE 的生成器与对拍用同一个 M，不要把 M 当超参交给 NPE。
6. **测量模型**：真实数据是数字化曲线（不是 V(I)），所以生成器里**不要**套 M9 的
   `measure.py` 完整测量链；只用 dd 白噪声 + 失配 GP。（如果要模拟合成测量，另开一档。）

## 8. 文件与文档约定

| 内容 | 路径 |
|---|---|
| NPE 实现 | `src/jjml/models/npe.py`（填实现，保持文件） |
| 训练/评估脚本 | `scripts/train_npe.py`、`scripts/audit_sbc.py` |
| 配置 | `configs/npe.yaml`（n_train、网络宽度、先验、超参扰动幅度、seed） |
| 测试 | `tests/test_npe.py`（接口/simulator 一致性/小规模对拍） |
| 报告 | `reports/M11_npe_sbc.md` |
| 文档同步 | `START_HERE.md` §2 行、`AGENTS.md` 状态段、`HANDOVER.md` §2、`reports/INDEX.md` |

## 9. 与 M14 计划的关系

M14 §6 的第 3–4 步已由 M14c 完成（单曲线扩展 + coverage），本文件是 **M14 之后的 M11**。
M14b/M14c 的结论不变：**失配必须建模、且只有多曲线共享时才有可辨识性**。M11 若在 Ghatak
4 条上做出后验，应同时报告"若换回 iid 似然"的对照（M14c 的 T0 coverage 0 % 就是对照结果）。
