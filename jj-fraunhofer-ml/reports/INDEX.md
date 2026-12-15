# 报告索引（自动生成）

> 由 `python scripts/project_status.py --write-index` 生成，**不要手改**。
> 挑报告时看「用途」一列；`*.json` 是对应报告的数字底稿，一般不用读。

| 报告 | 大小 | 用途 |
|---|---|---|
| `M10_real_data.md` | 18 KB | M10 真实数据：数字化、绝对 B 轴拟合、模型比较（2026-11-25 按 M12 修正似然后重算） |
| `M11_plan.md` | 9 KB | M11 计划：NPE / SBC（似然接口与实施步骤） |
| `M12_parameter_channels.md` | 10 KB | **M12 参数通道**：参数→通道→秩贡献→可辨识性判据（回应「参数再多点」） |
| `M12_prep_parameter_channels.md` | 12 KB | M12 前置探针（历史）：秩表 + 残差结构与似然 bug 的发现过程 |
| `M13_correlated_noise.md` | 9 KB | **M13 相关噪声**：AR(1)/GP 相关似然的实现、合成 coverage 42%→83%，以及真实残差非平稳的负结果 |
| `M14_discrepancy_diagnosis.md` | 9 KB | **M14 失配诊断**：残差是器件级模型失配（跨栅压相关 0.34–0.80、留一 R² 0.28–0.70）；给出分层失配模型与实施计划 |
| `M14b_hierarchical_discrepancy.md` | 16 KB | M14b 分层失配模型：共享 f(u) + 每曲线 g_c(u) + 白噪声 |
| `M14c_single_curve_and_coverage.md` | 13 KB | M14c 单曲线扩展（Suominen/Kim）与真实残差结构 coverage |
| `M14d_ghatak_lobes.md` | 6 KB | M14d Ghatak：−60 V 时侧瓣的消失和恢复能否从热图确认？ |
| `M15_ghatak.md` | 10 KB | M15 栅压为何会改变侧瓣的相对强弱？两器件热图与留出预测 |
| `M16_readout.md` | 8 KB | M16 栅压反转是开关判据造成的吗？从微分电阻到电压区间 |
| `M17_profiles.md` | 12 KB | M17 低偏压反转能证明超流重分配吗？展宽、耗散背景和峰位预测 |
| `M1_forward_v1.md` | 3 KB | M1 正演 v1 与解析极限 |
| `M2_dataset_v1.md` | 3 KB | M2 数据集 v1（10k 样本） |
| `M3_baselines.md` | 5 KB | M3 经典基线（参数拟合 / GS-HIO / 零点间距） |
| `M4_models.md` | 6 KB | M4 三任务 CNN 与 headline 指标 |
| `M5_robustness_ood_audit.md` | 7 KB | M5 鲁棒性 / OOD / 歧义 / 文献对照 |
| `M6_clem_screening.md` | 18 KB | M6 Clem 屏蔽修正（v2）与跨物理泛化 |
| `M7_final_report.md` | 20 KB | M7 结题报告（M0–M7 总结，引用旧指标看这里） |
| `M8_parameter_provenance.md` | 6 KB | M8 参数溯源表（16 项，带 grade/source） |
| `M8_reality_audit.md` | 32 KB | M8 参数溯源 + 适用域 + 现实性 holdout（适用域权威） |
| `M9_physics_v3.md` | 33 KB | **M9 物理 v3 权威结论**（η/d_eff/CPR/非对称/测量 + 可辨识性 + 给 M10 的输入） |

## 图（`reports/figs/`）

| 前缀 | 里程碑 | 说明 |
|---|---|---|
| `M3_*` / `M5_*` / `M6_*` | M3/M5/M6 | 基线与对照、鲁棒性/OOD、Clem 屏蔽 |
| `M8_*` | M8 | 适用域、现实性落差、`d_eff` 审计 |
| `M9_*` | M9 | v3 对比、节点抬升、先验适用域、测量误差、η·d_eff 简并 |
| `M14b_*` | M14b | T0→T2 残差、失配场后验均值、判据汇总、θ |
| `M14c_*` | M14c | Suominen/Kim 单曲线、Kim 点清理、coverage 的 z 分布 |
| `M15_ghatak.png` | M15 | 按刻度重标热图、通道干涉与分块留出预测 |
| `M16_readout.png` | M16 | 多电压判据、遮挡与固定偏压增量电压差 |
| `M17_profiles.png` | M17 | 展宽、背景电阻、跨栅压比例和隐藏峰外推 |
| `v1_*_qc.png` / `v2_dataset_qc.png` | M2/M6 | 数据集 QC |

> 看图用单张（低分辨率），**不要一次读整套**；读图很贵。
