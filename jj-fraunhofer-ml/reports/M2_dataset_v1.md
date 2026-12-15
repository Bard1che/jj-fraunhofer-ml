# M2 小结 — 数据集 v1（10k）

> **2026-10-09 更新（v1.1）**：M3 镜像审计发现 |I_c| 对 ρ(v) 与 ρ(−v) 完全相同，且 v1 中 60/60 测试样本为非对称 → T-A 目标非良定。按方案 A 重建镜像对称数据集 v1.1（`configs/dataset_v1_1.yaml`，`data/v1_1/dataset.h5`）：除 `symmetry: mirror` 外配置与 v1 完全相同；实测 `max_asymmetry = 0.0`，其余验收数字不变（10k、1.8–1.9 s、积分偏差 2×10⁻⁸）。QC 图：`reports/figs/v1_1_dataset_qc.png`（v1 为 `v1_dataset_qc.png`）。后续训练一律使用 v1.1。

日期：2026-10-09 ｜ 状态：✅ 完成（`pytest`：22 passed）

## 做了什么

- `data/sampling.py`：LHS 分层采样（4 类形状均衡；W 均匀覆盖；傅里叶/GMM 各半；梯形 slope 在 [0.2, 0.4]）。
- `data/noise.py`：逐样本随机畸变（乘性噪声 / 基线偏移 / B 轴标定误差 / 可选非对称项），并返回畸变参数。
- `data/generate.py`：生成流程 + HDF5 写入（gzip 压缩）+ 数值摘要 + git hash 记录。
- `viz.py`：`plot_ic` 与 QC 四联图；`scripts/make_dataset.py` 支持 `--n-samples` / `--output` CLI。
- 测试：`test_noise.py`（5 项）、`test_schema.py`（4 项）从占位改为启用。

## 验收数字（对齐 PLAN_v2.md §4 的 M2）

| 检查项 | 实测 | 验收 |
|---|---|---|
| 10k 生成耗时 | 1.8 s（脚本总 2.1 s） | < 30 min ✅ |
| 文件大小 | 11.7 MB（gzip-4） | — |
| split | train/val/test = 7000/1500/1500 | 70/15/15 ✅ |
| 形状均衡 | 2500 × 4 类 | ✅ |
| 调制族 | fourier 5001 / gmm 4999 | ≈50/50 ✅ |
| W 覆盖 | [0.501, 9.999] μm | LHS 均匀 ✅ |
| min(Ic) / min(rho) | 0.0 / 0.0（均非负） | ✅ |
| max \|∫ρ−1\| | 1.9e-8 | < 1e-5 ✅ |
| 曲线–标签自洽（噪声关闭时） | 用存储 ρ 重算 Ic，偏差 < 1e-5 | ✅ |
| QC 图 | `reports/figs/v1_dataset_qc.png`（W 分布、类别计数、随机曲线、剖面） | 全过 ✅ |

## 关键决策

1. **噪声参数逐样本抽取**（范围见 PLAN §3.2），并作为 `meta/noise_params (N,5)` 存盘，供 M5 鲁棒性分析按 σ/α 分层评估。
2. **B 轴标定误差的语义**：测量场 u_meas = α·u_true + β，存储曲线取 I_c((u−β)/α) 线性插值；超出域按端点截断（配置范围下影响可忽略）。这同时给 T-C 尺寸回归预埋了"标定误差 vs 真实 W"的混淆因素，M5 会专门量化。
3. **schema 两处增补**（`meta/slope`、`meta/noise_params`）已先同步到 PLAN_v2.md §3.3 再落代码。

## 遗留问题 / 下一步（M3）

- 经典基线：参数族 least_squares 拟合（T-A 上界）、Gerchberg–Saxton/HIO 相位恢复（下界）、T-C 的 FFT 零点间距基线。
- 数据集 J=64 的生产精度约 1.6e-3（M1 报告），M4 训练前若发现标签噪声影响收敛，可评估提升到 J=129。
- 可选：为 T-C 生成物理 B 轴视图（由 u、W、d_eff 换算，暂未存盘）。
