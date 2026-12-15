# M4 小结 — 1D-CNN 三任务训练与评估

日期：2026-10-09 ｜ 状态：✅ 完成（`pytest`：41 passed）

> **M5 修正注记（T-C）**：M5 审计发现原 T-C 输入使用固定 u 网格，B 轴范围 ∝ 1/W，
> 模型可从 B 轴幅度直接读出 W（打乱曲线通道后预测不变）——原 0.68% 的成绩是数据
> 表示泄漏。已改为**固定 B 轴**表示（v1.2-tc，`data/v1_1_tc/dataset.h5`）并重训；
> 修正后 T-C 中位误差 3.63%（3-seed 集成），仍满足 ≤5% 验收。详见
> `reports/M5_robustness_ood_audit.md` §4。本表中 T-C 行已更新为修正结果，
> T-A/T-B 不受影响。

## 实现内容

- `data/torch_data.py`：三任务输入管道（v1.1）
  - T-A：`Ic + log10(Ic) + 形状 one-hot(4) + W/10μm` → 7 通道；
  - T-B：`Ic + log10(Ic)` → 2 通道；
  - T-C：`B/100mT + Ic + log10(Ic)` → 3 通道（物理 B 轴，d_eff 固定）；
  - 由标签 ρ 向量化重建"干净曲线"（用于一致性损失与干净输入评估）；
  - **训练时动态噪声增强**：每次取样本都从干净曲线重新注入乘性噪声/基线偏移/B 轴标定误差。
- `models/torch_forward.py`：可微正演 `|FT[ρ]|/∫ρ`，与 numpy 实现最大偏差 4.8×10⁻⁷。
- `models/cnn1d.py`：共享 1D CNN 编码器（stride=2 × 3–4 层 + BN + 全局池化）：
  - T-A 输出 softplus + 梯形归一化（保证 ρ ≥ 0、∫ρ = 1）；
  - T-B softmax 四分类；T-C softplus 回归 W/10μm。
- `train.py` + `scripts/train_task{A,B,C}.py`：AdamW + cosine 调度 + 早停，单种子约 1–3 分钟（CPU）；
- `scripts/evaluate_ensemble.py`：多随机种子集成（平均 ρ / softmax / W）；
- 训练配置：`configs/taskA.yaml`（80 epochs, lr 1e-3, MSE + 0.1×正演一致性）、
  `taskB.yaml`（140 epochs，更宽编码器 + 首层 kernel 15 + 动态增强）、`taskC.yaml`（80 epochs）。

## 结果（test split，1500 样本；输入为含噪曲线）

| 任务 | 指标 | 单种子（3 seeds） | 3-seed 集成 | 验收 | 基线（M3, v1.1） |
|---|---|---|---|---|---|
| **T-A** 剖面反演 | 相对 L2（clean，中位） | 4.46 / 4.39 / 4.43 % | **4.25 %** | ≤ 5 % ✅ | HIO 15.2–26.2 %；参数拟合 ~10⁻⁵（oracle） |
| | 相对 L2（clean，均值） | 6.32 % | 6.05 % | — | — |
| **T-B** 形状分类 | 准确率（含噪） | 91.0 / 91.3 / 91.0 % | **91.1 %** | ≥ 90 % ✅ | — |
| | macro-F1（含噪） | 91.1 / 91.4 / 91.1 % | 91.2 % | — | — |
| | 准确率（干净输入） | — | 92.7 % | — | — |
| **T-C** 尺寸回归（固定 B 轴，M5 修正） | 相对误差（中位） | 3.54 / 3.71 / 4.20 % | **3.63 %** | ≤ 5 % ✅ | 零点间距：rect ~0 %、椭圆 11 %、菱形 49 %、梯形 38 % |
| | 5% 内样本比例 | — | 61.0 % | — | — |

- **T-A**：含噪与干净输入几乎一致（集成 4.31% vs 4.25%），说明模型对测量噪声不敏感；
  曲线自洽误差中位 4.1%。误差主要来自陡峭的调制峰（见 `runs/taskA/example_profiles.png`，
  样例 4.6% / 5.8% / 12.8%）；与 HIO 相比误差降低约 4 倍，但距 oracle 参数拟合仍有差距。
- **T-B**：消融链：基线结构 84.9% → 加宽网络 + kernel 15 **89.5%** → 动态噪声增强 **91.0%**；
  混淆矩阵：rect 99.7%、ellipse 97.4%、diamond 85.4%、trapezoid 81.9%。
  剩余错误集中在 **diamond ↔ trapezoid**——梯形 slope 上限 0.4 已接近三角形（0.5），
  叠加噪声后属于物理近简并对（见 `runs/taskB/confusion.png`）。
- **T-C**（固定 B 轴，M5 修正）：分形状中位误差 rect 2.32%、ellipse 3.55%、
  diamond 4.25%、trapezoid 5.20%（3-seed 集成），仍显著优于零点间距基线
  （对非矩形有整倍系统偏差）；模型隐式学到了"形状相关的零点结构 + B 轴标定误差"
  （见 `runs/taskC/size_scatter.png`）。

## 关键结论

1. 在镜像对称数据集 v1.1 上，三个任务全部达到 PLAN 验收线；
2. T-A 的误差尺度说明：**无参数先验的 CNN 能恢复剖面主体（~4%），但锐利特征仍可提升**——
   这与 HIO（15–26%）对比明确了"学习式反演"的价值；
3. T-B 的关键是**训练时噪声增强**（+1.5 个百分点）与足够大的感受野；
4. T-C（固定 B 轴）表明尺寸信息编码在图案的零点结构里，CNN 能自动完成
   "形状条件化的零点间距估计"；其精度对 B 轴标定与 d_eff 误差近似 1:1 敏感（M5 审计）。

## 交付物

- 代码：`src/jjml/{data/torch_data.py, models/*, train.py}`、`scripts/train_task*.py`、`scripts/evaluate_ensemble.py`
- 训练产物（`runs/`，不入库）：`task{A,B,C}/best.pt`、`metrics.json`、`history.png`、
  `example_profiles.png` / `confusion.png` / `size_scatter.png`；三个种子的 `taskX_s{1,2}/`；
  集成结果 `task{A,B,C}_ensemble/metrics.json`
- 复现命令：

```powershell
& .\.venv\Scripts\python scripts/train_taskA.py --config configs/taskA.yaml
& .\.venv\Scripts\python scripts/train_taskB.py --config configs/taskB.yaml
& .\.venv\Scripts\python scripts/train_taskC.py --config configs/taskC.yaml
& .\.venv\Scripts\python scripts/evaluate_ensemble.py --task B --config configs/taskB.yaml `
    --runs runs/taskB runs/taskB_s1 runs/taskB_s2
```

## 下一步（M5）

1. 鲁棒性阶梯：噪声幅度/标定误差分层评估（0.5%→5%→10%），验证退化曲线；
2. 外推集：未见 W 区间（W>8 μm）、未见形状组合；T-A/T-C 分别报告；
3. 歧义审计：在对称先验之外，量化残余模糊（如近简并形状对）；
4. 文献真实曲线数字化对照（Ghatak 2018 / Suominen 2017）；
5. 可选：把动态噪声增强扩展到 T-A/T-C，或提升剖面分辨率 J=64→129。
