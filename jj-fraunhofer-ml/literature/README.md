# 文献数字化数据

## 来源

S. Ghatak et al., "Anomalous Fraunhofer patterns in gated Josephson junctions based on
the bulk-insulating topological insulator BiSbTeSe₂", Nano Lett. (2018),
DOI: 10.1021/acs.nanolett.8b02029；arXiv:1803.09976。

- 器件：Device 1，BiSbTeSe₂ 薄片，W = 2.9 μm，L = 70 nm；
- 图：Fig. 3(a)（Vg = 40 V，dV/dI 二维图上的红色 MaxEnt 拟合曲线）
  与 Fig. 3(f)（归一化电流密度 j(x)/j_avg，40 V 曲线）；
- 论文报告：反常夫琅禾费图案，平均周期 ΔB_avg ≈ 1.44 mT（比几何预期 5.29 mT 小，
  归因于磁通聚焦）；MaxEnt + 蒙特卡洛反演得到非均匀 j(x)。

## 数字化方法

1. arXiv PDF 以 300 dpi 渲染第 5 页；
2. 由黑色坐标框定位数据区域（panel a: x 0–16 mT, y 0–600 nA；
   panel f: x 0–3 μm, y 0–200 %）；
3. 颜色阈值提取曲线（panel a 红色虚线取每列最低红色像素以避开红色箭头；
   panel f 取暗红色 40 V 曲线）；
4. 线性映射到物理坐标，局部中值去除毛刺，保存 CSV。

- `ghatak2018_fig3a_ic.csv`：`B_mT, Ic_nA, Ic_norm`
- `ghatak2018_fig3f_jx.csv`：`x_um, j_over_javg_percent`

## 使用与局限

`scripts/literature_comparison.py` 读取这两个 CSV，用 ΔB_avg = 1.44 mT 把 B
映射到 u = B/ΔB_avg，送入 T-A 模型（形状 rect、W = 2.9 μm），并与论文 j(x) 对比。

这是**定性对照**：论文器件是 3D 拓扑绝缘体薄片，存在磁通聚焦与体态贡献，
而本项目假设理想平面结；论文的 j(x) 也非严格镜像对称，而模型采用对称先验。
数字化本身也有 ~1–2% 的像素级误差。结论只应解读为"特征层面的相似性"。
