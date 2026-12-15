"""文献真实曲线对照：Ghatak et al. 2018, Fig.3(a)/(f)，Vg = 40 V。

流程：
1. 读取数字化后的 Ic(B)（red dashed MaxEnt fit）与 j(x)/j_avg（40V 曲线）；
2. 用论文报告的等效周期 ΔB_avg ≈ 1.44 mT 把 B 映射为 u = B/ΔB_avg；
3. 输入 3-seed T-A 模型（形状=rect，W=2.9 μm），得到 ρ(y)；
4. 与论文 MaxEnt 反演的 j(x) 对比（定性——论文器件为 3D TI 薄片，存在
   磁通聚焦；我们的模型为理想平面结 + 镜像对称先验）。

数据：literature/ghatak2018_fig3{a_ic,f_jx}.csv（数字化方法见 literature/README.md）
输出：reports/figs/M5_literature_comparison.png、reports/M5_literature.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from jjml.data.torch_data import build_input
from jjml.models.cnn1d import build_ic_inverter
from jjml.physics.forward import ic_curve
from jjml.train import _predict

LIT = Path("literature")
B0_MT = 1.44          # 论文报告的平均周期（flux-focusing 后的等效值）
W_UM = 2.9            # 论文器件的结宽
U_MODEL = np.linspace(-8.0, 8.0, 257)
V_MODEL = np.linspace(-0.5, 0.5, 64)
RUNS = ["runs/taskA", "runs/taskA_s1", "runs/taskA_s2"]


def _load_ic() -> tuple[np.ndarray, np.ndarray]:
    B, ic = [], []
    with open(LIT / "ghatak2018_fig3a_ic.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            B.append(float(row["B_mT"]))
            ic.append(float(row["Ic_norm"]))
    B = np.asarray(B)
    ic = np.asarray(ic)
    order = np.argsort(B)
    return B[order], ic[order]


def _load_jx() -> tuple[np.ndarray, np.ndarray]:
    x, j = [], []
    with open(LIT / "ghatak2018_fig3f_jx.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            x.append(float(row["x_um"]))
            j.append(float(row["j_over_javg_percent"]))
    x = np.asarray(x)
    j = np.asarray(j) / 100.0
    order = np.argsort(x)
    return x[order], j[order]


def main() -> None:
    B_dig, ic_dig = _load_ic()
    x_dig, j_dig = _load_jx()

    u_dig = B_dig / B0_MT
    ic_model = np.interp(np.abs(U_MODEL), u_dig, ic_dig, left=1.0)
    ic_model = np.clip(ic_model, 0.0, None)

    x_input = build_input(
        "A", U_MODEL, ic_model[None, :], np.array([0]), np.array([W_UM * 1e-6]), 1e-7
    )
    preds = []
    for run in RUNS:
        with open(Path(run) / "config.yaml", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        model = build_ic_inverter(cfg.get("model", {}))
        model.load_state_dict(torch.load(Path(run) / "best.pt", map_location="cpu"))
        model.eval()
        preds.append(_predict(model, x_input))
    rho_pred = np.mean(preds, axis=0)[0]

    v_paper = (x_dig - W_UM / 2.0) / W_UM
    keep = (v_paper >= -0.5) & (v_paper <= 0.5)
    v_paper, j_paper = v_paper[keep], j_dig[keep]
    j_on_model = np.interp(V_MODEL, v_paper, j_paper)
    j_on_model = j_on_model / np.mean(j_on_model)

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a, b)[0, 1])

    corr_direct = corr(rho_pred, j_on_model)
    corr_mirror = corr(rho_pred[::-1], j_on_model)
    rmse_direct = float(np.sqrt(np.mean((rho_pred - j_on_model) ** 2)))
    rmse_mirror = float(np.sqrt(np.mean((rho_pred[::-1] - j_on_model) ** 2)))

    ic_pred = ic_curve(U_MODEL, rho_pred, V_MODEL)
    abs_u = np.abs(U_MODEL)
    order_u = np.argsort(abs_u)
    within = u_dig <= 8.0
    ic_pred_pos = np.interp(u_dig[within], abs_u[order_u], ic_pred[order_u], left=1.0)
    curve_rmse = float(np.sqrt(np.mean((ic_pred_pos - ic_dig[within]) ** 2)))

    result = {
        "source": "Ghatak et al., Nano Lett. 2018, Fig.3(a,f) (arXiv:1803.09976)",
        "device": "BiSbTeSe2 JJ, Vg=40V, W=2.9 um",
        "B0_mT": B0_MT,
        "n_digitized_points_ic": int(B_dig.size),
        "n_digitized_points_j": int(x_dig.size),
        "corr_direct": corr_direct,
        "corr_mirror": corr_mirror,
        "rmse_direct": rmse_direct,
        "rmse_mirror": rmse_mirror,
        "forward_curve_rmse_first8_periods": curve_rmse,
        "caveats": "3D TI flake, flux focusing; ideal planar model with mirror-symmetric prior",
    }
    Path("reports/M5_literature.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plt.rcParams.update({"font.size": 14, "axes.titlesize": 14, "axes.labelsize": 13})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    ax.plot(B_dig, ic_dig, "o", ms=2.5, color="C3", label="digitized (MaxEnt fit)")
    ax.plot(u_dig[within] * B0_MT, ic_pred_pos, "-", lw=1.5, color="C0",
            label="forward of predicted rho (u<=8)")
    ax.axvline(8 * B0_MT, color="gray", ls=":", lw=1, label="model input limit (8 Phi0)")
    ax.set_xlabel("B (mT)")
    ax.set_ylabel("Ic / Ic0")
    ax.set_title("Ghatak 2018 Fig.3(a): real anomalous pattern")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(V_MODEL, rho_pred, "-", lw=2, label="model rho(v)")
    ax.plot(v_paper, j_paper / np.mean(j_paper), "--", lw=1.6,
            label="digitized j(x)/javg (40V)")
    ax.set_xlabel("v = y/W  (paper: x/W - 0.5)")
    ax.set_ylabel("normalized current density")
    ax.set_title("Inverse result vs paper MaxEnt reconstruction")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    fig.tight_layout()
    out = Path("reports/figs/M5_literature_comparison.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("figure:", out.resolve())


if __name__ == "__main__":
    main()
