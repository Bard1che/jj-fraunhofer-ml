"""M6 报告用图：Clem 相位剖面 / 干涉图案 / 磁通标度 / 实例曲线。

生成（reports/figs/）：
    M6_phase_profiles.png  g(v;λ) vs 线性 2v（Clem Fig.4 的对照）
    M6_ic_curves.png       I_c(B·W²/Φ0)（复现 Clem Fig.5）+ 同 u₂ 表示
    M6_flux_scale.png      B₁(λ, W) 与文献实测点（Ghatak 2018）
    M6_example_curves.png  v2 曲线 vs v1 曲线 + v1 模型的剖面预测

用法：python scripts/make_figs_m6.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from jjml.physics.constants import N_RHO, PHI0, U_MAX, U_MIN
from jjml.physics.forward_v2 import (
    clem_edge_sum,
    clem_flux_per_u2,
    clem_profile,
    ic_curve_v2,
)
from jjml.physics.profiles import ellipse_profile, rect_profile, trapezoid_profile

FIG_DIR = Path("reports") / "figs"
SHAPE_NAMES = ["rect", "ellipse", "diamond", "trapezoid"]


def fig_phase_profiles() -> str:
    v = np.linspace(-0.5, 0.5, 401)
    lambdas = [0.1, 0.3, 1.0, 4.0]
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ax.plot(v, 2.0 * v, "k--", lw=1.0, label="v1 ideal (2v)")
    cmap = plt.get_cmap("viridis")
    for k, lam in enumerate(lambdas):
        ax.plot(v, clem_profile(v, lam), color=cmap(0.15 + 0.7 * k / (len(lambdas) - 1)),
                lw=1.8, label=f"λ = L/W = {lam:g}")
    ax.plot(v, clem_profile(v, 1e6), color="C3", lw=1.4, ls=":",
            label="λ → ∞ (Clem)")
    ax.set_xlabel("v = y/W")
    ax.set_ylabel(r"$g(v;\lambda) = \Delta\gamma(v)/(\pi u_2)$")
    ax.set_title("Clem screening phase profile (v2)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out = FIG_DIR / "M6_phase_profiles.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def fig_ic_curves() -> str:
    v = np.linspace(-0.5, 0.5, 64)
    rho = rect_profile(v)
    lambdas = [0.1, 0.5, 1.0, 2.0, 1e6]
    u2 = np.linspace(0.0, 8.0, 1601)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    ax = axes[0]
    for lam in lambdas:
        ic = ic_curve_v2(u2, rho, v, lam)
        phi2 = u2 * np.pi**3 / (16.0 * clem_edge_sum(lam))  # B·W²/Φ0
        label = "λ → ∞" if lam > 1e5 else f"λ = {lam:g}"
        ax.plot(phi2, ic, lw=1.4, label=label)
    ax.set_xlim(0, 4.0)
    ax.set_xlabel(r"$B W^2/\Phi_0$")
    ax.set_ylabel(r"$I_c(B)/I_c(0)$")
    ax.set_title("rect junction vs B·W²/Φ₀ (Clem Fig.5 reproduction)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    for lam in lambdas:
        ic = ic_curve_v2(u2, rho, v, lam)
        label = "λ → ∞" if lam > 1e5 else f"λ = {lam:g}"
        ax.plot(u2, ic, lw=1.4, label=label)
    ax.set_xlim(0, 8.0)
    ax.set_xlabel(r"$u_2 = \Delta\gamma(W/2)/\pi$")
    ax.set_ylabel(r"$I_c/I_c(0)$")
    ax.set_title("same curves in the v2 dataset coordinate u₂")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "M6_ic_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def fig_flux_scale() -> str:
    lams = np.exp(np.linspace(np.log(0.05), np.log(5.0), 200))
    widths_um = [0.5, 1.0, 2.9, 5.0, 10.0]
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    for w_um in widths_um:
        b1 = np.array([clem_flux_per_u2(w_um * 1e-6, float(s)) for s in lams]) * 1e3
        ax.plot(lams, b1, lw=1.5, label=f"W = {w_um:g} μm")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\lambda = L/W$")
    ax.set_ylabel(r"$B_1 = \pi^3\Phi_0/(16 S(\lambda) W^2)$  [mT]")
    ax.set_title("v2 flux scale: 1 unit of $u_2$ vs $L/W$ and $W$")

    # 文献点：Ghatak 2018 器件 W=2.9 μm，实测周期 1.44 mT；v1 几何预期 5.28 mT
    w_ref, b_meas, d_eff_geom = 2.9e-6, 1.44, 135e-9
    lam_fit = float(lams[np.argmin(np.abs(
        np.array([clem_flux_per_u2(w_ref, float(s)) for s in lams]) * 1e3 - b_meas))])
    ax.scatter([lam_fit], [b_meas], s=60, marker="*", color="C3", zorder=5,
               label=f"Ghatak 2018 (W=2.9 μm): 1.44 mT → λ≈{lam_fit:.2f}")
    ax.axhline(b_meas, color="C3", lw=0.8, ls=":")
    ax.axhline(PHI0 / (w_ref * d_eff_geom) * 1e3, color="k", lw=0.8, ls="--",
               label="v1 geometric expectation: 5.28 mT")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0), framealpha=1.0)
    fig.tight_layout()
    out = FIG_DIR / "M6_flux_scale.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def fig_example_curves() -> str:
    """取 v2 test 集三个不同 λ 的样本：v2 曲线、λ→0（=v1）曲线、v1 模型的剖面预测。"""
    import h5py

    from jjml.data.torch_data import build_input
    from jjml.models.cnn1d import build_ic_inverter
    from jjml.train import _predict

    with h5py.File("data/v2/dataset.h5", "r") as f:
        split = f["meta/split"][:]
        idx_all = np.where(split == 2)[0]
        lam_all = f["meta/L_over_W"][:]
        shape_all = f["meta/shape_id"][:]
        rho_all = f["rho"][:]
        W_all = f["meta/W"][:]
        ic_all = f["Ic"][:]
        clean_all = f["Ic_clean"][:]
        u = f["u"][0].astype(np.float32)

    order = idx_all[np.argsort(lam_all[idx_all])]
    picks = [order[len(order) // 10], order[len(order) // 2], order[int(0.9 * len(order))]]

    models = []
    for run in ("runs/taskA", "runs/taskA_s1", "runs/taskA_s2"):
        with open(Path(run) / "config.yaml", encoding="utf-8") as fh:
            run_cfg = yaml.safe_load(fh)
        m = build_ic_inverter(run_cfg.get("model", {}))
        m.load_state_dict(torch.load(Path(run) / "best.pt", map_location="cpu"))
        m.eval()
        models.append(m)
    x = build_input("A", u, ic_all[picks], shape_all[picks], W_all[picks], 1e-7)
    preds = np.mean([_predict(m, x) for m in models], axis=0)
    rel = np.linalg.norm(preds - rho_all[picks], axis=1) / np.linalg.norm(rho_all[picks], axis=1)

    v = np.linspace(-0.5, 0.5, rho_all.shape[1])
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.2))
    for k, i in enumerate(picks):
        ax = axes[0, k]
        ax.plot(u, clean_all[i], "k-", lw=1.2, label=f"v2 (λ={lam_all[i]:.2f})")
        ax.plot(u, ic_curve_v2(u, rho_all[i].astype(float), v, 1e-6), "C3--", lw=1.0,
                label="v1 (λ→0)")
        ax.plot(u, ic_all[i], color="0.45", lw=0.8, alpha=0.8, label="measured (noisy)")
        ax.set_title(f"{SHAPE_NAMES[int(shape_all[i])]}, λ={lam_all[i]:.2f}, "
                     f"W={W_all[i] * 1e6:.1f} μm")
        ax.set_xlabel("u₂")
        ax.set_ylabel("I_c/I_c0")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

        ax = axes[1, k]
        ax.plot(v, rho_all[i], "k-", lw=2, label="true ρ")
        ax.plot(v, preds[k], "C0--", lw=1.5, label="v1 model pred.")
        ax.set_title(f"profile: rel-L2 = {rel[k]:.1%}")
        ax.set_xlabel("v = y/W")
        ax.set_ylabel("ρ(v)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out = FIG_DIR / "M6_example_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (fig_phase_profiles, fig_ic_curves, fig_flux_scale, fig_example_curves):
        print(fn())


if __name__ == "__main__":
    main()
