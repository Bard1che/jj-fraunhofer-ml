"""M6：λ = L/W 的可辨识性审计（oracle 最小二乘 + 曲线距离）。

两个问题：
1. 如果剖面 ρ(v) 已知（oracle），能否从 v2 曲线反推出 λ？→ 网格搜索 λ̂，报相对误差。
   这是"理论上界"：误差只来自噪声/网格，不含 ρ 反演误差。
2. L/W 的影响有多大？→ 同一 (形状, ρ) 下不同 λ 的曲线距离，与不同形状之间的距离对比。

用法：
    python scripts/audit_lambda_identifiability.py --dataset data/v2/dataset.h5 --n 150
输出：
    reports/M6_lambda_identifiability.json + reports/figs/M6_lambda_fit.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jjml.data.torch_data import load_task_dataset
from jjml.physics.forward_v2 import clem_profile, ic_curve_v2
from jjml.train import SHAPE_NAMES

LAM_GRID = np.exp(np.linspace(np.log(0.02), np.log(4.0), 241))


def _curves_for_lambdas(u: np.ndarray, rho: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(n_lam, n_u) 的候选曲线库。"""
    return np.array([ic_curve_v2(u, rho, v, float(lam)) for lam in LAM_GRID])


def _fit_lambda(ic_meas: np.ndarray, lib: np.ndarray) -> float:
    err = np.linalg.norm(lib - ic_meas[None, :], axis=1)
    return float(LAM_GRID[int(np.argmin(err))])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/v2/dataset.h5")
    parser.add_argument("--n", type=int, default=150)
    args = parser.parse_args()

    ds = load_task_dataset("A", args.dataset, 2)
    n = min(int(args.n), len(ds))
    idx = np.arange(n)

    lam_true = ds.l_over_w[idx].astype(float)
    lam_fit = np.empty(n)
    lam_fit_clean = np.empty(n)
    for k, i in enumerate(idx):
        lib = _curves_for_lambdas(ds.u, ds.rho[i], ds.v)
        lam_fit[k] = _fit_lambda(ds.ic[i].astype(float), lib)
        lam_fit_clean[k] = _fit_lambda(ds.clean[i].astype(float), lib)
    rel = np.abs(lam_fit - lam_true) / lam_true
    rel_clean = np.abs(lam_fit_clean - lam_true) / lam_true

    # 对照：完全忽略 L 的 v1 模型（等价于固定的线性相位 g=2v）在同一批数据上的曲线残差
    v1_res, v2_res = np.empty(n), np.empty(n)
    for k, i in enumerate(idx):
        u = ds.u.astype(float)
        rho = ds.rho[i].astype(float)
        v = ds.v
        pred_v2 = ic_curve_v2(u, rho, v, float(lam_fit[k]))
        pred_v1 = ic_curve_v2(u, rho, v, 1e-6)  # λ→0 = v1 理想模型
        meas = ds.ic[i].astype(float)
        v1_res[k] = np.linalg.norm(pred_v1 - meas) / np.linalg.norm(meas)
        v2_res[k] = np.linalg.norm(pred_v2 - meas) / np.linalg.norm(meas)

    # 曲线距离：同一 (形状, ρ) 下不同 λ vs 不同形状
    rng = np.random.default_rng(0)
    pick = rng.choice(n, size=min(20, n), replace=False)
    d_lam, d_shape = [], []
    for i in pick:
        u = ds.u.astype(float)
        rho = ds.rho[i].astype(float)
        c_small = ic_curve_v2(u, rho, ds.v, 0.15)
        c_large = ic_curve_v2(u, rho, ds.v, 1.5)
        d_lam.append(np.linalg.norm(c_small - c_large) / np.linalg.norm(c_small))
        c_ref = ic_curve_v2(u, rho, ds.v, 1.0)
        for sid in range(4):
            if sid == int(ds.shape[i]):
                continue
            other = ds.rho[ds.shape == sid][0].astype(float)
            c_other = ic_curve_v2(u, other, ds.v, 1.0)
            d_shape.append(np.linalg.norm(c_ref - c_other) / np.linalg.norm(c_ref))

    by_shape = {}
    for sid, name in enumerate(SHAPE_NAMES):
        mask = ds.shape[idx] == sid
        if mask.any():
            by_shape[name] = {
                "n": int(mask.sum()),
                "median_rel_err": float(np.median(rel[mask])),
                "median_lambda": float(np.median(lam_true[mask])),
            }

    # 误差随 λ 的依赖（小 λ 时 g≈2v，λ 难分辨）
    lam_bins = [0.1, 0.2, 0.35, 0.6, 1.0, 2.01]
    by_lambda = []
    for lo, hi in zip(lam_bins[:-1], lam_bins[1:]):
        mask = (lam_true >= lo) & (lam_true < hi)
        if mask.any():
            by_lambda.append({
                "lambda": [lo, hi],
                "n": int(mask.sum()),
                "median_rel_err_noisy": float(np.median(rel[mask])),
                "median_rel_err_clean": float(np.median(rel_clean[mask])),
            })

    result = {
        "n": int(n),
        "lambda_range": [float(lam_true.min()), float(lam_true.max())],
        "fit_rel_err_median": float(np.median(rel)),
        "fit_rel_err_mean": float(np.mean(rel)),
        "fit_rel_err_p90": float(np.percentile(rel, 90)),
        "frac_within_10pct": float(np.mean(rel <= 0.10)),
        "frac_within_20pct": float(np.mean(rel <= 0.20)),
        "fit_rel_err_clean_median": float(np.median(rel_clean)),
        "fit_rel_err_clean_mean": float(np.mean(rel_clean)),
        "fit_rel_err_clean_p90": float(np.percentile(rel_clean, 90)),
        "frac_within_10pct_clean": float(np.mean(rel_clean <= 0.10)),
        "frac_within_20pct_clean": float(np.mean(rel_clean <= 0.20)),
        "fit_rel_err_by_shape": by_shape,
        "fit_rel_err_by_lambda": by_lambda,
        "curve_residual_v1_median": float(np.median(v1_res)),
        "curve_residual_v2_median": float(np.median(v2_res)),
        "curve_distance_lambda_0.15_vs_1.5_median": float(np.median(d_lam)),
        "curve_distance_across_shapes_median": float(np.median(d_shape)),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    ax = axes[0]
    ax.scatter(lam_true, lam_fit_clean, s=11, alpha=0.55, label="clean input")
    ax.scatter(lam_true, lam_fit, s=11, alpha=0.55, marker="x", label="noisy input")
    lims = [0.02, 4.0]
    ax.plot(lims, lims, "k--", lw=1, label="identity")
    ax.plot(lims, [x * 1.2 for x in lims], "k:", lw=0.8)
    ax.plot(lims, [x * 0.8 for x in lims], "k:", lw=0.8, label="±20%")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"true $\lambda = L/W$")
    ax.set_ylabel(r"fitted $\hat\lambda$ (oracle $\rho$)")
    ax.set_title(
        f"λ recovery: median err {np.median(rel_clean):.1%} (clean) / {np.median(rel):.1%} (noisy)"
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = axes[1]
    hi = min(1.0, float(np.percentile(np.concatenate([rel, rel_clean]), 99)))
    bins = np.linspace(0, hi, 30)
    ax.hist(rel_clean, bins=bins, color="C0", alpha=0.7, label="clean")
    ax.hist(rel, bins=bins, color="C1", alpha=0.55, label="noisy")
    ax.axvline(float(np.median(rel_clean)), color="C0", ls="--", lw=1)
    ax.axvline(float(np.median(rel)), color="C3", ls="--", lw=1)
    ax.set_xlabel(r"$|\hat\lambda-\lambda|/\lambda$")
    ax.set_ylabel("count")
    ax.set_title("oracle λ fit error")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_fig = Path("reports") / "figs" / "M6_lambda_fit.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    result["figure"] = str(out_fig)

    out = Path("reports") / "M6_lambda_identifiability.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
