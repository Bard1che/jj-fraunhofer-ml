"""M3 基线评估：在 test 集分层抽样上运行三个经典基线。

用法：
    python scripts/evaluate_baselines.py --config configs/baselines.yaml

输出：
- 终端打印 JSON 摘要（按形状 / 家族分组）
- reports/figs/M3_baselines.png（四联图：示例、误差箱线图、尺寸偏差）

指标说明：
- T-A：相对 L2 误差；同时报告"直至镜像"（mirror）指标——|FT| 对 rho(v) 与
  rho(-v) 完全相同，这是 1D 相位恢复的基本简并；
- T-C：相对误差 |W_est/W_true - 1|，零点间距基线对非矩形形状有已知整倍偏差。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from jjml.baselines import param_fit, phase_retrieval, size_fft
from jjml.physics import forward
from jjml.physics.constants import N_RHO, PHI0

SHAPES = {0: "rect", 1: "ellipse", 2: "diamond", 3: "trapezoid"}
FAMILIES = {0: "fourier", 1: "gmm"}


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def mirror_rel(a: np.ndarray, b: np.ndarray) -> float:
    return min(rel(a, b), rel(a[::-1], b))


def select_test_samples(path: str, n_per_shape: int, seed: int) -> list[int]:
    with h5py.File(path, "r") as f:
        split = f["meta/split"][:]
        shape_id = f["meta/shape_id"][:]
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for sid in SHAPES:
        pool = np.where((split == 2) & (shape_id == sid))[0]
        if pool.size == 0:
            continue
        k = min(n_per_shape, pool.size)
        picked.extend(rng.choice(pool, size=k, replace=False).tolist())
    return sorted(picked)


def main() -> None:
    parser = argparse.ArgumentParser(description="M3 经典基线评估")
    parser.add_argument("--config", default="configs/baselines.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    ds_path = cfg["dataset"]
    n_per_shape = int(cfg["n_per_shape"])
    seed = int(cfg["seed"])
    fit_cfg = cfg["param_fit"]
    hio_cfg = cfg["hio"]
    fig_path = Path(cfg["figure"])

    with h5py.File(ds_path, "r") as f:
        u = f["u"][0].astype(float)
        Ic = f["Ic"][:]
        rho_all = f["rho"][:]
        shape_all = f["meta/shape_id"][:]
        family_all = f["meta/j_family"][:]
        W_all = f["meta/W"][:].astype(float)
        slope_all = f["meta/slope"][:].astype(float)
        d_eff = float(f["meta/d_eff"][()])

    v64 = np.linspace(-0.5, 0.5, N_RHO)
    idx = select_test_samples(ds_path, n_per_shape, seed)
    print(f"evaluating {len(idx)} samples (test split)")

    records = []
    t_start = time.perf_counter()
    for count, i in enumerate(idx, 1):
        shape = SHAPES[int(shape_all[i])]
        family = FAMILIES[int(family_all[i])]
        rho = rho_all[i].astype(float)
        W = float(W_all[i])
        ic_clean = forward.ic_curve(u, rho, v64)
        ic_obs = Ic[i].astype(float)

        fit = param_fit.fit_profile(
            u, ic_clean, shape, family=family, slope=float(slope_all[i]),
            n_restarts=int(fit_cfg["n_restarts"]), seed=seed + i,
        )
        hio = phase_retrieval.gerchberg_saxton(
            u, ic_clean, n_iter=int(hio_cfg["n_iter"]), n_er=int(hio_cfg["n_er"]),
            n_restarts=int(hio_cfg["n_restarts"]), seed=seed + i,
        )

        B = u * PHI0 / (W * d_eff) * 1000.0
        size_clean = size_fft.estimate_width(B, ic_clean, d_eff)
        size_noisy = size_fft.estimate_width(B, ic_obs, d_eff)

        records.append({
            "shape": shape,
            "family": family,
            "param_rel": rel(fit["rho"], rho),
            "param_mirror": mirror_rel(fit["rho"], rho),
            "param_curve": fit["curve_rel_err"],
            "hio_rel": rel(hio["rho"], rho),
            "hio_mirror": mirror_rel(hio["rho"], rho),
            "hio_curve": hio["curve_rel_err"],
            "size_clean_err": abs(size_clean["W"] / W - 1.0),
            "size_noisy_err": abs(size_noisy["W"] / W - 1.0),
            "size_method": size_noisy["method"],
            "asymmetry": rel(rho, rho[::-1]),
            "ic_mirror_check": float(np.max(np.abs(ic_clean - forward.ic_curve(u, rho[::-1], v64)))),
        })
        if count % 15 == 0:
            print(f"  {count}/{len(idx)} done")
    total = time.perf_counter() - t_start

    def group_stats(key: str, group_by: str) -> dict:
        out = {}
        for g in sorted({r[group_by] for r in records}):
            vals = np.array([r[key] for r in records if r[group_by] == g])
            out[g] = {
                "n": int(vals.size),
                "median": float(np.median(vals)),
                "mean": float(np.mean(vals)),
            }
        return out

    summary = {
        "n_samples": len(records),
        "runtime_s": round(total, 1),
        "mirror_invariance_max_abs_diff": float(max(r["ic_mirror_check"] for r in records)),
        "asymmetric_fraction": float(np.mean([r["asymmetry"] > 1e-3 for r in records])),
        "param_rel": group_stats("param_rel", "shape"),
        "param_mirror": group_stats("param_mirror", "shape"),
        "hio_rel": group_stats("hio_rel", "shape"),
        "hio_mirror": group_stats("hio_mirror", "shape"),
        "size_clean_err": group_stats("size_clean_err", "shape"),
        "size_noisy_err": group_stats("size_noisy_err", "shape"),
        "param_rel_by_family": group_stats("param_rel", "family"),
        "param_mirror_by_family": group_stats("param_mirror", "family"),
        "hio_rel_by_family": group_stats("hio_rel", "family"),
        "hio_mirror_by_family": group_stats("hio_mirror", "family"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    summary_path = Path(cfg["figure"]).parent.parent / (
        Path(cfg["figure"]).stem + "_summary.json"
    )
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- 四联图 ----
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6))

    ax = axes[0, 0]
    pick = next(r for r in records if r["shape"] == "ellipse" and r["family"] == "fourier")
    i = next(k for k, r in zip(idx, records) if r is pick)
    rho = rho_all[i].astype(float)
    fit = param_fit.fit_profile(u, forward.ic_curve(u, rho, v64), "ellipse",
                                family="fourier", n_restarts=3, seed=seed)
    hio = phase_retrieval.gerchberg_saxton(u, forward.ic_curve(u, rho, v64),
                                           n_iter=2000, n_er=300, n_restarts=6, seed=seed)
    ax.plot(v64, rho, "k-", lw=2, label="true")
    ax.plot(v64, fit["rho"], "--", lw=1.4, label="parametric fit")
    ax.plot(v64, hio["rho"], ":", lw=1.6, label="HIO")
    ax.set_title("T-A example: ellipse + Fourier modulation")
    ax.set_xlabel("v = y/W")
    ax.set_ylabel("rho(v)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    has_asymmetric = any(r["family"] == "gmm" and r["asymmetry"] > 0.2 for r in records)
    if has_asymmetric:
        pick = next(r for r in records if r["family"] == "gmm" and r["asymmetry"] > 0.2)
        title = "T-A example: asymmetric GMM (mirror ambiguity)"
        fit_label = "fit (mirror solution)"
    else:
        pick = next(r for r in records if r["family"] == "gmm")
        title = "T-A example: symmetric GMM"
        fit_label = "parametric fit"
    i = next(k for k, r in zip(idx, records) if r is pick)
    rho = rho_all[i].astype(float)
    ic = forward.ic_curve(u, rho, v64)
    fit = param_fit.fit_profile(u, ic, pick["shape"], family="gmm", n_restarts=3, seed=seed)
    hio = phase_retrieval.gerchberg_saxton(u, ic, n_iter=2000, n_er=300,
                                           n_restarts=6, seed=seed)
    ax.plot(v64, rho, "k-", lw=2, label="true")
    ax.plot(v64, fit["rho"], "--", lw=1.4, label=fit_label)
    ax.plot(v64, hio["rho"], ":", lw=1.6, label="HIO")
    ax.set_title(title)
    ax.set_xlabel("v = y/W")
    ax.set_ylabel("rho(v)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    methods = ["param_rel", "param_mirror", "hio_rel", "hio_mirror"]
    labels = ["fit\n(plain)", "fit\n(up to mirror)", "HIO\n(plain)", "HIO\n(up to mirror)"]
    data = [np.array([r[m] for r in records]) for m in methods]
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_title("T-A relative L2 error (clean curves)")
    ax.set_ylabel("relative L2 error")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    shapes = list(SHAPES.values())
    ax.boxplot(
        [np.array([r["size_noisy_err"] for r in records if r["shape"] == s]) for s in shapes],
        tick_labels=shapes, showfliers=False,
    )
    ax.set_title("T-C size baseline: zero-spacing estimate (noisy)")
    ax.set_ylabel("relative error")
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    print(f"figure: {fig_path.resolve()}")


if __name__ == "__main__":
    main()
