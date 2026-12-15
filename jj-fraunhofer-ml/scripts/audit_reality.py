"""M8 现实性审计主驱动（PLAN_v3.md §7.1 / §8.1）。

四件事：
1. 参数溯源表：读 `configs/parameter_provenance.yaml`，打印/落盘 markdown 表；
2. 适用域：读 `configs/devices.yaml`，算 Λ/ℓ/λ_J，出适用域图；
3. 现实性 holdout：分层（T0 控制 → T1/T2/T3/T4 单因素 → T5/T6 叠加）重评
   v1（3-seed 集成）与 v2（700 样本重训）模型，报告"理想 → 现实"的落差；
4. d_eff 误设实验：固定 B 轴、把真 d_eff 从 50 nm 扫到 400 nm，量化 T-C 的
   3.63% 对 "d_eff = 100 nm 已知" 这一前提的依赖。

用法：
    python scripts/audit_reality.py                       # 全套
    python scripts/audit_reality.py --skip-holdout        # 只做表 + 适用域
    python scripts/audit_reality.py --tiers T0_ideal T5_real_mild
输出（reports/）：
    M8_reality_audit.json、M8_parameter_provenance.md、
    figs/M8_applicability.png、figs/M8_reality_drop.png、
    figs/M8_ta_shift.png、figs/M8_deff_audit.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from jjml.data.devices import device_domain_rows, load_registry, material_priors
from jjml.data.torch_data import load_task_dataset
from jjml.models.cnn1d import build_classifier, build_ic_inverter, build_regressor
from jjml.train import _macro_f1, _predict, _rel_l2

BUILDERS = {"A": build_ic_inverter, "B": build_classifier, "C": build_regressor}
V1_RUNS = {
    "A": ["runs/taskA", "runs/taskA_s1", "runs/taskA_s2"],
    "B": ["runs/taskB", "runs/taskB_s1", "runs/taskB_s2"],
    "C": ["runs/taskC", "runs/taskC_s1", "runs/taskC_s2"],
}
V2_RUNS = {"A": ["runs/taskA_v2"], "B": ["runs/taskB_v2"]}

# holdout tier → (模型集, 说明)。T7 用 v2 模型，其余用 v1 模型。
TIER_MODELS = {
    "T0_ideal": ("v1", "控制组：与 v1.1 训练分布一致"),
    "T1_geometry": ("v1", "现实几何（矩形/圆角矩形 + W log-U）"),
    "T2_mild": ("v1", "有限幅度非对称剖面（PLAN_v3 §3.2 族）"),
    "T3_strong": ("v1", "v1.0 数据集那一族非对称剖面（大幅）"),
    "T4_measure": ("v1", "测量代理噪声（电压判据 + 系统标定）"),
    "T5_real_mild": ("v1", "T1+T2+T4：温和的现实"),
    "T6_real_strong": ("v1", "T1+T3+T4：最坏的现实"),
    "T7_real_mild_v2": ("v2", "T5 的物理换成 v2（Clem），重评 v2 模型"),
}


# ---------------------------------------------------------------- 1. 参数溯源表
def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def provenance_table(cfg: dict) -> tuple[list[dict], str]:
    rows = cfg.get("rows", [])
    lines = [
        "| 参数 | 符号 | 本项目现值 | 真实范围 | 出处 | 采样方式(M9) | 等级 | 后果 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            "| {param} | `{symbol}` | {current} | {realistic} | {source} | {sampling} | {grade} | {consequence} |".format(
                **{k: str(r.get(k, "")).replace("|", "\\|") for k in (
                    "param", "symbol", "current", "realistic", "source", "sampling", "grade", "consequence"
                )}
            )
        )
    return rows, "\n".join(lines)


# ---------------------------------------------------------------- 2. 适用域
def applicability_figure(rows: list[dict], path: Path) -> str:
    """适用域三联图（图内文字用英文，遵循 viz.py 的约定）。"""
    ok = [r for r in rows if r["status"] == "ok"]
    _seen: set[str] = set()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))

    # (a) 屏蔽：W vs Λ
    ax = axes[0]
    w_grid = np.logspace(-1, 1.6, 200) * 1e-6
    ax.plot(w_grid * 1e6, 10.0 * w_grid * 1e9, "k--", lw=1.1, label=r"$\Lambda = 10\,W$ (weak-screening bound)")
    ax.plot(w_grid * 1e6, 3.0 * w_grid * 1e9, "k:", lw=1.0, label=r"$\Lambda = 3\,W$ (marginal)")
    ax.fill_between(w_grid * 1e6, 1e-2, 10.0 * w_grid * 1e9, color="C3", alpha=0.07)
    ax.text(0.6, 1.2e-2, "strong screening: v1/v2 both invalid", color="C3", fontsize=8)
    for r in ok:
        ax.scatter(
            r["W_um"], r["pearl_nm"], s=46, zorder=5,
            marker="o" if r["kind"] == "device" else "s",
            label="measured device" if r["kind"] == "device" and "device" not in _seen else (
                "archetype/placeholder" if r["kind"] != "device" and "arch" not in _seen else None
            ),
        )
        _seen.add("device" if r["kind"] == "device" else "arch")
        ax.annotate(r["id"].split("_")[0], (r["W_um"], r["pearl_nm"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$W$ [um]")
    ax.set_ylabel(r"$\Lambda = 2\lambda_L^2/d$ [nm]")
    ax.set_title(r"(a) Screening: Clem requires $\Lambda \gg W$")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6.5, loc="upper left")

    # (b) 自场：W vs λ_J
    ax = axes[1]
    j_grid = np.logspace(2, 6.6, 200)  # A/cm²
    d_ref = 1e-7
    lam_j = np.sqrt(2.067833848e-15 / (2 * np.pi * 1.25663706212e-6 * j_grid * 1e4 * d_ref))
    ax.plot(2.0 * lam_j * 1e6, lam_j * 1e6, "k--", lw=1.1,
            label=r"$W = 0.5\,\lambda_J$ (reference at $d_{eff}$=100 nm)")
    ax.fill_between(2.0 * lam_j * 1e6, 1e-2, lam_j * 1e6, color="C3", alpha=0.07)
    ax.text(0.55, 1.2e-2, "self-field significant (needs L4)", color="C3", fontsize=8)
    for r in ok:
        hi = r["ratio_self_field_span"][1]
        ax.scatter(r["W_um"], r["W_um"] / max(hi, 1e-12), s=46, zorder=5,
                   marker="o" if r["kind"] == "device" else "s")
        ax.annotate(r["id"].split("_")[0], (r["W_um"], r["W_um"] / max(hi, 1e-12)),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$W$ [um]")
    ax.set_ylabel(r"$\lambda_J$ [um]  (per-device $d_{eff}$)")
    ax.set_title(r"(b) Self-field: $W/\lambda_J$")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6.5, loc="upper left")

    # (c) 三个判据的比值
    ax = axes[2]
    labels = [r["id"].replace("_archetype", "").replace("_dev1", "").replace("_dev", "")
              .replace("_", "\n") for r in ok]
    x = np.arange(len(ok))
    width = 0.26
    vals = [
        [max(r["ratio_pearl"], 1e-6) for r in ok],
        [max(r["ratio_self_field_span"][1], 1e-6) for r in ok],
        [max(r["ratio_order_parameter_span"][1], 1e-6) for r in ok],
    ]
    colours = ["C0", "C1", "C2"]
    names = [r"$\Lambda/\min(L_s,W)$", r"$W/\lambda_J$", r"$W/l_{\rm Clem}$"]
    for k in range(3):
        ax.bar(x + (k - 1) * width, vals[k], width, color=colours[k], label=names[k])
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    for y in (10.0, 0.5, 0.3):
        ax.axhline(y, color="grey", lw=0.6, ls="-", alpha=0.5)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("ratio (weak-assumption needs >1)")
    ax.set_title("(c) Three domain criteria (worst end)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


# ---------------------------------------------------------------- 3. holdout 评估
def _load_models(task: str, runs: list[str]) -> list[torch.nn.Module]:
    models = []
    for run in runs:
        run_dir = Path(run)
        if not (run_dir / "best.pt").exists():
            raise FileNotFoundError(f"缺少检查点: {run_dir / 'best.pt'}")
        with open(run_dir / "config.yaml", encoding="utf-8") as fh:
            run_cfg = yaml.safe_load(fh)
        model = BUILDERS[task](run_cfg.get("model", {}))
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
        model.eval()
        models.append(model)
    return models


def _predict_ensemble(task: str, models, x: np.ndarray) -> np.ndarray:
    preds = [_predict(m, x) for m in models]
    if task in ("A", "C"):  # 回归任务（T-A 剖面 / T-C 尺寸）直接取均值
        return np.mean(preds, axis=0)
    probs = [torch.softmax(torch.from_numpy(p), dim=1).numpy() for p in preds]
    return np.mean(probs, axis=0)


def _asym_index(rho: np.ndarray) -> np.ndarray:
    return np.linalg.norm(rho - rho[:, ::-1], axis=1) / np.maximum(
        np.linalg.norm(rho, axis=1), 1e-12
    )


def eval_task_a(ds, models) -> dict[str, Any]:
    """T-A：plain / 镜像取优 / 对"对称化真值"的误差 + 对称输出模型的理论下界。"""
    pred = _predict_ensemble("A", models, ds.x)
    pred_clean = _predict_ensemble("A", models, ds.x_clean)
    rho = ds.rho.astype(np.float64)
    rho_sym = 0.5 * (rho + rho[:, ::-1])

    def stats(p: np.ndarray) -> dict[str, float]:
        return {
            "median": float(np.median(p)),
            "mean": float(np.mean(p)),
            "p90": float(np.percentile(p, 90)),
            "frac_within_5pct": float(np.mean(p <= 0.05)),
        }

    plain = _rel_l2(pred, rho)
    plain_clean = _rel_l2(pred_clean, rho)
    mirror = _rel_l2(pred, rho[:, ::-1])
    mirror_best = np.minimum(plain, mirror)
    mirror_best_clean = np.minimum(plain_clean, _rel_l2(pred_clean, rho[:, ::-1]))
    err_sym = _rel_l2(pred, rho_sym)
    lower_bound = _rel_l2(rho_sym, rho)  # 任何"对称输出"模型的最好成绩
    return {
        "n": int(rho.shape[0]),
        "rel_l2_noisy_plain": stats(plain),
        "rel_l2_clean_plain": stats(plain_clean),
        "rel_l2_clean_mirror_best": stats(mirror_best_clean),
        "rel_l2_noisy_mirror_best": stats(mirror_best),
        "rel_l2_clean_vs_symtruth": stats(err_sym),
        "asym_index_median": float(np.median(_asym_index(rho))),
        "sym_output_lower_bound_median": float(np.median(lower_bound)),
        "per_sample": {
            "asym_index": _asym_index(rho).tolist(),
            "rel_l2_clean_mirror_best": mirror_best_clean.tolist(),
        },
    }


def eval_task_b(ds, models) -> dict[str, Any]:
    pred = _predict_ensemble("B", models, ds.x)
    pred_clean = _predict_ensemble("B", models, ds.x_clean)
    y = pred.argmax(axis=1)
    y_clean = pred_clean.argmax(axis=1)
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(ds.shape, y):
        cm[int(t), int(p)] += 1
    return {
        "n": int(len(y)),
        "accuracy": float(np.mean(y == ds.shape)),
        "accuracy_clean": float(np.mean(y_clean == ds.shape)),
        "macro_f1": _macro_f1(ds.shape, y, 4),
        "rect_rate": float(np.mean(y == 0)),
        "confusion": cm.tolist(),
        "per_sample": {"pred": y.tolist(), "true": ds.shape.tolist()},
    }


def run_holdout(
    tiers: list[str], holdout_dir: Path, do_plot: bool = True
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    results: dict[str, Any] = {}
    curves: dict[str, dict[str, np.ndarray]] = {}
    models_a_v1 = _load_models("A", V1_RUNS["A"])
    models_b_v1 = _load_models("B", V1_RUNS["B"])
    models_a_v2 = _load_models("A", V2_RUNS["A"])
    models_b_v2 = _load_models("B", V2_RUNS["B"])

    for tier in tiers:
        path = holdout_dir / f"{tier}.h5"
        if not path.exists():
            raise FileNotFoundError(f"缺少 holdout: {path}（先跑 scripts/make_reality_holdout.py）")
        family, note = TIER_MODELS.get(tier, ("v1", ""))
        models_a = models_a_v2 if family == "v2" else models_a_v1
        models_b = models_b_v2 if family == "v2" else models_b_v1

        ds_a = load_task_dataset("A", str(path), 2)
        res_a = eval_task_a(ds_a, models_a)
        ds_b = load_task_dataset("B", str(path), 2)
        res_b = eval_task_b(ds_b, models_b)

        entry = {
            "models": family,
            "note": note,
            "taskA": res_a,
            "taskB": res_b,
        }
        # 按几何真值分箱（rounded_rect 的软边对 T-A 的影响要与 4 类形状区分开）
        import h5py

        with h5py.File(path, "r") as f:
            geom = f["meta/geom_id"][:]
        err_clean = np.asarray(res_a["per_sample"]["rel_l2_clean_mirror_best"])
        entry["taskA_by_geom"] = {}
        for gid, gname in enumerate(("rect", "ellipse", "diamond", "trapezoid", "rounded_rect")):
            mask = geom == gid
            if mask.any():
                entry["taskA_by_geom"][gname] = {
                    "n": int(mask.sum()),
                    "median_rel_l2_clean": float(np.median(err_clean[mask])),
                }
        if getattr(ds_a, "l_over_w", None) is not None:
            entry["taskA_by_lambda"] = []
            lam = np.asarray(ds_a.l_over_w, dtype=float)
            err = np.asarray(res_a["per_sample"]["rel_l2_clean_mirror_best"])
            for lo, hi in ((0.1, 0.3), (0.3, 1.0), (1.0, 2.0), (2.0, 10.1)):
                mask = (lam >= lo) & (lam < hi)
                if mask.any():
                    entry["taskA_by_lambda"].append(
                        {"lambda": [lo, hi], "n": int(mask.sum()), "median_err": float(np.median(err[mask]))}
                    )
        results[tier] = entry
        curves[tier] = {
            "asym_index": np.asarray(res_a["per_sample"]["asym_index"]),
            "rel_l2_clean_mirror_best": np.asarray(res_a["per_sample"]["rel_l2_clean_mirror_best"]),
        }
        print(
            f"[{tier}] A(clean, mirror-best) = {res_a['rel_l2_clean_mirror_best']['median']:.2%}  "
            f"A(plain) = {res_a['rel_l2_clean_plain']['median']:.2%}  "
            f"B acc = {res_b['accuracy']:.1%}  rect-rate = {res_b['rect_rate']:.1%}",
            flush=True,
        )
        for gname, gval in entry["taskA_by_geom"].items():
            print(
                f"    geometry={gname:<12s} n={gval['n']:4d}  A median = {gval['median_rel_l2_clean']:.2%}",
                flush=True,
            )

    if do_plot:
        _plot_drop(results)
        _plot_ta_shift(curves)
    return results, curves


def _plot_drop(results: dict[str, Any]) -> str:
    tiers = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    x = np.arange(len(tiers))
    ax = axes[0]
    med = [results[t]["taskA"]["rel_l2_clean_mirror_best"]["median"] for t in tiers]
    p90 = [results[t]["taskA"]["rel_l2_clean_mirror_best"]["p90"] for t in tiers]
    bound = np.array([results[t]["taskA"]["sym_output_lower_bound_median"] for t in tiers])
    bound_plot = np.where(bound > 0, bound, np.nan)
    ax.bar(x, med, 0.5, color="C0", label="median (mirror-best)")
    ax.plot(x, p90, "k^", ms=6, label="p90 (mirror-best)")
    ax.plot(x, bound_plot, "D--", color="C4", ms=5, lw=1.0,
            label="floor: any symmetric output")
    ax.axhline(0.0425, color="C3", ls=":", lw=1.2, label="M4 headline 4.25%")
    ax.set_yscale("log")
    ax.set_ylim(0.035, 0.75)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", "\n") for t in tiers], fontsize=7)
    ax.set_ylabel("relative L2 error (clean)")
    ax.set_title("(a) Task A: error vs the symmetric-output floor")
    ax.grid(alpha=0.3, axis="y", which="both")
    ax.legend(fontsize=6.0, loc="upper center", ncol=2, framealpha=0.95)

    ax = axes[1]
    acc = [results[t]["taskB"]["accuracy"] for t in tiers]
    acc_clean = [results[t]["taskB"]["accuracy_clean"] for t in tiers]
    rect = [results[t]["taskB"]["rect_rate"] for t in tiers]
    ax.bar(x - 0.2, acc, 0.38, color="C0", label="accuracy (noisy)")
    ax.bar(x + 0.18, acc_clean, 0.38, color="C2", alpha=0.8, label="accuracy (clean)")
    ax.plot(x, rect, "ko", ms=5, label="rect-rate")
    ax.axhline(0.911, color="C3", ls=":", lw=1.2, label="M4 headline 91.1%")
    ax.set_ylim(0, 1.30)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", "\n") for t in tiers], fontsize=7)
    ax.set_ylabel("accuracy")
    ax.set_title("(b) Task B: 4-class label accuracy / rect-rate")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=6.5, loc="upper center", ncol=2, framealpha=0.95)

    out = Path("reports") / "figs" / "M8_reality_drop.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def _plot_ta_shift(curves: dict[str, dict[str, np.ndarray]]) -> str:
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for k, (tier, c) in enumerate(curves.items()):
        ax.scatter(c["asym_index"], c["rel_l2_clean_mirror_best"], s=7, alpha=0.35,
                   color=colours[k % len(colours)], label=tier)
    lim = [1e-3, 3.0]
    ax.plot(lim, lim, "k--", lw=1.0, label="symmetric-output floor (asym index)")
    ax.axhline(0.047, color="C3", ls=":", lw=1.1, label="model resolution (T0 = 4.7%)")
    ax.text(0.0045, 0.052, "prior-limited", fontsize=8, color="C3")
    ax.text(0.0045, 0.021, "model-limited", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.003, 2.0)
    ax.set_ylim(0.01, 2.0)
    ax.set_xlabel(r"profile asymmetry $\|\rho-\rho_{\rm mirror}\|/\|\rho\|$")
    ax.set_ylabel("relative L2 error (clean)")
    ax.set_title("Task A error vs profile asymmetry")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6.5, loc="upper left")
    out = Path("reports") / "figs" / "M8_ta_shift.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


# ---------------------------------------------------------------- 4. d_eff 误设
def _load_profiles_for_deff_scan(n: int, seed: int) -> dict[str, np.ndarray]:
    """给 d_eff 扫描用的 (形状, W, ρ, slope)：理想 4 类、镜像对称、W 现实区间。"""
    from jjml.data.generate import generate_dataset

    cfg = load_yaml("configs/dataset_v1_1.yaml")
    with open(Path(cfg.pop("forward_config")), encoding="utf-8") as fh:
        cfg["forward"] = yaml.safe_load(fh)
    cfg["n_samples"] = int(n)
    cfg["geometry"]["W_um"] = [0.5, 3.0]  # 现实小尺寸结；同时保证 u = B·W·d_eff/Φ0 < 128
    cfg["split"] = {"train": 0.0, "val": 0.0, "test": 1.0}
    cfg["output"] = str(Path("data") / "reality" / "_deff_source.h5")
    path = generate_dataset(cfg)
    import h5py

    with h5py.File(path, "r") as f:
        rho = f["rho"][:].astype(np.float64)
        W = f["meta/W"][:].astype(np.float64)
        shape = f["meta/shape_id"][:]
        family = f["meta/j_family"][:]
        slope = f["meta/slope"][:]
    return {"rho": rho, "W": W, "shape_id": shape, "j_family": family, "slope": slope, "source": path}


def _write_fixed_b(path: Path, base: dict, d_eff: float, B_max_mT: float, n_points: int,
                   noise_cfg: dict, seed: int) -> Path:
    """把 base（ρ, W）按给定真 d_eff 生成固定 B 轴数据集（T-C 表示）。"""
    import h5py

    from jjml.physics.constants import PHI0
    from jjml.physics.forward import ic_curve_fine

    rng = np.random.default_rng(seed)
    B = np.linspace(-B_max_mT, B_max_mT, int(n_points))
    rho, W = base["rho"], base["W"]
    n = rho.shape[0]
    v = np.linspace(-0.5, 0.5, rho.shape[1])
    clean = np.zeros((n, B.size), dtype=np.float32)
    noisy = np.zeros((n, B.size), dtype=np.float32)
    noise = np.zeros((n, 4), dtype=np.float32)
    sigma_range = noise_cfg.get("sigma_mult_range", [0.005, 0.05])
    offset_frac = float(noise_cfg.get("offset_frac", 0.02))
    scale_range = noise_cfg.get("B_scale_range", [0.98, 1.02])
    beta_frac_range = float(noise_cfg.get("B_offset_frac_of_period", 0.05))
    for i in range(n):
        u = (B * 1e-3) * (W[i] * d_eff / PHI0)
        ic = ic_curve_fine(u, rho[i], v)
        clean[i] = ic
        b0 = PHI0 / (W[i] * d_eff) * 1000.0
        sigma = float(rng.uniform(*sigma_range))
        offset = float(rng.uniform(-offset_frac, offset_frac))
        alpha = float(rng.uniform(*scale_range))
        beta = float(rng.uniform(-beta_frac_range, beta_frac_range)) * b0
        warped = np.interp((B - beta) / alpha, B, ic)
        noisy[i] = np.clip(warped * (1 + sigma * rng.standard_normal(B.size)) + offset, 0, None)
        noise[i] = [sigma, offset, alpha, beta]
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("B", data=B.astype(np.float32))
        f.create_dataset("Ic", data=noisy)
        f.create_dataset("Ic_clean", data=clean)
        f.create_dataset("rho", data=rho.astype(np.float32))
        meta = f.create_group("meta")
        meta.create_dataset("W", data=W.astype(np.float32))
        meta.create_dataset("shape_id", data=base["shape_id"])
        meta.create_dataset("j_family", data=base["j_family"])
        meta.create_dataset("split", data=np.full(n, 2, dtype=np.uint8))
        meta.create_dataset("slope", data=base["slope"])
        meta.create_dataset("noise_params", data=noise)
        meta.create_dataset("d_eff", data=np.float64(1e-7))       # 模型假设
        meta.create_dataset("d_eff_true", data=np.float64(d_eff))  # 生成用真值
        f.attrs.update(
            version="0.9-deff-audit", representation="fixed_B",
            B_max_mT=float(B_max_mT), n_points=int(n_points), d_eff_true=float(d_eff),
        )
    return path


def case_study_ghatak(reg: dict) -> dict[str, Any]:
    """Ghatak 器件的"周期压缩"逐个模型对账（M6 的 λ≈0.38 到底站不站得住）。

    观测：ΔB = 1.44 mT（本项目数字化的 Fig.3a）。三个候选：
      v1（无屏蔽）           B₁ = Φ0/(W·d_eff)，d_eff = L_j + 2λ_Al
      v2（Clem，真实 λ）     B₁ = π³Φ0/(16 S(λ) W²)，λ = L_s/W = 400 nm / 2.9 μm
      v2（Clem，M6 拟合 λ）  同上，λ = 0.38（M6 用来匹配 1.44 mT 的值）
    """
    from jjml.physics.applicability import gu_flux_focusing
    from jjml.physics.forward_v2 import clem_flux_per_u2

    dev = reg["devices"]["ghatak2018_dev1"]["params"]
    W = float(dev["W_um"]["value"]) * 1e-6
    L_j = float(dev["L_j_um"]["value"]) * 1e-6
    L_s = float(dev["L_s_um"]["value"]) * 1e-6
    lam_L = float(dev["lambda_L_nm"]["value"]) * 1e-9
    d_eff = L_j + 2.0 * lam_L
    measured = reg["devices"]["ghatak2018_dev1"].get("measured", {})
    obs = float(measured["dI_dB_mT"]["value"]) * 1e-3
    paper_b1 = (measured.get("geometric_expectation_mT") or {}).get("value")

    lam_real = L_s / W
    lam_m6 = 0.38
    b_v1 = 2.067833848e-15 / (W * d_eff)
    grid = np.exp(np.linspace(np.log(0.02), np.log(4.0), 4001))
    b_grid = np.array([clem_flux_per_u2(W, x) for x in grid])
    lam_needed = float(grid[int(np.argmin(np.abs(b_grid - obs)))])
    return {
        "observed_dB_mT": obs * 1e3,
        "paper_geometric_expectation_mT": None if paper_b1 is None else float(paper_b1),
        "paper_implied_d_eff_nm": None if paper_b1 is None else float(
            2.067833848e-15 / (W * paper_b1 * 1e-3) * 1e9
        ),
        "paper_compression": None if paper_b1 is None else float(paper_b1 * 1e-3 / obs),
        "W_um": W * 1e6,
        "L_j_nm": L_j * 1e9,
        "L_s_nm": L_s * 1e9,
        "d_eff_nm": d_eff * 1e9,
        "lambda_clem_real": lam_real,
        "lambda_clem_m6": lam_m6,
        "lambda_clem_needed": lam_needed,
        "L_s_needed_um": lam_needed * W * 1e6,
        "B_v1_mT": b_v1 * 1e3,
        "compression_v1": b_v1 / obs,
        "B_clem_real_mT": float(clem_flux_per_u2(W, lam_real)) * 1e3,
        "covers_obs_by_clem_real": float(clem_flux_per_u2(W, lam_real)) / obs,
        "B_clem_m6_mT": float(clem_flux_per_u2(W, lam_m6)) * 1e3,
        "gu_flux_focusing": float(gu_flux_focusing(W, L_j)),
    }


def run_deff_audit(n: int = 200, seed: int = 7) -> dict[str, Any]:
    base = _load_profiles_for_deff_scan(n, seed)
    noise_cfg = {"sigma_mult_range": [0.005, 0.05], "offset_frac": 0.02,
                 "B_scale_range": [0.98, 1.02], "B_offset_frac_of_period": 0.05}
    models = _load_models("C", V1_RUNS["C"])

    # 先量一条基线：T-C 在**它自己的** test 上按 W 分箱的误差。
    # headline 3.63% 是 W~U[0.5,10] 的中位数；小结（W<1 μm）其实很差。
    ds_own = load_task_dataset("C", "data/v1_1_tc/dataset.h5", 2)
    pred_own = _predict_ensemble("C", models, ds_own.x) * 10.0
    w_own = ds_own.W.astype(np.float64) * 1e6
    rel_own = np.abs(pred_own - w_own) / w_own
    baseline = {
        "dataset": "data/v1_1_tc/dataset.h5",
        "n": int(w_own.size),
        "median_rel_err_all": float(np.median(rel_own)),
        "by_W_um": [],
    }
    for lo, hi in ((0.5, 0.8), (0.8, 1.2), (1.2, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 10.1)):
        mask = (w_own >= lo) & (w_own < hi)
        if mask.any():
            baseline["by_W_um"].append(
                {"W_um": [lo, hi], "n": int(mask.sum()),
                 "median_rel_err": float(np.median(rel_own[mask]))}
            )
    print("[T-C baseline] 中位 %.2f%%（按 W 分箱见 JSON）" % (100 * np.median(rel_own)), flush=True)

    cells = []
    out_dir = Path("data") / "reality"
    for d_eff_nm in (50.0, 100.0, 200.0, 400.0):
        d_eff = d_eff_nm * 1e-9
        path = _write_fixed_b(
            out_dir / f"deff_{int(d_eff_nm)}nm.h5", base, d_eff, 150.0, 2049, noise_cfg, seed
        )
        ds = load_task_dataset("C", str(path), 2, b_scale_mT=150.0)
        pred = _predict_ensemble("C", models, ds.x) * 10.0
        pred_clean = _predict_ensemble("C", models, ds.x_clean) * 10.0
        w_true = ds.W.astype(np.float64) * 1e6
        rel = np.abs(pred - w_true) / w_true
        rel_clean = np.abs(pred_clean - w_true) / w_true
        cells.append(
            {
                "d_eff_true_nm": d_eff_nm,
                "expected_bias_frac": abs(1.0 - d_eff_nm / 100.0),
                "median_rel_err": float(np.median(rel)),
                "p90_rel_err": float(np.percentile(rel, 90)),
                "median_rel_err_clean": float(np.median(rel_clean)),
                "frac_within_5pct": float(np.mean(rel <= 0.05)),
                "pred_over_true_median": float(np.median(pred / w_true)),
            }
        )
        print(f"[d_eff {d_eff_nm:.0f} nm] W 误差中位 {np.median(rel):.1%}", flush=True)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    d = [c["d_eff_true_nm"] for c in cells]
    ax.plot(d, [c["median_rel_err"] for c in cells], "o-", label="median (noisy)")
    ax.plot(d, [c["p90_rel_err"] for c in cells], "s--", label="p90 (noisy)")
    ax.plot(d, [c["median_rel_err_clean"] for c in cells], "^:", label="median (clean)")
    dd = np.logspace(np.log10(45), np.log10(450), 100)
    ax.plot(dd, np.abs(1.0 - dd / 100.0), "k--", lw=1.0,
            label=r"$|1 - d_{eff}^{\rm true}/d_{eff}^{\rm assumed}|$ (linear theory)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"true $d_{eff}$ [nm]  (model assumes 100 nm)")
    ax.set_ylabel("relative W error")
    ax.set_title("Task C sensitivity to the d_eff assumption")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    out = Path("reports") / "figs" / "M8_deff_audit.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return {"cells": cells, "baseline": baseline, "figure": str(out), "source": base["source"]}


# ---------------------------------------------------------------- main
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 控制台默认 GBK，Λ/ℓ/λ 会抛错
    parser = argparse.ArgumentParser(description="M8 现实性审计")
    parser.add_argument("--param-config", default="configs/parameter_provenance.yaml")
    parser.add_argument("--devices", default="configs/devices.yaml")
    parser.add_argument("--holdout-dir", default="data/reality")
    parser.add_argument("--tiers", nargs="+", default=None)
    parser.add_argument("--skip-holdout", action="store_true")
    parser.add_argument("--skip-deff", action="store_true")
    parser.add_argument("--deff-n", type=int, default=200)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    result: dict[str, Any] = {}

    prov_rows, prov_md = provenance_table(load_yaml(args.param_config))
    out_md = Path("reports") / "M8_parameter_provenance.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(prov_md + "\n", encoding="utf-8")
    result["parameter_provenance"] = {"n_rows": len(prov_rows), "markdown": str(out_md)}
    print(f"[params] {len(prov_rows)} 行 → {out_md}")

    reg = load_registry(args.devices)
    dev_rows = device_domain_rows(reg)
    result["devices"] = {"rows": dev_rows, "materials": material_priors(reg)}
    ok = [r for r in dev_rows if r["status"] == "ok"]
    real = [r for r in ok if r["kind"] == "device"]
    result["devices"]["n_computed"] = len(ok)
    result["devices"]["n_real_device_computed"] = len(real)
    for r in ok:
        print(
            f"[domain] {r['id']:<26s} Λ/min={r['ratio_pearl']:.3e} ({r['screening']}), "
            f"W/λJ<={r['ratio_self_field_span'][1]:.2f} ({r['self_field']}), "
            f"W/ℓ<={r['ratio_order_parameter_span'][1]:.2e} ({r['order_parameter']})",
            flush=True,
        )
    if not args.no_plot:
        result["devices"]["figure"] = applicability_figure(
            dev_rows, Path("reports") / "figs" / "M8_applicability.png"
        )
    result["ghatak_case_study"] = case_study_ghatak(reg)
    cs = result["ghatak_case_study"]
    print(
        "[ghatak] v1 周期 %.2f mT（压缩 %.2f×；论文自己的几何预期 %.2f mT → %.2f×，隐含 d_eff %.0f nm）; "
        "Clem(λ=%.3f) %.2f mT; Clem(λ=0.38) %.2f mT; 观测 1.44 mT; 需要 λ=%.3f（L_s=%.2f μm）"
        % (
            cs["B_v1_mT"],
            cs["compression_v1"],
            cs["paper_geometric_expectation_mT"],
            cs["paper_compression"],
            cs["paper_implied_d_eff_nm"],
            cs["lambda_clem_real"],
            cs["B_clem_real_mT"],
            cs["B_clem_m6_mT"],
            cs["lambda_clem_needed"],
            cs["L_s_needed_um"],
        ),
        flush=True,
    )

    if not args.skip_holdout:
        tiers = args.tiers or list(TIER_MODELS)
        hold, curves = run_holdout(tiers, Path(args.holdout_dir))
        for tier in hold:
            hold[tier]["taskA"].pop("per_sample", None)
            hold[tier]["taskB"].pop("per_sample", None)
        result["holdout"] = hold

    if not args.skip_deff:
        result["deff_audit"] = run_deff_audit(n=args.deff_n)

    out = Path("reports") / "M8_reality_audit.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] → {out}")


if __name__ == "__main__":
    main()
