"""M9 物理 v3 审计主驱动（PLAN_v3.md §7.1 / §8.2）。

五件事，全部 CPU、可复现（~1 min）：

1. **先验级适用域**（`v3_prior_summary`）：这个先验里有多少器件落在 v1/v2 的适用域内？
   M8 只算过具体器件，这里给分布——报告 §4 的表格来自这里；
2. **数据集 QC**：`data/v3/dataset.h5`（固定 u）与 `dataset_B.h5`（固定 B 轴）的 schema 摘要；
3. **可辨识性**：`η` 与 `d_eff` 的乘积简并（精确 + Fisher 定量），以及"要靠 d_eff 先验才能分开 η"
   的数值上限；
4. **节点抬升**：CPR `c2` 与非对称剖面各自能把节点填到多少（含 `|c2·Z2|` 的解析对照）；
5. **测量误差分解**：判据偏差 / 噪声 / 扫描离散化 / 电压噪声各自的量级。

用法：
    python scripts/audit_v3.py                 # 全部（含图）
    python scripts/audit_v3.py --no-figs       # 只算数字
    python scripts/audit_v3.py --skip-dataset  # 跳过数据集 QC

输出：`reports/M9_audit_v3.json` + `reports/figs/M9_{v3_vs_v1,node_lifting,
prior_applicability,measurement,deff_eta}.png`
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
import yaml
from scipy.optimize import brentq

from jjml.data import measure as ms
from jjml.data.generate_v3 import v3_prior_summary
from jjml.physics import applicability as ap
from jjml.physics import forward
from jjml.physics import forward_v3 as f3
from jjml.physics import profiles
from jjml.physics.constants import PHI0

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "reports" / "figs"
V_GRID = np.linspace(-0.5, 0.5, 64)
U_GRID = np.linspace(-8.0, 8.0, 257)


def load_cfg(path: str = "configs/dataset_v3.yaml") -> dict:
    with open(REPO / path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = path
    return cfg


# ---------------------------------------------------------------------------
# 1. 先验级适用域
# ---------------------------------------------------------------------------
def prior_audit(cfg: dict) -> dict[str, Any]:
    """先验里"器件"的适用域分布 + 与 M8 器件级结论的对照。"""
    prior = v3_prior_summary(cfg, n=4000, seed=2026)
    # 两个实测器件作为锚点（M8 §4.2）
    anchors = {
        "ghatak2018_dev1": ap.device_domain(
            W=2.9e-6, lambda_L=16e-9, d_film=50e-9, j_c=192e4, d_eff=102e-9, L_char=0.4e-6
        ),
        "suominen2017_dev": ap.device_domain(
            W=1.5e-6, lambda_L=16e-9, d_film=10e-9, j_c=1e4 * 1e4, d_eff=482e-9, L_char=1.5e-6
        ),
    }
    return {
        "prior": prior,
        "anchors": {
            k: {
                "W_um": v["W_um"],
                "d_eff_nm": v["d_eff_nm"],
                "pearl_nm": v["pearl_length_nm"],
                "ratio_pearl": v["ratio_pearl"],
                "ratio_self_field": v["ratio_self_field"],
                "ratio_order_parameter": v["ratio_order_parameter"],
                "screening": v["screening"],
                "self_field": v["self_field"],
                "order_parameter": v["order_parameter"],
                "fraunhofer_period_mT": v["fraunhofer_period_mT"],
            }
            for k, v in anchors.items()
        },
        "thresholds": {
            "CLEM_WEAK_SCREENING_MIN": ap.CLEM_WEAK_SCREENING_MIN,
            "CLEM_MARGINAL_MIN": ap.CLEM_MARGINAL_MIN,
            "SELF_FIELD_MAX_W_OVER_LAMBDA_J": ap.SELF_FIELD_MAX_W_OVER_LAMBDA_J,
            "ORDER_PARAMETER_MAX_W_OVER_ELL": ap.ORDER_PARAMETER_MAX_W_OVER_ELL,
        },
    }


# ---------------------------------------------------------------------------
# 2. 可辨识性：η·d_eff 简并
# ---------------------------------------------------------------------------
def _median_device(cfg: dict, seed: int = 7) -> dict[str, Any]:
    """从先验里抽一个"中位数附近"的器件作为算例（保证数字可对照数据集）。"""
    from jjml.data.generate_v3 import (
        _sample_materials,
        _sample_temperature,
        _sample_cpr,
        _draw,
    )
    from jjml.data.devices import load_registry, material_priors
    from jjml.data.realistic_prior import sample_geometry, sample_profiles

    rng = np.random.default_rng(seed)
    registry = load_registry(REPO / cfg["materials"]["registry"])
    priors = material_priors(registry)
    n = 400
    geo = sample_geometry(n, cfg["geometry"], rng)
    prof = sample_profiles(geo["shape"], cfg["profile"], {}, rng)
    mat = _sample_materials(n, cfg["materials"], priors, rng)
    mat.pop("names")
    temp, t_frac = _sample_temperature(n, cfg["temperature"], mat["Tc"], rng)
    c2, c3 = _sample_cpr(n, cfg["cpr"], rng)
    eta = _draw(rng, n, cfg["flux_focusing"]["eta"], "eta")
    lam1 = np.array([f3.lambda_london(mat["lambda_L1_0"][i], temp[i], mat["Tc"][i]) for i in range(n)])
    lam2 = np.array([f3.lambda_london(mat["lambda_L2_0"][i], temp[i], mat["Tc"][i]) for i in range(n)])
    d_eff = geo["L_j"] + lam1 + lam2
    # 中位数样本：按 d_eff 与 W 的中位排序取中间那个，避免挑到极端
    score = np.abs(np.log(d_eff / np.median(d_eff))) + np.abs(np.log(geo["W"] / np.median(geo["W"])))
    i = int(np.argmin(score))
    jp = dict(prof["j_params_list"][i])
    if geo["shape"][i] == "rounded_rect":
        jp["corner_frac"] = float(geo["corner_frac"][i])
        jp["W_over_L"] = float(geo["W_over_L"][i])
    return {
        "shape": geo["shape"][i],
        "j_params": jp,
        "W": float(geo["W"][i]),
        "L_j": float(geo["L_j"][i]),
        "L_s": float(geo["L_s"][i]),
        "d_eff": float(d_eff[i]),
        "eta": float(eta[i]),
        "c2": float(c2[i]),
        "c3": float(c3[i]),
        "T": float(temp[i]),
        "lambda_L1": float(lam1[i]),
        "lambda_L2": float(lam2[i]),
        "lambda_scale_ln_std": float(np.std(np.log(_draw(rng, 4000, cfg["materials"]["lambda_scale"], "s")))),
    }


def _curve_of(dev: dict, u: np.ndarray) -> np.ndarray:
    ic, _, _ = f3.forward_sample_v3(
        dev["shape"], dev["W"], dev["j_params"], u,
        d_eff=dev["d_eff"], c2=dev["c2"], c3=dev["c3"],
    )
    return ic


def identifiability(cfg: dict) -> dict[str, Any]:
    """`η` 与 `d_eff` 的乘积简并：精确性 + Fisher 定量 + 先验上限。

    1. 精确：`η·d_eff` 不变时曲线逐点相同（机器精度），所以单曲线无法分开两者；
    2. 定量：把曲线看作只依赖 `P = η·d_eff` 的单参数模型，`σ_lnP = σ_noise/‖∂I_c/∂lnP‖`；
       敏感度 `∂I_c/∂lnP` 由"u 方向伸缩"给出：`u·∂I_c/∂u`；
    3. 上限：`σ_η/η = sqrt(σ_lnP² + σ_ln d_eff²)`，`σ_ln d_eff` 由材料 λ_L 散度与 `2λ/d_eff` 定。
    """
    dev = _median_device(cfg)
    ic = _curve_of(dev, U_GRID)
    g = U_GRID * np.gradient(ic, U_GRID)  # dI_c/d lnP（u ∝ P）
    norm = float(np.linalg.norm(g) / np.sqrt(g.size))  # 每点均方敏感度
    out: dict[str, Any] = {"device": {k: dev[k] for k in ("shape", "W", "L_j", "d_eff", "eta", "c2", "c3")}}

    # 精确简并：η 与 d_eff 反向缩放的曲线
    ic_a = _curve_of(dev, U_GRID)
    dev_b = dict(dev, d_eff=dev["d_eff"] * 2.0, eta=dev["eta"] / 2.0)
    ic_b = _curve_of(dev_b, U_GRID)
    out["exact_degeneracy_max_abs"] = float(np.max(np.abs(ic_a - ic_b)))
    out["mean_abs_sensitivity_per_lnP"] = norm
    out["sigma_lnP"] = {}
    for sigma in (0.005, 0.01, 0.02):
        out["sigma_lnP"][f"noise_{sigma:.3f}"] = float(sigma / norm)
    # d_eff 的先验散度：λ_L 的对数散度经 2λ/d_eff 缩放
    frac = 2.0 * dev["lambda_L1"] / dev["d_eff"]
    sigma_ln_deff = float(frac * dev["lambda_scale_ln_std"])
    out["sigma_ln_deff_from_material_prior"] = sigma_ln_deff
    out["sigma_eta_over_eta"] = {
        f"noise_{s:.3f}": float(np.hypot(out["sigma_lnP"][f"noise_{s:.3f}"], sigma_ln_deff))
        for s in (0.005, 0.01, 0.02)
    }
    out["interpretation"] = (
        "η 与 d_eff 只以乘积 η·d_eff 进入图案：单条曲线对两者严格简并（差 ~1e-16）。"
        "乘积的精度由曲线噪声决定（σ_lnP），而把 η 单独定下来只能靠 d_eff 的先验"
        "（L_j 版图 + 材料 λ_L），于是 σ_η/η ≥ σ_ln d_eff。"
    )

    # 不同材料栈下"d_eff 先验"的散度：2λ/d_eff 越大，λ_L 的文献散度越致命
    stacks = {
        "Al, L_j=70 nm (Ghatak 类)": (16e-9, 70e-9),
        "Al, L_j=450 nm (Suominen 类)": (16e-9, 450e-9),
        "Nb, L_j=200 nm (AlOx)": (39e-9, 200e-9),
        "NbN, L_j=100 nm": (200e-9, 100e-9),
    }
    table: dict[str, Any] = {}
    for name, (lam, lj) in stacks.items():
        d = lj + 2.0 * lam
        frac = 2.0 * lam / d
        s_deff = float(frac * dev["lambda_scale_ln_std"])
        table[name] = {
            "lambda_L_nm": lam * 1e9,
            "L_j_nm": lj * 1e9,
            "d_eff_nm": d * 1e9,
            "frac_2lambda": float(frac),
            "sigma_ln_deff": s_deff,
            "sigma_eta_over_eta_at_1pct": float(
                np.hypot(out["sigma_lnP"]["noise_0.010"], s_deff)
            ),
        }
    out["stacks"] = table
    return out


# ---------------------------------------------------------------------------
# 3. 节点抬升
# ---------------------------------------------------------------------------
def _first_zeros(rho: np.ndarray, n_zeros: int = 2) -> list[float]:
    """用模块自己的离散化找 `Z_1(u)` 的前 n 个零点（区间二分）。"""
    def z1(u: float) -> float:
        return float(f3.harmonic_amplitudes(np.array([u]), rho, V_GRID, 1)[0, 0].real)

    zeros: list[float] = []
    u_scan = np.linspace(0.05, 8.0, 4001)
    vals = np.array([z1(float(x)) for x in u_scan])
    for k in range(vals.size - 1):
        if vals[k] * vals[k + 1] < 0.0:
            zeros.append(float(brentq(z1, u_scan[k], u_scan[k + 1], xtol=1e-12)))
        if len(zeros) >= n_zeros:
            break
    return zeros


def node_lifting() -> dict[str, Any]:
    """`c2` 与非对称剖面分别把第一个节点填到多高（含解析对照 `|c2·Z2|`）。"""
    shapes = {
        "rect": profiles.rect_profile(V_GRID),
        "ellipse": profiles.ellipse_profile(V_GRID),
        "rect+b_sin(pi v)=0.2": profiles.rect_profile(V_GRID)
        * profiles.linear_modulation(V_GRID, np.array([[0.0, 0.2]])),
        "rounded_rect(q=0.1)": profiles.rounded_rect_profile(V_GRID, 0.1, 2.0),
    }
    table: dict[str, Any] = {}
    for name, rho in shapes.items():
        zeros = _first_zeros(rho, 2)
        row: dict[str, Any] = {"first_zeros_u": zeros, "fill_vs_c2": {}}
        if not zeros:
            table[name] = row
            continue
        u1 = zeros[0]
        z2 = float(np.abs(f3.harmonic_amplitudes(np.array([u1]), rho, V_GRID, 2)[0, 1]))
        base = f3.ic_curve_v3(np.array([u1]), rho, V_GRID)  # c=0 时的归一化值（≈0 或节点填充）
        row["c0_value"] = float(base[0])
        row["second_harmonic_at_node"] = z2
        for c2 in (0.0, 0.05, 0.1, 0.2, 0.3):
            ic = float(f3.ic_curve_v3(np.array([u1]), rho, V_GRID, c2=c2)[0])
            row["fill_vs_c2"][f"{c2:.2f}"] = ic
            if c2 > 0.0:
                row["fill_vs_c2"][f"{c2:.2f}_analytic_c2Z2"] = c2 * z2
        table[name] = row
    return {
        "table": table,
        "note": (
            "矩形的整数节点不会被 c2 抬起（sinc 的各阶同时为零）；非对称剖面的节点填充"
            "来自 |FT_odd| 在求和中按平方相加（|FT|² = |FT_sym|² + |FT_odd|²），与 c2 无关；"
            "椭圆/圆角矩形两类机制同时存在。"
        ),
    }


# ---------------------------------------------------------------------------
# 4. 测量误差分解
# ---------------------------------------------------------------------------
def measurement_audit() -> dict[str, Any]:
    """判据偏差 / 电流噪声 / 扫描离散化 / 电压噪声，各自对 I_c(B) 的贡献。"""
    rho = profiles.ellipse_profile(V_GRID)
    ic = f3.ic_curve_v3(U_GRID, rho, V_GRID, c2=0.1)
    rng = np.random.default_rng(11)
    base_cfg = {
        "enabled": True,
        "I_noise_frac": [0.02, 0.02],
        "sigma_abs_range": [0.0, 0.0],
        "sweep_points": 0,
    }
    clean, _ = ms.measure_curve(ic, U_GRID, dict(base_cfg, I_noise_frac=[0.0, 0.0]), rng)
    criterion, _ = ms.measure_curve(ic, U_GRID, base_cfg, rng)
    rel_bias = (criterion - ic) / np.maximum(ic, 1e-9)
    out: dict[str, Any] = {
        "device_note": "算例曲线：ellipse + c2=0.1，I_c(0)=1，u∈[-8,8]",
        "node": {
            "ic_clean_at_node": float(ic.min()),
            "abs_bias_at_node": float(criterion[np.argmin(ic)] - ic.min()),
            "rel_bias_at_node": float(rel_bias[np.argmin(ic)]),
            "rel_bias_median": float(np.median(rel_bias)),
            "I_noise_frac": 0.02,
        },
    }
    # 电流噪声
    noisy, _ = ms.measure_curve(
        ic, U_GRID, dict(base_cfg, sigma_abs_range=[0.01, 0.01]), rng
    )
    out["current_noise"] = {
        "sigma_abs": 0.01,
        "std_after_criterion": float(np.std(noisy - criterion)),
        "mean_bias": float(np.mean(noisy - criterion)),
    }
    # 扫描离散化：RSJ 反解 vs 朴素插值
    sweep: dict[str, Any] = {}
    ref = criterion
    for n in (100, 200, 400, 800, 1600):
        rsj, _ = ms.measure_curve(ic, U_GRID, dict(base_cfg, sweep_points=n), rng)
        naive, _ = ms.measure_curve(
            ic, U_GRID, dict(base_cfg, sweep_points=n, interp_on="v"), rng
        )
        sweep[str(n)] = {
            "rsj_max_abs_bias": float(np.max(np.abs(rsj - ref))),
            "naive_max_abs_bias": float(np.max(np.abs(naive - ref))),
            "naive_mean_bias": float(np.mean(naive - ref)),
        }
    out["sweep"] = sweep
    # 电压噪声
    volt: dict[str, Any] = {}
    for sv in (0.05, 0.1, 0.2):
        obs, _ = ms.measure_curve(
            ic, U_GRID,
            dict(base_cfg, sweep_points=400, noise_mode="voltage", sigma_v_frac=[sv, sv]),
            rng,
        )
        volt[f"{sv:.2f}"] = {
            "mean_bias": float(np.mean(obs - ref)),
            "std": float(np.std(obs - ref)),
            "max_abs_bias": float(np.max(np.abs(obs - ref))),
        }
    out["voltage_noise"] = volt
    out["ghatak_criterion"] = {
        "i_noise_frac": ms.i_noise_frac_from_device(2e-6, 186.0, 0.39e-6),
        "note": "V_c=2 μV、R_n=186 Ω、I_c=0.39 μA（Ghatak 2018）→ 近节点绝对偏差 2.8 %·I_c0",
    }
    return out


# ---------------------------------------------------------------------------
# 5. 数据集 QC
# ---------------------------------------------------------------------------
def dataset_audit() -> dict[str, Any]:
    from jjml.data.generate_v3 import summarize_v3

    out: dict[str, Any] = {}
    for name, rel in (("v3_u", "data/v3/dataset.h5"), ("v3_B", "data/v3/dataset_B.h5")):
        path = REPO / rel
        if path.exists():
            out[name] = summarize_v3(str(path))
    return out


# ---------------------------------------------------------------------------
# 6. 图
# ---------------------------------------------------------------------------
def fig_v3_vs_v1(path: Path) -> None:
    """Ghatak 类器件：v1（d_eff=100 nm）vs v3（η / 材料 d_eff / CPR）在**绝对 B 轴**上。

    右图专门回答"节点处的电流从哪来"：对称剖面 + c2（CPR）只抬到 ~1 %，
    非对称剖面（|FT_odd| 在求和里按平方相加）能填到 ~6 %——量级差 6 倍，机制不同。
    """
    W, L_j = 2.9e-6, 70e-9
    lam = 16e-9
    d_v3 = L_j + 2 * lam
    b_axis = np.linspace(-12.0, 12.0, 1201) * 1e-3
    rho_asym = profiles.rect_profile(V_GRID) * profiles.linear_modulation(
        V_GRID, np.array([[0.0, 0.15]])
    )
    rho_sym = profiles.rect_profile(V_GRID)
    cases = {
        "v1  (d_eff=100 nm, eta=1)": dict(d_eff=100e-9, eta=1.0, c2=0.0),
        "v3 L2 (d_eff=L_j+2λ=102 nm, eta=1)": dict(d_eff=d_v3, eta=1.0, c2=0.0),
        "v3 L2 (+ eta=3 flux focusing)": dict(d_eff=d_v3, eta=3.0, c2=0.0),
        "v3 L3 (+ c2=0.15 CPR)": dict(d_eff=d_v3, eta=3.0, c2=0.15),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
    for label, case in cases.items():
        u = f3.u_from_B(b_axis, W, d_eff=case["d_eff"], eta=case["eta"])
        ic = f3.ic_curve_v3(u, rho_asym, V_GRID, c2=case["c2"])
        b1 = f3.B_from_u(1.0, W, d_eff=case["d_eff"], eta=case["eta"]) * 1e3
        axes[0].plot(b_axis * 1e3, ic, lw=1.1, label=f"{label}  → B₁={b1:.2f} mT")
    axes[0].set_xlabel("B (mT)")
    axes[0].set_ylabel("I_c(B)/I_c(0)")
    axes[0].set_title("same profile, absolute field axis (Ghatak-like W=2.9 μm)")
    axes[0].legend(fontsize=6.5, loc="upper right")
    axes[0].grid(alpha=0.25)

    # 右图：η=3 的第一节点（2.33 mT）附近，四种"节点填充"机制
    b_node = f3.B_from_u(1.0, W, d_eff=d_v3, eta=3.0) * 1e3
    u_node = f3.u_from_B(b_axis, W, d_eff=d_v3, eta=3.0)
    fill_cases = {
        "symmetric j, c2=0 (v1/L2)": (rho_sym, 0.0),
        "symmetric j, c2=0.15 (CPR)": (rho_sym, 0.15),
        "asymmetric j (b=0.15), c2=0": (rho_asym, 0.0),
        "asymmetric j + c2=0.15": (rho_asym, 0.15),
    }
    for label, (rho, c2) in fill_cases.items():
        ic = f3.ic_curve_v3(u_node, rho, V_GRID, c2=c2)
        axes[1].plot(b_axis * 1e3, ic, lw=1.4, label=label)
    axes[1].axvspan(b_node - 0.6, b_node + 0.6, color="0.90", zorder=0)
    axes[1].set_xlim(b_node - 0.6, b_node + 0.6)
    axes[1].set_ylim(-0.004, 0.09)
    axes[1].set_xlabel("B (mT)")
    axes[1].set_title(f"zoom on the first node (B₁={b_node:.2f} mT): who fills it?")
    axes[1].legend(fontsize=7, loc="upper center")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_node_lifting(node: dict[str, Any], path: Path) -> None:
    rho = profiles.ellipse_profile(V_GRID)
    zeros = _first_zeros(rho, 1)
    u1 = zeros[0] if zeros else 1.22
    u_zoom = np.linspace(u1 - 0.35, u1 + 0.35, 401)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))
    for c2 in (0.0, 0.05, 0.1, 0.2, 0.3):
        axes[0].plot(u_zoom, f3.ic_curve_v3(u_zoom, rho, V_GRID, c2=c2), lw=1.2, label=f"c2={c2:.2f}")
    axes[0].axvline(u1, color="k", ls=":", lw=0.8)
    axes[0].set_xlabel("u = Φ/Φ0")
    axes[0].set_ylabel("I_c/I_c(0)")
    axes[0].set_title(f"first node of an ellipse profile (u₁={u1:.3f})")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.25)

    c2s_all = None
    for name, hue in (("rect", "C0"), ("ellipse", "C1"), ("rect+b_sin(pi v)=0.2", "C2"),
                      ("rounded_rect(q=0.1)", "C3")):
        row = node["table"].get(name, {})
        if not row.get("first_zeros_u"):
            continue
        keys = sorted(
            (k for k in row["fill_vs_c2"] if not k.endswith("analytic_c2Z2")), key=float
        )
        c2s = np.array([float(k) for k in keys])
        vals = [row["fill_vs_c2"][k] for k in keys]
        axes[1].plot(c2s, vals, "o-", ms=3, lw=1.1, color=hue, label=name.replace("_", " "))
        c2s_all = c2s
    axes[1].set_xlabel("c2")
    axes[1].set_ylabel("I_c at first node / I_c(0)")
    axes[1].set_title("node filling vs second-harmonic CPR")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_prior_applicability(cfg: dict, path: Path) -> None:
    """先验里的器件在 (W, Λ/min) 与 W/λ_J 平面上的位置（阈值线来自代码常数）。"""
    from jjml.data.generate_v3 import (
        _draw,
        _sample_cpr,
        _sample_materials,
        _sample_temperature,
    )
    from jjml.data.devices import load_registry, material_priors
    from jjml.data.realistic_prior import sample_geometry

    rng = np.random.default_rng(2026)
    registry = load_registry(REPO / cfg["materials"]["registry"])
    priors = material_priors(registry)
    n = 3000
    geo = sample_geometry(n, cfg["geometry"], rng)
    mat = _sample_materials(n, cfg["materials"], priors, rng)
    mat.pop("names")
    temp, _ = _sample_temperature(n, cfg["temperature"], mat["Tc"], rng)
    lam1 = np.array([f3.lambda_london(mat["lambda_L1_0"][i], temp[i], mat["Tc"][i]) for i in range(n)])
    lam2 = np.array([f3.lambda_london(mat["lambda_L2_0"][i], temp[i], mat["Tc"][i]) for i in range(n)])
    d_eff = geo["L_j"] + lam1 + lam2
    pearl = ap.pearl_length(lam1, mat["d_sc"])
    lam_j = np.array([ap.josephson_penetration(float(mat["j_c"][i]), float(d_eff[i])) for i in range(n)])
    r_pearl = pearl / np.minimum(geo["L_s"], geo["W"])
    r_self = geo["W"] / lam_j
    names = sorted(np.unique(mat["material"]))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))
    for name in names:
        mask = mat["material"] == name
        axes[0].scatter(
            geo["W"][mask] * 1e6, r_pearl[mask], s=4, alpha=0.35, label=name, edgecolors="none"
        )
        axes[1].scatter(
            geo["W"][mask] * 1e6, r_self[mask], s=4, alpha=0.35, label=name, edgecolors="none"
        )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].axhline(ap.CLEM_WEAK_SCREENING_MIN, color="C3", ls="--", lw=1.0)
    axes[0].axhline(ap.CLEM_MARGINAL_MIN, color="C3", ls=":", lw=1.0)
    axes[0].set_xlabel("W (μm)")
    axes[0].set_ylabel("Λ / min(L_s, W)")
    axes[0].set_title(f"weak screening needs Λ/min ≥ {ap.CLEM_WEAK_SCREENING_MIN:g}  (v1/v2 domain)")
    axes[0].legend(fontsize=7, markerscale=2.5)
    axes[0].grid(alpha=0.25, which="both")

    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].axhline(ap.SELF_FIELD_MAX_W_OVER_LAMBDA_J, color="C3", ls="--", lw=1.0)
    axes[1].set_xlabel("W (μm)")
    axes[1].set_ylabel("W / λ_J")
    axes[1].set_title("self-field significant above the dashed line (needs L4)")
    axes[1].legend(fontsize=7, markerscale=2.5)
    axes[1].grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_measurement(meas: dict[str, Any], path: Path) -> None:
    rho = profiles.ellipse_profile(V_GRID)
    ic = f3.ic_curve_v3(U_GRID, rho, V_GRID, c2=0.1)
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.3))
    for i_n in (0.005, 0.02, 0.05):
        cfg = {"enabled": True, "I_noise_frac": [i_n, i_n], "sigma_abs_range": [0.0, 0.0],
               "sweep_points": 0}
        obs, _ = ms.measure_curve(ic, U_PROD_CHECK, cfg, rng)
        rel = np.abs(obs - ic) / np.maximum(ic, 1e-6)
        axes[0].semilogy(U_PROD_CHECK, rel, lw=0.9, label=f"I_n/I_c0={i_n:.3f}")
    axes[0].set_xlabel("u = Φ/Φ0")
    axes[0].set_ylabel("relative criterion bias |ΔI_c|/I_c")
    axes[0].set_title("voltage-criterion bias blows up at the nodes")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.25, which="both")

    ns = sorted(int(k) for k in meas["sweep"])
    naive = [meas["sweep"][str(n)]["naive_max_abs_bias"] for n in ns]
    rsj = [meas["sweep"][str(n)]["rsj_max_abs_bias"] for n in ns]
    axes[1].loglog(ns, naive, "o-", lw=1.1, label="naive V interpolation (O(ΔI))")
    axes[1].loglog(ns, rsj, "s-", lw=1.1, label="RSJ inversion V²=I²−I_c² (exact)")
    axes[1].set_xlabel("current-sweep points per curve")
    axes[1].set_ylabel("max |bias| in I_c/I_c(0)")
    axes[1].set_title("finite sweep: interpolation matters, inversion does not")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_deff_eta(ident: dict[str, Any], path: Path) -> None:
    """χ² 在 (η, d_eff) 平面的等高线：一条双曲线谷 = 精确简并。"""
    dev = _median_device(load_cfg())
    rng = np.random.default_rng(5)
    u = np.linspace(-8.0, 8.0, 128)
    truth = _curve_of(dev, u)
    noisy = truth + 0.01 * rng.standard_normal(truth.size)
    eta0, d0 = dev["eta"], dev["d_eff"]
    etas = np.exp(np.linspace(np.log(eta0 / 3.0), np.log(eta0 * 3.0), 121))
    deffs = np.exp(np.linspace(np.log(d0 / 3.0), np.log(d0 * 3.0), 121))
    chi2 = np.zeros((etas.size, deffs.size))
    for a, eta in enumerate(etas):
        # P = η·d_eff：等价于把 u 轴伸缩
        scale = (eta / eta0) * (deffs / d0)
        for b, s in enumerate(scale):
            model = _curve_of(dev, u * s)
            chi2[a, b] = float(np.mean((model - noisy) ** 2))

    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    cs = ax.contourf(etas, deffs * 1e9, chi2.T, levels=24, cmap="viridis_r")
    ax.contour(etas, deffs * 1e9, chi2.T, levels=[1e-4, 4e-4, 1.6e-3], colors="w", linewidths=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot([eta0], [d0 * 1e9], "r*", ms=9, label="truth")
    ax.set_xlabel("η (flux focusing)")
    ax.set_ylabel("d_eff (nm)")
    ax.set_title(f"χ² of one curve: only the product η·d_eff is constrained\n"
                 f"σ_ln(η·d_eff) ≈ {ident['sigma_lnP']['noise_0.010']:.3f} at 1 % noise")
    ax.legend(fontsize=8, loc="upper right")
    fig.colorbar(cs, ax=ax, label="mean squared residual")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


U_PROD_CHECK = np.linspace(-8.0, 8.0, 257)


def _json_default(obj: Any):
    """把 numpy 标量/数组/Path 转成 JSON 可写对象（node_lifting 的表里有 ndarray）。"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"不可序列化: {type(obj)!r}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="M9 物理 v3 审计")
    parser.add_argument("--no-figs", action="store_true")
    parser.add_argument("--skip-dataset", action="store_true")
    parser.add_argument("--out", default="reports/M9_audit_v3.json")
    args = parser.parse_args()

    cfg = load_cfg()
    print("[1/5] 先验级适用域 ...", flush=True)
    prior = prior_audit(cfg)
    print("[2/5] 可辨识性（η·d_eff 简并）...", flush=True)
    ident = identifiability(cfg)
    print("[3/5] 节点抬升 ...", flush=True)
    node = node_lifting()
    print("[4/5] 测量误差分解 ...", flush=True)
    meas = measurement_audit()
    print("[5/5] 数据集 QC ...", flush=True)
    data = {} if args.skip_dataset else dataset_audit()

    payload = {
        "prior_applicability": prior,
        "identifiability": ident,
        "node_lifting": node,
        "measurement": meas,
        "datasets": data,
        "median_device": _median_device(cfg),
    }
    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8"
    )
    print(f"[json] {out_path}", flush=True)

    if not args.no_figs:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        print("[fig] M9_v3_vs_v1.png ...", flush=True)
        fig_v3_vs_v1(FIG_DIR / "M9_v3_vs_v1.png")
        print("[fig] M9_node_lifting.png ...", flush=True)
        fig_node_lifting(node, FIG_DIR / "M9_node_lifting.png")
        print("[fig] M9_prior_applicability.png ...", flush=True)
        fig_prior_applicability(cfg, FIG_DIR / "M9_prior_applicability.png")
        print("[fig] M9_measurement.png ...", flush=True)
        fig_measurement(meas, FIG_DIR / "M9_measurement.png")
        print("[fig] M9_deff_eta.png ...", flush=True)
        fig_deff_eta(ident, FIG_DIR / "M9_deff_eta.png")
        print("[done] figs → reports/figs/M9_*.png", flush=True)

    # 控制台摘要
    p = prior["prior"]
    print("\n== 先验级适用域 ==")
    print(f"  Λ/min(L_s,W): 中位 {p['ratio_pearl']['median']:.3f}，"
          f"弱屏蔽 {p['ratio_pearl']['frac_weak_screening']:.1%}，"
          f"临界 {p['ratio_pearl']['frac_marginal']:.1%}，强屏蔽 {p['ratio_pearl']['frac_strong']:.1%}")
    print(f"  W/λ_J: 中位 {p['ratio_self_field']['median']:.2f}，"
          f"超阈值 {p['ratio_self_field']['frac_flagged']:.1%}")
    print(f"  W/ℓ: 中位 {p['ratio_ell']['median']:.3f}，达标 {p['ratio_ell']['frac_ok']:.1%}")
    print(f"  d_eff: 中位 {p['d_eff_nm']['median']:.0f} nm，B/u 中位 {p['b_per_u_T']['median_mT']:.3f} mT")
    print("\n== 可辨识性 ==")
    print(f"  精确简并残差: {ident['exact_degeneracy_max_abs']:.2e}")
    print(f"  σ_lnP (1% 噪声): {ident['sigma_lnP']['noise_0.010']:.4f}；"
          f"σ_η/η ≥ {ident['sigma_eta_over_eta']['noise_0.010']:.3f}")
    print("\n== 测量 ==")
    print(f"  近节点相对偏差: {meas['node']['rel_bias_at_node']:.1%}")
    print(f"  朴素插值 @200 点最大偏差: {meas['sweep']['200']['naive_max_abs_bias']:.2e}；"
          f"RSJ 反解: {meas['sweep']['200']['rsj_max_abs_bias']:.2e}")


if __name__ == "__main__":
    main()
