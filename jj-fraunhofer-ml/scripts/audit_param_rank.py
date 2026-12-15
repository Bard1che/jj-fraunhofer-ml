"""M12 探针：参数个数 ≠ 可辨识维数（先验 σ 归一化的 SVD）+ 真实曲线残差的结构检验。

这不是 M12 的交付，只是把两件事量化成可以放进汇报的表：

1. **秩结构**：在标称器件上，把曲线 `I_c(B)` 对每个物理参数做中心差分，步长取该参数
   **先验的 1 个标准差**（所以每个奇异值 = "沿该方向移动 1σ，曲线 RMS 变化多少"，
   行与行可比——这是 OAT 弹性表做不到的）。SVD 之后：
   - 奇异值 ~1e-17 的方向 = **结构性简并**（参数只以某个组合进入，任何数据都分不开）；
   - 奇异值小但有限的方向 = **实际不可辨**（被噪声/模型误差淹没）。
   两者必须分开说，混在一起就会把"设计选择"讲成"物理事实"。

2. **残差结构**：拿 M10 的 M4 拟合残差做 Durbin–Watson（lag-1 自相关）。白噪声 ρ₁≈0；
   若 ρ₁ 明显为正，说明"jitter"不是噪声而是**没建模的结构**（空间不均匀/自场/CPR），
   这时加"均匀标量参数"是没用的——这正是另一份报告里"散斑"那页想说的话，
   但这里用的是真实数据，不是合成参数场。

用法（`jj-fraunhofer-ml/` 下）::

    & .\\.venv\\Scripts\\python scripts\\audit_param_rank.py
    & .\\.venv\\Scripts\\python scripts\\audit_param_rank.py --json-out reports\\param_rank_probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from jjml.physics import forward_v3 as f3  # noqa: E402
from jjml.physics import profiles  # noqa: E402
from jjml.physics.constants import PHI0  # noqa: E402

# 参数名 + 该参数的**先验 1σ**（用来做步长与归一化；数值出处见 configs/dataset_v3.yaml）
# log 型参数给 sd(ln x)，线性参数给 sd(x)。
PRIOR_SD = {
    "eta": ("ln", 0.5 * np.log(5.0) / np.sqrt(3.0)),          # log-U[1,5]
    "L_j": ("ln", 0.5 * np.log(1.0 / 0.07) / np.sqrt(3.0)),   # log-U[0.07,1] μm
    "lambda_L1": ("ln", 0.5 * np.log(1.25 / 0.80) / np.sqrt(3.0)),   # lambda_scale
    "lambda_L2": ("ln", 0.5 * np.log(1.67 / 0.60) / np.sqrt(3.0)),   # lambda2/1
    "T_over_Tc": ("lin", 0.83 / np.sqrt(12.0)),               # U[0.02,0.85]
    "a1": ("lin", 0.40 / np.sqrt(3.0)),
    "a2": ("lin", 0.40 / np.sqrt(3.0)),
    "a3": ("lin", 0.40 / np.sqrt(3.0)),
    "b1": ("lin", 0.40 / np.sqrt(3.0)),
    "b2": ("lin", 0.40 / np.sqrt(3.0)),
    "b3": ("lin", 0.40 / np.sqrt(3.0)),
    "c2": ("lin", 0.30 / np.sqrt(3.0)),
    "c3": ("lin", 0.15 / np.sqrt(3.0)),
}
NAMES = list(PRIOR_SD)

DEVICES = [
    # 标称器件：几何/材料取自 configs/devices.yaml（A/B 级），T 取实测温度。
    # 剖面取 M10 的 M4 拟合值（a2≈−0.25、b1≈0.33）：**必须在非对称点上做局部化**，
    # 否则 b1 的一阶导数为零（|FT|²=A²+B²，B∝b1 ⇒ ∂/∂b1=0 在 b1=0 处），
    # 会把"二阶才起作用"误读成"完全无用"。
    dict(name="Ghatak2018  (Al, W=2.9um, Lj=70nm, 8mK)",   W=2.9e-6, Lj=70e-9,  lam=16e-9,  Tc=1.2,  f=8e-3 / 1.2, a2=-0.24, b1=0.33),
    dict(name="Suominen2017(Al, W=1.5um, Lj=450nm, 30mK)", W=1.5e-6, Lj=450e-9, lam=16e-9,  Tc=1.2,  f=30e-3 / 1.2, a2=-0.31, b1=0.25),
    dict(name="Nb  archetype (W=2um, Lj=200nm, 0.3K)",     W=2.0e-6, Lj=200e-9, lam=39e-9,  Tc=9.2,  f=0.3 / 9.2, a2=-0.20, b1=0.25),
    dict(name="NbN archetype (W=2um, Lj=100nm, 4K)",       W=2.0e-6, Lj=100e-9, lam=200e-9, Tc=16.0, f=4.0 / 16.0, a2=-0.15, b1=0.20),
    dict(name="Ghatak 器件加热到 0.6 Tc",                    W=2.9e-6, Lj=70e-9,  lam=16e-9,  Tc=1.2,  f=0.60, a2=-0.24, b1=0.33),
]


# ---------------------------------------------------------------------------
# 1. 参数 -> 曲线的秩结构
# ---------------------------------------------------------------------------
def _curve(x: dict, dev: dict, v: np.ndarray, B_grid: np.ndarray) -> np.ndarray:
    """由参数字典算归一化 `I_c(B)`（绝对 B 轴，走 u = B·W·η·d_eff/Φ0）。"""
    ratio = 1.0 / np.sqrt(1.0 - float(x["T_over_Tc"]) ** 4)
    lam1 = dev["lam"] * np.exp(x["lambda_L1"]) * ratio
    lam2 = dev["lam"] * np.exp(x["lambda_L2"]) * ratio
    d_eff = dev["Lj"] * np.exp(x["L_j"]) + lam1 + lam2
    eta = np.exp(x["eta"])
    u = B_grid * dev["W"] * eta * d_eff / PHI0

    base = profiles.rect_profile(v)
    mod = np.ones_like(v)
    mod = mod + x["a1"] * np.cos(1 * np.pi * v) + x["a2"] * np.cos(2 * np.pi * v) + x["a3"] * np.cos(3 * np.pi * v)
    mod = mod + x["b1"] * np.sin(1 * np.pi * v) + x["b2"] * np.sin(2 * np.pi * v) + x["b3"] * np.sin(3 * np.pi * v)
    rho = base * mod
    return f3.ic_curve_v3(u, rho, v, c2=float(x["c2"]), c3=float(x["c3"]))


def _jacobian(dev: dict, u_max: float = 8.0, n_pts: int = 257, n_rho: int = 64,
              h: float = 1e-3):
    """标称点上的 Jacobian（**小步长求导 × 先验 σ**），返回 ``(J, B_grid, ic0)``。

    差分步长必须是**小量**（这里 h=1e-3）：若直接拿 1σ 当步长，`L_j` 的 1σ 相当于
    d_eff 变 1.6 倍，图案整体错开一个瓣，量到的是"弦"不是切线，尺度列会假性地不再共线
    ——那会把"数值伪影"读成"多出来的可辨识维数"。
    """
    v = np.linspace(-0.5, 0.5, n_rho)
    x0 = {k: 0.0 for k in NAMES}
    x0["T_over_Tc"] = float(dev["f"])
    x0["a2"] = float(dev.get("a2", 0.0))
    x0["b1"] = float(dev.get("b1", 0.0))
    # 标称 θ 决定 B 窗：u_max 个半瓣 => B 窗端点
    lam_ratio = 1.0 / np.sqrt(1.0 - dev["f"] ** 4)
    d_eff0 = dev["Lj"] + 2.0 * dev["lam"] * lam_ratio
    scale = dev["W"] * d_eff0 / PHI0      # [u per T] at eta=1
    B_grid = np.linspace(-u_max, u_max, n_pts) / scale

    ic0 = _curve(x0, dev, v, B_grid)
    cols = np.zeros((n_pts, len(NAMES)))
    for i, k in enumerate(NAMES):
        _, sd = PRIOR_SD[k]
        xp, xm = dict(x0), dict(x0)
        xp[k] += h
        xm[k] -= h
        # 导数 × 先验 σ = "沿该参数动 1σ 时曲线的变化"（线性化）
        cols[:, i] = (_curve(xp, dev, v, B_grid) - _curve(xm, dev, v, B_grid)) / (2.0 * h) * sd

    # 只取 B>=0 一侧（曲线偶对称，另一侧不提供新信息）
    half = n_pts // 2
    return cols[half:, :], B_grid, ic0


def param_channels(dev: dict, u_max: float = 8.0, n_pts: int = 257,
                   n_rho: int = 64, h: float = 1e-3) -> list[dict]:
    """逐参数分解：每个旋钮落在**哪条通道**、贡献多大、能不能被分辨。

    口径与 `rank_table` 一致：Jacobian 的列已乘过该参数的先验 σ，再按行数开方，
    所以 ``rms`` 的单位是"**沿该参数动 1 个先验 1σ 时，曲线的 RMS 变化**"，
    可以直接和噪声底（1 % / 3 %）比。``share`` 是它落在主导通道上的能量占比：
    share≈1 说明这个旋钮只推动一条通道（加它不增加维数），share 小说明它在几条
    通道之间"混着"（更难解释，但确实是新信息）。
    """
    J, B_grid, _ = _jacobian(dev, u_max=u_max, n_pts=n_pts, n_rho=n_rho, h=h)
    Jn = J / np.sqrt(J.shape[0])
    _, sv, vt = np.linalg.svd(Jn, full_matrices=False)
    energy = (sv[:, None] * vt) ** 2            # (方向, 参数)
    total = energy.sum(axis=0)                  # = 该参数列的 RMS²
    dom = np.argmax(energy, axis=0)

    dir_names = {}
    for i in range(len(sv)):
        top = [NAMES[j] for j in np.argsort(-np.abs(vt[i, :]))[:3] if abs(vt[i, j]) > 0.15]
        dir_names[i] = "+".join(top) if top else "—"

    rows = []
    for j, name in enumerate(NAMES):
        kind, sd = PRIOR_SD[name]
        rows.append({
            "param": name,
            "prior": f"{kind}-σ={sd:.3g}",
            "rms": float(np.sqrt(total[j])),
            "direction": int(dom[j]) + 1,
            "channel": dir_names[int(dom[j])],
            "loading": float(vt[dom[j], j]),
            "share": float(energy[dom[j], j] / max(total[j], 1e-300)),
        })
    return rows


def rank_table(dev: dict, u_max: float = 8.0, n_pts: int = 257, n_rho: int = 64,
               h: float = 1e-3) -> dict:
    """标称点上的 Jacobian → SVD → 奇异值谱与方向负载（每行 = 该方向的 RMS 灵敏度）。"""
    J, B_grid, ic0 = _jacobian(dev, u_max=u_max, n_pts=n_pts, n_rho=n_rho, h=h)
    u, sv, vt = np.linalg.svd(J, full_matrices=False)
    sv = sv / np.sqrt(J.shape[0])

    dirs = []
    for i in range(min(4, len(sv))):
        load = {NAMES[j]: round(float(vt[i, j]), 3) for j in np.argsort(-np.abs(vt[i, :]))[:4]
                if abs(vt[i, j]) > 0.15}
        dirs.append({"sigma": float(sv[i]), "top_loadings": load})

    return {
        "device": dev["name"],
        "u_max": u_max,
        "B_max_mT": float(abs(B_grid[-1]) * 1e3),
        "singular_values": [float(s) for s in sv],
        "effective_rank_1pct": int(np.sum(sv > 0.01)),
        "effective_rank_3pct": int(np.sum(sv > 0.03)),
        "leading_directions": dirs,
        "exact_nullity": int(np.sum(sv < 1e-12)),
        "ic0_rms": float(np.sqrt(np.mean(ic0**2))),
    }


# ---------------------------------------------------------------------------
# 2. 真实曲线残差的结构（白噪声 vs 模型误差）
# ---------------------------------------------------------------------------
def residual_structure(data_dir: Path, model: str = "M4_asym") -> list[dict]:
    """重拟合每条曲线，再检验残差是不是白噪声。

    jitter 直接取 `fit_curve` 的返回值（M12 修正后它落在内点，3–5 %·I_peak）。
    M10 时期 `fits.json` 里的 `err["jitter"]` 是**标准误**不是拟合值，拟合值全部撞
    0.5 上界——那是缺 `Σ log σ` + 用局部 `|Ic|` 当尺度两处错误叠加的结果。
    """
    import fit_real_data as F  # 复用 M10 的模型与 σ_eff 定义

    curves = F.load_curves(data_dir)
    v = np.linspace(-0.5, 0.5, 64)
    out = []
    for curve in curves:
        rec = F.fit_curve(curve, model, v)
        if rec is None:
            continue
        D = np.asarray(curve.Ic_A, dtype=float)
        S = np.asarray(curve.sigma_A, dtype=float)
        p = {"ln_theta": float(np.log(rec["theta"])), "a2": rec["a2"],
             "b1": rec["b1"], "c2": rec["c2"]}
        M = F.model_ic(curve, p, v)
        jitter = float(rec["jitter"])
        sig = F._sigma_eff(S, curve.peak, jitter)
        A = F._amplitude(M, D, sig)
        r = (D - A * M) / sig
        dw = float(np.sum(np.diff(r) ** 2) / max(np.sum(r**2), 1e-30))
        rho1 = 1.0 - dw / 2.0
        # 积分自相关时间（>1 表示相邻点不独立；N_eff ≈ N/tau）
        tau = 1.0 + 2.0 * sum(max(0.0, float(np.corrcoef(r[:-k], r[k:])[0, 1])) for k in range(1, 51))
        d_eff = F._d_eff(curve.device)
        u = np.abs(F.f3.u_from_B(curve.B_m, curve.device["W_m"], d_eff=d_eff,
                                 eta=float(rec["theta"]) / d_eff))
        q = np.quantile(u, [1 / 3, 2 / 3])
        bins = [np.sqrt(np.mean(r[u <= q[0]] ** 2)),
                np.sqrt(np.mean(r[(u > q[0]) & (u <= q[1])] ** 2)),
                np.sqrt(np.mean(r[u > q[1]] ** 2))]
        out.append({
            "curve": curve.name, "model": model, "N": int(D.size),
            "chi2_dof": float(rec["chi2_dof"]), "jitter_fit": float(jitter),
            "dw": dw, "rho1": rho1, "tau_int": float(tau),
            "n_eff": float(D.size / max(tau, 1.0)),
            "rho1_white_1sigma": float(1.0 / np.sqrt(D.size)),
            "rms_by_u_third": [float(b) for b in bins],
        })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="参数-可观测量秩结构 + 真实残差结构")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "real")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--no-residuals", action="store_true")
    args = ap.parse_args(argv)

    result: dict = {"rank": [], "residuals": []}

    print("=" * 96)
    print("A. 参数 → 曲线：先验 σ 归一化的 SVD（奇异值 = 动 1σ 时曲线 RMS 变化）")
    print("   噪声底：统计噪声 ~1 %；含 jitter 的模型误差 ~3 %。两者之间的方向只能算'勉强'。")
    print("=" * 96)
    for dev in DEVICES:
        for u_max in (8.0, 16.0):
            row = rank_table(dev, u_max=u_max)
            result["rank"].append(row)
            sv = row["singular_values"]
            print(f"\n{row['device']}  |B|≤{row['B_max_mT']:.2f} mT  ({int(u_max)} 个半瓣)")
            print("  奇异值: " + " ".join(f"{s:.2e}" for s in sv[:8]))
            print(f"  有效秩(1 %)={row['effective_rank_1pct']}  (3 %)={row['effective_rank_3pct']}"
                  f"  精确零={row['exact_nullity']}/{len(sv)}")
            for i, d in enumerate(row["leading_directions"]):
                print(f"    v{i+1} (σ={d['sigma']:.2e}) <- {d['top_loadings']}")

    print("\n" + "=" * 96)
    print("A2. 逐参数：每个旋钮落在哪条通道（RMS = 动 1 个先验 σ 时曲线的 RMS 变化）")
    print("    share→1：只推一条通道（加它不增加维数）；share 小：在几条通道间混着")
    print("=" * 96)
    result["param_channels"] = []
    for dev in DEVICES:
        rows = param_channels(dev, u_max=8.0)
        result["param_channels"].append({"device": dev["name"], "rows": rows})
        print(f"\n{dev['name']}")
        print(f"  {'param':10s} {'prior':12s} {'RMS(1σ)':>9s} {'通道':>3s}  {'load':>6s} {'share':>5s}  通道内容")
        for r in rows:
            print(f"  {r['param']:10s} {r['prior']:12s} {r['rms']:9.2e} {r['direction']:3d}  "
                  f"{r['loading']:+6.2f} {r['share']:5.2f}  {r['channel']}")

    if not args.no_residuals and args.data.exists():
        print("\n" + "=" * 96)
        print("B. M4 重拟合后的残差：白噪声 ρ₁≈0；模型误差 ρ₁>0、τ_int>1")
        print("   （jitter_fit 是拟合值（%·I_peak）；M12 修正后落内点，可与模型误差对话）")
        print("=" * 96)
        rows = residual_structure(args.data)
        result["residuals"] = rows
        print(f"{'curve':32s} {'N':>4s} {'χ²/dof':>7s} {'jit':>5s} {'ρ₁':>6s} {'τ':>6s} "
              f"{'N_eff':>6s}  rms(低|中|高 |u|)")
        for r in rows:
            print(f"{r['curve']:32s} {r['N']:4d} {r['chi2_dof']:7.3f} {r['jitter_fit']:5.2f} "
                  f"{r['rho1']:6.3f} {r['tau_int']:6.1f} {r['n_eff']:6.1f}  "
                  + " ".join(f"{b:5.2f}" for b in r["rms_by_u_third"]))

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n写出 {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
