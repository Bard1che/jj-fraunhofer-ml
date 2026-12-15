"""M14 诊断：真实曲线的残差是"器件级模型失配"，不是单曲线平稳噪声。

背景
----
M13 把残差当成每条曲线独立的平稳高斯过程（指数核 / AR(1)），合成数据上 coverage 修好了
（42 %→83 %），但真实数据上 `χ²_Q/dof` 散在 0.79–2.52、`ℓ_MLE/ℓ_MoM=2–7`、jitter 撞下界。
本脚本回答"那残差到底是什么"。

三组检验（都基于 iid M4 的残差，**不重新拟合**，所以互不干扰）：

A. **单基相关**：r 与 `dM/dB`（B 标定尺度）、`B·dM/dB`（零点）、平滑包络、`|M|` 的相关。
   若某一种系统误差主导，这里应该看到接近 ±1 的相关。

B. **谐波子空间**：把 r 投影到 `∂M/∂a1, ∂M/∂a3, ∂M/∂b2, ∂M/∂b3`（剖面高次谐波的灵敏度），
   看 R² 与扣除后的 ρ₁。若残差只是"少拟合了两个谐波"，R² 应该很高、ρ₁ 掉到 0 附近。

C. **跨曲线共享**：同一论文的多条曲线换到 u 坐标后在共同网格上做相关；
   再做留一（用其它曲线的残差均值预测这一条）的 R² 与 ρ₁。
   若残差是"器件级失配"，跨栅压应该显著正相关，且留一 R² 远大于 0。

用法（在 `jj-fraunhofer-ml/` 下）::

    & .\\.venv\\Scripts\\python scripts\\audit_discrepancy.py
    & .\\.venv\\Scripts\\python scripts\\audit_discrepancy.py --json-out reports\\discrepancy_probe.json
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

import fit_real_data as F  # noqa: E402
from jjml.physics import forward_v3 as f3  # noqa: E402
from jjml.physics import profiles  # noqa: E402

V = np.linspace(-0.5, 0.5, 64)


# ---------------------------------------------------------------------------
def _rho_of(coeffs: dict, v: np.ndarray) -> np.ndarray:
    """``j(v) = rect(v)·[1 + Σ a_k cos(kπv) + Σ b_k sin(kπv)]``。"""
    mod = np.ones_like(v)
    for key, c in coeffs.items():
        k = int(key[1:])
        mod = mod + c * (np.cos(k * np.pi * v) if key.startswith("a") else np.sin(k * np.pi * v))
    return profiles.rect_profile(v) * mod


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def _rho1(z: np.ndarray) -> float:
    z = z - z.mean()
    return float(z[:-1] @ z[1:] / (z @ z))


def _std_resid(curve, rec: dict) -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(B, 标准化残差)``，按 B 升序。"""
    p = dict(ln_theta=float(np.log(rec["theta"])), a2=rec["a2"],
             b1=rec["b1"], c2=rec["c2"])
    m = rec["amplitude"] * F.model_ic(curve, p, V)
    sig = F._sigma_eff(curve.sigma_A, curve.peak, rec["jitter"])
    o = np.argsort(curve.B_m)
    return curve.B_m[o], ((curve.Ic_A - m) / sig)[o]


def _u_of(curve, rec: dict) -> np.ndarray:
    d = F._d_eff(curve.device)
    return f3.u_from_B(curve.B_m, curve.device["W_m"], d_eff=d,
                       eta=float(rec["theta"]) / d)


def _model_on_B(curve, rec: dict) -> np.ndarray:
    p = dict(ln_theta=float(np.log(rec["theta"])), a2=rec["a2"],
             b1=rec["b1"], c2=rec["c2"])
    return rec["amplitude"] * F.model_ic(curve, p, V)


# ---------------------------------------------------------------------------
# A. 单基相关
# ---------------------------------------------------------------------------
def basis_correlations(curve, rec: dict) -> dict:
    B, r = _std_resid(curve, rec)
    m = _model_on_B(curve, rec)[np.argsort(curve.B_m)]
    dM = np.gradient(m, B)
    k = max(5, len(m) // 25)
    pad = np.pad(np.abs(m), k // 2, mode="edge")
    env = np.array([pad[i:i + k].max() for i in range(len(m))])
    return dict(curve=curve.name, N=int(len(B)),
                corr_dM=_corr(r, dM), corr_BdM=_corr(r, B * dM),
                corr_env=_corr(r, env), corr_M=_corr(r, m),
                corr_absM=_corr(r, np.abs(m)))


# ---------------------------------------------------------------------------
# B. 谐波子空间
# ---------------------------------------------------------------------------
def harmonic_subspace(curve, rec: dict) -> dict:
    """r 对 {a1,a3,b2,b3}（及 a2/b1 作对照）的灵敏度做最小二乘投影。"""
    d = F._d_eff(curve.device)
    theta = float(rec["theta"])
    u = f3.u_from_B(curve.B_m, curve.device["W_m"], d_eff=d, eta=theta / d)
    A = rec["amplitude"]
    base = dict(a2=rec["a2"], b1=rec["b1"])

    def ic(extra: dict) -> np.ndarray:
        return A * f3.ic_curve_v3(u, _rho_of(dict(base, **extra), V), V)

    r = curve.Ic_A - ic({})
    sig = F._sigma_eff(curve.sigma_A, curve.peak, rec["jitter"])
    rz = r / sig

    def deriv(k: str, h: float = 2e-3) -> np.ndarray:
        p = dict(base)
        m = dict(base)
        p[k] = p.get(k, 0.0) + h
        m[k] = m.get(k, 0.0) - h
        return (ic(p) - ic(m)) / (2 * h) / sig

    cols = {k: deriv(k) for k in ("a1", "a3", "b2", "b3", "a2", "b1")}

    def fit(keys: list[str]):
        X = np.column_stack([np.ones_like(rz)] + [cols[k] for k in keys])
        co, *_ = np.linalg.lstsq(X, rz, rcond=None)
        pred = X @ co
        r2 = 1.0 - np.sum((rz - pred) ** 2) / np.sum((rz - rz.mean()) ** 2)
        return float(r2), pred

    r2_sym, _ = fit(["a1", "a3"])
    r2_asym, _ = fit(["b2", "b3"])
    r2_ab, _ = fit(["a1", "a3", "b2", "b3"])
    r2_all, pred = fit(["a1", "a3", "b2", "b3", "a2", "b1"])
    return dict(curve=curve.name, r2_sym=r2_sym, r2_asym=r2_asym,
                r2_four=r2_ab, r2_six=r2_all,
                rho1=_rho1(rz), rho1_after=_rho1(rz - pred))


# ---------------------------------------------------------------------------
# C. 跨曲线共享
# ---------------------------------------------------------------------------
def shared_discrepancy(curves, fits: dict, u_grid: np.ndarray) -> list[dict]:
    grid = {}
    for c in curves:
        rec = fits[f"{c.name}|M4_asym"]
        u = _u_of(c, rec)
        _, r = _std_resid(c, rec)
        o = np.argsort(u)
        grid[c.name] = np.interp(u_grid, u[o], r[o])

    names = list(grid)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append(dict(a=names[i], b=names[j],
                              corr=_corr(grid[names[i]], grid[names[j]])))

    loo = []
    for k in names:
        others = [grid[j] for j in names if j != k]
        if not others:
            continue
        f = np.mean(others, axis=0)
        X = np.column_stack([np.ones_like(f), f])
        co, *_ = np.linalg.lstsq(X, grid[k], rcond=None)
        pred = X @ co
        r2 = 1.0 - np.sum((grid[k] - pred) ** 2) / np.sum((grid[k] - grid[k].mean()) ** 2)
        loo.append(dict(curve=k, r2=float(r2), rho1=_rho1(grid[k]),
                        rho1_after=_rho1(grid[k] - pred)))
    return pairs, loo


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "real")
    ap.add_argument("--fits", type=Path,
                    default=ROOT / "data" / "real" / "fit_results" / "fits.json")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    curves = F.load_curves(args.data)
    fits = json.loads(args.fits.read_text(encoding="utf-8"))
    result: dict = {"basis": [], "harmonics": [], "shared": [], "loo": []}

    print("=" * 100)
    print("A. 单基相关：残差与物理上说得通的系统误差基（B 标定 / 幅度）")
    print("=" * 100)
    print(f"{'curve':34s} {'N':>4s} {'r(dM)':>6s} {'r(BdM)':>7s} {'r(env)':>7s} {'r(M)':>6s}")
    for c in curves:
        row = basis_correlations(c, fits[f"{c.name}|M4_asym"])
        result["basis"].append(row)
        print(f"{row['curve']:34s} {row['N']:4d} {row['corr_dM']:6.2f} "
              f"{row['corr_BdM']:7.2f} {row['corr_env']:7.2f} {row['corr_M']:6.2f}")

    print("\n" + "=" * 100)
    print("B. 谐波子空间：r 能被 {a1,a3,b2,b3} 的解释比例（R²）与扣除后的 ρ₁")
    print("=" * 100)
    print(f"{'curve':34s} {'R2sym':>6s} {'R2asym':>7s} {'R2(4)':>6s} {'R2(6)':>6s} {'rho1':>5s} {'after':>6s}")
    for c in curves:
        row = harmonic_subspace(c, fits[f"{c.name}|M4_asym"])
        result["harmonics"].append(row)
        print(f"{row['curve']:34s} {row['r2_sym']:6.2f} {row['r2_asym']:7.2f} "
              f"{row['r2_four']:6.2f} {row['r2_six']:6.2f} {row['rho1']:5.2f} {row['rho1_after']:6.2f}")

    print("\n" + "=" * 100)
    print("C. 跨曲线共享：同一论文的曲线在 u 空间的残差相关 + 留一预测")
    print("=" * 100)
    for paper in sorted({c.paper for c in curves}):
        group = [c for c in curves if c.paper == paper]
        if len(group) < 2:
            continue
        ug = np.linspace(0.35, 11.8, 160) if paper == "ghatak2018" \
            else np.linspace(max(0.2, min(_u_of(c, fits[f"{c.name}|M4_asym"]).min() for c in group)),
                             min(4.5, max(_u_of(c, fits[f"{c.name}|M4_asym"]).max() for c in group)), 120)
        pairs, loo = shared_discrepancy(group, fits, ug)
        result["shared"] += [dict(paper=paper, **p) for p in pairs]
        result["loo"] += [dict(paper=paper, **r) for r in loo]
        print(f"\n[{paper}] u ∈ [{ug[0]:.2f}, {ug[-1]:.2f}]")
        for p in pairs:
            print(f"  {p['a'].split(':')[-1]:20s} vs {p['b'].split(':')[-1]:20s} corr={p['corr']:+.2f}")
        for r in loo:
            print(f"  LOO {r['curve'].split(':')[-1]:20s} R2={r['r2']:.2f}  "
                  f"rho1 {r['rho1']:.2f} -> {r['rho1_after']:.2f}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n写出 {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
