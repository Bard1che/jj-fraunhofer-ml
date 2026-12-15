"""M14c 第 4 步：用 Ghatak T2 拟合出的**真实失配结构**做合成 coverage 验证。

做法（M14 §6 实施计划第 4 步）
------------------------------
M14b 在 Ghatak 4 条曲线上得到 T2 的失配后验均值 `f̂(u)+ĝ_c(u)` 与物理参数
`θ*=532.3 nm, a2_c*, b1_c*, a_c*`、白噪声 `σ_c = sqrt(σ_dd,c² + jitter_c²)`。
本脚本把 `f̂+ĝ` 当作**真值失配函数**，重采样同规模的合成数据：

    y_c = a_c*·m_c(θ*, a2_c*, b1_c*) + [f̂+ĝ]_c + σ_c·N(0,1)

对每个实现用**同一套经验贝叶斯超参**重拟合 T2，得到 `θ̂` 与其 Laplace `σ_θ`，
统计标准化误差 `z = (θ̂ − θ*)/σ_θ` 的覆盖。对照：同样数据上 T0（无失配）的 z
——它把强相关的失配当白噪声，按 M13 的经验应该严重过信（|z|≫1）。

判据（M14 §6）：`|z|<1` 的比例应在 0.6–0.75（名义 0.68），`|z|<2` 接近 0.95。

用法（在 `jj-fraunhofer-ml/` 下）::

    & .\\.venv\\Scripts\\python scripts\\coverage_hierarchical.py              # 12 次，~8 min
    & .\\.venv\\Scripts\\python scripts\\coverage_hierarchical.py --n-sims 4    # 冒烟
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fit_hierarchical as H  # noqa: E402
import fit_real_data as F  # noqa: E402


def _build_sim_block(block: H.BlockData, p2: dict, diag: dict,
                     rng: np.random.Generator, n_grid: int) -> H.BlockData:
    """按 T2 的失配后验均值 + 白噪声重采样一个合成 block。"""
    n = block.n_curves
    disc = [np.asarray(diag["pred_disc"][c], float) for c in range(n)]
    a_hat = np.asarray(diag["a_hat"], float)
    jitter = np.exp(np.asarray(p2["log_jitter"], float))
    sigma = [np.sqrt(block.s_noise[c] ** 2 + jitter[c] ** 2) for c in range(n)]
    ms = block.models(p2)
    curves = []
    for c in range(n):
        y = a_hat[c] * ms[c] + disc[c] + sigma[c] * rng.standard_normal(block.N[c])
        orig = block.curves[c]
        curves.append(F.Curve(
            name=f"sim{c}_{orig.name.split(':')[-1]}", paper=orig.paper,
            B_m=orig.B_m.copy(), Ic_A=block.peaks[c] * y,
            sigma_A=orig.sigma_A.copy(), device=dict(orig.device),
            meta=dict(orig.meta)))
    return H.BlockData(curves=curves, n_grid=n_grid, noise="digit",
                       s_noise_override=[sigma[c] for c in range(n)])


def run_coverage(probe: Path, n_sims: int = 12, n_grid: int | None = None,
                 seed: int = 0, out: Path | None = None) -> dict:
    probe_d = json.loads(Path(probe).read_text(encoding="utf-8"))
    t2 = probe_d["tiers"]["T2"]
    x_all = np.asarray(t2["x"], float)
    fixed = dict(t2["fixed_hyper"])
    n_curves = int(probe_d["n_curves"])
    n_grid = int(n_grid or probe_d["n_grid"])
    block = H.load_block(probe_d["paper"], n_grid=n_grid)
    p2 = H.unpack(x_all, n_curves, "T2")
    theta_true_nm = float(np.exp(p2["ln_theta"]) * 1e9)
    x_phys = x_all[:1 + 3 * n_curves]
    diag = block.diagnostics(p2, "T2")
    print(f"=== coverage: truth θ*={theta_true_nm:.1f} nm, n_sims={n_sims}, "
          f"M={block.B_nodes.size}, 白噪声={probe_d['noise']}")

    sims = []
    t_start = time.time()
    for s in range(n_sims):
        rng = np.random.default_rng(seed + 1000 * s)
        sim_block = _build_sim_block(block, p2, diag, rng, block.B_nodes.size)
        row: dict = dict(sim=s, seed=seed + 1000 * s)
        for tier in ("T2", "T0"):
            t0 = time.time()
            r = H.fit_tier(sim_block, tier, starts=[x_phys],
                           fixed_hyper=(fixed if tier == "T2" else None),
                           maxiter=300, maxfun=3000, hessian=True, verbose=False)
            th = float(r["params"]["theta_nm"])
            sig = float(r.get("sigma_theta_nm", float("nan")))
            row[tier] = dict(theta_nm=th, sigma_theta_nm=sig,
                             z=(th - theta_true_nm) / sig if sig > 0 else float("nan"),
                             chi2_dof=float(r["diagnostics"].get("chi2_dof", np.nan)),
                             seconds=float(time.time() - t0))
        sims.append(row)
        print(f"  sim {s + 1:2d}/{n_sims}: T2 θ̂={row['T2']['theta_nm']:7.1f} "
              f"σ={row['T2']['sigma_theta_nm']:5.2f} z={row['T2']['z']:+.2f}  |  "
              f"T0 z={row['T0']['z']:+.2f}  ({time.time() - t_start:.0f}s)")

    def _summary(key: str) -> dict:
        z = np.asarray([r[key]["z"] for r in sims], float)
        z = z[np.isfinite(z)]
        return dict(n=int(z.size), mean_z=float(np.mean(z)) if z.size else None,
                    rms_z=float(np.sqrt(np.mean(z ** 2))) if z.size else None,
                    cover_1sigma=float(np.mean(np.abs(z) < 1.0)) if z.size else None,
                    cover_2sigma=float(np.mean(np.abs(z) < 2.0)) if z.size else None,
                    z=[float(v) for v in z])

    result = dict(probe=str(probe), paper=probe_d["paper"], n_sims=n_sims,
                  n_grid=block.B_nodes.size, noise=probe_d["noise"],
                  theta_true_nm=theta_true_nm,
                  t2=_summary("T2"), t0=_summary("T0"),
                  sims=sims, seconds=float(time.time() - t_start))
    print("\n覆盖率（名义 |z|<1 = 68 %, |z|<2 = 95 %）：")
    for key, name in (("t2", "T2 分层失配（主）"), ("t0", "T0 无失配（对照）")):
        s = result[key]
        print(f"  {name:22s}: mean_z={s['mean_z']:+.2f}  rms_z={s['rms_z']:.2f}  "
              f"|z|<1: {s['cover_1sigma'] * 100:.0f} %  |z|<2: {s['cover_2sigma'] * 100:.0f} %")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n写出 {out}")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=Path,
                    default=ROOT / "reports" / "M14b_hierarchical_probe.json")
    ap.add_argument("--n-sims", type=int, default=12)
    ap.add_argument("--n-grid", type=int, default=None,
                    help="重采样/重拟合的网格结点数（默认与 probe 一致）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "M14c_coverage.json")
    args = ap.parse_args(argv)
    run_coverage(args.probe, n_sims=args.n_sims, n_grid=args.n_grid,
                 seed=args.seed, out=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
