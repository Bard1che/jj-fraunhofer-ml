"""M14c 报告图：单曲线扩展（Suominen/Kim）+ 真实残差结构 coverage。

读 `reports/M14c_{suominen,kim,coverage}.json`，不重新拟合。
用法（在 `jj-fraunhofer-ml/` 下）::

    & .\\.venv\\Scripts\\python scripts\\make_figs_m14c.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fit_hierarchical as H  # noqa: E402
import fit_real_data as F  # noqa: E402


def _load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    dk = _load(ROOT / "reports" / "M14c_kim.json")
    ds = _load(ROOT / "reports" / "M14c_suominen.json")
    dc = _load(ROOT / "reports" / "M14c_coverage.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4))

    # A. Kim Ic−：原始点、被去掉的数字化缺陷点、T1 拟合
    ax = axes[0, 0]
    raw = [c for c in F.load_curves(ROOT / "data" / "real")
           if c.name.endswith("Icminus")][0]
    Bm = raw.B_m * 1e3
    y_all = raw.Ic_A / raw.peak
    removed = np.asarray(dk["cleaning"][0]["removed_B_mT_and_y"], float) if dk["cleaning"] else np.zeros((0, 2))
    is_rm = np.zeros(raw.N, dtype=bool)
    for b, y in removed:
        is_rm |= (np.abs(Bm - b) < 0.06) & (np.abs(y_all - y) < 1e-3)
    ax.scatter(Bm[~is_rm], y_all[~is_rm], s=7, color="#4c72b0", alpha=0.7,
               label=f"保留 {int((~is_rm).sum())} 点")
    if removed.size:
        ax.scatter(removed[:, 0], removed[:, 1], s=45, color="#d62728", marker="x",
                   label=f"去掉 {len(removed)} 个缺陷点")
    block = H.load_block("kim2025", n_grid=dk["n_grid"])
    p1 = H.unpack(np.asarray(dk["tiers"]["T1"]["x"], float), 1, "T1")
    diag = block.diagnostics(p1, "T1")
    ms = block.models(p1)[0]
    pred = diag["a_hat"][0] * ms + np.asarray(diag["pred_disc"][0])
    ax.plot(block.curves[0].B_m * 1e3, pred, "k-", lw=1.2,
            label=f"T1 拟合（theta={dk['tiers']['T1']['params']['theta_nm']:.0f} nm）")
    ax.set_xlabel("B [mT]")
    ax.set_ylabel("|Ic| / I_peak")
    ax.set_title("A. Kim Ic−：数字化缺陷点清理与单 GP 拟合")
    ax.legend(fontsize=7, loc="upper right")

    # B. Suominen：T0 / T1 残差（u 空间）
    ax = axes[0, 1]
    bs = H.load_block("suominen2017", n_grid=ds["n_grid"])
    p0 = H.unpack(np.asarray(ds["tiers"]["T0"]["x"], float), 1, "T0")
    p1 = H.unpack(np.asarray(ds["tiers"]["T1"]["x"], float), 1, "T1")
    d0 = bs.diagnostics(p0, "T0")
    d1 = bs.diagnostics(p1, "T1")
    scale = bs.deviation_scale(bs.theta_nm(p1))
    u = bs.curves[0].B_m / scale
    r0 = bs.y[0] - d0["a_hat"][0] * bs.models(p0)[0]
    r1 = bs.y[0] - d1["a_hat"][0] * bs.models(p1)[0] - np.asarray(d1["pred_disc"][0])
    ax.plot(u, r0, color="#999999", lw=1.0, label="T0 残差")
    ax.plot(u, r1, color="#4c72b0", lw=1.2, label="T1 条件残差")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("u = B·W·theta/Φ0")
    ax.set_ylabel("残差 / I_peak")
    ax.set_title(f"B. Suominen：theta={ds['tiers']['T1']['params']['theta_nm']:.0f} nm"
                 f"（M10: 1289 nm；N=81 过拟合）")
    ax.legend(fontsize=8)

    # C. coverage：每个模拟的 z
    ax = axes[1, 0]
    z2 = np.asarray(dc["t2"]["z"], float)
    z0 = np.asarray(dc["t0"]["z"], float)
    ax.axhspan(-1, 1, color="green", alpha=0.12, label="±1σ")
    ax.axhspan(-2, -1, color="green", alpha=0.05)
    ax.axhspan(1, 2, color="green", alpha=0.05)
    ax.axhline(0, color="k", lw=0.5)
    ax.scatter(np.arange(z0.size), np.clip(z0, -8, 8), s=26, color="#999999",
               label=f"T0 无失配（rms z={dc['t0']['rms_z']:.2f}）")
    ax.scatter(np.arange(z2.size) + 0.15, z2, s=30, color="#4c72b0",
               label=f"T2 分层失配（rms z={dc['t2']['rms_z']:.2f}）")
    ax.set_xlabel("模拟编号")
    ax.set_ylabel("z = (theta_hat−theta*)/σ_theta")
    ax.set_title("C. 合成 coverage：T2 vs T0")
    ax.legend(fontsize=8, loc="upper left")

    # D. T2 z 分布 vs 名义正态
    ax = axes[1, 1]
    bins = np.linspace(-3.5, 3.5, 14)
    ax.hist(z2, bins=bins, density=True, color="#4c72b0", alpha=0.65,
            label=f"T2：|z|<1 {dc['t2']['cover_1sigma'] * 100:.0f} %，"
                  f"|z|<2 {dc['t2']['cover_2sigma'] * 100:.0f} %")
    xs = np.linspace(-3.5, 3.5, 200)
    ax.plot(xs, np.exp(-0.5 * xs ** 2) / np.sqrt(2 * np.pi), "k--", lw=1.2,
            label="名义 N(0,1)（|z|<1 68 %，|z|<2 95 %）")
    ax.set_xlabel("z")
    ax.set_ylabel("概率密度")
    ax.set_title("D. T2 的 z 分布：1σ 校准、2σ 尾巴偏窄")
    ax.legend(fontsize=8)

    fig.suptitle(f"M14c 单曲线扩展（Suominen/Kim）与真实残差结构 coverage"
                 f"（{dc['n_sims']} 次模拟，theta*={dc['theta_true_nm']:.1f} nm）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = ROOT / "reports" / "figs" / "M14c_extension_coverage.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=125)
    plt.close(fig)
    print(f"写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
