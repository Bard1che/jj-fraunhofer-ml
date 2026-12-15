"""固定 B 轴数据集生成（T-C 用，v1.2-tc）。

M5 审计发现：原 T-C 输入以固定 u 网格存储，B 轴范围 ∝ 1/W，模型可直接
从 B 轴幅度读出 W（打乱曲线通道后预测不变）。这里改为固定 B 范围，
逐样本按 u = B·W·d_eff/Φ0 用高精度正演计算 I_c(B)，并注入与 v1.1 相同的
噪声（乘性 + 基线 + B 轴标定）。

输出 schema：
    B (N_B,) float32  [mT]
    Ic (n, N_B)      含噪曲线
    Ic_clean (n, N_B)
    rho (n, 64)      剖面标签（供审计/复算）
    meta/{W, shape_id, j_family, split, slope, noise_params, d_eff}
    attrs: version="1.2-tc", representation="fixed_B", ...
"""

from __future__ import annotations

import time
from pathlib import Path

import h5py
import numpy as np

from ..physics.constants import PHI0
from ..physics.forward import ic_curve_fine

__all__ = ["generate_fixed_b_dataset"]


def generate_fixed_b_dataset(
    source_path: str,
    output_path: str,
    B_max_mT: float = 150.0,
    n_points: int = 2049,
    noise_cfg: dict | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> str:
    noise_cfg = dict(noise_cfg or {})
    sigma_range = noise_cfg.get("sigma_mult_range", [0.005, 0.05])
    offset_frac = float(noise_cfg.get("offset_frac", 0.02))
    scale_range = noise_cfg.get("B_scale_range", [0.98, 1.02])
    beta_frac_range = float(noise_cfg.get("B_offset_frac_of_period", 0.05))

    with h5py.File(source_path, "r") as f:
        rho = f["rho"][:].astype(np.float64)
        W = f["meta/W"][:].astype(np.float64)
        shape = f["meta/shape_id"][:]
        family = f["meta/j_family"][:]
        split = f["meta/split"][:]
        slope = f["meta/slope"][:].astype(np.float32)
        d_eff = float(f["meta/d_eff"][()])
        source_version = str(f.attrs.get("version", "?"))

    n = rho.shape[0]
    B = np.linspace(-float(B_max_mT), float(B_max_mT), int(n_points))
    v = np.linspace(-0.5, 0.5, rho.shape[1])
    rng = np.random.default_rng(int(seed))

    clean = np.empty((n, n_points), dtype=np.float32)
    noisy = np.empty((n, n_points), dtype=np.float32)
    noise = np.zeros((n, 4), dtype=np.float32)
    t0 = time.perf_counter()
    for i in range(n):
        u_curve = (B * 1e-3) * (W[i] * d_eff / PHI0)
        ic = ic_curve_fine(u_curve, rho[i], v)
        clean[i] = ic

        b0 = PHI0 / (W[i] * d_eff) * 1000.0
        sigma = float(rng.uniform(*sigma_range))
        offset = float(rng.uniform(-offset_frac, offset_frac))
        alpha = float(rng.uniform(*scale_range))
        beta_frac = float(rng.uniform(-beta_frac_range, beta_frac_range))
        warped = np.interp((B - beta_frac * b0) / alpha, B, ic)
        ic_noisy = warped * (1.0 + sigma * rng.standard_normal(n_points)) + offset
        noisy[i] = np.clip(ic_noisy, 0.0, None)
        noise[i] = [sigma, offset, alpha, beta_frac]
        if verbose and (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)
    elapsed = time.perf_counter() - t0

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    compression = {"compression": "gzip", "compression_opts": 4}
    with h5py.File(out, "w") as f:
        f.create_dataset("B", data=B.astype(np.float32), **compression)
        f.create_dataset("Ic", data=noisy, **compression)
        f.create_dataset("Ic_clean", data=clean, **compression)
        f.create_dataset("rho", data=rho.astype(np.float32), **compression)
        meta = f.create_group("meta")
        meta.create_dataset("W", data=W.astype(np.float32))
        meta.create_dataset("shape_id", data=shape)
        meta.create_dataset("j_family", data=family)
        meta.create_dataset("split", data=split)
        meta.create_dataset("slope", data=slope)
        meta.create_dataset("noise_params", data=noise)
        meta.create_dataset("d_eff", data=np.float64(d_eff))
        f.attrs.update(
            version="1.2-tc",
            source=str(source_path),
            source_version=source_version,
            B_max_mT=float(B_max_mT),
            n_points=int(n_points),
            seed=int(seed),
            generation_seconds=round(elapsed, 1),
            representation="fixed_B",
        )
    return str(out)
