"""现实性 holdout 主生成流程（M8）。

与 `generate.py` / `generate_v2.py` 的差别：
- 几何与剖面来自 `data.realistic_prior`（现实器件库 / 非对称族），不再只有 4 类理想形状；
- 噪声可以是 `ideal`（与 v1.1 训练数据完全一致）或 `proxy`（测量代理：V(I) 电压判据）；
- 正演可以是 v1 或 v2（v2 用自己的 u₂ 坐标，λ = L_s/W 来自现实几何）；
- 每个 tier 单独一个文件，`split` 全为 2（test），因为 holdout 只用于评估。

HDF5 与现有工具链兼容（`load_task_dataset` 能直接读），额外字段：
    meta/geom_id (0..4)  meta/L_j  meta/L_s  meta/corner_frac  meta/W_over_L
    meta/d_eff_true      meta/L_over_W（仅 v2）  meta/cooldown_id  meta/meas_params
attrs 记录 tier 与四个选择（geometry/profile/noise/forward），便于追溯。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ..physics.constants import D_EFF_DEFAULT
from ..physics.forward import forward_sample, trapz_weights
from ..physics.forward_v2 import forward_sample_v2
from .generate import _git_hash
from .noise import apply_noise
from .realistic_prior import (
    draw_cooldowns,
    measurement_proxy,
    sample_geometry,
    sample_profiles,
)

__all__ = ["generate_reality_holdout", "summarize_reality"]

_DATASET_VERSION = "0.9-reality"
_LAMBDA_L_AL = 16e-9  # m，Al 电极（见 configs/devices.yaml materials.al）


def _grid(cfg: dict[str, Any], n_points: int) -> np.ndarray:
    g = cfg.get("grid", {})
    return np.linspace(float(g.get("u_min", -8.0)), float(g.get("u_max", 8.0)), int(n_points))


def generate_reality_holdout(
    cfg: dict[str, Any],
    tier_name: str,
    n_samples: int | None = None,
    output: str | None = None,
    seed: int | None = None,
) -> str:
    """生成一个现实性 holdout tier，返回输出路径。"""
    if tier_name not in cfg["tiers"]:
        raise KeyError(f"未知 tier: {tier_name}（可选 {sorted(cfg['tiers'])}）")
    tier = cfg["tiers"][tier_name]
    geo_name = str(tier["geometry"])
    prof_name = str(tier["profile"])
    noise_name = str(tier["noise"])
    forward_name = str(tier.get("forward", "v1"))

    geo_cfg = cfg["geometry"][geo_name]
    prof_cfg = dict(cfg["profile"][prof_name])
    noise_cfg = dict(cfg["noise"][noise_name])
    fwd_cfg = cfg["forward"]

    n = int(n_samples if n_samples is not None else cfg.get("n_samples", 1000))
    n_points = int(cfg.get("grid", {}).get("n_points", 257))
    n_rho = int(cfg.get("rho_grid", {}).get("n_points", 64))
    seed_value = int(seed if seed is not None else cfg.get("seed", 0))
    rng = np.random.default_rng(seed_value)

    grid = _grid(cfg, n_points)
    geo = sample_geometry(n, geo_cfg, rng)
    prof = sample_profiles(geo["shape"], prof_cfg, fwd_cfg, rng)
    # 圆角/宽长比是几何量，但 _shape_profile 从 j_params 里读，故合并进去
    for i in range(n):
        jp = prof["j_params_list"][i]
        if geo["shape"][i] == "rounded_rect":
            jp["corner_frac"] = float(geo["corner_frac"][i])
            jp["W_over_L"] = float(geo["W_over_L"][i])

    use_proxy = noise_name == "proxy"
    if use_proxy:
        alpha, beta_u, cooldown_id = draw_cooldowns(n, noise_cfg, rng)
    else:
        alpha = beta_u = np.zeros(n)
        cooldown_id = np.zeros(n, dtype=np.int32)

    ic_all = np.zeros((n, grid.size), dtype=np.float32)
    clean_all = np.zeros((n, grid.size), dtype=np.float32)
    rho_all = np.zeros((n, n_rho), dtype=np.float32)
    noise_all = np.zeros((n, 5), dtype=np.float32)
    meas_all = np.zeros((n, 3), dtype=np.float32)
    b_per_u2 = np.zeros(n, dtype=np.float32)

    t0 = time.perf_counter()
    for i in range(n):
        shape = geo["shape"][i]
        jp = prof["j_params_list"][i]
        if forward_name == "v2":
            ic, rho, v_grid, b1 = forward_sample_v2(
                shape, float(geo["W"][i]), float(geo["L_over_W"][i]), jp, grid, n_rho=n_rho
            )
            b_per_u2[i] = b1 * 1e3
        elif forward_name == "v1":
            ic, rho, v_grid = forward_sample(
                shape, float(geo["W"][i]), jp, grid, d_eff=D_EFF_DEFAULT, n_rho=n_rho
            )
        else:
            raise ValueError(f"未知正演: {forward_name!r}")

        if use_proxy:
            ic_noisy, nparams = measurement_proxy(
                ic, grid, noise_cfg, rng, float(alpha[i]), float(beta_u[i])
            )
            meas_all[i] = [noise_cfg["I_noise_frac"][0], 0.0, float(alpha[i])]
        else:
            ic_noisy, nparams = apply_noise(ic, grid, noise_cfg, rng)
        clean_all[i] = ic
        ic_all[i] = ic_noisy
        rho_all[i] = rho
        noise_all[i] = nparams

        if (i + 1) % 500 == 0:
            print(f"  {tier_name}: {i + 1}/{n} ({time.perf_counter() - t0:.1f}s)", flush=True)
    elapsed = time.perf_counter() - t0

    v_grid = np.linspace(-0.5, 0.5, n_rho)
    wq = trapz_weights(v_grid)
    d_eff_true = geo["L_j"] + 2.0 * _LAMBDA_L_AL

    out_path = Path(output or (Path(cfg.get("output_dir", "data/reality")) / f"{tier_name}.h5"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    compression = {"compression": "gzip", "compression_opts": 4}
    with h5py.File(out_path, "w") as f:
        f.create_dataset("u", data=np.tile(grid.astype(np.float32), (n, 1)), **compression)
        f.create_dataset("Ic", data=ic_all, **compression)
        f.create_dataset("Ic_clean", data=clean_all, **compression)
        f.create_dataset("rho", data=rho_all, **compression)
        meta = f.create_group("meta")
        meta.create_dataset("shape_id", data=geo["shape_id"])
        meta.create_dataset("geom_id", data=geo["geom_id"])
        meta.create_dataset("W", data=geo["W"].astype(np.float32))
        meta.create_dataset("L_j", data=geo["L_j"].astype(np.float32))
        meta.create_dataset("L_s", data=geo["L_s"].astype(np.float32))
        meta.create_dataset("corner_frac", data=geo["corner_frac"].astype(np.float32))
        meta.create_dataset("W_over_L", data=geo["W_over_L"].astype(np.float32))
        meta.create_dataset("d_eff", data=np.float64(D_EFF_DEFAULT))
        meta.create_dataset("d_eff_true", data=d_eff_true.astype(np.float32))
        meta.create_dataset("j_family", data=prof["family"])
        meta.create_dataset("j_params", data=prof["j_params_matrix"])
        meta.create_dataset("slope", data=prof["slope"].astype(np.float32))
        meta.create_dataset("noise_params", data=noise_all)
        meta.create_dataset("meas_params", data=meas_all)
        meta.create_dataset("cooldown_id", data=cooldown_id)
        meta.create_dataset("split", data=np.full(n, 2, dtype=np.uint8))
        if forward_name == "v2":
            meta.create_dataset("L_over_W", data=geo["L_over_W"].astype(np.float32))
            meta.create_dataset("b_per_u2_mT", data=b_per_u2)
        f.attrs.update(
            version=str(cfg.get("version", _DATASET_VERSION)),
            tier=tier_name,
            geometry=geo_name,
            profile=prof_name,
            noise=noise_name,
            forward_model="clem2010" if forward_name == "v2" else "v1",
            seed=seed_value,
            git_hash=_git_hash(),
            n_samples=n,
            u_grid_spec=f"linspace({grid[0]},{grid[-1]},{grid.size})",
            rho_grid_spec=f"linspace(-0.5,0.5,{n_rho})",
            generator="jjml.data.generate_reality",
            j_params_layout=(
                "fourier/linear:[K,a1,b1,..,a8,b8];"
                "gmm:[M,A1..A4,m1..m4,s1..s4,0,0,0,0]"
            ),
            split_note="holdout：全部样本 split=2（只用于评估，不训练）",
            d_eff_note=(
                "meta/d_eff 为 v1 工具链兼容标量；meta/d_eff_true = L_j + 2λ_Al(16 nm) "
                "才是该样本的垂直场磁厚度。v1 归一化曲线不使用 d_eff。"
            ),
            shape_note=(
                "meta/shape_id 是模型输入用的版图类别（rounded_rect→0）；"
                "meta/geom_id 是几何真值（4=rounded_rect）"
            ),
            generation_seconds=round(elapsed, 2),
        )
    return str(out_path)


def summarize_reality(path: str) -> dict[str, Any]:
    """数值摘要（供 QC 与报告）。"""
    p = Path(path)
    with h5py.File(p, "r") as f:
        ic = f["Ic"][:]
        clean = f["Ic_clean"][:]
        rho = f["rho"][:]
        geom = f["meta/geom_id"][:]
        w_um = f["meta/W"][:] * 1e6
        attrs = dict(f.attrs)
    v = np.linspace(-0.5, 0.5, rho.shape[1])
    wq = trapz_weights(v)
    asym = np.linalg.norm(rho - rho[:, ::-1], axis=1) / np.maximum(np.linalg.norm(rho, axis=1), 1e-12)
    return {
        "path": str(p.resolve()),
        "file_mb": round(p.stat().st_size / 1e6, 2),
        "tier": str(attrs.get("tier")),
        "geometry": str(attrs.get("geometry")),
        "profile": str(attrs.get("profile")),
        "noise": str(attrs.get("noise")),
        "forward_model": str(attrs.get("forward_model")),
        "n_samples": int(ic.shape[0]),
        "geom_counts": {str(int(k)): int((geom == k).sum()) for k in np.unique(geom)},
        "W_um_range": [round(float(w_um.min()), 3), round(float(w_um.max()), 3)],
        "W_um_median": round(float(np.median(w_um)), 3),
        "min_Ic": float(ic.min()),
        "min_Ic_clean": float(clean.min()),
        "max_abs_rho_integral_error": float(np.max(np.abs(rho @ wq - 1.0))),
        "asymmetry_median": float(np.median(asym)),
        "asymmetry_p90": float(np.percentile(asym, 90)),
        "generation_seconds": float(attrs.get("generation_seconds", -1.0)),
    }
