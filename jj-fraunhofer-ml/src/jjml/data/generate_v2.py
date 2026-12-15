"""v2 数据集主生成流程（M6：Clem 2010 有限条带屏蔽修正）。

与 v1 的唯一区别是正演：曲线在 v2 自己的无量纲磁通 u₂ = Δγ(W/2)/π 上采样
（u₂ ∈ [-8, 8]，257 点，与 v1 的 u 网格同范围同分辨率，~8 个瓣），
剖面先验、噪声模型、形状/W 分布都与 v1.1 保持一致，便于"同分布、换物理"比较。

HDF5 schema（v2，其余字段与 v1 相同）
------------------------------------
dataset.h5
├── u                          (N, 257)  float32   v2 无量纲磁通 u₂（全样本共享）
├── Ic                         (N, 257)  float32   含噪归一化临界电流
├── Ic_clean                   (N, 257)  float32   干净曲线（v2 正演，供增强/干净评估）
├── rho                        (N, 64)   float32   剖面标签
├── meta/
│   ├── shape_id               (N,)      uint8
│   ├── W                      (N,)      float32   m
│   ├── L                      (N,)      float32   m   条带长度（v2 新增）
│   ├── L_over_W               (N,)      float32   λ = L/W（v2 的几何参数）
│   ├── b_per_u2_mT            (N,)      float32   单位 u₂ 对应的物理场 [mT]
│   ├── d_eff                  scalar    (v1 工具链兼容，v2 不使用)
│   ├── j_family / j_params / slope / noise_params / split
└── attrs: version="2.0-clem", forward_model="clem2010", u_grid_spec,
          lambda_range, seed, git_hash, generator, ...
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ..physics.constants import PHI0
from ..physics.forward import trapz_weights
from ..physics.forward_v2 import forward_sample_v2
from .generate import _git_hash, _split_indices
from .noise import apply_noise
from .sampling import sample_parameters

__all__ = ["generate_dataset_v2", "summarize_dataset_v2"]

_DATASET_VERSION = "2.0-clem"


def _sample_lambda(
    n_samples: int,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """λ = L/W 对数均匀采样（几何效应在 λ ≳ 2 后饱和，故取 [l_min, l_max]）。

    geometry.L_over_W_fixed 非空时退化为固定值（用于 λ→0 的管道自检）。
    """
    fixed = cfg["geometry"].get("L_over_W_fixed")
    if fixed is not None:
        return np.full(int(n_samples), float(fixed))
    l_min = float(cfg["geometry"]["L_over_W"][0])
    l_max = float(cfg["geometry"]["L_over_W"][1])
    if l_min <= 0 or l_max <= l_min:
        raise ValueError("L_over_W 范围须满足 0 < min < max")
    u = rng.random(int(n_samples))
    return np.exp(np.log(l_min) + u * (np.log(l_max) - np.log(l_min)))


def generate_dataset_v2(cfg: dict[str, Any]) -> str:
    """按配置生成 v2 数据集，返回输出路径。"""
    fwd = cfg["forward"]
    grid = fwd["grid"]
    u2_grid = np.linspace(float(grid["u_min"]), float(grid["u_max"]), int(grid["n_points"]))
    n_rho = int(cfg["rho_grid"]["n_points"])
    n_samples = int(cfg["n_samples"])
    seed = int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)

    params = sample_parameters(n_samples, cfg, rng)
    l_over_w = _sample_lambda(n_samples, cfg, rng)
    W = params["W"]

    u_all = np.tile(u2_grid.astype(np.float32), (n_samples, 1))
    ic_all = np.zeros((n_samples, u2_grid.size), dtype=np.float32)
    clean_all = np.zeros((n_samples, u2_grid.size), dtype=np.float32)
    rho_all = np.zeros((n_samples, n_rho), dtype=np.float32)
    noise_all = np.zeros((n_samples, 5), dtype=np.float32)
    b_per_u2 = np.zeros(n_samples, dtype=np.float32)

    t0 = time.perf_counter()
    for i in range(n_samples):
        ic, rho, _, b1 = forward_sample_v2(
            params["shape"][i],
            float(W[i]),
            float(l_over_w[i]),
            params["j_params_list"][i],
            u2_grid,
            n_rho=n_rho,
        )
        ic_noisy, noise_params = apply_noise(ic, u2_grid, cfg["noise"], rng)
        clean_all[i] = ic
        ic_all[i] = ic_noisy
        rho_all[i] = rho
        noise_all[i] = noise_params
        b_per_u2[i] = b1 * 1e3  # mT
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n_samples} ({time.perf_counter() - t0:.1f}s)", flush=True)
    elapsed = time.perf_counter() - t0

    split = _split_indices(n_samples, cfg, rng)

    out_path = Path(cfg["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    compression = {"compression": "gzip", "compression_opts": 4}
    with h5py.File(out_path, "w") as f:
        f.create_dataset("u", data=u_all, **compression)
        f.create_dataset("Ic", data=ic_all, **compression)
        f.create_dataset("Ic_clean", data=clean_all, **compression)
        f.create_dataset("rho", data=rho_all, **compression)
        meta = f.create_group("meta")
        meta.create_dataset("shape_id", data=params["shape_id"])
        meta.create_dataset("W", data=W.astype(np.float32))
        meta.create_dataset("L", data=(W * l_over_w).astype(np.float32))
        meta.create_dataset("L_over_W", data=l_over_w.astype(np.float32))
        meta.create_dataset("b_per_u2_mT", data=b_per_u2)
        meta.create_dataset("d_eff", data=np.float64(float(fwd["physics"]["d_eff"])))
        meta.create_dataset("j_family", data=params["family"])
        meta.create_dataset("j_params", data=params["j_params_matrix"])
        meta.create_dataset("slope", data=params["slope"].astype(np.float32))
        meta.create_dataset("noise_params", data=noise_all)
        meta.create_dataset("split", data=split)
        f.attrs.update(
            version=str(cfg.get("version", _DATASET_VERSION)),
            forward_model="clem2010",
            seed=seed,
            git_hash=_git_hash(),
            u_grid_spec=f"linspace({grid['u_min']},{grid['u_max']},{grid['n_points']})",
            rho_grid_spec=f"linspace(-0.5,0.5,{n_rho})",
            generator="jjml.data.generate_v2",
            j_params_layout="fourier:[K,a1,b1,..,a8,b8];gmm:[M,A1..A4,m1..m4,s1..s4,0,0,0,0]",
            noise_enabled=bool(cfg["noise"].get("enabled", True)),
            symmetry=str(cfg.get("symmetry", "none")),
            lambda_range=f"[{cfg['geometry']['L_over_W'][0]},{cfg['geometry']['L_over_W'][1]}]",
            d_eff_note="v2 不使用 d_eff：磁通标度为 B·W²/Φ0（Clem 2010）；该字段仅为 v1 工具链兼容保留",
            generation_seconds=round(elapsed, 1),
        )
    return str(out_path)


def summarize_dataset_v2(path: str) -> dict[str, Any]:
    """v2 数据集数值摘要（供 QC 报告与脚本输出）。"""
    p = Path(path)
    with h5py.File(p, "r") as f:
        ic = f["Ic"][:]
        clean = f["Ic_clean"][:]
        rho = f["rho"][:]
        split = f["meta/split"][:]
        shape_id = f["meta/shape_id"][:]
        w_um = f["meta/W"][:] * 1e6
        lam = f["meta/L_over_W"][:]
        b1 = f["meta/b_per_u2_mT"][:]
        attrs = dict(f.attrs)
    v = np.linspace(-0.5, 0.5, rho.shape[1])
    w = trapz_weights(v)
    ic0 = clean[:, clean.shape[1] // 2]  # u₂ = 0 处应恒为 1
    return {
        "path": str(p.resolve()),
        "file_mb": round(p.stat().st_size / 1e6, 2),
        "version": str(attrs.get("version", "?")),
        "n_samples": int(ic.shape[0]),
        "split": {
            "train": int((split == 0).sum()),
            "val": int((split == 1).sum()),
            "test": int((split == 2).sum()),
        },
        "shapes": {str(int(k)): int((shape_id == k).sum()) for k in np.unique(shape_id)},
        "W_um_range": [round(float(w_um.min()), 3), round(float(w_um.max()), 3)],
        "L_over_W_range": [round(float(lam.min()), 3), round(float(lam.max()), 3)],
        "b_per_u2_mT_range": [round(float(b1.min()), 4), round(float(b1.max()), 4)],
        "min_Ic": float(ic.min()),
        "min_Ic_clean": float(clean.min()),
        "max_dev_ic_clean_at_u2_0": float(np.max(np.abs(ic0 - 1.0))),
        "max_abs_rho_integral_error": float(np.max(np.abs(rho @ w - 1.0))),
        "generation_seconds": float(attrs.get("generation_seconds", -1.0)),
    }
