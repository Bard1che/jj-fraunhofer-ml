"""数据集主生成流程。对应 PLAN_v2.md §3。

HDF5 schema（v1，含两处相对 PLAN 的增补：meta/slope、meta/noise_params）
-------------------------------------------------------------------------
dataset.h5
├── u                          (N, 257)  float32   无量纲磁通网格（全样本共享）
├── Ic                         (N, 257)  float32   含噪归一化临界电流
├── rho                        (N, 64)   float32   归一化剖面标签（T-A 目标）
├── meta/
│   ├── shape_id               (N,)      uint8     0=rect 1=ellipse 2=diamond 3=trapezoid
│   ├── W                      (N,)      float32   m
│   ├── d_eff                  scalar    float64   1e-7 m（v1 固定）
│   ├── j_family               (N,)      uint8     0=fourier 1=gmm
│   ├── j_params               (N, 17)   float32   布局见 data.sampling 文档
│   ├── slope                  (N,)      float32   梯形斜坡（非梯形为 0）
│   ├── noise_params           (N, 5)    float32   sigma/offset/alpha/beta/asym
│   └── split                  (N,)      uint8     0/1/2 = train/val/test
└── attrs: version, seed, git_hash, u_grid_spec, rho_grid_spec, generator,
          j_params_layout, noise_enabled

用法：cfg 为 dataset 配置字典，并须已注入 cfg["forward"]（正演配置内容）。
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ..physics.constants import N_RHO
from ..physics.forward import forward_sample, trapz_weights
from .noise import apply_noise
from .sampling import sample_parameters

__all__ = ["generate_dataset", "summarize_dataset"]

_DATASET_VERSION = "1.0"


def _git_hash() -> str:
    repo_root = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=repo_root,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "no-git"
    if out.returncode != 0 or not out.stdout.strip():
        return "no-commit"
    return out.stdout.strip()


def _split_indices(n_samples: int, cfg: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    fractions = cfg["split"]
    keys = ("train", "val", "test")
    frac = np.array([float(fractions[k]) for k in keys], dtype=float)
    if not np.isclose(frac.sum(), 1.0, atol=1e-6):
        raise ValueError("split 比例之和须为 1")
    counts = np.floor(frac * n_samples).astype(int)
    remainder = int(n_samples - counts.sum())
    if remainder > 0:
        counts[np.argmax(frac)] += remainder
    perm = rng.permutation(n_samples)
    split = np.empty(n_samples, dtype=np.uint8)
    start = 0
    for value, count in enumerate(counts):
        split[perm[start : start + count]] = value
        start += int(count)
    return split


def generate_dataset(cfg: dict[str, Any]) -> str:
    """按配置生成完整 HDF5 数据集，返回输出路径。"""
    fwd = cfg["forward"]
    grid = fwd["grid"]
    u_grid = np.linspace(float(grid["u_min"]), float(grid["u_max"]), int(grid["n_points"]))
    d_eff = float(fwd["physics"]["d_eff"])
    n_rho = int(cfg["rho_grid"]["n_points"])
    n_samples = int(cfg["n_samples"])
    seed = int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)

    params = sample_parameters(n_samples, cfg, rng)

    u_all = np.tile(u_grid.astype(np.float32), (n_samples, 1))
    ic_all = np.zeros((n_samples, u_grid.size), dtype=np.float32)
    rho_all = np.zeros((n_samples, n_rho), dtype=np.float32)
    noise_all = np.zeros((n_samples, 5), dtype=np.float32)

    t0 = time.perf_counter()
    for i in range(n_samples):
        ic, rho, _ = forward_sample(
            params["shape"][i],
            float(params["W"][i]),
            params["j_params_list"][i],
            u_grid,
            d_eff=d_eff,
            n_rho=n_rho,
        )
        ic_noisy, noise_params = apply_noise(ic, u_grid, cfg["noise"], rng)
        ic_all[i] = ic_noisy
        rho_all[i] = rho
        noise_all[i] = noise_params
    elapsed = time.perf_counter() - t0

    split = _split_indices(n_samples, cfg, rng)

    out_path = Path(cfg["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    compression = {"compression": "gzip", "compression_opts": 4}
    with h5py.File(out_path, "w") as f:
        f.create_dataset("u", data=u_all, **compression)
        f.create_dataset("Ic", data=ic_all, **compression)
        f.create_dataset("rho", data=rho_all, **compression)
        meta = f.create_group("meta")
        meta.create_dataset("shape_id", data=params["shape_id"])
        meta.create_dataset("W", data=params["W"].astype(np.float32))
        meta.create_dataset("d_eff", data=np.float64(d_eff))
        meta.create_dataset("j_family", data=params["family"])
        meta.create_dataset("j_params", data=params["j_params_matrix"])
        meta.create_dataset("slope", data=params["slope"].astype(np.float32))
        meta.create_dataset("noise_params", data=noise_all)
        meta.create_dataset("split", data=split)
        f.attrs.update(
            version=str(cfg.get("version", _DATASET_VERSION)),
            seed=seed,
            git_hash=_git_hash(),
            u_grid_spec=f"linspace({grid['u_min']},{grid['u_max']},{grid['n_points']})",
            rho_grid_spec=f"linspace(-0.5,0.5,{n_rho})",
            generator="jjml.data.generate",
            j_params_layout="fourier:[K,a1,b1,..,a8,b8];gmm:[M,A1..A4,m1..m4,s1..s4,0,0,0,0]",
            noise_enabled=bool(cfg["noise"].get("enabled", True)),
            symmetry=str(cfg.get("symmetry", "none")),
            generation_seconds=round(elapsed, 3),
        )
    return str(out_path)


def summarize_dataset(path: str) -> dict[str, Any]:
    """数据集数值摘要（供 QC 报告与脚本输出）。"""
    p = Path(path)
    with h5py.File(p, "r") as f:
        ic = f["Ic"][:]
        rho = f["rho"][:]
        split = f["meta/split"][:]
        shape_id = f["meta/shape_id"][:]
        family = f["meta/j_family"][:]
        w_um = f["meta/W"][:] * 1e6
        v = np.linspace(-0.5, 0.5, rho.shape[1])
        w = trapz_weights(v)
        integrals = rho @ w
        asymmetry = np.linalg.norm(rho - rho[:, ::-1], axis=1) / np.maximum(
            np.linalg.norm(rho, axis=1), 1e-12
        )
        summary = {
            "path": str(p.resolve()),
            "file_mb": round(p.stat().st_size / 1e6, 2),
            "n_samples": int(ic.shape[0]),
            "split": {"train": int((split == 0).sum()), "val": int((split == 1).sum()), "test": int((split == 2).sum())},
            "shapes": {str(int(k)): int((shape_id == k).sum()) for k in np.unique(shape_id)},
            "families": {str(int(k)): int((family == k).sum()) for k in np.unique(family)},
            "W_um_range": [round(float(w_um.min()), 3), round(float(w_um.max()), 3)],
            "min_Ic": float(ic.min()),
            "min_rho": float(rho.min()),
            "max_abs_rho_integral_error": float(np.max(np.abs(integrals - 1.0))),
            "max_asymmetry": float(np.max(asymmetry)),
            "symmetry": str(f.attrs.get("symmetry", "none")),
            "version": str(f.attrs.get("version", _DATASET_VERSION)),
            "generation_seconds": float(f.attrs.get("generation_seconds", -1.0)),
        }
    return summary
