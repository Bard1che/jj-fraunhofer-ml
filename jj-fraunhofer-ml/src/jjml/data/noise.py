"""噪声与畸变注入。对应 PLAN_v2.md §3.2。

每样本随机抽取一组畸变参数：
- B 轴标定误差：测量场 u_meas = alpha*u_true + beta，
  存储曲线按 ic_meas(u) = ic_true((u - beta)/alpha) 通过线性插值实现；
- 乘性高斯噪声：ic * (1 + sigma*z)；
- 基线偏移：+ offset（绝对量，曲线已归一化到 ic(0)=1）；
- 非对称项：+ asym * tanh(u/2)（模拟势垒/器件不对称）；
最后 clip 到非负。

注意：插值对超出 [-8, 8] 的 u' 采用端点值截断（配置范围下影响可忽略）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["NOISE_PARAM_NAMES", "sample_noise_parameters", "apply_noise"]

NOISE_PARAM_NAMES = ("sigma", "offset", "alpha", "beta", "asym")


def sample_noise_parameters(cfg: dict[str, Any], rng: np.random.Generator) -> dict[str, float]:
    """从配置范围抽取单样本畸变参数（范围均设为对称分布，均值为理想值）。"""
    asym = float(cfg.get("asym_frac", 0.0))
    return {
        "sigma": float(rng.uniform(*cfg["sigma_mult_range"])),
        "offset": float(rng.uniform(-cfg["offset_frac"], cfg["offset_frac"])),
        "alpha": float(rng.uniform(*cfg["B_scale_range"])),
        "beta": float(rng.uniform(*cfg["B_offset_range"])),
        "asym": float(rng.uniform(-asym, asym)) if asym > 0 else 0.0,
    }


def apply_noise(
    ic: np.ndarray,
    u: np.ndarray,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """对干净曲线注入畸变。

    返回 (ic_noisy, params)，params 为 (5,) float64，顺序见 NOISE_PARAM_NAMES。
    cfg.enabled=False 时返回 (ic.copy(), 全零参数)。
    """
    ic = np.asarray(ic, dtype=float)
    u = np.asarray(u, dtype=float)
    if ic.shape != u.shape:
        raise ValueError("ic 与 u 形状须一致")
    if not cfg.get("enabled", True):
        return ic.copy(), np.zeros(len(NOISE_PARAM_NAMES))

    p = sample_noise_parameters(cfg, rng)
    ic_noisy = np.interp((u - p["beta"]) / p["alpha"], u, ic)
    ic_noisy = ic_noisy * (1.0 + p["sigma"] * rng.standard_normal(ic.size))
    ic_noisy = ic_noisy + p["offset"]
    if p["asym"] != 0.0:
        ic_noisy = ic_noisy + p["asym"] * np.tanh(u / 2.0)
    ic_noisy = np.clip(ic_noisy, 0.0, None)
    return ic_noisy, np.array([p[name] for name in NOISE_PARAM_NAMES])
