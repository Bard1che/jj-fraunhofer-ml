"""参数族最小二乘拟合基线（T-A 上界参考）。对应 PLAN_v2.md §2。

思路：已知几何形状与调制族（oracle 设定），用 scipy.optimize.least_squares
拟合调制参数，使正演曲线与观测曲线最接近，把拟合剖面作为反演结果。

- Fourier 族：K = k_max（默认 8），多起点；
- GMM 族：M ∈ gmm_bumps（默认 2,3,4），逐 M 多起点，取残差最小者。

返回 dict：rho（J=64，归一化）、curve、params、family、curve_rel_err。
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ..physics import profiles
from ..physics.constants import N_RHO
from ..physics.forward import trapz_weights

__all__ = ["fit_profile"]

_V = np.linspace(-0.5, 0.5, N_RHO)
_W = trapz_weights(_V)


def _base_profile(shape: str, slope: float) -> np.ndarray:
    if shape == "rect":
        return profiles.rect_profile(_V)
    if shape == "ellipse":
        return profiles.ellipse_profile(_V)
    if shape == "diamond":
        return profiles.diamond_profile(_V)
    if shape == "trapezoid":
        return profiles.trapezoid_profile(_V, slope)
    raise ValueError(f"未知形状: {shape!r}")


class _Forward:
    """缓存 cos/sin 基的快速正演算子（与 physics.forward.ic_curve 等价）。"""

    def __init__(self, u: np.ndarray, base: np.ndarray) -> None:
        self.base = base
        phase = 2.0 * np.pi * np.outer(np.asarray(u, dtype=float), _V)
        self.cos = np.cos(phase)
        self.sin = np.sin(phase)

    def curve(self, modulation: np.ndarray) -> np.ndarray:
        rho = self.base * modulation
        total = float(_W @ rho)
        if total <= 0.0:
            total = 1.0
        re = self.cos @ (rho * _W)
        im = self.sin @ (rho * _W)
        return np.hypot(re, im) / total

    def profile(self, modulation: np.ndarray) -> np.ndarray:
        rho = self.base * modulation
        return rho / float(_W @ rho)


def _fit_fourier(
    fwd: _Forward,
    ic: np.ndarray,
    k: int,
    n_restarts: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict, float]:
    def residual(c: np.ndarray) -> np.ndarray:
        return fwd.curve(profiles.fourier_modulation(_V, c.reshape(k, 2))) - ic

    best = None
    for r in range(n_restarts):
        x0 = np.zeros(2 * k) if r == 0 else rng.normal(0.0, 0.1, 2 * k)
        res = least_squares(residual, x0, bounds=(-0.75, 0.75), max_nfev=2500)
        if best is None or res.cost < best.cost:
            best = res
    coeffs = best.x.reshape(k, 2)
    modulation = profiles.fourier_modulation(_V, coeffs)
    params = {"family": "fourier", "coeffs": coeffs}
    return fwd.profile(modulation), params, float(best.cost)


def _fit_gmm(
    fwd: _Forward,
    ic: np.ndarray,
    m_choices: tuple[int, ...],
    n_restarts: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict, float]:
    best = None
    best_params = None
    for m in m_choices:
        lo = np.concatenate([np.full(m, -0.9), np.full(m, -0.55), np.full(m, 0.02)])
        hi = np.concatenate([np.full(m, 1.5), np.full(m, 0.55), np.full(m, 0.2)])

        def residual(p: np.ndarray, m: int = m) -> np.ndarray:
            modulation = profiles.gmm_modulation(_V, p[:m], p[m : 2 * m], p[2 * m :])
            return fwd.curve(modulation) - ic

        for r in range(n_restarts):
            if r == 0:
                amps = np.full(m, 0.5)
                means = np.linspace(-0.3, 0.3, m)
                sigmas = np.full(m, 0.08)
            else:
                amps = rng.uniform(-0.5, 1.5, m)
                means = rng.uniform(-0.5, 0.5, m)
                sigmas = rng.uniform(0.04, 0.14, m)
            x0 = np.clip(np.concatenate([amps, means, sigmas]), lo + 1e-6, hi - 1e-6)
            res = least_squares(residual, x0, bounds=(lo, hi), max_nfev=2000)
            if best is None or res.cost < best.cost:
                best = res
                best_params = {
                    "family": "gmm",
                    "amps": res.x[:m].copy(),
                    "means": res.x[m : 2 * m].copy(),
                    "sigmas": res.x[2 * m :].copy(),
                }
    modulation = profiles.gmm_modulation(
        _V, best_params["amps"], best_params["means"], best_params["sigmas"]
    )
    return fwd.profile(modulation), best_params, float(best.cost)


def fit_profile(
    u: np.ndarray,
    ic: np.ndarray,
    shape: str,
    family: str = "fourier",
    slope: float = 0.3,
    k_max: int = 8,
    gmm_bumps: tuple[int, ...] = (2, 3, 4),
    n_restarts: int = 3,
    seed: int = 0,
) -> dict:
    """参数族最小二乘拟合。

    参数
    ----
    u, ic     : 观测曲线（ic 已归一化）
    shape     : 已知几何（oracle 设定）
    family    : "fourier" | "gmm"（oracle 设定）
    slope     : 梯形斜坡（仅 trapezoid 使用）
    k_max     : Fourier 族的最大阶数
    gmm_bumps : GMM 族尝试的凸起个数
    n_restarts: 多起点次数
    seed      : 随机数种子

    返回
    ----
    dict: rho(64)、curve、params、family、curve_rel_err
    """
    u = np.asarray(u, dtype=float)
    ic = np.asarray(ic, dtype=float)
    if u.shape != ic.shape:
        raise ValueError("u 与 ic 形状须一致")
    fwd = _Forward(u, _base_profile(shape, slope))
    rng = np.random.default_rng(seed)

    if family == "fourier":
        rho, params, cost = _fit_fourier(fwd, ic, int(k_max), int(n_restarts), rng)
    elif family == "gmm":
        rho, params, cost = _fit_gmm(fwd, ic, tuple(gmm_bumps), int(n_restarts), rng)
    else:
        raise ValueError(f"未知调制族: {family!r}")

    curve = fwd.curve(
        profiles.fourier_modulation(_V, params["coeffs"])
        if family == "fourier"
        else profiles.gmm_modulation(_V, params["amps"], params["means"], params["sigmas"])
    )
    rel = float(np.linalg.norm(curve - ic) / max(np.linalg.norm(ic), 1e-12))
    return {
        "rho": rho,
        "curve": curve,
        "params": params,
        "family": family,
        "curve_rel_err": rel,
        "cost": cost,
    }
