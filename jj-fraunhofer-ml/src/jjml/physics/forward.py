"""正演模型 v1。对应 PLAN_v2.md §1.1。

    I_c(u) / I_c(0) = | integral_{-1/2}^{1/2} rho(v) exp(i*2*pi*u*v) dv |

    u = Phi/Phi0 = B * W * d_eff / Phi0

实现分层
--------
- 生产路径：均匀网格 + 复合梯形（ic_curve 默认），J=64，快；
- 验证路径：Simpson（均匀奇数网格）或 Gauss-Legendre（光谱精度），
  供解析极限单测与高精度参考使用。
- v1 理想模型中曲线只依赖 rho(v) 的形状；W 与 d_eff 不改变归一化曲线，
  保留参数是为了 v2（Clem 屏蔽修正）的 API 兼容。几何到物理 B 轴的换算
  由数据层负责：B = u * Phi0 / (W * d_eff)。
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from . import profiles
from .constants import D_EFF_DEFAULT, N_RHO

__all__ = [
    "trapz_weights",
    "simpson_weights",
    "gauss_legendre_grid_weights",
    "ic_curve",
    "ic_curve_fine",
    "forward_sample",
]


def trapz_weights(v_grid: np.ndarray) -> np.ndarray:
    """复合梯形求积权重（支持非均匀网格）。"""
    v = np.asarray(v_grid, dtype=float)
    if v.ndim != 1 or v.size < 2:
        raise ValueError("v_grid 须为一维且至少 2 个点")
    dv = np.diff(v)
    w = np.empty_like(v)
    w[0] = dv[0] / 2.0
    w[-1] = dv[-1] / 2.0
    if v.size > 2:
        w[1:-1] = (dv[:-1] + dv[1:]) / 2.0
    return w


def simpson_weights(v_grid: np.ndarray) -> np.ndarray:
    """复合 Simpson 求积权重（要求均匀网格、奇数点数）。"""
    v = np.asarray(v_grid, dtype=float)
    if v.ndim != 1 or v.size < 3 or v.size % 2 == 0:
        raise ValueError("Simpson 需要一维奇数（>=3）网格")
    dv = np.diff(v)
    if not np.allclose(dv, dv[0], rtol=1e-10, atol=1e-14):
        raise ValueError("Simpson 需要均匀网格")
    h = float(dv[0])
    w = np.ones(v.size)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w * h / 3.0


def gauss_legendre_grid_weights(
    n: int,
    v_min: float = -0.5,
    v_max: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """n 点 Gauss-Legendre 节点与权重（默认映射到 [-0.5, 0.5]）。"""
    if n < 2:
        raise ValueError("n 须 >= 2")
    x, wq = np.polynomial.legendre.leggauss(n)
    scale = 0.5 * (v_max - v_min)
    shift = 0.5 * (v_max + v_min)
    return scale * x + shift, scale * wq


def ic_curve(
    u_grid: np.ndarray,
    rho_v: np.ndarray,
    v_grid: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """由剖面采样计算归一化 I_c(u)/I_c(0) 曲线。

    参数
    ----
    u_grid  : (N_u,) 无量纲磁通网格
    rho_v   : (J,) 剖面采样值（非负，内部按 weights 归一化）
    v_grid  : (J,) 剖面网格（生产网格 [-0.5, 0.5] 上 64 点）
    weights : (J,) 可选求积权重；默认取 v_grid 的复合梯形权重

    返回
    ----
    ic : (N_u,) 归一化临界电流（>= 0）
    """
    u = np.asarray(u_grid, dtype=float)
    rho = np.asarray(rho_v, dtype=float)
    v = np.asarray(v_grid, dtype=float)
    if u.ndim != 1 or rho.ndim != 1 or v.ndim != 1:
        raise ValueError("输入须为一维数组")
    if rho.size != v.size:
        raise ValueError("rho_v 与 v_grid 长度须一致")
    w = trapz_weights(v) if weights is None else np.asarray(weights, dtype=float)
    if w.size != v.size:
        raise ValueError("weights 与 v_grid 长度须一致")
    total = float(w @ rho)
    if not total > 0.0:
        raise ValueError("rho 的加权积分必须为正")
    phase = 2.0 * np.pi * np.outer(u, v)
    re = np.cos(phase) @ (rho * w)
    im = np.sin(phase) @ (rho * w)
    return np.hypot(re, im) / total


def ic_curve_fine(
    u_grid: np.ndarray,
    rho_v: np.ndarray,
    v_grid: np.ndarray,
    n_fft: int = 32768,
    domain: float = 128.0,
) -> np.ndarray:
    """高精度 |FT[rho]|：CubicSpline 插值 + 零填充 FFT。

    用于 u 超出 64 点梯形网格 Nyquist（|u| > 32）的场景，例如固定 B 轴的
    T-C 数据（W 较大时 u = B·W·d_eff/Φ0 可达 ~72）。
    频率采样间隔 Δu = 1/domain（默认 1/128），覆盖 |u| < n_fft/(2·domain)。
    注意：只取模值，因此实空间网格的整体平移不影响结果。
    """
    u = np.asarray(u_grid, dtype=float)
    rho = np.asarray(rho_v, dtype=float)
    v = np.asarray(v_grid, dtype=float)
    dv = domain / n_fft
    v_fine = -domain / 2.0 + np.arange(n_fft) * dv
    mask = (v_fine >= v[0]) & (v_fine <= v[-1])
    spline = CubicSpline(v, rho, extrapolate=False)
    vals = np.zeros(n_fft, dtype=float)
    vals[mask] = spline(v_fine[mask])
    spectrum = np.abs(np.fft.fft(vals)) * dv
    freqs = np.fft.fftfreq(n_fft, d=dv)
    order = np.argsort(freqs)
    total = float(trapz_weights(v) @ rho)
    if total <= 0.0:
        raise ValueError("rho 的加权积分必须为正")
    return np.interp(u, freqs[order], spectrum[order]) / total


def _shape_profile(shape: str, v: np.ndarray, j_params: dict | None) -> np.ndarray:
    params = j_params or {}
    if shape == "rect":
        return profiles.rect_profile(v)
    if shape == "ellipse":
        return profiles.ellipse_profile(v)
    if shape == "diamond":
        return profiles.diamond_profile(v)
    if shape == "trapezoid":
        return profiles.trapezoid_profile(v, float(params.get("slope", 0.3)))
    if shape == "rounded_rect":
        # M8 现实形状：只在 reality holdout / 未来 v3 数据里使用，不进入 SHAPE_IDS
        return profiles.rounded_rect_profile(
            v,
            float(params.get("corner_frac", 0.1)),
            float(params.get("W_over_L", 1.0)),
        )
    raise ValueError(f"未知形状: {shape!r}")


def _modulation(v: np.ndarray, j_params: dict | None) -> np.ndarray:
    params = j_params or {}
    family = params.get("family", "uniform")
    if family == "uniform":
        return np.ones_like(v)
    if family == "fourier":
        return profiles.fourier_modulation(v, params["coeffs"])
    if family == "linear":
        return profiles.linear_modulation(
            v, params["coeffs"], params.get("l1_bound")
        )
    if family == "gmm":
        return profiles.gmm_modulation(v, params["amps"], params["means"], params["sigmas"])
    raise ValueError(f"未知调制族: {family!r}")


def forward_sample(
    shape: str,
    W: float,
    j_params: dict | None,
    u_grid: np.ndarray,
    d_eff: float = D_EFF_DEFAULT,
    n_rho: int = N_RHO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """采样一个完整正演样本。

    参数
    ----
    shape    : "rect" | "ellipse" | "diamond" | "trapezoid"
    W        : 结宽（m）；v1 中不改变归一化曲线，保留以兼容 v2
    j_params : 调制参数字典；None 或 {"family": "uniform"} 表示均匀
               {"family": "fourier", "coeffs": (K,2)}
               {"family": "gmm", "amps": (M,), "means": (M,), "sigmas": (M,)}
               trapezoid 形状可附 "slope"（默认 0.3）
    u_grid   : (N_u,) 无量纲磁通网格
    d_eff    : 磁有效厚度（m）；v1 中同上，保留以兼容 v2
    n_rho    : 剖面网格点数（默认 64）

    返回
    ----
    (ic, rho_label, v_grid)：归一化曲线、归一化剖面标签（J 点）、剖面网格
    """
    v_grid = np.linspace(-0.5, 0.5, n_rho)
    rho_raw = _shape_profile(shape, v_grid, j_params) * _modulation(v_grid, j_params)
    ic = ic_curve(u_grid, rho_raw, v_grid)
    w = trapz_weights(v_grid)
    rho_label = rho_raw / float(w @ rho_raw)
    return ic, rho_label, v_grid
