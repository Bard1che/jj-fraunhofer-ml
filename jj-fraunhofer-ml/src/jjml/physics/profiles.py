"""形状边缘剖面 rho(v) 与电流调制族。对应 PLAN_v2.md §1.2–§1.3。

约定
----
- v = y / W，定义域 [-0.5, 0.5]，生产网格 J = 64
- 形状剖面返回未归一化权重；归一化由 physics.forward 统一处理
- 调制族必须保证最终 rho >= 0（傅里叶族用 exp；GMM 族 clip 到 >= EPS_POSITIVE）
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "EPS_POSITIVE",
    "rect_profile",
    "ellipse_profile",
    "diamond_profile",
    "trapezoid_profile",
    "rounded_rect_profile",
    "fourier_modulation",
    "linear_modulation",
    "gmm_modulation",
]

EPS_POSITIVE = 1e-6


def rect_profile(v: np.ndarray) -> np.ndarray:
    """矩形：rho0(v) = 1。均匀极限 I_c/I_c0 = |sinc(pi*u)|。"""
    v = np.asarray(v, dtype=float)
    return np.ones_like(v)


def ellipse_profile(v: np.ndarray) -> np.ndarray:
    """椭圆/圆：rho0(v) = sqrt(1 - 4v^2)，|v| <= 0.5。

    均匀极限 I_c/I_c0 = |2*J1(pi*u)/(pi*u)|，第一零点 u ≈ 1.2197。
    """
    v = np.asarray(v, dtype=float)
    return np.sqrt(np.clip(1.0 - 4.0 * v**2, 0.0, None))


def diamond_profile(v: np.ndarray) -> np.ndarray:
    """菱形：rho0(v) = 1 - 2|v|。均匀极限 I_c/I_c0 = |sinc(u/2)|^2。"""
    v = np.asarray(v, dtype=float)
    return np.clip(1.0 - 2.0 * np.abs(v), 0.0, None)


def trapezoid_profile(v: np.ndarray, slope: float = 0.3) -> np.ndarray:
    """梯形：rho0(v) = min(1, (0.5 - |v|) / slope)，slope ∈ (0, 0.5)。

    数据集使用 slope ∈ [0.2, 0.4]：下限防止退化为矩形，上限防止退化为菱形。
    """
    if not 0.0 < slope < 0.5:
        raise ValueError("slope 必须在 (0, 0.5) 内（数据集默认 [0.2, 0.4]）")
    v = np.asarray(v, dtype=float)
    return np.clip(np.minimum(1.0, (0.5 - np.abs(v)) / slope), 0.0, None)


def rounded_rect_profile(
    v: np.ndarray,
    corner_frac: float = 0.1,
    W_over_L: float = 1.0,
) -> np.ndarray:
    """圆角矩形（M8 现实形状）：版图上是矩形，四个角有半径 r 的圆角。

    均匀 j_c 时沿 y 的边际电流密度正比于该高度处的 x 有效长度。设
    q = r/W（y 方向的圆角占比）、s = |v|：

        s <= 1/2 - q   :  rho = 1
        s >  1/2 - q   :  t = (s - (1/2 - q)) / q
                          rho = 1 - 2*(r/L_j)*(1 - sqrt(1 - t^2))
                          （2r/L_j = 2*q*W_over_L）

    边界处 rho(±1/2) = 1 - 2r/L_j。`corner_frac -> 0` 严格退回矩形。
    约束 `corner_frac * W_over_L <= 0.5`（即 r <= L_j/2）保证非负。
    """
    q = float(corner_frac)
    if not 0.0 < q <= 0.5:
        raise ValueError("corner_frac 必须在 (0, 0.5] 内")
    aspect = float(W_over_L)
    if not aspect > 0.0:
        raise ValueError("W_over_L 必须为正")
    amp = 2.0 * q * aspect
    if amp > 1.0 + 1e-12:
        raise ValueError("corner_frac * W_over_L 须 <= 0.5（r <= L_j/2）")
    v = np.asarray(v, dtype=float)
    s = np.abs(v)
    rho = np.ones_like(s)
    edge = s > (0.5 - q)
    if np.any(edge):
        t = (s[edge] - (0.5 - q)) / q
        rho[edge] = 1.0 - amp * (1.0 - np.sqrt(np.clip(1.0 - t**2, 0.0, None)))
    return np.clip(rho, 0.0, None)


def fourier_modulation(v: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """傅里叶调制：exp( sum_k [a_k*cos(2*pi*k*v) + b_k*sin(2*pi*k*v)] )。

    coeffs 形状 (K, 2)，第 k 行为 [a_k, b_k]（k 从 1 开始）。
    """
    v = np.asarray(v, dtype=float)
    coeffs = np.asarray(coeffs, dtype=float)
    if coeffs.ndim != 2 or coeffs.shape[1] != 2:
        raise ValueError("coeffs 形状须为 (K, 2)，每行为 [a_k, b_k]")
    k = np.arange(1, coeffs.shape[0] + 1, dtype=float)
    phase = 2.0 * np.pi * np.outer(v, k)
    exponent = np.cos(phase) @ coeffs[:, 0] + np.sin(phase) @ coeffs[:, 1]
    return np.exp(exponent)


def linear_modulation(
    v: np.ndarray,
    coeffs: np.ndarray,
    l1_bound: float | None = None,
) -> np.ndarray:
    """有界线性调制（M8 / PLAN_v3 §3.2 的 j_c(v) 参数化）：

        j(v) = 1 + sum_k [a_k*cos(k*pi*v) + b_k*sin(k*pi*v)],  v ∈ [-1/2, 1/2]

    因为 |cos|,|sin| <= 1，只要 `sum(|a|+|b|) <= 1` 就**一定**有 j > 0，
    不需要 exp 或 clip——这是它相对 `fourier_modulation` 的优点（线性、可解释、
    系数幅度直接等于电流密度的相对起伏）。`l1_bound` 给出时做硬校验。

    `b_k != 0` 表示非镜像对称；PLAN_v3 §3.6 用它取代"镜像对称先验"。
    """
    v = np.asarray(v, dtype=float)
    coeffs = np.asarray(coeffs, dtype=float)
    if coeffs.ndim != 2 or coeffs.shape[1] != 2:
        raise ValueError("coeffs 形状须为 (K, 2)，每行为 [a_k, b_k]")
    l1 = float(np.abs(coeffs).sum())
    if l1_bound is not None and l1 > float(l1_bound) + 1e-12:
        raise ValueError(f"sum(|a|+|b|) = {l1:.6f} 超出 l1_bound = {l1_bound}")
    if l1 > 1.0 + 1e-12:
        raise ValueError("sum(|a|+|b|) 必须 <= 1 才能保证 j > 0")
    k = np.arange(1, coeffs.shape[0] + 1, dtype=float)
    phase = np.pi * np.outer(v, k)
    return 1.0 + np.cos(phase) @ coeffs[:, 0] + np.sin(phase) @ coeffs[:, 1]


def gmm_modulation(
    v: np.ndarray,
    amps: np.ndarray,
    means: np.ndarray,
    sigmas: np.ndarray,
) -> np.ndarray:
    """高斯混合调制：1 + sum_m A_m*exp(-(v-v_m)^2/(2*sigma_m^2))，输出 clip 到 >= EPS_POSITIVE。"""
    v = np.asarray(v, dtype=float)
    amps = np.asarray(amps, dtype=float)
    means = np.asarray(means, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    if not (amps.size == means.size == sigmas.size) or amps.size == 0:
        raise ValueError("amps / means / sigmas 长度须一致且非空")
    if np.any(sigmas <= 0.0):
        raise ValueError("sigmas 必须为正")
    bumps = np.zeros_like(v)
    for a, m, s in zip(amps, means, sigmas):
        bumps = bumps + a * np.exp(-((v - m) ** 2) / (2.0 * s**2))
    return np.clip(1.0 + bumps, EPS_POSITIVE, None)
