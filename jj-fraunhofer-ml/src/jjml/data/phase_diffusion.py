"""M17：正弦 CPR 的过阻尼热相位扩散、准静态高斯偏流噪声与有限激励读出。

两种噪声是备选假设，不叠加。输入电流须同单位，输出为 dV/dI 除以耗散电阻。
"""

from __future__ import annotations

import numpy as np
from scipy.special import i0e, roots_chebyu, roots_legendre

from ..physics.constants import K_B, PHI0
from .measure import rsj_voltage


def thermal_current(temperature_K: float) -> float:
    """kBT / (Φ0 / 2π)，单位 A。"""
    if not np.isfinite(temperature_K) or temperature_K < 0:
        raise ValueError("噪声温度必须非负且有限")
    return float(2 * np.pi * K_B * temperature_K / PHI0)


def _thermal_voltage(i, j, noise):
    """稳态倾斜周期势的平均电压除以 R；用平方代换分辨大偏置时的端点。"""
    if j.max() > 500 * noise or np.abs(i).max() > 900 * noise:
        raise ValueError("超出 M17 求积验证范围：Ic/It ≤ 500，|I|/It ≤ 900")
    a, b = j[:, None] / noise, np.abs(i) / noise
    x, w = roots_legendre(96)
    t = np.pi / 2 * (1 + x)**2
    arg = 2 * a * np.sin(t / 2)
    # 分子、分母同乘 exp(-a)，避免直接计算 I0(2a) 溢出。
    kernel = i0e(arg) * np.exp(arg - a) * (np.pi * (1 + x) * w)
    integral = kernel @ np.exp(-t[:, None] * b)
    return np.sign(i) * noise * np.exp(-a) * (-np.expm1(-2 * np.pi * b)) / integral


def _gaussian_voltage(i, j, sigma):
    """把奇延拓的零温 RSJ 电压与偏流高斯分布卷积，拆开正负两个阈值。"""
    x, w = roots_legendre(48)
    s = (1 + x) / 2

    def branch(bias):
        # 在平方根起点附近用 z = lo + (8−lo)s²，积分至 8σ。
        lo = np.clip((j[:, None] - bias) / sigma, -8., 8.)
        span = 8 - lo
        result = np.zeros_like(lo)
        for node, weight in zip(s, w, strict=True):
            z = lo + span * node**2
            v = rsj_voltage(np.maximum(0., bias + sigma * z), j[:, None])
            result += weight * node * v * np.exp(-.5 * z**2)
        return result * span / np.sqrt(2 * np.pi)

    return branch(i) - branch(-i)


def lockin_response(edges, critical, noise: float, ac: float, model: str, *, order: int = 8):
    """返回 (临界电流数, 偏压箱数) 的平均微分电阻。ac 是正弦激励峰值。

    thermal 的 noise 是热电流，gaussian 的是慢偏流标准差。取准静态一阶锁相信号：
    等价于以半圆核卷积微分电阻；先卷积电压再在箱边界差分，避免直接采样奇点。
    """
    edges, j = np.asarray(edges, float), np.asarray(critical, float)
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or not (np.diff(edges) > 0).all():
        raise ValueError("电流箱边界必须有限且严格递增")
    if j.ndim != 1 or not j.size or not np.isfinite(j).all() or (j < 0).any():
        raise ValueError("需要一维非负有限临界电流")
    if not np.isfinite([noise, ac]).all() or min(noise, ac) < 0:
        raise ValueError("噪声和激励幅度必须非负且有限")
    if model not in ("thermal", "gaussian"):
        raise ValueError(f"未知噪声模型：{model}")
    nodes, weights = roots_chebyu(order) if ac else (np.array([0.]), np.array([1.]))
    i = (edges[:, None] + ac * nodes).ravel()
    if noise == 0:
        v = np.sign(i) * rsj_voltage(abs(i), j[:, None])
    elif model == "thermal":
        v = _thermal_voltage(i, j, noise)
    else:
        v = _gaussian_voltage(i, j, noise)
    mean = v.reshape(len(j), len(edges), -1) @ (weights / weights.sum())
    return np.diff(mean, axis=1) / np.diff(edges)
