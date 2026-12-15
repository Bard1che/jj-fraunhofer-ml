"""Gerchberg–Saxton / Fienup HIO 相位恢复基线（T-A 下界参考）。

对应 PLAN_v2.md §2 与 §7。核心思想：
- 观测量是 |FT[rho]| 在 u ∈ [-8, 8]（间隔 1/16）上的采样；
- 选择实空间窗口长度 L = 16（v 单位）→ DFT 频率间隔 1/L = 1/16，与观测一致；
- 交替投影：傅里叶模替换 + 实值 + 支撑集 [-0.5, 0.5] + 非负；
- HIO 反馈项缓解停滞；多随机初值取曲线残差最小者。

注意：|FT| 存在镜像简并（rho(v) 与 rho(-v) 图案完全相同），故评估时应同时
报告"直至镜像"的误差。返回 dict：rho（J=64，归一化）、curve_rel_err 等。
"""

from __future__ import annotations

import numpy as np

from ..physics.constants import N_RHO
from ..physics.forward import trapz_weights

__all__ = ["gerchberg_saxton"]

_L = 16.0
_J = 512
_V = -_L / 2.0 + np.arange(_J) * (_L / _J)
_SUPPORT = np.abs(_V) <= 0.5 + 1e-12
_W = trapz_weights(_V)
_V64 = np.linspace(-0.5, 0.5, N_RHO)


def _to_freq_space(rho: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft(np.fft.ifftshift(rho)))


def _to_real_space(freq: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(freq)))


def _measured_indices(u: np.ndarray) -> np.ndarray:
    m = u * _L
    if not np.allclose(m, np.rint(m), atol=1e-9):
        raise ValueError("观测 u 需与 1/L 的整数倍对齐（本数据集为 1/16 网格）")
    idx = np.rint(m).astype(int) + _J // 2
    if np.any(idx < 0) or np.any(idx >= _J):
        raise ValueError("观测 u 超出 FFT 频率范围")
    return idx


def gerchberg_saxton(
    u: np.ndarray,
    ic: np.ndarray,
    n_iter: int = 2000,
    n_er: int = 300,
    beta: float = 0.9,
    n_restarts: int = 6,
    seed: int = 0,
    symmetry: bool = False,
) -> dict:
    """从 |I_c(u)| 恢复归一化剖面。

    参数
    ----
    u, ic     : 观测曲线（ic 已归一化）
    n_iter    : 每次重启的 HIO 迭代次数
    n_er      : HIO 之后误差下降（ER）精修次数
    beta      : HIO 反馈系数（0 < beta < 1）
    n_restarts: 随机初值次数（取曲线残差最小者）
    seed      : 随机数种子
    symmetry  : 是否施加镜像对称先验

    返回
    ----
    dict: rho(64, 归一化)、curve_rel_err、restart、n_iter
    """
    u = np.asarray(u, dtype=float)
    ic = np.asarray(ic, dtype=float)
    if u.shape != ic.shape:
        raise ValueError("u 与 ic 形状须一致")
    idx = _measured_indices(u)
    rng = np.random.default_rng(seed)
    norm_ic = max(float(np.linalg.norm(ic)), 1e-12)

    best = None
    for restart in range(n_restarts):
        freq = np.zeros(_J, dtype=complex)
        freq[idx] = ic * np.exp(2j * np.pi * rng.random(idx.size))
        g = np.real(_to_real_space(freq))
        g = np.where(_SUPPORT, np.maximum(g, 0.0), 0.0)

        for _ in range(int(n_iter)):
            freq = _to_freq_space(g)
            freq[idx] = ic * np.exp(1j * np.angle(freq[idx]))
            g_new = np.real(_to_real_space(freq))
            g_new = np.where(_SUPPORT, np.maximum(g_new, 0.0), g_new)
            if symmetry:
                mirrored = np.where(_SUPPORT, np.maximum(g_new[::-1], 0.0), 0.0)
                g_new = 0.5 * (g_new + mirrored)
            g = np.where(_SUPPORT, g_new, g - beta * g_new)

        for _ in range(int(n_er)):
            freq = _to_freq_space(g)
            freq[idx] = ic * np.exp(1j * np.angle(freq[idx]))
            g_new = np.real(_to_real_space(freq))
            g = np.where(_SUPPORT, np.maximum(g_new, 0.0), 0.0)
            if symmetry:
                mirrored = np.where(_SUPPORT, np.maximum(g_new[::-1], 0.0), 0.0)
                g = 0.5 * (g + mirrored)

        g_final = np.where(_SUPPORT, np.maximum(g, 0.0), 0.0)
        freq = _to_freq_space(g_final)
        curve_err = float(
            np.linalg.norm(np.abs(freq[idx]) - ic) / norm_ic
        )
        if best is None or curve_err < best[0]:
            best = (curve_err, g_final, restart)

    curve_err, g_final, restart = best
    rho64 = np.interp(_V64, _V[_SUPPORT], g_final[_SUPPORT])
    total = float(trapz_weights(_V64) @ rho64)
    if total <= 0.0:
        raise RuntimeError("相位恢复失败：重建剖面积分为零")
    rho64 = rho64 / total
    return {
        "rho": rho64,
        "curve_rel_err": curve_err,
        "restart": restart,
        "n_iter": int(n_iter),
    }
