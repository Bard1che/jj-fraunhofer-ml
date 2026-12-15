"""T-C 尺寸回归的经典基线：零点间距 / 自相关周期估计。

对应 PLAN_v2.md §2。输入物理 B 轴（mT）与归一化 I_c(B)，d_eff 固定，
估计结宽 W：B_0 = Phi0 / (W * d_eff)。

方法：
1. 利用 I_c(B) = I_c(-B) 的平均降噪；
2. Savitzky–Golay 平滑后检测极小值，取相邻极小值间距的中位数作为 B_0；
3. 若极小值不足，退化为自相关第一个峰（对非矩形形状存在系统偏差）。

注意：零点间距法的 B_0 依赖形状（矩形/椭圆 ≈ 1 Phi0，菱形 ≈ 2 Phi0），
因此对非矩形样本存在已知系统偏差——这正是需要学习式回归的动机之一。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from ..physics.constants import PHI0

__all__ = ["estimate_width"]


def _symmetrize(B: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keys = np.round(np.abs(B), 12)
    uniq, inv = np.unique(keys, return_inverse=True)
    sums = np.bincount(inv, weights=y)
    counts = np.bincount(inv)
    return uniq, sums / counts


def _autocorr_period(B: np.ndarray, y: np.ndarray) -> float:
    dB = float(np.median(np.diff(B)))
    r = y - np.mean(y)
    ac = np.correlate(r, r, mode="full")[r.size - 1 :]
    ac = ac / ac[0]
    min_lag = max(2, int(0.05 / max(dB, 1e-12)))
    peaks, _ = find_peaks(ac[min_lag:])
    if peaks.size == 0:
        raise RuntimeError("自相关未找到周期峰")
    lag = peaks[0] + min_lag
    return float(lag * dB)


def _fft_period(B: np.ndarray, y: np.ndarray) -> float:
    dB = float(np.median(np.diff(B)))
    r = (y - np.mean(y)) * np.hanning(y.size)
    spec = np.abs(np.fft.rfft(r))
    spec[0] = 0.0
    freqs = np.fft.rfftfreq(y.size, d=dB)
    k = int(np.argmax(spec))
    if k == 0 or freqs[k] <= 0.0:
        raise RuntimeError("FFT 未找到周期峰")
    return float(1.0 / freqs[k])


def estimate_width(
    B_mT: np.ndarray,
    ic: np.ndarray,
    d_eff: float,
    smooth_window: int = 7,
    polyorder: int = 3,
    prominence: float = 0.005,
) -> dict:
    """由 I_c(B) 估计结宽 W（零点间距法，失败时退回自相关）。

    返回 dict：W（m）、B0（mT）、n_minima、method。
    """
    B = np.asarray(B_mT, dtype=float)
    y = np.asarray(ic, dtype=float)
    if B.shape != y.shape:
        raise ValueError("B 与 ic 形状须一致")
    order = np.argsort(B)
    B, y = B[order], y[order]

    Bp, yp = _symmetrize(B, y)
    window = min(smooth_window, Bp.size // 2 * 2 + 1)
    if window >= 5:
        ys = savgol_filter(yp, window_length=window, polyorder=min(polyorder, window - 2))
    else:
        ys = yp

    peaks, _ = find_peaks(-ys, prominence=prominence)
    peaks = peaks[(peaks > 1) & (peaks < Bp.size - 2)]

    if peaks.size >= 2:
        spacings = np.diff(Bp[peaks])
        B0 = float(np.median(spacings))
        method = "minima-spacing"
    else:
        try:
            B0 = _autocorr_period(Bp, yp)
            method = "autocorr"
        except RuntimeError:
            B0 = _fft_period(Bp, yp)
            method = "fft"

    if B0 <= 0.0:
        raise RuntimeError("估计到的周期非正")
    W = PHI0 / (B0 * 1e-3 * d_eff)
    return {"W": float(W), "B0": B0, "n_minima": int(peaks.size), "method": method}
