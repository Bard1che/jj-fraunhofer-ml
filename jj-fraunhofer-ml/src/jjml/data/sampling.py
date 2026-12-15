"""参数空间采样（拉丁超立方，分层覆盖）。对应 PLAN_v2.md §3.1。

采样空间
--------
- 形状：4 类均衡（按 geometry.shape_weights 分配样本数）
- W：LHS 均匀覆盖 geometry.W_um
- 调制族：傅里叶 / GMM 各 50%
- trapezoid：slope ~ U(min_slope, max_slope)

j_params 矩阵布局（供 HDF5 存储，宽 17）
----------------------------------------
- family=0（fourier）：[K, a1, b1, ..., a8, b8]
- family=1（gmm）    ：[M, A1..A4, m1..m4, s1..s4, 0, 0, 0, 0]
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import qmc

from ..physics.constants import SHAPE_IDS

__all__ = ["J_PARAMS_DIM", "FAMILY_IDS", "sample_parameters"]

J_PARAMS_DIM = 17
FAMILY_IDS = {"fourier": 0, "gmm": 1}
FAMILY_NAMES = {v: k for k, v in FAMILY_IDS.items()}


def _allocate(n_samples: int, weights: list[float]) -> np.ndarray:
    """按权重把样本数分配到各类别（最大余数法）。"""
    w = np.asarray(weights, dtype=float)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("shape_weights 必须非负且总和为正")
    raw = n_samples * (w / w.sum())
    counts = np.floor(raw).astype(int)
    remainder = int(n_samples - counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        counts[order[:remainder]] += 1
    return counts


def _sample_fourier(
    rng: np.random.Generator,
    n: int,
    k_max: int,
    coeff_bound: float,
    symmetric: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """傅里叶族：K ~ U{1..k_max}，系数缩放使 sum(|a|+|b|) <= coeff_bound。

    symmetric=True 时只保留余弦项（b_k = 0），得到镜像对称剖面。
    """
    ks = rng.integers(1, k_max + 1, size=n)
    coeffs = np.zeros((n, k_max, 2))
    params = []
    for i in range(n):
        k = int(ks[i])
        raw = rng.uniform(-1.0, 1.0, size=(k, 2))
        if symmetric:
            raw[:, 1] = 0.0
        norm = float(np.abs(raw).sum())
        target = coeff_bound * float(rng.uniform(0.05, 1.0))
        if norm > 0:
            raw = raw * (target / norm)
        coeffs[i, :k, :] = raw
        params.append({"family": "fourier", "coeffs": raw.copy()})
    return ks, coeffs, params


def _sample_gmm(
    rng: np.random.Generator,
    n: int,
    m_min: int,
    m_max: int,
    sigma_range: list[float],
    mean_range: list[float],
    amplitude_range: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """GMM 族：M ~ U{m_min..m_max}，幅度/位置/宽度均匀采样。"""
    ms = rng.integers(m_min, m_max + 1, size=n)
    amps = np.zeros((n, m_max))
    means = np.zeros((n, m_max))
    sigmas = np.zeros((n, m_max))
    params = []
    for i in range(n):
        m = int(ms[i])
        a = rng.uniform(amplitude_range[0], amplitude_range[1], size=m)
        mu = rng.uniform(mean_range[0], mean_range[1], size=m)
        s = rng.uniform(sigma_range[0], sigma_range[1], size=m)
        amps[i, :m], means[i, :m], sigmas[i, :m] = a, mu, s
        params.append({"family": "gmm", "amps": a.copy(), "means": mu.copy(), "sigmas": s.copy()})
    return ms, amps, means, sigmas, params


def _sample_gmm_symmetric(
    rng: np.random.Generator,
    n: int,
    m_min: int,
    m_max: int,
    sigma_range: list[float],
    amplitude_range: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """镜像对称 GMM 族：中心凸起 + 成对凸起（±m 同幅度、同宽度）。

    M=2 → 一对；M=3 → 一对 + 中心；M=4 → 两对。
    """
    ms = rng.integers(m_min, m_max + 1, size=n)
    amps = np.zeros((n, m_max))
    means = np.zeros((n, m_max))
    sigmas = np.zeros((n, m_max))
    params = []
    for i in range(n):
        m = int(ms[i])
        n_pairs, has_center = divmod(m, 2)
        a_list: list[float] = []
        mu_list: list[float] = []
        s_list: list[float] = []
        for _ in range(n_pairs):
            pos = float(rng.uniform(0.06, 0.45))
            amp = float(rng.uniform(amplitude_range[0], amplitude_range[1]))
            sig = float(rng.uniform(sigma_range[0], sigma_range[1]))
            a_list += [amp, amp]
            mu_list += [pos, -pos]
            s_list += [sig, sig]
        if has_center:
            a_list += [float(rng.uniform(amplitude_range[0], amplitude_range[1]))]
            mu_list += [0.0]
            s_list += [float(rng.uniform(sigma_range[0], sigma_range[1]))]
        order = rng.permutation(m)
        a = np.asarray(a_list)[order]
        mu = np.asarray(mu_list)[order]
        s = np.asarray(s_list)[order]
        amps[i, :m], means[i, :m], sigmas[i, :m] = a, mu, s
        params.append({"family": "gmm", "amps": a.copy(), "means": mu.copy(), "sigmas": s.copy()})
    return ms, amps, means, sigmas, params


def sample_parameters(
    n_samples: int,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """分层 LHS 采样。

    参数
    ----
    n_samples : 样本总数
    cfg       : 需包含 dataset 配置与 cfg["forward"]（正演配置内容）；
                cfg["symmetry"] = "mirror" 时生成镜像对称电流分布（v1.1 起）
    rng       : 显式随机数发生器

    返回 dict：
    shape_id (N,) uint8 / shape (list[str]) / W (N,) m / family (N,) uint8 /
    slope (N,) / j_params_list (list[dict]) / j_params_matrix (N, 17)
    """
    fwd = cfg["forward"]
    shapes: list[str] = list(fwd["shapes"])
    weights = [float(cfg["geometry"]["shape_weights"][s]) for s in shapes]
    counts = _allocate(n_samples, weights)
    symmetric = str(cfg.get("symmetry", "none")).lower() == "mirror"

    w_um = cfg["geometry"]["W_um"]
    f_cfg = fwd["modulation"]["fourier"]
    g_cfg = fwd["modulation"]["gmm"]
    slope_cfg = fwd["trapezoid"]

    shape_ids = np.zeros(n_samples, dtype=np.uint8)
    shape_names: list[str] = []
    W = np.zeros(n_samples)
    family = np.zeros(n_samples, dtype=np.uint8)
    slope = np.zeros(n_samples)
    j_params_list: list[dict] = []
    j_matrix = np.zeros((n_samples, J_PARAMS_DIM), dtype=np.float32)

    cursor = 0
    for shape, n_s in zip(shapes, counts):
        n_s = int(n_s)
        lhs = qmc.LatinHypercube(d=1, seed=rng)
        W[cursor : cursor + n_s] = (
            w_um[0] + lhs.random(n_s)[:, 0] * (w_um[1] - w_um[0])
        ) * 1e-6
        fam = rng.integers(0, 2, size=n_s)
        family[cursor : cursor + n_s] = fam
        shape_ids[cursor : cursor + n_s] = SHAPE_IDS[shape]
        shape_names.extend([shape] * n_s)

        n_fourier = int((fam == 0).sum())
        n_gmm = n_s - n_fourier
        ks, coeffs, p_f = _sample_fourier(
            rng, n_fourier, int(f_cfg["k_max"]), float(f_cfg["coeff_bound"]),
            symmetric=symmetric,
        )
        if n_gmm > 0:
            if symmetric:
                ms, amps, means, sigmas, p_g = _sample_gmm_symmetric(
                    rng,
                    n_gmm,
                    int(g_cfg["n_bumps_min"]),
                    int(g_cfg["n_bumps_max"]),
                    g_cfg["sigma_range"],
                    g_cfg["amplitude_range"],
                )
            else:
                ms, amps, means, sigmas, p_g = _sample_gmm(
                    rng,
                    n_gmm,
                    int(g_cfg["n_bumps_min"]),
                    int(g_cfg["n_bumps_max"]),
                    g_cfg["sigma_range"],
                    g_cfg["mean_range"],
                    g_cfg["amplitude_range"],
                )
        else:
            ms = np.zeros(0, dtype=int)
            amps = means = sigmas = np.zeros((0, int(g_cfg["n_bumps_max"])))
            p_g = []

        i_f = 0
        i_g = 0
        for j in range(n_s):
            idx = cursor + j
            if fam[j] == 0:
                k = int(ks[i_f])
                j_matrix[idx, 0] = k
                j_matrix[idx, 1 : 1 + 2 * k] = coeffs[i_f, :k, :].reshape(-1)
                j_params_list.append(p_f[i_f])
                i_f += 1
            else:
                m = int(ms[i_g])
                j_matrix[idx, 0] = m
                j_matrix[idx, 1 : 1 + m] = amps[i_g, :m]
                j_matrix[idx, 5 : 5 + m] = means[i_g, :m]
                j_matrix[idx, 9 : 9 + m] = sigmas[i_g, :m]
                j_params_list.append(p_g[i_g])
                i_g += 1
            if shape == "trapezoid":
                slope[idx] = rng.uniform(slope_cfg["min_slope"], slope_cfg["max_slope"])
                j_params_list[-1] = {**j_params_list[-1], "slope": float(slope[idx])}
        cursor += n_s

    return {
        "shape_id": shape_ids,
        "shape": shape_names,
        "W": W,
        "family": family,
        "slope": slope,
        "j_params_list": j_params_list,
        "j_params_matrix": j_matrix,
    }
