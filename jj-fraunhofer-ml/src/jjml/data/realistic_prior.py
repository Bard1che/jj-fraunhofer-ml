"""现实性先验采样（M8）：几何 / 剖面 / 测量代理。

三块内容对应 PLAN_v3 §3.4–§3.7 里"从占位符换成有出处的先验"：

1. **几何**：真实器件是矩形或圆角矩形，W 跨量级（log-U），结长 L_j 与电极长 L_s
   分开采样（v1/v2 里前者被 d_eff 吸收、后者被 λ 吸收）。
2. **剖面**：镜像对称先验是 v1.1 的人为约束。这里提供两档非对称族：
   - `linear`：PLAN_v3 §3.2 的有界线性族（K≤3、Σ|a|+|b|≤0.4，正性由界保证）；
   - `legacy`：v1.0 数据集那一族（exp-Fourier + GMM，幅度大得多），用来给上界。
3. **测量**：RSJ + 电压判据 → 近节点正偏差；绝对噪声 → 异方差；
   B 标定按 cooldown 块共享 → 系统误差。**这是代理**，M9 会用完整 V(I) 模拟器替换。

所有随机性走显式 `rng`（AGENTS.md 约定 6）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..physics.forward import _modulation, _shape_profile
from ..physics.constants import N_RHO
from .sampling import _sample_fourier, _sample_gmm, _sample_gmm_symmetric

__all__ = [
    "GEOM_IDS",
    "MODEL_SHAPE_IDS",
    "FAMILY_IDS",
    "J_PARAMS_DIM",
    "sample_geometry",
    "sample_profiles",
    "build_raw_profile",
    "profiles_from_matrix",
    "draw_cooldowns",
    "measurement_proxy",
    "default_rho_grid",
]

# 几何名称 → 数据集里的 geom_id（4 = rounded_rect，模型看不见）
GEOM_IDS = {"rect": 0, "ellipse": 1, "diamond": 2, "trapezoid": 3, "rounded_rect": 4}
# 几何名称 → 模型输入用的 shape_id（圆角矩形在"已知版图"里就是矩形 = 0）
MODEL_SHAPE_IDS = {"rect": 0, "ellipse": 1, "diamond": 2, "trapezoid": 3, "rounded_rect": 0}
FAMILY_IDS = {"fourier": 0, "gmm": 1, "linear": 2}
# 与 data/sampling.py 相同的 17 列布局（linear 族复用 fourier 的 [K, a1, b1, ...]）
J_PARAMS_DIM = 17


def _allocate(n: int, weights: dict[str, float]) -> list[tuple[str, int]]:
    """按权重分配样本数（最大余数法），返回 [(name, count), ...]。"""
    names = list(weights)
    w = np.array([float(weights[k]) for k in names], dtype=float)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("shapes 权重必须非负且总和为正")
    raw = n * (w / w.sum())
    counts = np.floor(raw).astype(int)
    remainder = int(n - counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        counts[order[:remainder]] += 1
    return [(name, int(c)) for name, c in zip(names, counts)]


def _draw(rng: np.random.Generator, n: int, spec: dict[str, Any], name: str) -> np.ndarray:
    """按 {dist, lo, hi} 抽 n 个样本。"""
    dist = str(spec.get("dist", "uniform"))
    lo, hi = float(spec["lo"]), float(spec["hi"])
    if not hi > lo:
        raise ValueError(f"{name}: 需要 hi > lo")
    u = rng.random(n)
    if dist == "uniform":
        return lo + u * (hi - lo)
    if dist == "log_uniform":
        return np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))
    raise ValueError(f"{name}: 未知分布 {dist!r}")


def sample_geometry(n: int, geo_cfg: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """采样几何：形状、W、L_j、L_s、圆角。

    返回 dict（全部 SI，长度 m）：
        shape (n,) list[str] / geom_id (n,) uint8 / shape_id (n,) uint8（模型输入用）
        W (n,) / L_j (n,) / L_s (n,) / L_over_W (n,)（= L_s/W，v2 的 λ）
        corner_frac (n,)（= r/W，非圆角为 0）/ W_over_L (n,)（= W/L_j）
    """
    n = int(n)
    blocks = _allocate(n, geo_cfg["shapes"])
    shapes: list[str] = []
    for name, count in blocks:
        if name not in GEOM_IDS:
            raise ValueError(f"未知形状: {name!r}")
        shapes.extend([name] * count)
    shapes_arr = np.asarray(shapes)
    rng.shuffle(shapes_arr)

    W = _draw(rng, n, geo_cfg["W_um"], "W_um") * 1e-6
    L_j = _draw(rng, n, geo_cfg.get("L_j_um", {"dist": "uniform", "lo": 0.1, "hi": 1.0}), "L_j_um") * 1e-6
    ls_over_w = _draw(
        rng,
        n,
        geo_cfg.get("L_s_over_W", {"dist": "log_uniform", "lo": 0.1, "hi": 2.0}),
        "L_s_over_W",
    )

    corner_frac = np.zeros(n)
    is_round = shapes_arr == "rounded_rect"
    if np.any(is_round):
        spec = geo_cfg.get(
            "corner_radius_nm", {"dist": "log_uniform", "lo": 5.0, "hi": 50.0}
        )
        r = _draw(rng, int(is_round.sum()), spec, "corner_radius_nm") * 1e-9
        # 物理约束：r <= L_j/2（保证边际剖面非负）且 r <= W/2（圆角半径不能超过半宽）
        r = np.minimum(r, 0.5 * L_j[is_round])
        r = np.minimum(r, 0.5 * W[is_round])
        corner_frac[is_round] = r / W[is_round]

    return {
        "shape": [str(s) for s in shapes_arr],
        "geom_id": np.array([GEOM_IDS[s] for s in shapes_arr], dtype=np.uint8),
        "shape_id": np.array([MODEL_SHAPE_IDS[s] for s in shapes_arr], dtype=np.uint8),
        "W": W,
        "L_j": L_j,
        "L_s": ls_over_w * W,
        "L_over_W": ls_over_w,
        "corner_frac": corner_frac,
        "W_over_L": W / L_j,
    }


def sample_profiles(
    shapes: list[str],
    prof_cfg: dict[str, Any],
    fwd_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """采样电流调制族。

    返回：family (n,) uint8 / j_params_list (list[dict]) / j_params_matrix (n,17) / slope (n,)
    """
    n = len(shapes)
    family_name = str(prof_cfg.get("family", "legacy"))
    slope_cfg = fwd_cfg.get("trapezoid", {"min_slope": 0.2, "max_slope": 0.4})
    slope = np.zeros(n)
    for i, s in enumerate(shapes):
        if s == "trapezoid":
            slope[i] = rng.uniform(float(slope_cfg["min_slope"]), float(slope_cfg["max_slope"]))

    family = np.zeros(n, dtype=np.uint8)
    matrix = np.zeros((n, J_PARAMS_DIM), dtype=np.float32)
    params: list[dict[str, Any]] = []

    if family_name == "linear":
        k_max = int(prof_cfg.get("k_max", 3))
        bound = float(prof_cfg.get("coeff_bound", 0.4))
        ks = rng.integers(1, k_max + 1, size=n)
        for i in range(n):
            k = int(ks[i])
            raw = rng.uniform(-1.0, 1.0, size=(k, 2))
            norm = float(np.abs(raw).sum())
            target = bound * float(rng.uniform(0.1, 1.0))
            if norm > 0:
                raw = raw * (target / norm)
            family[i] = FAMILY_IDS["linear"]
            matrix[i, 0] = k
            matrix[i, 1 : 1 + 2 * k] = raw.reshape(-1)
            params.append({"family": "linear", "coeffs": raw.copy(), "l1_bound": 1.0})
    elif family_name == "legacy":
        symmetric = str(prof_cfg.get("symmetry", "none")).lower() == "mirror"
        f_cfg = fwd_cfg["modulation"]["fourier"]
        g_cfg = fwd_cfg["modulation"]["gmm"]
        fam = rng.integers(0, 2, size=n)
        n_f, n_g = int((fam == 0).sum()), int((fam == 1).sum())
        ks, coeffs, p_f = _sample_fourier(
            rng, n_f, int(f_cfg["k_max"]), float(f_cfg["coeff_bound"]), symmetric=symmetric
        )
        if n_g > 0:
            if symmetric:
                ms, amps, means, sigmas, p_g = _sample_gmm_symmetric(
                    rng, n_g, int(g_cfg["n_bumps_min"]), int(g_cfg["n_bumps_max"]),
                    g_cfg["sigma_range"], g_cfg["amplitude_range"],
                )
            else:
                ms, amps, means, sigmas, p_g = _sample_gmm(
                    rng, n_g, int(g_cfg["n_bumps_min"]), int(g_cfg["n_bumps_max"]),
                    g_cfg["sigma_range"], g_cfg["mean_range"], g_cfg["amplitude_range"],
                )
        else:
            p_g, ms = [], np.zeros(0, dtype=int)
            amps = means = sigmas = np.zeros((0, int(g_cfg["n_bumps_max"])))
        i_f = i_g = 0
        for i in range(n):
            if fam[i] == 0:
                k = int(ks[i_f])
                family[i] = FAMILY_IDS["fourier"]
                matrix[i, 0] = k
                matrix[i, 1 : 1 + 2 * k] = coeffs[i_f, :k, :].reshape(-1)
                params.append(p_f[i_f])
                i_f += 1
            else:
                m = int(ms[i_g])
                family[i] = FAMILY_IDS["gmm"]
                matrix[i, 0] = m
                matrix[i, 1 : 1 + m] = amps[i_g, :m]
                matrix[i, 5 : 5 + m] = means[i_g, :m]
                matrix[i, 9 : 9 + m] = sigmas[i_g, :m]
                params.append(p_g[i_g])
                i_g += 1
    else:
        raise ValueError(f"未知剖面族: {family_name!r}")

    for i in range(n):
        if shapes[i] == "trapezoid":
            params[i] = {**params[i], "slope": float(slope[i])}

    return {
        "family": family,
        "j_params_list": params,
        "j_params_matrix": matrix,
        "slope": slope,
    }


def build_raw_profile(shape: str, v: np.ndarray, j_params: dict[str, Any] | None) -> np.ndarray:
    """形状剖面 × 调制（未归一化）。供 / 与归一化后写 HDF5。"""
    return _shape_profile(shape, v, j_params) * _modulation(v, j_params)


def draw_cooldowns(
    n: int,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 cooldown 块抽系统标定 (α, β)，块内共享。

    返回 (alpha (n,), beta_u (n,), cooldown_id (n,))；β 以 u 为单位（= 若干周期）。
    """
    n = int(n)
    size = int(cfg.get("cooldown_size", n))
    if size < 1:
        raise ValueError("cooldown_size 必须 >= 1")
    n_blocks = int(np.ceil(n / size))
    alpha_blocks = rng.uniform(*cfg["B_scale_range"], size=n_blocks)
    beta_blocks = rng.uniform(
        -float(cfg["B_offset_frac_of_period"]), float(cfg["B_offset_frac_of_period"]),
        size=n_blocks,
    )
    block_id = np.arange(n) // size
    return alpha_blocks[block_id], beta_blocks[block_id], block_id.astype(np.int32)


def measurement_proxy(
    ic: np.ndarray,
    grid: np.ndarray,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    alpha: float,
    beta_u: float,
) -> tuple[np.ndarray, np.ndarray]:
    """测量代理：场标定 → 电压判据(R SJ) → 绝对噪声。

        1. 场标定：观测轴 x_meas = α·x_true + β ⇒ 在 x_true = (x−β)/α 上取值
        2. 电压判据：I_meas = sqrt(I_c² + I_n²)，I_n = V_c/R_n（近节点正偏差）
        3. 噪声：I_obs = I_meas + ε，ε ~ N(0, σ_abs²)（**绝对**，故近节点相对误差大）

    返回 (ic_obs, params)，params = [σ_abs, 0, α, β, I_n]（与 noise_params 5 列布局对齐）。
    """
    ic = np.asarray(ic, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if ic.shape != grid.shape:
        raise ValueError("ic 与 grid 形状须一致")
    i_n = float(rng.uniform(*cfg["I_noise_frac"]))
    sigma_abs = float(rng.uniform(*cfg["sigma_abs_range"]))
    warped = np.interp((grid - float(beta_u)) / float(alpha), grid, ic)
    measured = np.hypot(warped, i_n)
    measured = measured + sigma_abs * rng.standard_normal(ic.size)
    return np.clip(measured, 0.0, None), np.array(
        [sigma_abs, 0.0, float(alpha), float(beta_u), i_n], dtype=np.float64
    )


def profiles_from_matrix(
    shape: str,
    matrix_row: np.ndarray,
    family_id: int,
    slope: float,
    corner_frac: float,
    W_over_L: float,
) -> dict[str, Any]:
    """把 HDF5 里的 17 列 j_params 还原成 forward 用的 dict（供复算/QC）。"""
    row = np.asarray(matrix_row, dtype=float)
    if int(family_id) == FAMILY_IDS["gmm"]:
        m = int(row[0])
        params: dict[str, Any] = {
            "family": "gmm",
            "amps": row[1 : 1 + m],
            "means": row[5 : 5 + m],
            "sigmas": row[9 : 9 + m],
        }
    else:
        k = int(row[0])
        params = {
            "family": "linear" if int(family_id) == FAMILY_IDS["linear"] else "fourier",
            "coeffs": row[1 : 1 + 2 * k].reshape(k, 2),
        }
        if int(family_id) == FAMILY_IDS["linear"]:
            params["l1_bound"] = 1.0
    if shape == "trapezoid":
        params["slope"] = float(slope)
    if shape == "rounded_rect":
        params["corner_frac"] = float(corner_frac)
        params["W_over_L"] = float(W_over_L)
    return params


def default_rho_grid(n: int = N_RHO) -> np.ndarray:
    """剖面网格 v ∈ [-1/2, 1/2]。"""
    return np.linspace(-0.5, 0.5, int(n))
