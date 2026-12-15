"""测量模拟器（M9）：完整 `V(I)` + 电压判据，替换 M8 的 `measurement_proxy` 代理。

PLAN_v3.md §3.7
---------------
真实 `I_c(B)` 不是直接测的，而是扫 `V(I)`、在固定电压判据 `V_c` 下取电流：

    过阻尼 RSJ：  V(I) = R_n·sqrt(I² − I_c²),   I > I_c
    电压判据：    I_meas = sqrt(I_c² + (V_c/R_n)²)
    测量噪声：    I_obs = I_meas + ε_I,  ε_I ~ N(0, σ_I²)
                 B_obs = α·B_true + β          （α、β 一次 cooldown 共享）

三个必须区分开的"误差"
----------------------
1. **判据偏差**（系统性、永远为正）：`I_meas = hypot(I_c, I_n)`，`I_n = V_c/R_n`。
   近节点 `I_c → 0` 时相对偏差发散（绝对偏差 ~I_n），这正是"节点附近的点最不可靠"的来源。
2. **噪声**（随机）：按 `noise_mode` 加在电流上（`"current"`，PLAN_v3 的 ε_I）
   或加在电压上（`"voltage"`，更接近实验：V(I) 曲线有电压噪声，
   判据交点由插值给出，`σ_I = σ_V/(dV/dI)` 在近节点最大）。
3. **扫描离散化**（系统性）：真实扫描的电流步长有限，判据交点靠插值。
   `sweep_points > 1` 时按"首个 V≥V_c 的相邻两点线性插值"求交点（这是真的 V(I) 模拟器）；
   `sweep_points = 0` 时用解析交点 `hypot`（与前者在 σ_V→0、步长→0 时一致，tests 里验）。

单位约定
--------
全部用**归一化单位**：电流以 `I_c(0)` 为单位、电压以 `R_n·I_c(0)` 为单位。
于是电压判据就是无量纲数 `i_noise = V_c/(R_n·I_c(0))`，它同时是"近节点绝对电流偏差"。
器件量换算见 `i_noise_frac_from_device`（Ghatak：V_c=2 μV、R_n=186 Ω、I_c=0.39 μA → 2.8 %）。
这样做的理由：本项目的正演只给**归一化**图案 `I_c(B)/I_c(0)`，不给绝对安培数
（见 reports/M9_physics_v3.md §局限）。

与 M8 `measurement_proxy` 的关系
--------------------------------
`realistic_prior.measurement_proxy` 已经实现了 `hypot` + 绝对噪声（即上面第 1、2 条），
但它的噪声只能加在电流上、也没有扫描离散化。本模块是它的超集，
并保留 M8 的接口与测试不动（`test_realistic_prior.py` 依赖它）。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "MEASURE_PARAM_NAMES",
    "NOISE_MODES",
    "i_noise_frac_from_device",
    "rsj_voltage",
    "rsj_map",
    "voltage_criterion_current",
    "extract_crossing",
    "measure_curve",
]

# meta/meas_params 的列（比 M8 的 5 列 noise_params 多一列 σ_V 与扫描点数）
MEASURE_PARAM_NAMES = ("sigma_abs", "sigma_v", "alpha", "beta_u", "i_noise", "sweep_points")
NOISE_MODES = ("current", "voltage")


def i_noise_frac_from_device(Vc_V: float, Rn_ohm: float, Ic0_A: float) -> float:
    """器件量 → 无量纲判据 `V_c/(R_n·I_c(0))`。

    例：Ghatak 2018（`R_N = 186 Ω`、`I_c = 0.39 μA`）取 `V_c = 2 μV`
    → 2e-6/(186·0.39e-6) = 2.8 %，即"近节点的绝对电流偏差是零场临界电流的 2.8 %"。
    """
    v, r, i = float(Vc_V), float(Rn_ohm), float(Ic0_A)
    if not np.isfinite(r) or r <= 0.0:
        raise ValueError("R_n 必须为有限正数")
    if not np.isfinite(i) or i <= 0.0:
        raise ValueError("I_c(0) 必须为有限正数")
    if not np.isfinite(v) or v < 0.0:
        raise ValueError("V_c 必须为非负有限数")
    return v / (r * i)


def rsj_voltage(I, Ic, Rn: float = 1.0):
    """过阻尼 RSJ 的直流 `I-V`：`V = R_n·sqrt(I²−I_c²)`（`I ≤ I_c` 时为 0）。

    归一化单位下 `Rn=1`。`I` 与 `Ic` 可广播。
    """
    i = np.asarray(I, dtype=float)
    ic = np.asarray(Ic, dtype=float)
    r = float(Rn)
    if not np.isfinite(r) or r <= 0.0:
        raise ValueError("R_n 必须为有限正数")
    return r * np.sqrt(np.clip(i**2 - ic**2, 0.0, None))


def rsj_map(ic: np.ndarray, i_sweep: np.ndarray, Rn: float = 1.0) -> np.ndarray:
    """整条 `V(I, B)` 二维图（供 QC/画图）：返回 `(N_B, N_I)`。"""
    ic = np.asarray(ic, dtype=float)
    i = np.asarray(i_sweep, dtype=float)
    if ic.ndim != 1 or i.ndim != 1:
        raise ValueError("ic 与 i_sweep 须为一维")
    return rsj_voltage(i[None, :], ic[:, None], Rn)


def voltage_criterion_current(Ic, i_noise):
    """电压判据的解析交点：`I_meas = sqrt(I_c² + (V_c/R_n)²)`（`i_noise = V_c/(R_n I_c0)`）。"""
    ic = np.asarray(Ic, dtype=float)
    n = np.asarray(i_noise, dtype=float)
    if np.any(n < 0.0):
        raise ValueError("i_noise 必须非负")
    return np.hypot(ic, n)


def extract_crossing(
    I_sweep: np.ndarray,
    V: np.ndarray,
    Vc: float,
    *,
    interp_on: str = "rsj",
) -> np.ndarray:
    """在（含噪）`V(I)` 扫描上找首个 `V ≥ V_c` 的交点，返回对应电流。

    `V` 可以是 `(N,)` 或 `(N, N_I)`；后者逐行提取。没有交点（扫描上限不够）返回 NaN。

    `interp_on` 是两个**精度差两个量级**的估计法（`reports/M9_physics_v3.md` §测量 有表）：

    - `"v"`：在首个超阈区间上对 `V` 做线性插值。近节点 `V ∝ sqrt(I−I_c)` 是平方根奇点，
      这个方法会**系统性低估** `I_c`，偏差 O(ΔI)（ΔI = 扫描步长）。
      它代表"不假思索地看第一个超阈点"的做法，用来量化扫描分辨率不够的代价。
    - `"rsj"`（默认）：利用 `V² = R_n²(I²−I_c²)` 在首个超阈点反解

          I_meas = sqrt(I₁² − (V₁/R_n)² + (V_c/R_n)²)

      对理想 RSJ 是**精确**的（与扫描步长无关，tests 里验到 1e-12），
      也正是一般实验中"拟合 V²–I 直线求截距"的做法。含电压噪声时噪声如实传播。
    """
    i = np.asarray(I_sweep, dtype=float)
    v = np.asarray(V, dtype=float)
    vc = float(Vc)
    if not np.isfinite(vc) or vc <= 0.0:
        raise ValueError("V_c 必须为有限正数")
    if i.ndim != 1:
        raise ValueError("I_sweep 须为一维")
    one_d = v.ndim == 1
    vv = v[None, :] if one_d else v
    if vv.ndim != 2 or vv.shape[1] != i.size:
        raise ValueError("V 的形状须为 (N_I,) 或 (N, N_I)，且最后一维与 I_sweep 一致")
    if interp_on not in ("v", "rsj"):
        raise ValueError("interp_on 只能取 'v' 或 'rsj'")

    above = vv >= vc
    has = above.any(axis=1)
    i1 = np.argmax(above, axis=1)  # 无交点时全 False → 0
    rows = np.arange(vv.shape[0])

    if interp_on == "v":
        i0 = np.maximum(i1 - 1, 0)
        v0 = vv[rows, i0]
        v1 = vv[rows, i1]
        den = v1 - v0
        ok = has & (np.abs(den) > 0.0)
        t = np.zeros_like(v0)
        t[ok] = (vc - v0[ok]) / den[ok]
        t = np.clip(t, 0.0, 1.0)
        out = i[i0] + t * (i[i1] - i[i0])
    else:
        # RSJ：V₁² = I₁² − I_c²（归一化 R_n=1）→ I_meas² = I₁² − V₁² + V_c²
        v1 = np.clip(vv[rows, i1], 0.0, None)
        out = np.sqrt(np.clip(i[i1] ** 2 - v1**2 + vc**2, 0.0, None))

    out = np.where(has, out, np.nan)
    # 第一个点就已超过判据：只能给扫描下限（信息不足）
    out = np.where(has & (i1 == 0), i[0], out)
    return out[0] if one_d else out


def measure_curve(
    ic: np.ndarray,
    grid: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    alpha: float = 1.0,
    beta_u: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """对一条干净的归一化曲线 `I_c(B)` 模拟一次测量，返回 `(ic_obs, params)`。

    参数
    ----
    ic, grid : 干净曲线与磁通轴（网格可以是无量纲 u，也可以是物理 B——只要求同刻度）
    cfg      : 见 `configs/dataset_v3.yaml::noise`；用到的键
        enabled             False → 原样返回（全零参数）
        I_noise_frac        [lo, hi]，`V_c/(R_n I_c0)`，即近节点绝对偏差
        sigma_abs_range     [lo, hi]，电流噪声（"current" 模式）
        sigma_v_frac        [lo, hi]，电压噪声（占 `V_c` 的比例，"voltage" 模式）
        noise_mode          "current"（默认，PLAN_v3 的 ε_I）| "voltage"
        sweep_points        0/1 = 解析交点；≥2 = 有限电流扫描 + 交点估计
        interp_on           扫描模式的估计法："rsj"（默认，精确）| "v"（朴素插值，O(ΔI) 偏差）
        sweep_max_frac      扫描上限（相对该曲线最大 I_c，默认 1.5）
        B_scale_range       场标定 α 的抽样范围（仅当调用方不给 alpha 时参考）
        keep_above_zero     是否 clip 到 ≥0（默认 True）
    rng      : 显式随机数发生器
    alpha, beta_u : cooldown 级的**系统性**标定（由调用方按块抽样，见 `realistic_prior.draw_cooldowns`）

    返回
    ----
    ic_obs : (N,) 观测到的归一化临界电流
    params : (6,) = MEASURE_PARAM_NAMES

    步骤（顺序有物理含义，不要调换）
    1. 场标定：观测轴 `x_obs = α·x_true + β` ⇒ 在 `x_true = (x_obs − β)/α` 上取值；
    2. 电压判据：解析 `hypot` 或有限扫描插值；
    3. 噪声：电流模式加 ε_I；电压模式在前一步的 V 曲线里加噪声；
    4. clip 到非负（真实测量里读不到负电流，负值说明判据/噪声失控）。
    """
    ic = np.asarray(ic, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if ic.shape != grid.shape:
        raise ValueError("ic 与 grid 形状须一致")
    if ic.ndim != 1:
        raise ValueError("ic 须为一维")
    names = MEASURE_PARAM_NAMES
    if not cfg.get("enabled", True):
        return ic.copy(), np.zeros(len(names))

    mode = str(cfg.get("noise_mode", "current"))
    if mode not in NOISE_MODES:
        raise ValueError(f"未知 noise_mode: {mode!r}（可选 {NOISE_MODES}）")

    i_noise = float(rng.uniform(*cfg.get("I_noise_frac", [0.005, 0.02])))
    sigma_abs = float(rng.uniform(*cfg.get("sigma_abs_range", [0.005, 0.02])))
    sigma_v_frac = float(rng.uniform(*cfg.get("sigma_v_frac", [0.0, 0.0])))
    n_sweep = int(cfg.get("sweep_points", 0))
    if mode == "voltage" and n_sweep < 2:
        raise ValueError(
            "noise_mode='voltage' 需要 sweep_points >= 2（电压噪声加在 V(I) 扫描上）"
        )

    # 1) 场标定（系统误差；一次 cooldown 内共享）
    warped = np.interp((grid - float(beta_u)) / float(alpha), grid, ic)

    # 2) 电压判据
    if n_sweep >= 2:
        sweep_max = float(cfg.get("sweep_max_frac", 1.5)) * max(
            1.0, float(np.max(np.abs(warped)))
        )
        i_sweep = np.linspace(0.0, sweep_max, n_sweep)
        v_map = rsj_map(warped, i_sweep)
        vc = max(i_noise, 1e-9)
        if mode == "voltage":
            v_map = v_map + (sigma_v_frac * vc) * rng.standard_normal(v_map.shape)
            v_map = np.clip(v_map, 0.0, None)
        measured = extract_crossing(
            i_sweep, v_map, vc, interp_on=str(cfg.get("interp_on", "rsj"))
        )
        # 扫描上限不够的样本退回解析交点
        bad = ~np.isfinite(measured)
        if np.any(bad):
            measured = np.where(bad, voltage_criterion_current(warped, i_noise), measured)
    else:
        measured = voltage_criterion_current(warped, i_noise)

    # 3) 噪声
    if mode == "current":
        observed = measured + sigma_abs * rng.standard_normal(measured.size)
    else:
        observed = measured
        if sigma_abs > 0.0:
            # 电源/放大器带来的绝对电流误差仍然存在（与电压噪声独立）
            observed = observed + sigma_abs * rng.standard_normal(observed.size)

    if cfg.get("keep_above_zero", True):
        observed = np.clip(observed, 0.0, None)

    params = np.array(
        [sigma_abs, sigma_v_frac, float(alpha), float(beta_u), i_noise, float(n_sweep)],
        dtype=np.float64,
    )
    return observed, params
