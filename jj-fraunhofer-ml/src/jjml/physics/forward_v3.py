"""正演模型 v3：现实几何 / 材料 / CPR 谐波 / 磁通聚焦（M9）。对应 PLAN_v3.md §3.1–§3.2。

v3 在 v1（理想平面结）与 v2（Clem 2010 弱屏蔽）之上加四件事，**每件都可单独关掉**，
关掉后必须严格退回旧模型（§3.8 的极限表就是靠这一点验收的）：

1. **磁通聚焦** `B_eff = η·B_ext`（L2）。η 是唯象因子：电极的 Meissner 屏蔽把外场
   挤进结区，使结"看到"的场比外场大。锚点是 Suominen 2017 实测 `Γ ≈ 3`；
   可选场依赖形式 `η(B) = 1 + (η0-1)/(1+(B/B_f)²)`（高场下 Meissner 屏蔽被淬灭，
   Γ → 1，Suominen 的 `B_f ≈ B_c1 = 8.2 mT`）。
2. **磁厚度由材料算出** `d_eff(T) = L_j + λ_L1(T) + λ_L2(T)`，
   `λ_L(T) = λ_L(0)/sqrt(1-(T/Tc)^4)`（L2）。M8 定案：垂直膜面场就是这一条；
   **不再固定 100 nm**，也不再独立采样 `d_eff`。
3. **CPR 谐波** `I(φ0) = Im ∫ j(v)·Σ_n c_n e^{i n Δγ(v)} dv`（L3）。
   有谐波以后 `I_c(B) ≠ |FT[j]|`：必须对结的相位偏置 φ0 取极大。
   两个后果写进报告：节点被抬高（node lifting），且曲线不再被 1 界住。
4. **非对称电流分布** `j(v) = 1 + Σ_k [a_k cos(kπv) + b_k sin(kπv)]`（L2）。
   复用 `physics.profiles.linear_modulation`（M8 已就绪）：`b_k ≠ 0` 即非镜像对称。

统一的无量纲磁通
----------------
v1 用 `u = B·W·d_eff/Φ0`，v2 用 `u₂ = (16/π³)S(λ)·B·W²/Φ0`，两者数值差 κ ≈ 0.54·W/d_eff
（5–50 倍，见 M6 报告）。v3 把它们统一成**同一个量**：

    u  ≡ Δγ(W/2)/π        （结边缘处的相位差除以 π）

于是相位剖面一律写成

    Δγ(v) = π·u·G(v),     G(±1/2) = ±1

- 无屏蔽：`G(v) = 2v`，`u = B_eff·W·d_eff/Φ0` → 与 v1 的 `u` 逐字相同；
- Clem 屏蔽：`G(v) = g(v; L/W)`（`forward_v2.clem_profile`），
  `u = (16/π³)S(λ)·B_eff·W²/Φ0` → 与 v2 的 `u₂` 逐字相同。

因此 `u ∈ [-8, 8]` 对所有模型都是"8 个瓣"，旧数据/旧工具链的网格约定可以直接沿用。
`u` 与物理场的换算集中在 `flux_per_u`（**唯一**的 B 轴入口）：

    B_ext/u = Φ0/(η·W·d_eff)              （screening="none"）
    B_ext/u = π³Φ0/(16·S(λ)·η·W²)         （screening="clem"；d_eff 不进入）

**注意（写报告必须带）**：screening="none" 时图案只依赖乘积 `η·W·d_eff`，
所以单条曲线无法把 η 与 d_eff 分开（`η·d_eff` 的简并，见 reports/M9_physics_v3.md）。
screening="clem" 时 d_eff 根本不进入图案——这与 M6 的结论一致，也是"强屏蔽区需要 η
而不是 Clem"的另一个理由。

自场（L4）
----------
`W/λ_J ≳ 0.5` 时自场不可忽略（PLAN_v3 §3.1 的 L4，标为**可选**）。v3 本轮**不求解**
sine-Gordon，只提供 `self_field_ratio` / `self_field_flag` 把这类样本标出来
（`meta/self_field_flag`），数据集生成时可以据此过滤——"不要全局打开"。
`solve_self_field` 留成显式 `NotImplementedError`，避免有人误以为已经实现。

坐标与单位
----------
- 全部 SI：长度 m、`B` T、`j_c` A/m²；`u` 无量纲。
- `rho_v` 是**未归一化**的剖面权重（与 v1/v2 一致），内部按 `weights` 归一到 ∫ρdv。
- 随机性一律由调用方用显式 `rng` 注入（本模块本身不含随机数）。
"""

from __future__ import annotations

import numpy as np

from . import forward_v2 as f2
from .applicability import SELF_FIELD_MAX_W_OVER_LAMBDA_J, josephson_penetration
from .constants import D_EFF_DEFAULT, N_RHO, PHI0
from .forward import _modulation, _shape_profile, trapz_weights

__all__ = [
    "SCREENING_MODES",
    "ETA_MODELS",
    "N_PHI_DEFAULT",
    "lambda_ratio_T",
    "lambda_london",
    "magnetic_thickness_T",
    "flux_focusing",
    "flux_per_u",
    "u_from_B",
    "B_from_u",
    "phase_shape",
    "phase_radians",
    "cpr_coefficients",
    "harmonic_amplitudes",
    "ic_from_amplitudes",
    "ic_curve_v3",
    "forward_sample_v3",
    "self_field_ratio",
    "self_field_flag",
    "solve_self_field",
]

# 屏蔽项：none = 无屏蔽（v1 相位 + η + d_eff(T)），clem = Clem 2010 弱屏蔽
SCREENING_MODES = ("none", "clem")
# 磁通聚焦的场依赖：constant = η 不随场变；meissner = 高场饱和到 1
ETA_MODELS = ("constant", "meissner")
# φ0 网格点数：I(φ0) 是 ≤3 次三角多项式，128 点 + 三点抛物线细化，
# 与 8192 点参考相比最大相对误差 ~1e-6（tests 里验）；解析（只有 c1）时不用网格。
N_PHI_DEFAULT = 128
# CPR 系数低于此值视为 0（决定谐波截断到几阶）
CPR_ZERO_TOL = 1e-12


# ---------------------------------------------------------------------------
# 材料 / 温度
# ---------------------------------------------------------------------------
def lambda_ratio_T(T: float, Tc: float) -> float:
    """London 穿透的温度因子 `λ_L(T)/λ_L(0) = 1/sqrt(1-(T/Tc)^4)`。

    要求 `0 ≤ T < Tc`：T → Tc 时发散（GL 的 λ(T) 本来就不该用在 Tc 附近），
    数据集采样把 T/Tc 上界设成 0.85（见 configs/dataset_v3.yaml）。
    """
    t = float(T)
    tc = float(Tc)
    if not np.isfinite(tc) or tc <= 0.0:
        raise ValueError("Tc 必须为有限正数")
    if not np.isfinite(t) or t < 0.0:
        raise ValueError("T 必须为非负有限数")
    if t >= tc:
        raise ValueError(f"T = {t} 须严格小于 Tc = {tc}（λ_L(T) 在 Tc 处发散）")
    return float(1.0 / np.sqrt(1.0 - (t / tc) ** 4))


def lambda_london(lambda_L0: float, T: float = 0.0, Tc: float = 1.0) -> float:
    """`λ_L(T) = λ_L(0)/sqrt(1-(T/Tc)^4)`（m）。"""
    lam0 = float(lambda_L0)
    if not np.isfinite(lam0) or lam0 <= 0.0:
        raise ValueError("λ_L(0) 必须为有限正数")
    if T == 0.0:
        return lam0
    return lam0 * lambda_ratio_T(T, Tc)


def magnetic_thickness_T(
    L_j: float,
    lambda_L1_0: float,
    lambda_L2_0: float | None = None,
    *,
    T: float = 0.0,
    Tc: float = 1.0,
    Tc2: float | None = None,
) -> float:
    """垂直膜面场的磁厚度 `d_eff(T) = L_j + λ_L1(T) + λ_L2(T)`（m）。

    M8 定案（HANDOVER §4 决策 13）：**垂直场**几何的 `d_eff` 是结长加两侧穿透深度，
    与"面内场"的 `d_barrier + λ1 + λ2` 不是同一个量，不要再写混。
    `lambda_L2_0` 缺省表示两侧同材料同温度（λ2 = λ1）。
    """
    lj = float(L_j)
    if not np.isfinite(lj) or lj <= 0.0:
        raise ValueError("L_j 必须为有限正数")
    tc2 = Tc if Tc2 is None else float(Tc2)
    l1 = lambda_london(lambda_L1_0, T, Tc)
    lam2_0 = lambda_L1_0 if lambda_L2_0 is None else lambda_L2_0
    l2 = lambda_london(lam2_0, T, tc2)
    return lj + l1 + l2


# ---------------------------------------------------------------------------
# 磁通聚焦
# ---------------------------------------------------------------------------
def flux_focusing(
    B,
    eta0: float = 1.0,
    *,
    model: str = "constant",
    B_f: float = 8.2e-3,
):
    """磁通聚焦因子 `η(B) = B_eff/B_ext`（> 1 表示场被挤进结区）。

    - `model="constant"`：`η ≡ η0`；
    - `model="meissner"`：`η(B) = 1 + (η0-1)/(1+(B/B_f)²)`，
      B → 0 时 η0、B ≫ B_f 时 → 1（Meissner 屏蔽被淬灭）。锚点 Suominen 2017：
      Γ ≈ 3 在低场、`B_f ≈ B_c1 = 8.2 mT`（`configs/devices.yaml` 里是 A 级实测）。

    标量输入返回 float，数组输入返回 ndarray。
    """
    e0 = float(eta0)
    if not np.isfinite(e0) or e0 < 1.0:
        raise ValueError("η0 必须 >= 1（磁通聚焦只会让结看到的场变大）")
    if model == "constant":
        arr = np.asarray(B, dtype=float)
        out = np.full(arr.shape, e0)
        return float(out) if arr.ndim == 0 else out
    if model == "meissner":
        bf = float(B_f)
        if not np.isfinite(bf) or bf <= 0.0:
            raise ValueError("meissner 模型需要正的 B_f")
        arr = np.asarray(B, dtype=float)
        out = 1.0 + (e0 - 1.0) / (1.0 + (arr / bf) ** 2)
        return float(out) if arr.ndim == 0 else out
    raise ValueError(f"未知 η 模型: {model!r}（可选 {ETA_MODELS}）")


# ---------------------------------------------------------------------------
# 磁通标度：u ↔ B（唯一的 B 轴入口）
# ---------------------------------------------------------------------------
def flux_per_u(
    W: float,
    d_eff: float | None = None,
    *,
    eta: float = 1.0,
    screening: str = "none",
    l_over_w: float | None = None,
) -> float:
    """单位 `u` 对应的外场 [T/u]（`u = 边缘相位/π`）。

    - `screening="none"`：`B/u = Φ0/(η·W·d_eff)`，`d_eff` 必填；
    - `screening="clem"`：`B/u = π³Φ0/(16·S(λ)·η·W²)`，`d_eff` 不参与
      （v2 已如此；这也是"用 Clem 拟合 d_eff 是没意义的"的根源）。

    `eta` 在这里承担 `B_eff = η·B_ext` 的角色：`η` 越大，同样的外场给出越大的 `u`。
    """
    w = float(W)
    if not np.isfinite(w) or w <= 0.0:
        raise ValueError("W 必须为有限正数")
    e = float(eta)
    if not np.isfinite(e) or e <= 0.0:
        raise ValueError("η 必须为有限正数")
    if screening == "none":
        if d_eff is None:
            raise ValueError("screening='none' 需要 d_eff")
        d = float(d_eff)
        if not np.isfinite(d) or d <= 0.0:
            raise ValueError("d_eff 必须为有限正数")
        return PHI0 / (e * w * d)
    if screening == "clem":
        if l_over_w is None:
            raise ValueError("screening='clem' 需要 l_over_w = L_s/W")
        return np.pi**3 * PHI0 / (16.0 * f2.clem_edge_sum(float(l_over_w)) * e * w**2)
    raise ValueError(f"未知屏蔽模式: {screening!r}（可选 {SCREENING_MODES}）")


def u_from_B(
    B,
    W: float,
    *,
    d_eff: float | None = None,
    eta: float = 1.0,
    screening: str = "none",
    l_over_w: float | None = None,
):
    """物理外场 [T] → 无量纲磁通 u（标量或数组）。"""
    scale = flux_per_u(W, d_eff, eta=eta, screening=screening, l_over_w=l_over_w)
    return np.asarray(B, dtype=float) / scale


def B_from_u(
    u,
    W: float,
    *,
    d_eff: float | None = None,
    eta: float = 1.0,
    screening: str = "none",
    l_over_w: float | None = None,
):
    """无量纲磁通 u → 物理外场 [T]（标量或数组）。"""
    scale = flux_per_u(W, d_eff, eta=eta, screening=screening, l_over_w=l_over_w)
    return np.asarray(u, dtype=float) * scale


# ---------------------------------------------------------------------------
# 相位剖面
# ---------------------------------------------------------------------------
def phase_shape(
    v: np.ndarray,
    *,
    screening: str = "none",
    l_over_w: float | None = None,
) -> np.ndarray:
    """归一化相位形状 `G(v)`，满足 `G(±1/2) = ±1`。

    `screening="none"` → `G(v) = 2v`（此时 `Δγ(v) = π·u·2v = 2π·u·v`，与 v1 相同）；
    `screening="clem"` → `G(v) = g(v; λ)`（`forward_v2.clem_profile`，
    λ→0 时同样退回 2v）。
    """
    v = np.asarray(v, dtype=float)
    if v.ndim != 1:
        raise ValueError("v 须为一维")
    if screening == "none":
        return 2.0 * v
    if screening == "clem":
        if l_over_w is None:
            raise ValueError("screening='clem' 需要 l_over_w")
        return f2.clem_profile(v, float(l_over_w))
    raise ValueError(f"未知屏蔽模式: {screening!r}（可选 {SCREENING_MODES}）")


def phase_radians(
    v: np.ndarray,
    u: np.ndarray,
    *,
    screening: str = "none",
    l_over_w: float | None = None,
) -> np.ndarray:
    """相位差剖面 `Δγ(v) = π·u·G(v)`，返回 (N_u, J)。"""
    u = np.atleast_1d(np.asarray(u, dtype=float))
    g = phase_shape(v, screening=screening, l_over_w=l_over_w)
    return np.pi * np.outer(u, g)


# ---------------------------------------------------------------------------
# CPR 谐波与临界电流
# ---------------------------------------------------------------------------
def cpr_coefficients(c2: float = 0.0, c3: float = 0.0, *, tol: float = CPR_ZERO_TOL) -> np.ndarray:
    """CPR 系数 `[c1=1, c2, c3]`，末尾等于 0 的阶数被截掉（省算力）。"""
    c = np.array([1.0, float(c2), float(c3)], dtype=float)
    if not np.all(np.isfinite(c)):
        raise ValueError("CPR 系数必须有限")
    if np.any(np.abs(c) > 1.0):
        raise ValueError("CPR 系数幅度须 <= 1（c1 固定为 1，见 PLAN_v3 §3.2）")
    last = 0
    for i in range(c.size - 1, -1, -1):
        if abs(c[i]) > tol:
            last = i
            break
    return c[: last + 1].copy()


def harmonic_amplitudes(
    u_grid: np.ndarray,
    rho_v: np.ndarray,
    v_grid: np.ndarray,
    n_harm: int = 1,
    *,
    weights: np.ndarray | None = None,
    screening: str = "none",
    l_over_w: float | None = None,
) -> np.ndarray:
    """谐波复振幅 `Z_n(u) = ∫ ρ(v)·exp[i·n·π·u·G(v)] dv / ∫ρ dv`，返回 (N_u, n_harm)。

    `Z_1` 就是 v1 里 FT 的复数版本（`|Z_1|` = v1 的 `ic_curve`）。`n ≥ 2` 的第 n
    次谐波看到的相位是基波的 n 倍——这就是 node lifting 的来源。
    """
    u = np.atleast_1d(np.asarray(u_grid, dtype=float))
    rho = np.asarray(rho_v, dtype=float)
    v = np.asarray(v_grid, dtype=float)
    if u.ndim != 1 or rho.ndim != 1 or v.ndim != 1:
        raise ValueError("输入须为一维数组")
    if rho.size != v.size:
        raise ValueError("rho_v 与 v_grid 长度须一致")
    n_h = int(n_harm)
    if n_h < 1:
        raise ValueError("n_harm 须 >= 1")
    w = trapz_weights(v) if weights is None else np.asarray(weights, dtype=float)
    if w.size != v.size:
        raise ValueError("weights 与 v_grid 长度须一致")
    total = float(w @ rho)
    if not total > 0.0:
        raise ValueError("rho 的加权积分必须为正")

    g = phase_shape(v, screening=screening, l_over_w=l_over_w)
    # 一次 matmul 算完所有阶：u 堆成 (n_h*N_u,)，与 G 做外积
    orders = np.arange(1, n_h + 1, dtype=float)
    un = (orders[:, None] * u[None, :]).reshape(-1)  # (n_h*N_u,)
    phase = np.pi * np.outer(un, g)  # (n_h*N_u, J)
    cos_p = np.cos(phase) @ (rho * w)
    sin_p = np.sin(phase) @ (rho * w)
    z = (cos_p + 1j * sin_p).reshape(n_h, u.size).T / total
    return z


def ic_from_amplitudes(
    Z: np.ndarray,
    c: np.ndarray | None = None,
    *,
    n_phi: int = N_PHI_DEFAULT,
    refine: bool = True,
) -> np.ndarray:
    """由谐波振幅求归一化前的临界电流 `I_c/u0 = max_{φ0} |I(φ0)|`。

        I(φ0) = Σ_n c_n · Im[ e^{i n φ0} Z_n ] = Σ_n c_n [ sin(nφ0)·Re Z_n + cos(nφ0)·Im Z_n ]

    两点必须注意（都有对应测试）：

    1. 取的是 **|I(φ0)| 的极大**，不是 I 的极大：有谐波时 `I(φ0+π) ≠ -I(φ0)`
       （n 为奇/偶的项变号不同），所以正负极值不对称。
    2. 只有 c1 时 `|I(φ0)|` 与 φ0 无关（= |Z_1|），直接走解析路径；
       有谐波时在 n_phi 点网格上取极值，再用三点抛物线细化（与 8192 点参考差 ~1e-6）。
    """
    z = np.asarray(Z)
    if z.ndim == 1:
        z = z[:, None]
    if z.ndim != 2:
        raise ValueError("Z 形状须为 (N_u, n_harm)")
    n_h = z.shape[1]
    if c is None:
        c = np.ones(n_h)
    c = np.asarray(c, dtype=float).reshape(-1)
    if c.size != n_h:
        raise ValueError("c 的长度须与 Z 的谐波数一致")
    if n_h == 1:
        return np.abs(z[:, 0])

    n_phi = int(n_phi)
    if n_phi < 8:
        raise ValueError("n_phi 须 >= 8")
    re_z, im_z = z.real, z.imag  # (N_u, n_h)
    orders = np.arange(1, n_h + 1, dtype=float)
    ang = np.outer(2.0 * np.pi * np.arange(n_phi) / n_phi, orders)  # (n_phi, n_h)
    s = np.sin(ang) * c[None, :]
    cc = np.cos(ang) * c[None, :]
    vals = np.abs(s @ re_z.T + cc @ im_z.T)  # (n_phi, N_u)
    grid_max = vals.max(axis=0)
    if not refine:
        return grid_max

    cols = np.arange(vals.shape[1])
    idx = np.argmax(vals, axis=0)
    y1 = vals[idx, cols]
    y0 = vals[(idx - 1) % n_phi, cols]
    y2 = vals[(idx + 1) % n_phi, cols]
    den = y0 - 2.0 * y1 + y2
    safe = np.abs(den) > 1e-18
    delta = np.zeros_like(y1)
    delta[safe] = 0.5 * (y0[safe] - y2[safe]) / den[safe]
    peak = y1 - 0.25 * (y0 - y2) * np.clip(delta, -0.5, 0.5)
    # 抛物线顶点可能低于网格极大（局部极大落在格点上），取两者较大者
    return np.maximum(np.maximum(peak, grid_max), 0.0)


def ic_curve_v3(
    u_grid: np.ndarray,
    rho_v: np.ndarray,
    v_grid: np.ndarray,
    *,
    c2: float = 0.0,
    c3: float = 0.0,
    weights: np.ndarray | None = None,
    screening: str = "none",
    l_over_w: float | None = None,
    n_phi: int = N_PHI_DEFAULT,
    normalize: bool = True,
) -> np.ndarray:
    """v3 正演：`I_c(u)/I_c(0)`。

        I(φ0; u) = Im ∫ j(v)·Σ_n c_n·exp[i·n·π·u·G(v)+i·n·φ0] dv
        I_c(u)   = max_{φ0} |I(φ0; u)| / max_{φ0} |I(φ0; 0)|

    `c2 = c3 = 0` 且 `screening="none"` 时严格等于 `physics.forward.ic_curve`
    （tests 里验到 1e-12）；`screening="clem"` 且 λ→0 时同样退回 v1。
    """
    u = np.atleast_1d(np.asarray(u_grid, dtype=float))
    if u.ndim != 1:
        raise ValueError("u_grid 须为一维")
    c = cpr_coefficients(c2, c3)
    z = harmonic_amplitudes(
        u, rho_v, v_grid, c.size, weights=weights, screening=screening, l_over_w=l_over_w
    )
    ic = ic_from_amplitudes(z, c, n_phi=n_phi)
    if not normalize:
        return ic
    z0 = harmonic_amplitudes(
        np.zeros(1),
        rho_v,
        v_grid,
        c.size,
        weights=weights,
        screening=screening,
        l_over_w=l_over_w,
    )
    ic0 = float(ic_from_amplitudes(z0, c, n_phi=n_phi)[0])
    if not ic0 > 0.0:
        raise ValueError("I_c(0) 必须为正")
    return ic / ic0


def forward_sample_v3(
    shape: str,
    W: float,
    j_params: dict | None,
    u_grid: np.ndarray,
    *,
    d_eff: float = D_EFF_DEFAULT,
    c2: float = 0.0,
    c3: float = 0.0,
    screening: str = "none",
    l_over_w: float | None = None,
    n_rho: int = N_RHO,
    n_phi: int = N_PHI_DEFAULT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """采样一个完整 v3 正演样本，返回 `(ic, rho_label, v_grid)`。

    与 v1/v2 的分层一致：形状 → 未归一化剖面 → （可选）有界线性调制 → 归一化标签；
    曲线由 `ic_curve_v3` 给出。`W` / `d_eff` 只通过调用方的 `u_grid` 进入，
    本函数不参与 B 轴换算（见 `u_from_B` / `flux_per_u`）。
    """
    v_grid = np.linspace(-0.5, 0.5, int(n_rho))
    rho_raw = _shape_profile(shape, v_grid, j_params) * _modulation(v_grid, j_params)
    ic = ic_curve_v3(
        u_grid,
        rho_raw,
        v_grid,
        c2=c2,
        c3=c3,
        screening=screening,
        l_over_w=l_over_w,
        n_phi=n_phi,
    )
    w = trapz_weights(v_grid)
    rho_label = rho_raw / float(w @ rho_raw)
    return ic, rho_label, v_grid


# ---------------------------------------------------------------------------
# 自场（L4）：只做判据，不求解
# ---------------------------------------------------------------------------
def self_field_ratio(W: float, j_c: float, d_eff: float) -> float:
    """`W/λ_J`：> 0.5 时自场不可忽略（PLAN_v3 §3.1 / `applicability`）。

    `λ_J = sqrt(Φ0/(2π μ0 j_c d_eff))` 用的是**物理**磁厚度，不加 η
    （η 是图案的唯象修正，不改变真实的 Josephson 穿透深度）。
    """
    lam_j = josephson_penetration(float(j_c), float(d_eff))
    return float(W) / float(lam_j)


def self_field_flag(
    W: float,
    j_c: float,
    d_eff: float,
    *,
    threshold: float = SELF_FIELD_MAX_W_OVER_LAMBDA_J,
) -> int:
    """`W/λ_J > threshold` 返回 1（该样本的自场不可忽略），否则 0。"""
    return int(self_field_ratio(W, j_c, d_eff) > float(threshold))


def solve_self_field(*_args, **_kwargs):
    """L4（sine-Gordon 自场）**未实现**——显式抛错，避免被当成已有功能。

    PLAN_v3 §3.1 把 L4 标为"可选"，HANDOVER §8 的要求是"只在 `W/λ_J > 0.5` 的样本上
    启用、不要全局打开"。本轮的做法是：用 `self_field_flag` 把这类样本标出来，
    由数据生成器决定是否剔除；求解本身留到 M12（可辨识性/实验设计）之后按需实现。
    """
    raise NotImplementedError(
        "L4 自场（sine-Gordon）在 M9 未实现；请用 self_field_ratio/self_field_flag "
        "过滤 W/λ_J > 0.5 的样本，或等 M12 之后补上（PLAN_v3 §3.1 把 L4 标为可选）"
    )
