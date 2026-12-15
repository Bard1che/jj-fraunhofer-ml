"""正演模型 v2：Clem 2010 的有限条带屏蔽修正。对应 PLAN_v2.md §4（M6 可裁剪项）。

物理背景
--------
v1 假设结内相位差随 y 严格线性：Δγ = 2π·u·v，等价于"垂直场均匀穿透 + 无屏蔽电流"。
真实器件里，垂直磁场会在有限尺寸矩形条带中感应出屏蔽电流 j_y；它在结（x=0）处
沿 y 的分布不均匀，于是

    dΔγ/dy = (4πμ0λ²/φ0)·j_y(0, y)

Clem 2010（PRB 81, 144515；arXiv:1003.0839）在 Λ = 2λ²/d ≫ min(L, W)（弱屏蔽、
忽略自场）下用分离变量严格解出（该文 Eq. 11）：

    Δγ(y) = (16πB/(φ0·W)) Σ_{n≥0} (-1)^n/k_n³ · tanh(k_n·L/4) · sin(k_n·y)

    k_n = (2n+1)π/W

    I_c(B)/I_c(0) = (2/W)|∫_0^{W/2} cos[Δγ(y)] dy|            （该文 Eq. 15）

令 v = y/W，可写成无量纲形式（本模块的实现）：

    Δγ(v) = π·u₂·g(v; λ),        λ = L/W

    g(v; λ) = P(v; λ)/P(1/2; λ)
    P(v; λ) = Σ_n (-1)^n · T_n · sin((2n+1)πv) / (2n+1)³
    T_n     = tanh[(2n+1)πλ/4]

于是：
- g(±1/2) = ±1，u₂ ≡ Δγ(W/2)/π 是"边缘相位/π"，~8 个瓣仍落在 u₂∈[-8,8]（与 v1 的
  u 网格同规格、同分辨率）；
- λ → 0 时 g → 2v，**严格退回 v1**（修正项是 O(λ) 的剖面形状修正，幅值极小）；
- λ → ∞ 时 T_n → 1，g 变成 Clem/Moshe 的"展宽"剖面（g(v) > 2v，即等效于中心峰化的
  电流分布）。

磁通标度（关键，与 v1 不同）
---------------------------
v2 的天然无量纲磁通不是 v1 的 u = B·W·d_eff/φ0，而是

    u₂ = (16/π³)·S(λ)·(B·W²/φ0),      S(λ) = P(1/2; λ) = Σ_n T_n/(2n+1)³

因此"单位 u₂"对应的物理场（= Clem Eq. 16 的渐近周期 ΔB）是

    B₁ = π³φ0 / (16·S(λ)·W²)

极限：λ→∞ 时 S = 7ζ(3)/8 = 1.0518 → B₁ = 1.843 φ0/W²（Clem Fig. 5 的标度）；
λ≪1 时 S ≈ π³λ/32 → B₁ = 2φ0/(W·L)（Clem Eq. 13）。

与 v1 的关系：同一物理场下 u/u₂ = (16/π³)S·(d_eff/W)⁻¹，即 v2 的图案**周期比 v1
小 κ ≈ 0.54·W/d_eff 倍**（本项目参数下 5–50 倍）。因此不能把 v2 曲线直接塞进 v1 的
u 网格（会严重欠采样）；数据集一律用 v2 自己的 u₂ 表示，磁通标度差在
reports/M6_clem_screening.md 里单独讨论。

几何约定
--------
与 v1 一致：形状只通过边缘剖面 ρ(v) 进入；屏蔽解按**同宽 W、同长 L 的矩形条带**
计算，λ = L/W 是唯一的几何参数（Clem 只解了矩形条带；椭圆/菱形条带的推广见
Fermin et al., PRB 107, 064502 (2023)，本项目不实现）。
"""

from __future__ import annotations

import numpy as np

from .constants import D_EFF_DEFAULT, N_RHO, PHI0
from .forward import _modulation, _shape_profile, trapz_weights

__all__ = [
    "CLEM_N_TERMS",
    "CLEM_N_TERMS_MAX",
    "clem_odd_orders",
    "auto_n_terms",
    "clem_edge_sum",
    "clem_edge_coeff",
    "clem_profile",
    "clem_profile_batch",
    "clem_u2_from_B",
    "clem_flux_per_u2",
    "clem_first_zero_B",
    "clem_interp_edge_coeff",
    "ic_curve_v2",
    "forward_sample_v2",
]

# 奇数阶截断：n = 0..N-1 对应 (2n+1) = 1,3,...,2N-1。
# 级数以 1/(2n+1)³ 收敛；对 λ ≥ 0.1，N=201 时剖面误差 ~1e-5（tests 里有收敛性检查）。
CLEM_N_TERMS = 201
# λ 很小时 tanh 要到 n* ~ 4/(πλ) 才饱和，此时按 auto_n_terms 提高截断。
CLEM_N_TERMS_MAX = 20001


def clem_odd_orders(n_terms: int = CLEM_N_TERMS) -> np.ndarray:
    """级数用到的奇数 (2n+1)，形状 (n_terms,)。"""
    if int(n_terms) < 1:
        raise ValueError("n_terms 须 >= 1")
    return np.arange(1, 2 * int(n_terms), 2, dtype=float)


def auto_n_terms(l_over_w: float, base: int = CLEM_N_TERMS) -> int:
    """按 λ 自适应选择截断：λ≪1 时 tanh[(2n+1)πλ/4] 要到 n ~ 4/(πλ) 才饱和。"""
    lam = max(float(l_over_w), 1e-12)
    need = int(np.ceil(4.0 / (np.pi * lam))) + 8
    return int(min(CLEM_N_TERMS_MAX, max(int(base), need)))


def _clem_terms(l_over_w: float, n_terms: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 (m, A)：m = 2n+1，A_n = (-1)^n · tanh(mπλ/4) / m³。"""
    lam = float(l_over_w)
    if not np.isfinite(lam) or lam < 0.0:
        raise ValueError("L/W 必须为非负有限数")
    m = clem_odd_orders(n_terms)
    sign = np.where(((m - 1.0) / 2.0).astype(int) % 2 == 0, 1.0, -1.0)
    tanh = np.tanh(m * np.pi * lam / 4.0)
    return m, sign * tanh / m**3


def clem_edge_sum(l_over_w: float, n_terms: int | None = None) -> float:
    """S(λ) = P(1/2; λ) = Σ_n T_n/(2n+1)³（因为 (-1)^n·sin((2n+1)π/2) = 1）。

    λ→∞ 时 → 7ζ(3)/8 = 1.051800；λ≪1 时 → π³λ/32。
    """
    n = auto_n_terms(l_over_w) if n_terms is None else int(n_terms)
    m, a = _clem_terms(l_over_w, n)
    return float(np.sum(np.abs(a)))  # tanh ≥ 0，故 |A_n| = T_n/m³


def clem_edge_coeff(l_over_w: float, n_terms: int | None = None) -> float:
    """Δγ(W/2)/(B·W²/φ0) = (16/π²)·S(λ)；λ→∞ 时 = 1.7053（Clem Eq. 12）。"""
    return 16.0 * clem_edge_sum(l_over_w, n_terms) / np.pi**2


def clem_interp_edge_coeff(l_over_w: float) -> float:
    """Clem Eq. (14) 的插值近似，仅用于交叉验证（与级数最大差 ~8%，见 tests）。

        Δγ(W/2) ≈ (14ζ(3)BW²/π²φ0)·tanh[π³(L/W)/(28ζ(3))]
    """
    return 1.705258 * np.tanh(np.pi**3 * float(l_over_w) / (28.0 * 1.2020569))


def clem_profile(
    v: np.ndarray,
    l_over_w: float,
    n_terms: int | None = None,
) -> np.ndarray:
    """归一化相位剖面 g(v; λ)：g(±1/2) = ±1，λ→0 时 g → 2v。"""
    v = np.asarray(v, dtype=float)
    if v.ndim != 1:
        raise ValueError("v 须为一维")
    n = auto_n_terms(l_over_w) if n_terms is None else int(n_terms)
    m, a = _clem_terms(l_over_w, n)
    p = np.sin(np.pi * np.outer(v, m)) @ a
    return p / float(np.abs(a).sum())


def clem_profile_batch(
    v: np.ndarray,
    l_over_w: np.ndarray,
    n_terms: int = CLEM_N_TERMS,
) -> np.ndarray:
    """批量版 g(v; λ)：v (J,)，λ (N,) → (N, J)。固定截断（用于绘图/诊断）。"""
    v = np.asarray(v, dtype=float)
    lams = np.atleast_1d(np.asarray(l_over_w, dtype=float))
    m, _ = _clem_terms(0.0, n_terms)
    sign = np.where(((m - 1.0) / 2.0).astype(int) % 2 == 0, 1.0, -1.0)
    tanh = np.tanh(m[None, :] * np.pi * lams[:, None] / 4.0)
    a = sign[None, :] * tanh / m[None, :] ** 3
    p = np.sin(np.pi * np.outer(v, m)) @ a.T  # (J, N)
    return (p / np.abs(a).sum(axis=1)[None, :]).T


def clem_flux_per_u2(W: float, L_over_W: float, phi0: float = PHI0) -> float:
    """单位 u₂（=Δγ(W/2)/π）对应的物理磁场 [T]：

        B₁ = π³·φ0 / (16·S(λ)·W²)

    与 Clem Eq. (16) 的渐近周期 ΔB 相同。
    """
    return np.pi**3 * phi0 / (16.0 * clem_edge_sum(L_over_W) * float(W) ** 2)


def clem_u2_from_B(B: float, W: float, L_over_W: float, phi0: float = PHI0) -> float:
    """物理场 B [T] → v2 无量纲磁通 u₂。"""
    return float(B) / clem_flux_per_u2(W, L_over_W, phi0)


def clem_first_zero_B(W: float, L_over_W: float, phi0: float = PHI0) -> float:
    """矩形结第一个零点的物理场 [T]（u₂ ≈ 1；大 n 时等于 Eq. 16 的周期）。"""
    return clem_flux_per_u2(W, L_over_W, phi0)


def ic_curve_v2(
    u2_grid: np.ndarray,
    rho_v: np.ndarray,
    v_grid: np.ndarray,
    l_over_w: float,
    weights: np.ndarray | None = None,
    n_terms: int | None = None,
) -> np.ndarray:
    """v2 正演：由剖面 ρ(v) 与 λ=L/W 计算 I_c(u₂)/I_c(0)。

        I_c(u₂) = |∫ ρ(v)·exp(i·π·u₂·g(v;λ)) dv| / ∫ ρ(v) dv

    参数
    ----
    u2_grid : (N_u,) v2 无量纲磁通（= 边缘相位/π）
    rho_v   : (J,) 剖面采样（非负）
    v_grid  : (J,) v = y/W 网格
    l_over_w: L/W（标量）
    """
    u = np.asarray(u2_grid, dtype=float)
    rho = np.asarray(rho_v, dtype=float)
    v = np.asarray(v_grid, dtype=float)
    if u.ndim != 1 or rho.ndim != 1 or v.ndim != 1:
        raise ValueError("输入须为一维数组")
    if rho.size != v.size:
        raise ValueError("rho_v 与 v_grid 长度须一致")
    w = trapz_weights(v) if weights is None else np.asarray(weights, dtype=float)
    total = float(w @ rho)
    if not total > 0.0:
        raise ValueError("rho 的加权积分必须为正")
    g = clem_profile(v, l_over_w, n_terms=n_terms)
    phase = np.pi * np.outer(u, g)
    re = np.cos(phase) @ (rho * w)
    im = np.sin(phase) @ (rho * w)
    return np.hypot(re, im) / total


def forward_sample_v2(
    shape: str,
    W: float,
    L_over_W: float,
    j_params: dict | None,
    u2_grid: np.ndarray,
    d_eff: float = D_EFF_DEFAULT,
    n_rho: int = N_RHO,
    n_terms: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """采样一个完整 v2 正演样本。

    返回 (ic, rho_label, v_grid, b_per_u2_T)：b_per_u2_T 是该样本的物理场标度
    B₁ = π³φ0/(16 S W²) [T per u₂]，可用于把 u₂ 轴换回 mT。

    d_eff 仅为 API 兼容保留：v2 的磁通标度由 (W, L) 决定，不再含 d_eff。
    """
    v_grid = np.linspace(-0.5, 0.5, n_rho)
    rho_raw = _shape_profile(shape, v_grid, j_params) * _modulation(v_grid, j_params)
    ic = ic_curve_v2(u2_grid, rho_raw, v_grid, L_over_W, n_terms=n_terms)
    w = trapz_weights(v_grid)
    rho_label = rho_raw / float(w @ rho_raw)
    b_per_u2 = clem_flux_per_u2(W, L_over_W)
    return ic, rho_label, v_grid, b_per_u2
