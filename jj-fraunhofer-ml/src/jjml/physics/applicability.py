"""模型适用域判据（M8 现实性审计）。对应 PLAN_v3.md §3.3 / §1.6。

背景
----
v1（理想平面结）与 v2（Clem 2010 弱屏蔽）都默认"屏蔽可以忽略"：v1 干脆没有屏蔽项，
v2 只给了有限 Λ 下的一阶修正，且推导前提是 **Λ ≫ min(L, W)**。真实器件是否落在这个
区间，必须用材料/几何参数先算三个特征长度，再谈反演。

三个长度
--------
1. Pearl 长度（二维薄膜的有效穿透深度）

       Λ = 2 λ_L² / d_film

   屏蔽电流在薄膜里的横向衰减尺度。判据 `Λ ≫ min(L_s, W)`：弱屏蔽（Clem 适用）。
   `Λ ≪ min(L_s, W)` 是**强屏蔽/磁通聚焦**区，v1/v2 都不适用，需要 η 唯象或 2D London。

2. Clem 长度

       ℓ = Φ0 / (4π μ0 λ_L² j_c)

   Clem 2010 的第二个前提 `W ≪ ℓ`：约瑟夫森电流不抑制电极的序参量。物理上等价于
   "结的自场远小于穿透场"。j_c 越高越危险（10⁶ A/cm² 量级会掉到 μm 量级）。

3. Josephson 穿透深度

       λ_J = sqrt( Φ0 / (2π μ0 j_c d_eff) )

   判据 `W ≪ λ_J`：结内自场可忽略；`W/λ_J ≳ 0.5` 需要 sine-Gordon（PLAN_v3 L4）。

`d_eff` 的两种定义（M8 关键修正，见 reports/M8_reality_audit.md §3）
------------------------------------------------------------------
同样的公式 `u = B·W·d_eff/Φ0`，`d_eff` 的物理内容取决于场方向：

- **垂直膜面场（Ghatak/Suominen/Kim 三篇文献的实际几何）**
  `d_eff = L_j + λ1 + λ2`（结长 + 两侧穿透深度）—— 即"磁厚度"，量级 0.1–3 μm。
- **面内场（PLAN_v2 §1.1 的写法）**
  `d_eff = d_barrier + λ1 + λ2`（势垒厚度 + 穿透深度），量级 30–400 nm。

本项目 v1 固定 `d_eff = 100 nm`，只对"垂直场 + L_j ≈ 70 nm"的小结偶然成立
（Ghatak 器件 L_j = 70 nm，`d_eff = 70 + 2×16 = 102 nm`）。对 L_j = 0.45 μm 的
Suominen 器件就差 4.7 倍，对 2 μm 结长的 Nb 器件差 20 倍。

约定
----
- 全部 SI 单位（长度 m、j_c A/m²、B T）；`j_c_a_cm2()` 提供换算。
- 判据阈值是**工程约定**（"≫" 需要一个数字），集中定义在模块常数里，报告中明确写出。
- 函数接受标量或 numpy 数组；标量输入返回 float。
"""

from __future__ import annotations

import numpy as np

from .constants import MU0, PHI0

__all__ = [
    "CLEM_WEAK_SCREENING_MIN",
    "CLEM_MARGINAL_MIN",
    "SELF_FIELD_MAX_W_OVER_LAMBDA_J",
    "ORDER_PARAMETER_MAX_W_OVER_ELL",
    "j_c_a_cm2",
    "pearl_length",
    "clem_length",
    "josephson_penetration",
    "magnetic_thickness",
    "fraunhofer_period",
    "gu_flux_focusing",
    "screening_verdict",
    "self_field_verdict",
    "order_parameter_verdict",
    "device_domain",
]

# ---- 判据阈值（工程约定，报告中必须写明）------------------------------------
# Λ / min(L_s, W) 低于此值视为"弱屏蔽"前提失效。10 = 一个数量级，对应 "≫"。
CLEM_WEAK_SCREENING_MIN = 10.0
# 3–10 之间为"临界"：Clem 的一阶修正尚可参考，但不要说"适用"。
CLEM_MARGINAL_MIN = 3.0
# PLAN_v3.md §3.1：自场在 W/λ_J ≳ 0.5 时不可忽略，需要 L4（sine-Gordon）。
SELF_FIELD_MAX_W_OVER_LAMBDA_J = 0.5
# 判据 W ≪ ℓ：取 0.3 作为"≪"的工程量化。
ORDER_PARAMETER_MAX_W_OVER_ELL = 0.3


def _out(value, *, scalar: bool):
    """标量输入返回 float，数组输入返回 ndarray。"""
    arr = np.asarray(value, dtype=float)
    return float(arr) if scalar and arr.ndim == 0 else arr


def _positive(name: str, value):
    arr = np.asarray(value, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} 必须为有限正数")
    return arr, arr.ndim == 0


def j_c_a_cm2(j_c: float) -> float:
    """A/cm² → A/m²。"""
    return float(j_c) * 1.0e4


def pearl_length(lambda_L, d_film):
    """Λ = 2 λ_L² / d_film（长度单位 m）。"""
    lam, s1 = _positive("lambda_L", lambda_L)
    d, s2 = _positive("d_film", d_film)
    return _out(2.0 * lam**2 / d, scalar=(s1 and s2))


def clem_length(lambda_L, j_c):
    """ℓ = Φ0 / (4π μ0 λ_L² j_c)（长度单位 m）。j_c 用 A/m²。"""
    lam, s1 = _positive("lambda_L", lambda_L)
    j, s2 = _positive("j_c", j_c)
    return _out(PHI0 / (4.0 * np.pi * MU0 * lam**2 * j), scalar=(s1 and s2))


def josephson_penetration(j_c, d_eff):
    """λ_J = sqrt(Φ0 / (2π μ0 j_c d_eff))（长度单位 m）。"""
    j, s1 = _positive("j_c", j_c)
    d, s2 = _positive("d_eff", d_eff)
    return _out(np.sqrt(PHI0 / (2.0 * np.pi * MU0 * j * d)), scalar=(s1 and s2))


def magnetic_thickness(L_j, lambda_L1, lambda_L2=None):
    """垂直膜面场的磁厚度 d_eff = L_j + λ1 + λ2（长度单位 m）。

    λ2 缺省时取 λ2 = λ1（同种超导电极）。
    """
    lj, s1 = _positive("L_j", L_j)
    l1, s2 = _positive("lambda_L1", lambda_L1)
    l2, s3 = (l1, True) if lambda_L2 is None else _positive("lambda_L2", lambda_L2)
    return _out(lj + l1 + l2, scalar=(s1 and s2 and s3))


def fraunhofer_period(W, d_eff):
    """垂直场 Fraunhofer 第一零点/周期 B₁ = Φ0 / (W·d_eff)（单位 T）。"""
    w, s1 = _positive("W", W)
    d, s2 = _positive("d_eff", d_eff)
    return _out(PHI0 / (w * d), scalar=(s1 and s2))


def gu_flux_focusing(W, L_j):
    """Gu et al. (1979) 的低场磁通聚焦增强因子 Γ ≈ (2W/L_j)^{2/3}。

    Suominen 2017 用它解释 Al/InAs 器件的 Γ ≈ 3.5（W=1.5 μm、L=450 nm）。
    只作量级估计：它假设电极远大于结、且电极处于 Meissner 态；实测 Γ 会随场下降。
    """
    w, s1 = _positive("W", W)
    lj, s2 = _positive("L_j", L_j)
    return _out((2.0 * w / lj) ** (2.0 / 3.0), scalar=(s1 and s2))


def screening_verdict(lambda_over_char):
    """按 Λ/min(L_s,W) 判定屏蔽区间。"""
    r = np.asarray(lambda_over_char, dtype=float)
    out = np.full(r.shape, "strong", dtype=object)
    out[r >= CLEM_MARGINAL_MIN] = "marginal"
    out[r >= CLEM_WEAK_SCREENING_MIN] = "weak"
    if r.ndim == 0:
        return str(out)
    return out


def self_field_verdict(w_over_lambda_j):
    """按 W/λ_J 判定自场是否可忽略。"""
    r = np.asarray(w_over_lambda_j, dtype=float)
    out = np.where(r <= SELF_FIELD_MAX_W_OVER_LAMBDA_J, "negligible", "significant")
    if r.ndim == 0:
        return str(out)
    return out


def order_parameter_verdict(w_over_ell):
    """按 W/ℓ 判定约瑟夫森电流是否抑制电极序参量。"""
    r = np.asarray(w_over_ell, dtype=float)
    out = np.where(r <= ORDER_PARAMETER_MAX_W_OVER_ELL, "ok", "suppression")
    if r.ndim == 0:
        return str(out)
    return out


def device_domain(
    W: float,
    lambda_L: float,
    d_film: float,
    j_c: float,
    d_eff: float,
    L_char: float | None = None,
) -> dict:
    """一个器件/材料栈的完整适用域评估。

    参数（全部 SI）
    --------------
    W        : 结宽（相位梯度方向）[m]
    lambda_L : London 穿透深度 [m]
    d_film   : 定义 Λ 的超导膜厚度 [m]（Clem 的 d）
    j_c      : 临界电流密度 [A/m²]
    d_eff    : 磁厚度 [m]（垂直场几何下 = L_j + λ1 + λ2）
    L_char   : Clem 判据里的 min(L_s, W) [m]；缺省用 W

    返回 dict，可直接 json 序列化。
    """
    lam = float(lambda_L)
    w = float(W)
    d = float(d_film)
    j = float(j_c)
    de = float(d_eff)
    lc = float(L_char) if L_char is not None else w

    Lambda = pearl_length(lam, d)
    ell = clem_length(lam, j)
    lam_j = josephson_penetration(j, de)
    b1 = fraunhofer_period(w, de)

    r_screen = Lambda / lc
    r_self = w / lam_j
    r_ell = w / ell
    return {
        "W_um": w * 1e6,
        "L_char_um": lc * 1e6,
        "lambda_L_nm": lam * 1e9,
        "d_film_nm": d * 1e9,
        "d_eff_nm": de * 1e9,
        "j_c_A_cm2": j / 1e4,
        "pearl_length_nm": Lambda * 1e9,
        "clem_length_um": ell * 1e6,
        "josephson_penetration_um": lam_j * 1e6,
        "fraunhofer_period_mT": b1 * 1e3,
        "ratio_pearl": float(r_screen),
        "ratio_self_field": float(r_self),
        "ratio_order_parameter": float(r_ell),
        "screening": screening_verdict(r_screen),
        "self_field": self_field_verdict(r_self),
        "order_parameter": order_parameter_verdict(r_ell),
    }
