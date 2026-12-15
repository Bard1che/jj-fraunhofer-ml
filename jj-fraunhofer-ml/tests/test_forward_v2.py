"""v2 正演（Clem 2010 有限条带屏蔽修正）的解析极限 / 量纲 / 收敛性测试。

对应 PLAN_v2.md §4 的 M6 验收标准："转录公式通过量纲 / 极限检查"。

外部参考（J. R. Clem, PRB 81, 144515 (2010)，arXiv:1003.0839）：
- Eq. (11)：Δγ(y) = (16πB/(φ0W)) Σ (-1)^n/k_n³ tanh(k_nL/4) sin(k_n y)，k_n=(2n+1)π/W
- Eq. (12)：L→∞ 时 Δγ(W/2) = 1.705·B·W²/φ0
- Eq. (13)：L≪W 时 Δγ(W/2) = 1.571·B·W·L/φ0
- Eq. (14)：双渐近插值式（本模块仅用于交叉验证，与级数最大差 ~8%）
- Eq. (15)：I_c(B)/I_c(0) = (2/W)|∫_0^{W/2} cos[Δγ(y)] dy|
- Eq. (16)：渐近周期 ΔB = (π³φ0/16W²)/Σ tanh[(2n+1)πL/4W]/(2n+1)³
"""

from __future__ import annotations

import numpy as np
import pytest

from jjml.physics import forward, forward_v2 as f2, profiles
from jjml.physics.constants import N_U, PHI0, U_MAX, U_MIN


def _direct_profile(v: np.ndarray, W: float, lam: float, n: int = 4001) -> np.ndarray:
    """直接按 Clem Eq. (11)（y 用米、k_n 用 1/m）计算 Δγ(v)/Δγ(1/2)。"""
    y = np.asarray(v, dtype=float) * W
    m = np.arange(1, 2 * n, 2, dtype=float)
    kn = m * np.pi / W
    terms = ((-1.0) ** ((m - 1) / 2)) * np.tanh(kn * lam * W / 4.0) / kn**3
    dg = np.sin(np.outer(y, kn)) @ terms
    return dg / (np.sin(np.pi * m / 2.0) @ terms)


def test_module_imports() -> None:
    assert f2 is not None


def test_profile_matches_direct_clem_eq11() -> None:
    """g(v;λ) 与 Eq. (11) 的直接求和（米制、k_n=1/m）一致（< 1e-5）。"""
    v = np.linspace(-0.5, 0.5, 129)
    for W in (0.5e-6, 2.0e-6):
        for lam in (0.1, 1.0, 5.0):
            err = np.max(np.abs(f2.clem_profile(v, lam) - _direct_profile(v, W, lam)))
            assert err < 5e-5, f"W={W}, λ={lam}: 剖面偏差 {err:.2e}"


def test_profile_properties() -> None:
    """g 为奇函数、严格单调、g(0)=0、g(±1/2)=±1；λ 大时 g > 2v（中心峰化）。"""
    v = np.linspace(-0.5, 0.5, 257)
    for lam in (1e-3, 0.1, 0.5, 1.0, 10.0):
        g = f2.clem_profile(v, lam)
        assert np.allclose(g, -g[::-1], atol=1e-12), f"λ={lam} 非奇函数"
        assert np.all(np.diff(g) > 0.0), f"λ={lam} 非单调"
        assert abs(float(g[len(v) // 2])) < 1e-10, "g(0) ≠ 0"
        assert abs(float(g[-1]) - 1.0) < 1e-12, "g(1/2) ≠ 1"
    g_inf = f2.clem_profile(v, 1e6)
    inner = np.abs(v) < 0.5 - 1e-12
    assert np.all(np.abs(g_inf[inner]) >= np.abs(2.0 * v[inner]) - 1e-12), "λ→∞ 时应 |g| ≥ |2v|"
    assert float(np.max(g_inf[inner] - 2.0 * v[inner])) > 0.1


def test_small_lambda_recovers_v1() -> None:
    """λ→0 时 g→2v、I_c(u₂) 严格退回 v1 的 ic_curve。"""
    v = np.linspace(-0.5, 0.5, 64)
    g = f2.clem_profile(v, 1e-3)
    assert np.max(np.abs(g - 2.0 * v)) < 1e-3

    u = np.linspace(U_MIN, U_MAX, N_U)
    rho = np.ones_like(v)
    ic_v2 = f2.ic_curve_v2(u, rho, v, 1e-3)
    ic_v1 = forward.ic_curve(u, rho, v)
    assert np.max(np.abs(ic_v2 - ic_v1)) < 1e-3


def test_edge_coeff_asymptotes() -> None:
    """Eq. (12)：λ→∞ 时系数 = 14ζ(3)/π² = 1.7053；Eq. (13)：λ→0 时系数 = (π/2)λ。"""
    assert abs(f2.clem_edge_coeff(1e6) - 1.705258) < 3e-4
    assert abs(f2.clem_edge_coeff(1e6) - 14.0 * 1.2020569 / np.pi**2) < 3e-4
    small = f2.clem_edge_coeff(1e-4)
    assert abs(small / (np.pi / 2.0 * 1e-4) - 1.0) < 1e-3


def test_interp_formula_eq14() -> None:
    """Eq. (14) 是双渐近插值：与级数最大差 < 9%；两个渐近端一致（< 1%）。"""
    lams = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0])
    exact = np.array([f2.clem_edge_coeff(float(s)) for s in lams])
    interp = np.array([f2.clem_interp_edge_coeff(float(s)) for s in lams])
    rel = np.abs(interp / exact - 1.0)
    assert float(rel.max()) < 0.09, f"Eq.(14) 与级数偏差 {rel.max():.2%} 超限"
    assert rel[0] < 0.02 and rel[-1] < 0.01


def test_ic_curve_matches_direct_eq15() -> None:
    """与 Eq. (15) 的直接实现（(2/W)∫cos，梯形权）一致。"""
    v = np.linspace(-0.5, 0.5, 257)
    w = forward.trapz_weights(v)
    rho = np.ones_like(v)
    u = np.linspace(-8.0, 8.0, 129)
    for lam in (0.1, 1.0, 3.0):
        g = f2.clem_profile(v, lam)
        phase = np.pi * np.outer(u, g)
        ref = np.abs((np.cos(phase) * (rho * w)).sum(axis=1)) / (rho * w).sum()
        err = np.max(np.abs(ref - f2.ic_curve_v2(u, rho, v, lam)))
        assert err < 1e-9, f"λ={lam}: 曲线偏差 {err:.2e}"


def test_ic_curve_properties() -> None:
    """I_c(0)=1、关于 u₂ 偶对称、非负；矩形第一零点随 λ 从 1.0 内移到 0.82。"""
    v = np.linspace(-0.5, 0.5, 64)
    rho = np.ones_like(v)
    u = np.linspace(-8.0, 8.0, N_U)
    ic = f2.ic_curve_v2(u, rho, v, 1.0)
    assert abs(float(np.interp(0.0, u, ic)) - 1.0) < 1e-12
    assert np.allclose(ic, ic[::-1], atol=1e-12)
    assert ic.min() >= 0.0

    zoom = np.linspace(0.5, 1.6, 2201)
    first = {}
    for lam in (1e-6, 0.1, 1.0, 10.0):
        cur = f2.ic_curve_v2(zoom, rho, v, lam)
        first[lam] = float(zoom[int(np.argmin(cur))])
    assert abs(first[1e-6] - 1.0) < 5e-3
    assert 0.80 < first[10.0] < 0.84
    assert first[1e-6] > first[0.1] > first[1.0] > first[10.0]


def test_flux_scale_limits() -> None:
    """B₁ 的两个极限：λ→∞ → 1.843 φ0/W²；λ→0 → 2φ0/(W·L)（= Clem Eq. 16 的 ΔB）。"""
    W = 2e-6
    big = f2.clem_flux_per_u2(W, 1e6) / (PHI0 / W**2)
    assert abs(big - 1.84246) < 1e-3
    small = f2.clem_flux_per_u2(W, 1e-3) / (2.0 * PHI0 / (W * (1e-3 * W)))
    assert abs(small - 1.0) < 1e-3

    # 与 Eq. (16) 的渐近周期逐点一致
    for lam in (0.2, 1.0, 5.0):
        m = f2.clem_odd_orders(4001)
        eq16 = (np.pi**3 * PHI0 / (16.0 * W**2)) / np.sum(
            np.tanh(m * np.pi * lam / 4.0) / m**3
        )
        assert np.isclose(f2.clem_flux_per_u2(W, lam), eq16, rtol=5e-5)


def test_ghatak_period_consistency() -> None:
    """文献自洽性：Ghatak 2018 器件（W=2.9μm，实测 ΔB≈1.44 mT，几何预期 5.29 mT）。

    v2 在 λ=L/W≈0.4 时给出 1.38 mT（与实测差 4%），而 v1 的几何预期为 5.28 mT
    —— 这正是 M6 报告里"L/W 几何修正可解释 ~3.8 倍周期压缩"的依据。
    """
    W = 2.9e-6
    d_eff_geom = 135e-9
    b_v2 = f2.clem_flux_per_u2(W, 0.4) * 1e3  # mT
    b_v1 = PHI0 / (W * d_eff_geom) * 1e3
    assert abs(b_v2 / 1.44 - 1.0) < 0.06, f"v2 预测 {b_v2:.3f} mT 偏离实测 1.44 mT"
    assert abs(b_v1 - 5.28) < 0.05
    assert abs(b_v1 / b_v2 - 3.7) < 0.3


def test_truncation_convergence() -> None:
    """截断收敛：201 项与 2001 项的剖面差 < 1e-4（数据集默认用 201 项）。"""
    v = np.linspace(-0.5, 0.5, 257)
    for lam in (0.1, 1.0, 2.0):
        err = np.max(np.abs(f2.clem_profile(v, lam, 201) - f2.clem_profile(v, lam, 2001)))
        assert err < 1e-4, f"λ={lam}: 截断误差 {err:.2e}"


def test_forward_sample_v2_outputs() -> None:
    """采样接口：输出形状/归一化/正性，且 B₁ ∝ 1/W²。"""
    u = np.linspace(U_MIN, U_MAX, N_U)
    j_params = {
        "family": "gmm",
        "amps": np.array([1.0, 0.6]),
        "means": np.array([-0.2, 0.25]),
        "sigmas": np.array([0.08, 0.05]),
    }
    ic, rho, v, b1 = f2.forward_sample_v2("ellipse", 2e-6, 0.5, j_params, u)
    assert ic.shape == (N_U,) and rho.shape == (64,) and v.shape == (64,)
    assert v[0] == pytest.approx(-0.5) and v[-1] == pytest.approx(0.5)
    assert abs(float(forward.trapz_weights(v) @ rho) - 1.0) < 1e-12
    assert rho.min() >= 0.0 and ic.min() >= 0.0
    assert np.allclose(ic, ic[::-1], atol=1e-12)

    _, _, _, b1_half = f2.forward_sample_v2("ellipse", 1e-6, 0.5, j_params, u)
    assert abs(b1_half / b1 - 4.0) < 1e-9, "B₁ 应 ∝ 1/W²"


def test_shapes_differ_with_lambda() -> None:
    """同一剖面、不同 L/W 的曲线必须显著不同（L 进入图案的直接证据）。"""
    v = np.linspace(-0.5, 0.5, 64)
    u = np.linspace(U_MIN, U_MAX, N_U)
    rho = profiles.trapezoid_profile(v, 0.3)
    curves = {lam: f2.ic_curve_v2(u, rho, v, lam) for lam in (0.1, 0.5, 2.0)}
    d_small = np.linalg.norm(curves[0.1] - curves[0.5]) / np.linalg.norm(curves[0.1])
    d_large = np.linalg.norm(curves[0.5] - curves[2.0]) / np.linalg.norm(curves[0.5])
    assert d_small > 0.1 and d_large > 0.1, f"{d_small:.3f}, {d_large:.3f}"
