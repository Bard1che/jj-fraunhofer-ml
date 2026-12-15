"""正演模型的解析极限测试。对应 PLAN_v2.md §6 第 1–4 条。

求积格式说明（M1 预实验结论，详见 reports/M1_forward_v1.md）：
- 生产路径为均匀网格（J=64）+ 复合梯形，二阶收敛（J 加倍误差 ÷4）；
- 解析极限验证需要更高精度：矩形/菱形用 Simpson 细网格（J=8193），
  椭圆（端点半立方奇异）用 Gauss-Legendre（n=512）。
"""

from __future__ import annotations

import numpy as np
import scipy.special as sp

from jjml.physics import forward, profiles
from jjml.physics.constants import N_U, U_MAX, U_MIN


def test_module_imports() -> None:
    assert forward is not None


def test_trapz_weights_match_numpy() -> None:
    """梯形权重与 numpy.trapezoid 在多项式上一致。"""
    v = np.linspace(-0.5, 0.5, 64)
    f = 2.0 + 3.0 * v + 5.0 * v**2
    w = forward.trapz_weights(v)
    assert abs(float(w @ f) - float(np.trapezoid(f, v))) < 1e-12


def test_uniform_rect_matches_sinc() -> None:
    """矩形均匀结：与 |sinc(pi*u)| 偏差 < 1e-10；整数 u 处为零。"""
    u = np.linspace(0.0001, U_MAX, 2001)
    v = np.linspace(-0.5, 0.5, 8193)
    weights = forward.simpson_weights(v)
    rho = np.ones_like(v)

    ic = forward.ic_curve(u, rho, v, weights=weights)
    err = np.max(np.abs(ic - np.abs(np.sinc(u))))
    assert err < 1e-10, f"rect 偏差 {err:.3e} 超限"

    u_zeros = np.arange(1.0, 5.0)
    ic_zeros = forward.ic_curve(u_zeros, rho, v, weights=weights)
    assert np.all(ic_zeros < 1e-10)


def test_uniform_ellipse_matches_bessel() -> None:
    """圆盘均匀结：与 |2*J1(pi*u)/(pi*u)| 偏差 < 1e-8；第一零点 u ≈ 1.2197。"""
    u = np.linspace(0.0001, U_MAX, 2001)
    v, weights = forward.gauss_legendre_grid_weights(512)
    rho = profiles.ellipse_profile(v)

    ic = forward.ic_curve(u, rho, v, weights=weights)
    x = np.pi * u
    ref = np.abs(2.0 * sp.j1(x) / x)
    err = np.max(np.abs(ic - ref))
    assert err < 1e-8, f"ellipse 偏差 {err:.3e} 超限"

    u_zoom = np.linspace(1.15, 1.30, 301)
    ic_zoom = forward.ic_curve(u_zoom, rho, v, weights=weights)
    u_first_zero = float(u_zoom[np.argmin(ic_zoom)])
    assert abs(u_first_zero - 1.21967) < 1e-3
    assert float(ic_zoom.min()) < 3e-4


def test_uniform_diamond_matches_sinc2() -> None:
    """菱形均匀结：与 |sinc(u/2)|^2 偏差 < 1e-8。"""
    u = np.linspace(0.0001, U_MAX, 2001)
    v = np.linspace(-0.5, 0.5, 8193)
    weights = forward.simpson_weights(v)
    rho = profiles.diamond_profile(v)

    ic = forward.ic_curve(u, rho, v, weights=weights)
    err = np.max(np.abs(ic - np.sinc(u / 2) ** 2))
    assert err < 1e-8, f"diamond 偏差 {err:.3e} 超限"


def test_symmetry() -> None:
    """I_c(u) = I_c(-u)（对任意非对称剖面成立）。"""
    u = np.linspace(U_MIN, U_MAX, N_U)
    assert np.allclose(u, -u[::-1], atol=0.0)

    j_params = {
        "family": "gmm",
        "amps": np.array([1.0, 0.6]),
        "means": np.array([-0.2, 0.25]),
        "sigmas": np.array([0.08, 0.05]),
    }
    ic, rho_label, v_grid = forward.forward_sample("ellipse", 2e-6, j_params, u)
    assert rho_label.shape == (64,)
    assert v_grid[0] == -0.5 and v_grid[-1] == 0.5
    assert np.allclose(ic, ic[::-1], atol=1e-12)


def _gmm_rho(v: np.ndarray) -> np.ndarray:
    return profiles.gmm_modulation(
        v,
        amps=np.array([1.0, 0.6]),
        means=np.array([-0.2, 0.25]),
        sigmas=np.array([0.08, 0.05]),
    )


def test_grid_convergence() -> None:
    """剖面网格 J=129/257/513 的梯形曲线与高精度参考差 < 1% 且单调改善；
    u 网格嵌套时在公共点上完全一致。"""
    u = np.linspace(U_MIN, U_MAX, N_U)
    v_ref = np.linspace(-0.5, 0.5, 8193)
    ref = forward.ic_curve(u, _gmm_rho(v_ref), v_ref, weights=forward.simpson_weights(v_ref))

    errors = []
    for j in (129, 257, 513):
        v = np.linspace(-0.5, 0.5, j)
        ic = forward.ic_curve(u, _gmm_rho(v), v)
        errors.append(float(np.max(np.abs(ic - ref))))
    assert errors[2] < 1e-2, f"J=513 误差 {errors[2]:.3e} 超限"
    assert errors[0] > errors[1] > errors[2], f"误差未单调改善: {errors}"

    u_coarse = np.linspace(U_MIN, U_MAX, 129)
    u_fine = np.linspace(U_MIN, U_MAX, 257)[::2]
    assert np.allclose(u_coarse, u_fine, rtol=0.0, atol=0.0)
    v = np.linspace(-0.5, 0.5, 257)
    rho = _gmm_rho(v)
    assert np.allclose(
        forward.ic_curve(u_coarse, rho, v),
        forward.ic_curve(u_fine, rho, v),
        rtol=0.0,
        atol=1e-14,
    )
