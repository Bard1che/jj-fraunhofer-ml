"""形状剖面与调制族的单元测试。对应 PLAN_v2.md §6。"""

from __future__ import annotations

import numpy as np
import pytest

from jjml.physics import profiles


def test_module_imports() -> None:
    assert profiles is not None


def test_rect_profile_is_flat() -> None:
    """矩形剖面在 [-0.5, 0.5] 内恒为 1。"""
    v = np.linspace(-0.5, 0.5, 64)
    assert np.all(profiles.rect_profile(v) == 1.0)


def test_profiles_nonnegative_and_normalizable() -> None:
    """所有形状剖面输出非负且积分为正；关键形状在边界处为零。"""
    v = np.linspace(-0.5, 0.5, 257)
    candidates = {
        "rect": profiles.rect_profile(v),
        "ellipse": profiles.ellipse_profile(v),
        "diamond": profiles.diamond_profile(v),
        "trapezoid": profiles.trapezoid_profile(v, 0.3),
    }
    for name, rho in candidates.items():
        assert np.all(rho >= 0.0), name
        assert np.trapezoid(rho, v) > 0.0, name
    for name in ("ellipse", "diamond", "trapezoid"):
        assert candidates[name][0] == 0.0, name
        assert candidates[name][-1] == 0.0, name
    assert candidates["rect"][0] == 1.0
    assert candidates["ellipse"][len(v) // 2] == 1.0
    assert candidates["diamond"][len(v) // 2] == 1.0
    assert candidates["trapezoid"][len(v) // 2] == 1.0
    v_flat = np.linspace(-0.19, 0.19, 50)
    assert np.all(profiles.trapezoid_profile(v_flat, 0.3) == 1.0)


def test_modulation_families_positive() -> None:
    """傅里叶族与 GMM 族调制后的剖面处处 >= EPS_POSITIVE；零参数时为恒 1。"""
    v = np.linspace(-0.5, 0.5, 257)

    zero_coeffs = np.zeros((3, 2))
    assert np.allclose(profiles.fourier_modulation(v, zero_coeffs), 1.0)

    coeffs = np.array([[0.30, 0.20], [0.10, -0.15], [-0.05, 0.05]])
    fm = profiles.fourier_modulation(v, coeffs)
    assert np.all(fm > 0.0)

    gm = profiles.gmm_modulation(
        v,
        amps=np.array([1.0, -0.9]),
        means=np.array([-0.25, 0.30]),
        sigmas=np.array([0.05, 0.08]),
    )
    assert np.all(gm >= profiles.EPS_POSITIVE)

    gm_zero = profiles.gmm_modulation(
        v,
        amps=np.zeros(2),
        means=np.array([-0.25, 0.30]),
        sigmas=np.array([0.05, 0.08]),
    )
    assert np.allclose(gm_zero, 1.0)


def test_trapezoid_slope_validation() -> None:
    """slope 超出 (0, 0.5) 时抛 ValueError。"""
    v = np.linspace(-0.5, 0.5, 64)
    for bad in (0.0, 0.5, 0.6, -0.1):
        try:
            profiles.trapezoid_profile(v, bad)
        except ValueError:
            continue
        raise AssertionError(f"slope={bad} 应抛 ValueError")


def test_rounded_rect_limits_and_shape() -> None:
    """圆角矩形（M8）：q→0 退回矩形；中心=1；边界=1-2r/L_j；关于 v=0 对称单调。

    解析式 rho(v) = 1 - 2q·(W/L)·(1 - sqrt(1-t²))，t = (|v|-(1/2-q))/q。
    """
    v = np.linspace(-0.5, 0.5, 257)
    flat = profiles.rounded_rect_profile(v, corner_frac=1e-12, W_over_L=1.0)
    assert np.allclose(flat, 1.0, atol=1e-10)

    q, wl = 0.10, 2.0
    rho = profiles.rounded_rect_profile(v, corner_frac=q, W_over_L=wl)
    assert rho[257 // 2] == pytest.approx(1.0, abs=1e-12)
    # 边界：t=1 → rho = 1 - 2q·wl（端点处 t 有 1e-16 级舍入，容差放到 1e-6）
    assert rho[0] == pytest.approx(1.0 - 2.0 * q * wl, rel=1e-6)
    assert rho[-1] == pytest.approx(1.0 - 2.0 * q * wl, rel=1e-6)
    # 对称 + 中心平台 + 单调不增
    assert np.allclose(rho, rho[::-1])
    inner = np.abs(v) <= (0.5 - q)
    assert np.allclose(rho[inner], 1.0)
    # 从边界到中心单调不减（中心平台）
    assert np.all(np.diff(rho[: 257 // 2 + 1]) >= -1e-12)

    circle = profiles.rounded_rect_profile(v, corner_frac=0.5, W_over_L=1.0)
    assert circle[0] == pytest.approx(0.0, abs=1e-12)


def test_rounded_rect_validation() -> None:
    v = np.linspace(-0.5, 0.5, 16)
    with pytest.raises(ValueError):
        profiles.rounded_rect_profile(v, corner_frac=0.0)
    with pytest.raises(ValueError):
        profiles.rounded_rect_profile(v, corner_frac=0.6)
    with pytest.raises(ValueError):
        profiles.rounded_rect_profile(v, corner_frac=0.4, W_over_L=2.0)
    with pytest.raises(ValueError):
        profiles.rounded_rect_profile(v, corner_frac=0.1, W_over_L=0.0)

