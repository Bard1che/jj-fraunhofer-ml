"""M8 适用域判据测试：Λ / ℓ / λ_J 的量纲、标度与手算值（PLAN_v3 §3.8）。"""

from __future__ import annotations

import numpy as np
import pytest

from jjml.physics import applicability as ap

NM = 1e-9
UM = 1e-6


def test_pearl_length_hand_value() -> None:
    """Al 薄膜 100 nm、λ_L = 16 nm → Λ = 2λ²/d = 5.12 nm。"""
    assert ap.pearl_length(16 * NM, 100 * NM) == pytest.approx(5.12 * NM, rel=1e-6)
    assert ap.pearl_length(16 * NM, 50 * NM) == pytest.approx(10.24 * NM, rel=1e-6)


def test_clem_length_hand_value() -> None:
    """j_c = 10⁸ A/m²、λ_L = 16 nm → ℓ = Φ0/(4πμ0λ²j_c) ≈ 5.115 mm。"""
    expected = 2.067833848e-15 / (4.0 * np.pi * 1.25663706212e-6 * (16 * NM) ** 2 * 1e8)
    assert ap.clem_length(16 * NM, 1e8) == pytest.approx(expected, rel=1e-6)
    assert ap.clem_length(16 * NM, 1e8) == pytest.approx(5.1150e-3, rel=1e-4)


def test_josephson_penetration_hand_value() -> None:
    """j_c = 10¹⁰ A/m²、d_eff = 100 nm → λ_J = sqrt(Φ0/(2πμ0 j d)) ≈ 0.512 μm。"""
    expected = np.sqrt(2.067833848e-15 / (2.0 * np.pi * 1.25663706212e-6 * 1e10 * 100 * NM))
    assert ap.josephson_penetration(1e10, 100 * NM) == pytest.approx(expected, rel=1e-6)
    assert ap.josephson_penetration(1e10, 100 * NM) == pytest.approx(5.1176e-7, rel=1e-4)


def test_magnetic_thickness_and_period() -> None:
    """Ghatak 器件：d_eff = L_j + 2λ = 70 + 32 = 102 nm，B₁ = Φ0/(W d_eff) = 6.99 mT。"""
    d_eff = ap.magnetic_thickness(70 * NM, 16 * NM)
    assert d_eff == pytest.approx(102 * NM, rel=1e-12)
    assert ap.magnetic_thickness(70 * NM, 16 * NM, 20 * NM) == pytest.approx(106 * NM, rel=1e-12)
    assert ap.fraunhofer_period(2.9 * UM, d_eff) == pytest.approx(6.9906e-3, rel=1e-4)


def test_scaling_laws() -> None:
    """Λ ∝ λ²/d；ℓ ∝ 1/(λ² j_c)；λ_J ∝ 1/sqrt(j_c d_eff)。"""
    lam, d, j = 16 * NM, 50 * NM, 1e9
    assert ap.pearl_length(2 * lam, d) == pytest.approx(4.0 * ap.pearl_length(lam, d), rel=1e-12)
    assert ap.pearl_length(lam, 2 * d) == pytest.approx(0.5 * ap.pearl_length(lam, d), rel=1e-12)
    assert ap.clem_length(2 * lam, j) == pytest.approx(0.25 * ap.clem_length(lam, j), rel=1e-12)
    assert ap.clem_length(lam, 4 * j) == pytest.approx(0.25 * ap.clem_length(lam, j), rel=1e-12)
    lj = ap.josephson_penetration(4 * j, 100 * NM)
    assert lj == pytest.approx(0.5 * ap.josephson_penetration(j, 100 * NM), rel=1e-12)
    lj2 = ap.josephson_penetration(j, 400 * NM)
    assert lj2 == pytest.approx(0.5 * ap.josephson_penetration(j, 100 * NM), rel=1e-12)


def test_flux_focusing_matches_suominen() -> None:
    """Suominen 2017：W = 1.5 μm、L = 450 nm → Γ = (2W/L)^{2/3} ≈ 3.5。"""
    assert ap.gu_flux_focusing(1.5 * UM, 450 * NM) == pytest.approx(3.542, rel=1e-3)
    assert ap.gu_flux_focusing(2 * UM, 2 * UM) == pytest.approx(2.0 ** (2.0 / 3.0), rel=1e-12)


def test_array_input_and_scalar_output() -> None:
    """数组输入返回数组，标量输入返回 float。"""
    out = ap.pearl_length(np.array([16 * NM, 32 * NM]), 50 * NM)
    assert isinstance(out, np.ndarray) and out.shape == (2,)
    assert out[1] == pytest.approx(4.0 * out[0], rel=1e-12)
    assert isinstance(ap.pearl_length(16 * NM, 50 * NM), float)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        ap.pearl_length(0.0, 50 * NM)
    with pytest.raises(ValueError):
        ap.clem_length(16 * NM, -1.0)
    with pytest.raises(ValueError):
        ap.josephson_penetration(np.nan, 100 * NM)


def test_verdict_thresholds() -> None:
    assert ap.screening_verdict(0.003) == "strong"
    assert ap.screening_verdict(1.0) == "strong"
    assert ap.screening_verdict(5.0) == "marginal"
    assert ap.screening_verdict(10.0) == "weak"
    assert ap.screening_verdict(1e3) == "weak"
    assert ap.self_field_verdict(0.079) == "negligible"
    assert ap.self_field_verdict(0.5) == "negligible"
    assert ap.self_field_verdict(1.2) == "significant"
    assert ap.order_parameter_verdict(1e-5) == "ok"
    assert ap.order_parameter_verdict(1.0) == "suppression"


def test_device_domain_ghatak_like() -> None:
    """Ghatak 器件量级：强屏蔽、自场可忽略、W ≪ ℓ。"""
    dom = ap.device_domain(
        W=2.9 * UM,
        lambda_L=16 * NM,
        d_film=50 * NM,
        j_c=1.92e6,
        d_eff=102 * NM,
    )
    assert dom["pearl_length_nm"] == pytest.approx(10.24, rel=1e-6)
    assert dom["screening"] == "strong"
    assert dom["ratio_pearl"] < 0.01
    assert dom["self_field"] == "negligible"
    assert dom["order_parameter"] == "ok"
    assert dom["fraunhofer_period_mT"] == pytest.approx(6.99, rel=1e-3)
    # 全部为可由 json 直接序列化的 python 标量
    for key, value in dom.items():
        assert isinstance(value, (float, str)), key
