"""经典基线测试（M3）。对应 PLAN_v2.md §2 / §4。"""

from __future__ import annotations

import numpy as np
import pytest

from jjml.baselines import param_fit, phase_retrieval, size_fft
from jjml.physics import forward
from jjml.physics.constants import D_EFF_DEFAULT, PHI0

U = np.linspace(-8.0, 8.0, 257)


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def _mirror_rel(a: np.ndarray, b: np.ndarray) -> float:
    return min(_rel(a, b), _rel(a[::-1], b))


def test_param_fit_fourier_clean() -> None:
    jp = {"family": "fourier", "coeffs": np.array([[0.15, 0.10], [-0.08, 0.05]])}
    ic, rho, _ = forward.forward_sample("ellipse", 2e-6, jp, U)
    out = param_fit.fit_profile(U, ic, "ellipse", family="fourier", n_restarts=2, seed=0)
    assert out["curve_rel_err"] < 1e-6
    assert _rel(out["rho"], rho) < 0.02


def test_param_fit_gmm_clean_up_to_mirror() -> None:
    jp = {
        "family": "gmm",
        "amps": np.array([0.8, -0.4]),
        "means": np.array([-0.2, 0.25]),
        "sigmas": np.array([0.06, 0.09]),
    }
    ic, rho, _ = forward.forward_sample("ellipse", 2e-6, jp, U)
    out = param_fit.fit_profile(U, ic, "ellipse", family="gmm", n_restarts=3, seed=0)
    assert out["curve_rel_err"] < 1e-6
    assert _mirror_rel(out["rho"], rho) < 0.01


def test_param_fit_rejects_unknown_family() -> None:
    with pytest.raises(ValueError):
        param_fit.fit_profile(U, np.ones_like(U), "rect", family="nope")


def test_hio_uniform_rect() -> None:
    ic, rho, _ = forward.forward_sample("rect", 2e-6, None, U)
    out = phase_retrieval.gerchberg_saxton(
        U, ic, n_iter=1200, n_er=200, n_restarts=3, seed=0
    )
    assert out["curve_rel_err"] < 1e-3
    assert _rel(out["rho"], rho) < 0.2


def test_hio_symmetric_fourier() -> None:
    jp = {"family": "fourier", "coeffs": np.array([[0.2, 0.0], [-0.1, 0.0]])}
    ic, rho, _ = forward.forward_sample("diamond", 2e-6, jp, U)
    out = phase_retrieval.gerchberg_saxton(
        U, ic, n_iter=1500, n_er=200, n_restarts=3, seed=0
    )
    assert _mirror_rel(out["rho"], rho) < 0.2


def test_mirror_invariance() -> None:
    """|FT| 对 rho(v) 与 rho(-v) 完全相同（1D 相位恢复的基本简并）。"""
    rng = np.random.default_rng(0)
    v = np.linspace(-0.5, 0.5, 64)
    rho = np.abs(rng.normal(size=v.size)) + 0.1
    ic_a = forward.ic_curve(U, rho, v)
    ic_b = forward.ic_curve(U, rho[::-1], v)
    assert np.allclose(ic_a, ic_b, atol=1e-12)


def test_size_fft_rect_clean() -> None:
    W = 2e-6
    ic, _, _ = forward.forward_sample("rect", W, None, U)
    B = U * PHI0 / (W * D_EFF_DEFAULT) * 1000.0
    out = size_fft.estimate_width(B, ic, D_EFF_DEFAULT)
    assert abs(out["W"] / W - 1.0) < 0.02


def test_size_fft_diamond_known_bias() -> None:
    """菱形零点间距为 2 Phi0 → 基线系统性低估约 1/2（已知偏差）。"""
    W = 2e-6
    ic, _, _ = forward.forward_sample("diamond", W, None, U)
    B = U * PHI0 / (W * D_EFF_DEFAULT) * 1000.0
    out = size_fft.estimate_width(B, ic, D_EFF_DEFAULT)
    assert 0.4 < out["W"] / W < 0.6
