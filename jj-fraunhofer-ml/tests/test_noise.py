"""噪声注入统计量校验。对应 PLAN_v2.md §3.2。"""

from __future__ import annotations

import numpy as np

from jjml.data import noise


def test_module_imports() -> None:
    assert noise is not None


def _cfg(
    sigma: tuple[float, float] = (0.02, 0.02),
    offset: float = 0.0,
    scale: tuple[float, float] = (1.0, 1.0),
    b_offset: float = 0.0,
    asym: float = 0.0,
) -> dict:
    return {
        "enabled": True,
        "sigma_mult_range": list(sigma),
        "offset_frac": offset,
        "B_scale_range": list(scale),
        "B_offset_range": [-b_offset, b_offset],
        "asym_frac": asym,
    }


def test_mult_noise_statistics() -> None:
    """乘性噪声相对误差的均值≈0、标准差≈sigma（大样本统计）。"""
    u = np.linspace(-8.0, 8.0, 257)
    ic = np.abs(np.sinc(u))
    rng = np.random.default_rng(0)

    rels = []
    for _ in range(500):
        ic_noisy, params = noise.apply_noise(ic, u, _cfg(), rng)
        mask = ic > 0.05
        rels.append(((ic_noisy - ic) / ic)[mask])
        assert params[0] == 0.02
    rel = np.concatenate(rels)
    assert abs(float(rel.mean())) < 0.01
    assert abs(float(rel.std()) - 0.02) < 0.003


def test_noise_keeps_nonnegative() -> None:
    """强噪声 + 大偏移下 I_c 不发生负值（clip 保护）。"""
    u = np.linspace(-8.0, 8.0, 257)
    ic = np.abs(np.sinc(u))
    rng = np.random.default_rng(1)
    for _ in range(200):
        ic_noisy, _ = noise.apply_noise(ic, u, _cfg(sigma=(0.05, 0.05), offset=0.05), rng)
        assert np.all(ic_noisy >= 0.0)


def test_B_calibration_shift() -> None:
    """B 轴标定误差 alpha=1.02 使首个零点从 u=1 移到 u≈1.02。"""
    u = np.linspace(-8.0, 8.0, 2001)
    ic = np.abs(np.sinc(u))
    rng = np.random.default_rng(2)
    ic_warped, params = noise.apply_noise(ic, u, _cfg(scale=(1.02, 1.02)), rng)
    assert params[2] == 1.02
    zoom = (u > 0.9) & (u < 1.15)
    u_zero = float(u[zoom][np.argmin(ic_warped[zoom])])
    assert abs(u_zero - 1.02) < 0.01


def test_asymmetry_is_odd_like() -> None:
    """非对称项在 u > 0 与 u < 0 侧产生符号一致的奇对称形变。"""
    u = np.linspace(-8.0, 8.0, 257)
    ic = np.abs(np.sinc(u))
    rng = np.random.default_rng(3)
    ic_asym, params = noise.apply_noise(ic, u, _cfg(sigma=(0.0, 0.0), asym=0.01), rng)
    assert abs(params[4]) > 0.0
    mid = u.size // 2
    diff = ic_asym[mid + 1 :] - ic_asym[:mid][::-1]
    assert np.all(diff > 0.0) or np.all(diff < 0.0)
    assert np.all(np.abs(diff) > 1e-6)


def test_disabled_returns_clean_copy() -> None:
    u = np.linspace(-8.0, 8.0, 257)
    ic = np.abs(np.sinc(u))
    rng = np.random.default_rng(4)
    ic_out, params = noise.apply_noise(ic, u, {"enabled": False}, rng)
    assert np.array_equal(ic_out, ic)
    assert np.all(params == 0.0)
