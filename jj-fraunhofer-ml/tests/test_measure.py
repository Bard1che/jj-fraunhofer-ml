"""测量模拟器（M9：完整 V(I) + 电压判据）的解析极限与误差结构测试。

对应 PLAN_v3.md §3.7 与 M8 报告 §9.3 要求的验收：**`V_c→0 且 σ→0` 退回精确 `I_c`（< 1e-6）**。
"""

from __future__ import annotations

import numpy as np
import pytest

from jjml.data import measure as ms
from jjml.data.phase_diffusion import lockin_response, thermal_current
from jjml.physics import forward_v3 as f3, profiles

V_PROD = np.linspace(-0.5, 0.5, 64)
U_PROD = np.linspace(-8.0, 8.0, 257)


def _curve() -> np.ndarray:
    """一条带 CPR 的归一化曲线（节点不严格为零，更接近真实数据）。"""
    return f3.ic_curve_v3(U_PROD, profiles.ellipse_profile(V_PROD), V_PROD, c2=0.1)


CLEAN_CFG = {
    "enabled": True,
    "I_noise_frac": [0.0, 0.0],
    "sigma_abs_range": [0.0, 0.0],
    "sweep_points": 0,
}


# ---------------------------------------------------------------------------
# 1) RSJ 本构关系
# ---------------------------------------------------------------------------
def test_rsj_voltage_law() -> None:
    """V = R_n·sqrt(I²−I_c²)：I ≤ I_c 时严格为 0；且 V² − I² = −I_c² 处处成立。"""
    ic = np.array([0.5, 0.5, 0.5])
    i = np.array([0.2, 0.5, 1.3])
    v = ms.rsj_voltage(i, ic, Rn=2.0)
    assert v[0] == 0.0 and v[1] == 0.0  # 亚临界：无电压
    assert v[2] == pytest.approx(2.0 * np.sqrt(1.3**2 - 0.25), rel=1e-15)
    assert (v[2] / 2.0) ** 2 - i[2] ** 2 == pytest.approx(-ic[2] ** 2, rel=1e-15)
    # 数组单调
    ic_curve = np.array([0.8])
    vv = ms.rsj_voltage(np.linspace(0, 2, 21), ic_curve)
    assert np.all(np.diff(vv) >= 0.0)
    with pytest.raises(ValueError):
        ms.rsj_voltage(1.0, 1.0, Rn=0.0)


def test_rsj_map_shape() -> None:
    ic = np.linspace(0.0, 1.0, 11)
    i = np.linspace(0.0, 1.5, 31)
    v = ms.rsj_map(ic, i)
    assert v.shape == (11, 31)
    assert np.all(v[:, 0] == 0.0)  # I=0 永远无电压
    assert np.allclose(v[0, :], i)  # I_c=0 时是欧姆线


def test_i_noise_frac_from_device() -> None:
    """Ghatak 2018：V_c=2 μV、R_n=186 Ω、I_c=0.39 μA → 2.76 %。"""
    assert ms.i_noise_frac_from_device(2e-6, 186.0, 0.39e-6) == pytest.approx(0.02757, rel=1e-4)
    assert ms.i_noise_frac_from_device(0.0, 186.0, 0.39e-6) == 0.0
    with pytest.raises(ValueError):
        ms.i_noise_frac_from_device(2e-6, 0.0, 1e-6)
    with pytest.raises(ValueError):
        ms.i_noise_frac_from_device(-1e-6, 186.0, 1e-6)


def test_thermal_zero_bias_and_ohmic_limits():
    # Ambegaokar–Halperin：R(0)/Rn = 1/I0(Ic/It)^2。
    assert thermal_current(.008) == pytest.approx(.335612e-9, rel=1e-6)
    j = np.array([0., 1., 3., 8.])
    r = lockin_response([-1e-5, 1e-5], j, 1., 0., "thermal")
    np.testing.assert_allclose(r[:, 0], 1 / np.i0(j)**2, rtol=1e-8)
    for model in ("thermal", "gaussian"):
        out = lockin_response([-8., -2., 0., 2., 8.], j, .5, 1., model)
        np.testing.assert_allclose(out[0], 1., atol=1e-9)
        np.testing.assert_allclose(out, out[:, ::-1], atol=1e-10)


def test_cold_and_low_temperature_rsj_away_from_threshold():
    edges = np.array([0., 2., 4., 150., 180., 210.])
    cold = np.diff(ms.rsj_voltage(edges, 120.)) / np.diff(edges)
    np.testing.assert_allclose(lockin_response(edges, [120.], 0., 0., "thermal")[0], cold)
    low = lockin_response(edges, [120.], thermal_current(.008) * 1e9, 0., "thermal")
    np.testing.assert_allclose(low[0], cold, atol=2e-4)
    with pytest.raises(ValueError, match="递增"):
        lockin_response([0., 1., .5], [1.], 1., 0., "thermal")


def test_thermal_large_barrier_is_stable_at_domain_boundary():
    noise = thermal_current(.008) * 1e9
    j = 500 * noise
    r = lockin_response([0., j, 900 * noise], [j], noise, 0., "thermal")
    assert np.all(np.isfinite(r)) and 0 < r[0, 0] < 0.2 < r[0, 1]
    with pytest.raises(ValueError, match="求积"):
        lockin_response([0., j], [501 * noise], noise, 0., "thermal")


def test_lockin_matches_direct_first_harmonic():
    # 直接对余弦调制电压取一阶傅里叶系数，再沿偏压箱平均。
    phase = 2 * np.pi * np.arange(4096) / 4096
    nodes, weights = np.polynomial.legendre.leggauss(16)
    v = ms.rsj_voltage(4 + nodes[:, None] / 2 + .7 * np.cos(phase), 2.)
    expected = weights @ np.mean(v * np.cos(phase), axis=1) / .7
    result = lockin_response([3.5, 4.5], [2.], 0., .7, "thermal")
    assert result.item() == pytest.approx(expected, rel=1e-10)


def test_gaussian_response_includes_negative_bias_tail():
    from scipy.integrate import quad

    def mean_voltage(i):
        def integrand(z):
            bias = i + 3 * z
            v = np.sign(bias) * ms.rsj_voltage(abs(bias), 2.)
            return v * np.exp(-.5 * z**2) / np.sqrt(2 * np.pi)

        return quad(integrand, -10, 10, points=[(-2 - i) / 3, (2 - i) / 3])[0]

    result = lockin_response([1., 3.], [2.], 3., 0., "gaussian")
    assert result.item() == pytest.approx((mean_voltage(3) - mean_voltage(1)) / 2, abs=1e-9)


def test_voltage_criterion_is_hypot() -> None:
    ic = np.array([0.0, 0.1, 1.0])
    out = ms.voltage_criterion_current(ic, 0.02)
    assert np.allclose(out, np.hypot(ic, 0.02))
    assert np.allclose(ms.voltage_criterion_current(ic, 0.0), ic)  # V_c=0 时精确
    with pytest.raises(ValueError):
        ms.voltage_criterion_current(ic, -0.01)


# ---------------------------------------------------------------------------
# 2) 第一种曲线交点估计：朴素插值 vs RSJ 反解
# ---------------------------------------------------------------------------
def test_extract_crossing_naive_interpolation() -> None:
    """朴素法在**线性** V(I) 上就是精确插值（这里人为构造线性 trace 验算法本身）。"""
    i = np.linspace(0.0, 1.0, 101)
    v = 2.0 * i  # 线性
    assert ms.extract_crossing(i, v, 0.5, interp_on="v") == pytest.approx(0.25, rel=1e-12)
    # 二维批量
    vv = np.stack([v, v], axis=0)
    out = ms.extract_crossing(i, vv, 0.5, interp_on="v")
    assert out.shape == (2,) and np.allclose(out, 0.25)


def test_extract_crossing_no_crossing_and_first_point() -> None:
    i = np.linspace(0.0, 1.0, 11)
    v = np.zeros_like(i)  # 永不超阈
    out = ms.extract_crossing(i, v, 0.1, interp_on="v")
    assert np.all(np.isnan(out))
    # 第一个点就已超阈 → 只能给扫描下限
    v2 = np.full_like(i, 5.0)
    assert ms.extract_crossing(i, v2, 0.1, interp_on="v") == pytest.approx(0.0)
    with pytest.raises(ValueError):
        ms.extract_crossing(i, v, 0.0)
    with pytest.raises(ValueError):
        ms.extract_crossing(i, v, 0.1, interp_on="v2")


@pytest.mark.parametrize("n_sweep", [21, 101, 1001])
def test_extract_crossing_rsj_is_exact_at_any_resolution(n_sweep: int) -> None:
    """RSJ 反解与扫描步长无关：任意分辨率都精确恢复 I_c（< 1e-12）。

    这是"完整 V(I) 模拟器"能替代解析交点的根据；对照 `interp_on="v"`
    在同一分辨率下的 O(ΔI) 偏差见下一个测试。
    """
    ic_true = np.array([0.02, 0.3, 0.95])
    vc = 0.02
    i_sweep = np.linspace(0.0, 1.5, n_sweep)
    v_map = ms.rsj_map(ic_true, i_sweep)
    got = ms.extract_crossing(i_sweep, v_map, vc, interp_on="rsj")
    assert np.allclose(got, np.hypot(ic_true, vc), rtol=1e-12, atol=1e-12)


def test_extract_crossing_naive_bias_scales_with_step() -> None:
    """朴素插值在平方根奇点旁的偏差 O(ΔI)：步长减半，平均偏差约减半。

    单点比较会被"格点相位"干扰（偏差最大到 ΔI，取决于交点落在区间哪一处），
    因此这里对 50 个 `I_c` 取平均，让相位效应平均掉——平均偏差才能看出 1/ΔI 标度。
    """
    ic_true = np.linspace(0.05, 1.0, 50)
    vc = 0.02
    mean_err = {}
    for n in (101, 201, 401):
        i_sweep = np.linspace(0.0, 1.5, n)
        v_map = ms.rsj_map(ic_true, i_sweep)
        got = ms.extract_crossing(i_sweep, v_map, vc, interp_on="v")
        mean_err[n] = float(np.mean(np.abs(got - np.hypot(ic_true, vc))))
    assert mean_err[101] > mean_err[201] > mean_err[401] > 1e-6
    assert 1.8 < mean_err[101] / mean_err[201] < 4.0
    assert 1.8 < mean_err[201] / mean_err[401] < 4.0


# ---------------------------------------------------------------------------
# 3) 极限：V_c→0 且 σ→0 退回精确 I_c（M8 验收 < 1e-6）
# ---------------------------------------------------------------------------
def test_measure_recovers_exact_ic_in_zero_limit() -> None:
    """`V_c→0 且 σ→0`：解析路径与完整 V(I) 扫描都必须退回精确 I_c（< 1e-6）。"""
    rng = np.random.default_rng(0)
    ic = _curve()
    got, params = ms.measure_curve(ic, U_PROD, CLEAN_CFG, rng, alpha=1.0, beta_u=0.0)
    assert np.max(np.abs(got - ic)) < 1e-12
    assert params[4] == 0.0  # i_noise
    # 完整扫描路径同样精确（RSJ 反解）
    got_sw, _ = ms.measure_curve(
        ic, U_PROD, dict(CLEAN_CFG, sweep_points=50), rng, alpha=1.0, beta_u=0.0
    )
    assert np.max(np.abs(got_sw - ic)) < 1e-12


# ---------------------------------------------------------------------------
# 4) 判据偏差：近节点相对误差发散（"节点附近的点最不可靠"）
# ---------------------------------------------------------------------------
def test_measure_criterion_bias_grows_near_nodes() -> None:
    """电压判据 `hypot` 给出**正的**绝对偏差，相对偏差随 I_c→0 单调增大。"""
    rng = np.random.default_rng(1)
    ic = np.array([1e-4, 0.01, 0.1, 0.5, 1.0])
    grid = np.linspace(-8, 8, ic.size)
    cfg = dict(CLEAN_CFG, I_noise_frac=[0.01, 0.01])
    out, _ = ms.measure_curve(ic, grid, cfg, rng)
    assert np.allclose(out, np.sqrt(ic**2 + 1e-4), atol=1e-14)
    rel = (out - ic) / ic
    assert np.all(np.diff(rel) < 0.0)  # 单调递减（I_c 越大相对偏差越小）
    assert rel[0] > 50.0 and rel[-1] < 1e-4


def test_measure_noise_structure() -> None:
    """电流噪声：均值不变、标准差 ≈ σ_abs；电压噪声：均值**偏负**、随 σ_V 变宽。"""
    rng = np.random.default_rng(2)
    ic = _curve()
    grid = U_PROD
    cfg = dict(CLEAN_CFG, I_noise_frac=[0.02, 0.02], sigma_abs_range=[0.01, 0.01])
    out, params = ms.measure_curve(ic, grid, cfg, rng)
    base = ms.voltage_criterion_current(ic, 0.02)
    assert abs(float(np.mean(out - base))) < 5e-3
    assert float(np.std(out - base)) == pytest.approx(0.01, rel=0.15)
    assert params[0] == 0.01

    # 电压噪声：首个超阈点被噪声提前"命中" → I 偏小（系统性的负偏差）
    vcfg = dict(
        CLEAN_CFG,
        I_noise_frac=[0.02, 0.02],
        sweep_points=400,
        noise_mode="voltage",
        sigma_v_frac=[0.2, 0.2],
    )
    clean_v, _ = ms.measure_curve(ic, grid, dict(vcfg, sigma_v_frac=[0.0, 0.0]), rng)
    noisy_v, _ = ms.measure_curve(ic, grid, vcfg, rng)
    assert np.max(np.abs(clean_v - base)) < 1e-12  # 无噪声时电压路径= 解析路径
    assert float(np.mean(noisy_v - base)) < 0.0
    assert float(np.std(noisy_v - base)) > 1e-3


def test_measure_field_calibration_is_exact() -> None:
    """场标定：`x_obs = α·x_true + β` ⇒ 在 `(x−β)/α` 上取值（无噪声时严格等式）。"""
    rng = np.random.default_rng(3)
    ic = _curve()
    got, params = ms.measure_curve(ic, U_PROD, CLEAN_CFG, rng, alpha=1.02, beta_u=0.05)
    expect = np.interp((U_PROD - 0.05) / 1.02, U_PROD, ic)
    assert np.max(np.abs(got - expect)) < 1e-15
    assert params[2] == pytest.approx(1.02) and params[3] == pytest.approx(0.05)
    # α 的 2 % 标定误差会移动图案（不是小量）
    assert float(np.max(np.abs(got - ic))) > 0.01


def test_measure_sweep_naive_vs_rsj() -> None:
    """同一扫描分辨率下：RSJ 反解精确，朴素插值有 O(ΔI) 偏差；步长减小两者收敛。"""
    rng = np.random.default_rng(4)
    ic = _curve()
    cfg = dict(CLEAN_CFG, I_noise_frac=[0.028, 0.028])
    ref, _ = ms.measure_curve(ic, U_PROD, cfg, rng)
    for n in (50, 200, 800):
        rsj, _ = ms.measure_curve(ic, U_PROD, dict(cfg, sweep_points=n), rng)
        naive, _ = ms.measure_curve(ic, U_PROD, dict(cfg, sweep_points=n, interp_on="v"), rng)
        assert np.max(np.abs(rsj - ref)) < 1e-12, n
        assert np.max(np.abs(naive - ref)) > np.max(np.abs(rsj - ref))
    # 朴素偏差随步长减小而单调下降（50→800 点约降一个半量级）
    naive = {}
    for n in (50, 200, 800):
        naive[n] = np.max(
            np.abs(
                ms.measure_curve(ic, U_PROD, dict(cfg, sweep_points=n, interp_on="v"), rng)[0]
                - ref
            )
        )
    assert naive[50] > naive[200] > naive[800] > 1e-6
    assert naive[50] / naive[800] > 10.0


# ---------------------------------------------------------------------------
# 5) 接口与 schema
# ---------------------------------------------------------------------------
def test_measure_params_layout() -> None:
    assert ms.MEASURE_PARAM_NAMES == (
        "sigma_abs",
        "sigma_v",
        "alpha",
        "beta_u",
        "i_noise",
        "sweep_points",
    )
    assert len(ms.MEASURE_PARAM_NAMES) == 6


def test_measure_disabled_and_validation() -> None:
    rng = np.random.default_rng(5)
    ic = _curve()
    got, params = ms.measure_curve(ic, U_PROD, {"enabled": False}, rng)
    assert np.allclose(got, ic) and np.all(params == 0.0)
    with pytest.raises(ValueError):
        ms.measure_curve(ic, U_PROD, dict(CLEAN_CFG, noise_mode="both"), rng)
    with pytest.raises(ValueError):  # 电压噪声必须要扫描
        ms.measure_curve(
            ic, U_PROD, dict(CLEAN_CFG, noise_mode="voltage", sigma_v_frac=[0.1, 0.1]), rng
        )
    with pytest.raises(ValueError):
        ms.measure_curve(ic, U_PROD[:-1], CLEAN_CFG, rng)
    with pytest.raises(ValueError):
        ms.measure_curve(ic[:, None], U_PROD, CLEAN_CFG, rng)


def test_measure_no_negative_values() -> None:
    """大噪声下观测值必须被裁到非负（真实测量读不到负电流）。"""
    rng = np.random.default_rng(6)
    ic = _curve()
    cfg = dict(CLEAN_CFG, I_noise_frac=[0.0, 0.0], sigma_abs_range=[0.2, 0.2])
    out, _ = ms.measure_curve(ic, U_PROD, cfg, rng)
    assert out.min() >= 0.0
    assert np.any(out == 0.0)  # 确实发生了裁剪
    raw, _ = ms.measure_curve(ic, U_PROD, dict(cfg, keep_above_zero=False), rng)
    assert raw.min() < 0.0
