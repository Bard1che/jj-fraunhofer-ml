"""v3 正演（M9：η / d_eff(T) / CPR 谐波 / 非对称剖面）的解析极限与量纲测试。

对应 `PLAN_v3.md` §3.8 的极限表（M9 验收：`forward_v3.py` 通过所有解析极限测试），
外加 M8 报告 §9.3 要求补的两条（`corner_frac→0` 已在 `test_profiles.py`；
`V_c→0 且 σ→0` 在 `test_measure.py`）。

外部参考：
- v1：`I_c(u) = |∫ρ e^{i2πuv}dv| / ∫ρdv`（`physics/forward.py`）
- v2：Clem 2010 Eq.(11)/(15)，`Δγ(v) = π·u₂·g(v;λ)`（`physics/forward_v2.py`）
- CPR：`I(φ0) = Im ∫ j(v) Σ_n c_n e^{i n(φ0+Δγ(v))} dv`，`I_c = max_{φ0}|I|`
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from jjml.physics import forward, forward_v2 as f2, forward_v3 as f3, profiles
from jjml.physics.constants import N_U, PHI0, U_MAX, U_MIN

V_PROD = np.linspace(-0.5, 0.5, 64)
U_PROD = np.linspace(U_MIN, U_MAX, N_U)


def _asym_profile(v: np.ndarray, b: float = 0.3) -> np.ndarray:
    """j(v) = 1 + b·sin(πv)（有界线性族，b ≠ 0 即非镜像对称）。"""
    return profiles.linear_modulation(v, np.array([[0.0, b]]))


# ---------------------------------------------------------------------------
# 1) 极限：关掉 v3 的新物理必须严格退回 v1 / v2
# ---------------------------------------------------------------------------
def test_module_imports() -> None:
    assert f3 is not None
    assert f3.SCREENING_MODES == ("none", "clem")
    assert f3.ETA_MODELS == ("constant", "meissner")


@pytest.mark.parametrize("profile", ["rect", "ellipse", "diamond", "trapezoid", "asym"])
def test_v1_limit_is_exact(profile: str) -> None:
    """c2=c3=0、screening="none" 时逐点等于 v1（PLAN_v3 §3.8 要求 < 1e-3，实测 ~1e-16）。"""
    if profile == "asym":
        rho = _asym_profile(V_PROD)
    elif profile == "trapezoid":
        rho = profiles.trapezoid_profile(V_PROD, 0.3)
    else:
        rho = getattr(profiles, f"{profile}_profile")(V_PROD)
    ic_v3 = f3.ic_curve_v3(U_PROD, rho, V_PROD)
    ic_v1 = forward.ic_curve(U_PROD, rho, V_PROD)
    assert np.max(np.abs(ic_v3 - ic_v1)) < 1e-12


def test_clem_limit_small_lambda_recovers_v1() -> None:
    """λ→0 时 Clem 屏蔽项消失，v3 退回 v1（沿用 M6 的 `λ→0` 检查）。"""
    rho = profiles.ellipse_profile(V_PROD)
    ic_clem = f3.ic_curve_v3(U_PROD, rho, V_PROD, screening="clem", l_over_w=1e-4)
    ic_v1 = forward.ic_curve(U_PROD, rho, V_PROD)
    assert np.max(np.abs(ic_clem - ic_v1)) < 1e-3


def test_clem_branch_reproduces_v2_exactly() -> None:
    """screening="clem" 且 η=1 时，v3 的 u 就是 v2 的 u₂，曲线逐点相同（< 1e-12）。"""
    rho = profiles.trapezoid_profile(V_PROD, 0.3)
    for lam in (0.2, 1.0, 3.0):
        a = f3.ic_curve_v3(U_PROD, rho, V_PROD, screening="clem", l_over_w=lam)
        b = f2.ic_curve_v2(U_PROD, rho, V_PROD, lam)
        assert np.max(np.abs(a - b)) < 1e-12, f"λ={lam}"


# ---------------------------------------------------------------------------
# 2) 材料 / 温度：d_eff(T) = L_j + λ1(T) + λ2(T)
# ---------------------------------------------------------------------------
def test_london_penetration_temperature_factor() -> None:
    """λ_L(T)/λ_L(0) = 1/sqrt(1-(T/Tc)^4)：T=0 → 1；T/Tc=0.5 → 1/sqrt(1-1/16)。"""
    assert f3.lambda_ratio_T(0.0, 1.2) == pytest.approx(1.0, abs=1e-15)
    assert f3.lambda_ratio_T(0.6, 1.2) == pytest.approx(1.0 / np.sqrt(1.0 - 0.5**4), rel=1e-14)
    assert f3.lambda_ratio_T(0.9, 1.2) > f3.lambda_ratio_T(0.6, 1.2) > 1.0
    assert f3.lambda_london(16e-9, 0.0, 1.2) == pytest.approx(16e-9, rel=1e-15)
    assert f3.lambda_london(16e-9, 0.6, 1.2) == pytest.approx(
        16e-9 / np.sqrt(1.0 - 0.5**4), rel=1e-14
    )
    with pytest.raises(ValueError):
        f3.lambda_ratio_T(1.2, 1.2)
    with pytest.raises(ValueError):
        f3.lambda_ratio_T(1.5, 1.2)
    with pytest.raises(ValueError):
        f3.lambda_ratio_T(-0.01, 1.2)
    with pytest.raises(ValueError):
        f3.lambda_london(-16e-9)


def test_magnetic_thickness_from_materials() -> None:
    """d_eff(T) = L_j + λ1(T) + λ2(T)：T=0 时等于 M8 的 L_j+2λ；随 T 单调增。"""
    L_j, lam0, Tc = 70e-9, 16e-9, 1.2
    d0 = f3.magnetic_thickness_T(L_j, lam0, T=0.0, Tc=Tc)
    assert d0 == pytest.approx(70e-9 + 2 * 16e-9, rel=1e-14)  # Ghatak: 102 nm
    d_half = f3.magnetic_thickness_T(L_j, lam0, T=0.6, Tc=Tc)
    assert d_half == pytest.approx(L_j + 2 * lam0 / np.sqrt(1.0 - 0.5**4), rel=1e-14)
    assert d_half > d0
    # 两侧不同材料（λ2 ≠ λ1）
    d_asy = f3.magnetic_thickness_T(L_j, lam0, 32e-9, T=0.0, Tc=Tc)
    assert d_asy == pytest.approx(70e-9 + 16e-9 + 32e-9, rel=1e-14)
    # 与 M8 的 applicability.magnetic_thickness 在 T=0 时一致
    from jjml.physics.applicability import magnetic_thickness

    assert d0 == pytest.approx(magnetic_thickness(L_j, lam0), rel=1e-15)


# ---------------------------------------------------------------------------
# 3) 磁通聚焦 η
# ---------------------------------------------------------------------------
def test_flux_focusing_constant_and_meissner() -> None:
    """constant：η ≡ η0；meissner：η(0)=η0、η(B≫B_f)→1、随 |B| 单调下降。"""
    assert f3.flux_focusing(0.0, 3.0) == pytest.approx(3.0)
    assert f3.flux_focusing(0.1, 2.5) == pytest.approx(2.5)  # 标量返回 float
    b = np.array([0.0, 1e-3, 8.2e-3, 1.0])
    eta = f3.flux_focusing(b, 3.0, model="meissner", B_f=8.2e-3)
    assert eta.shape == b.shape
    assert eta[0] == pytest.approx(3.0, rel=1e-15)
    assert eta[2] == pytest.approx(2.0, rel=1e-12)  # B = B_f → 1 + (η0-1)/2
    assert eta[-1] == pytest.approx(1.0, rel=2e-4)  # B=1 T ≫ B_f → 只剩 2/(1+(B/B_f)²)
    assert np.all(np.diff(eta[:3]) < 0.0)
    # 对称：只依赖 |B|
    assert f3.flux_focusing(-8.2e-3, 3.0, model="meissner") == pytest.approx(
        f3.flux_focusing(8.2e-3, 3.0, model="meissner"), rel=1e-15
    )
    with pytest.raises(ValueError):
        f3.flux_focusing(0.0, 0.5)
    with pytest.raises(ValueError):
        f3.flux_focusing(0.0, 3.0, model="meissner", B_f=0.0)
    with pytest.raises(ValueError):
        f3.flux_focusing(0.0, 3.0, model="pancake")


# ---------------------------------------------------------------------------
# 4) 磁通标度：u ↔ B
# ---------------------------------------------------------------------------
def test_flux_per_u_matches_v1_and_v2() -> None:
    """screening="none" → Φ0/(η·W·d_eff)；screening="clem" → 与 v2 的 clem_flux_per_u2 相同。"""
    W, d = 2.9e-6, 102e-9
    assert f3.flux_per_u(W, d) == pytest.approx(PHI0 / (W * d), rel=1e-15)
    assert f3.flux_per_u(W, d, eta=3.0) == pytest.approx(PHI0 / (3.0 * W * d), rel=1e-15)
    for lam in (0.14, 0.5, 2.0):
        assert f3.flux_per_u(W, screening="clem", l_over_w=lam) == pytest.approx(
            f2.clem_flux_per_u2(W, lam), rel=1e-14
        )
    with pytest.raises(ValueError):
        f3.flux_per_u(W)  # 缺 d_eff
    with pytest.raises(ValueError):
        f3.flux_per_u(W, screening="clem")  # 缺 l_over_w
    with pytest.raises(ValueError):
        f3.flux_per_u(W, d, eta=0.0)


def test_u_B_roundtrip_and_absolute_axis() -> None:
    """u_from_B / B_from_u 互逆；Ghatak 几何下 8 个瓣对应的场窗与 M8 一致。"""
    W, d = 2.9e-6, 102e-9
    b = np.linspace(-20e-3, 20e-3, 41)
    u = f3.u_from_B(b, W, d_eff=d)
    assert np.allclose(f3.B_from_u(u, W, d_eff=d), b, atol=1e-18)
    # u=1（第一零点附近）对应 7.0 mT，与 M8 的 fraunhofer_period 一致
    assert f3.B_from_u(1.0, W, d_eff=d) * 1e3 == pytest.approx(6.99, abs=0.01)
    # η 把 B 轴压缩：η=3 时同一 u 对应的外场小 3 倍
    assert f3.B_from_u(1.0, W, d_eff=d, eta=3.0) * 3.0 == pytest.approx(
        f3.B_from_u(1.0, W, d_eff=d), rel=1e-12
    )


def test_eta_deff_degeneracy_is_exact() -> None:
    """图案只依赖 η·d_eff：η 与 d_eff 反向缩放时，同一条实测曲线被两边都预测得**一模一样**。

    两套模型（η=3、d_eff=100 nm）与（η=1、d_eff=300 nm）的磁通标度之比恰好为 1，
    因此在同一个物理 B 轴上算出的 u 完全相同 ⇒ I_c(B) 逐点相同，单条曲线无法区分它们。
    这是 reports/M9_physics_v3.md「可辨识性」的核心结论，也是 M10/M12 必须面对的限制。
    """
    W = 2e-6
    scale_a = f3.flux_per_u(W, 100e-9, eta=3.0)
    scale_b = f3.flux_per_u(W, 300e-9, eta=1.0)
    assert scale_a == pytest.approx(scale_b, rel=1e-15)
    b_axis = np.linspace(-20e-3, 20e-3, 41)
    u_a = f3.u_from_B(b_axis, W, d_eff=100e-9, eta=3.0)
    u_b = f3.u_from_B(b_axis, W, d_eff=300e-9, eta=1.0)
    assert np.max(np.abs(u_a - u_b)) < 1e-15
    # 曲线是 u 的函数 ⇒ 两个"模型"在观测上不可区分
    rho = profiles.ellipse_profile(V_PROD)
    assert np.allclose(
        f3.ic_curve_v3(u_a, rho, V_PROD, c2=0.1), f3.ic_curve_v3(u_b, rho, V_PROD, c2=0.1)
    , atol=0.0)
    # 单独改变 η（d_eff 不变）会改变 B 轴尺度 ⇒ 可区分
    assert f3.flux_per_u(W, 100e-9, eta=3.0) != pytest.approx(f3.flux_per_u(W, 100e-9, eta=1.0))


# ---------------------------------------------------------------------------
# 5) CPR 谐波
# ---------------------------------------------------------------------------
def test_cpr_coefficients_truncation() -> None:
    assert f3.cpr_coefficients().size == 1
    assert f3.cpr_coefficients(0.0, 0.0).size == 1
    assert f3.cpr_coefficients(0.2).size == 2
    assert np.allclose(f3.cpr_coefficients(0.0, -0.1), [1.0, 0.0, -0.1])
    with pytest.raises(ValueError):
        f3.cpr_coefficients(1.5)
    with pytest.raises(ValueError):
        f3.cpr_coefficients(np.nan)


def test_harmonic_amplitudes_sees_n_times_the_flux() -> None:
    """Z_n(u) = Z_1(n·u)（线性相位下第 n 次谐波看 n 倍磁通）——node lifting 的几何根源。"""
    rho = profiles.ellipse_profile(V_PROD)
    u = np.array([0.37, 0.95])
    z = f3.harmonic_amplitudes(u, rho, V_PROD, 3)
    for n in (1, 2, 3):
        z_n = f3.harmonic_amplitudes(n * u, rho, V_PROD, 1)[:, 0]
        assert np.allclose(z[:, n - 1], z_n, atol=1e-14)
    # |Z_1| 就是 v1 的归一化曲线
    ic_v1 = forward.ic_curve(u, rho, V_PROD)
    assert np.allclose(np.abs(z[:, 0]), ic_v1, atol=1e-14)


def test_node_lifting_follows_c2_times_second_harmonic() -> None:
    """c2 单独存在时，在 Z_1 的零点处 `I_c = |c2·Z_2|`（小 c2 展开，偏差 ~c2²）。

    这就是 "node lifting" 的定量形式：节点不再是零，抬升幅度正比于 |c2| 与该处二阶谐波。
    """
    rho = profiles.ellipse_profile(V_PROD)

    def z1_real(u: float) -> float:
        return float(f3.harmonic_amplitudes(np.array([u]), rho, V_PROD, 1)[0, 0].real)

    u_star = brentq(z1_real, 1.15, 1.30, xtol=1e-14)  # 椭圆第一零点
    assert abs(z1_real(u_star)) < 1e-15
    z2 = abs(f3.harmonic_amplitudes(np.array([u_star]), rho, V_PROD, 2)[0, 1])

    prev = None
    for c2 in (0.01, 0.02):
        ic = float(f3.ic_curve_v3(np.array([u_star]), rho, V_PROD, c2=c2)[0])
        assert ic == pytest.approx(c2 * z2, rel=2e-3)  # 归一化修正 ~c2²
        if prev is not None:
            # 偏差按 c2² 缩放（一阶项精确）
            assert abs(ic / (c2 * z2) - 1.0) / abs(prev - 1.0) < 6.0
        prev = ic / (c2 * z2) - 1.0

    # 矩形结的整数节点**不会**被 c2 抬起（sinc 的所有阶同时为零）
    ic_rect = f3.ic_curve_v3(np.array([1.0]), np.ones_like(V_PROD), V_PROD, c2=0.3, c3=0.1)
    assert float(ic_rect[0]) < 1e-12
    # 椭圆会被抬起
    ic_ell = f3.ic_curve_v3(np.array([u_star]), rho, V_PROD, c2=0.3)
    assert float(ic_ell[0]) > 0.5 * 0.3 * z2


def test_asymmetry_fills_nodes_analytically() -> None:
    """非对称剖面填补节点：j = 1 + b·sin(πv) 时，u=1 处 `I_c = 4b/(3π)`（手算）。

    机制：`|FT[j]|² = |FT[j_sym]|² + |FT[j_odd]|²`（偶/奇部正交）。
    这里同时验证这条正交恒等式与 v3 在真实网格上的数值。
    """
    b = 0.3
    j = _asym_profile(V_PROD, b)
    i1 = int(np.argmin(np.abs(U_PROD - 1.0)))
    v_fine = np.linspace(-0.5, 0.5, 256)
    j_fine = _asym_profile(v_fine, b)
    ic_fine = forward.ic_curve(np.array([1.0]), j_fine, v_fine)
    assert float(ic_fine[0]) == pytest.approx(4.0 * b / (3.0 * np.pi), rel=1e-3)
    ic = forward.ic_curve(U_PROD, j, V_PROD)
    assert ic[i1] == pytest.approx(4.0 * b / (3.0 * np.pi), rel=2e-3)
    assert f3.ic_curve_v3(U_PROD, j, V_PROD)[i1] == pytest.approx(ic[i1], rel=1e-12)

    # 正交恒等式（未归一化复 FT）
    w = forward.trapz_weights(V_PROD)
    ph = 2.0 * np.pi * np.outer(U_PROD, V_PROD)

    def raw_ft(f: np.ndarray) -> np.ndarray:
        return (np.cos(ph) @ (f * w)) + 1j * (np.sin(ph) @ (f * w))

    j_sym = 0.5 * (j + j[::-1])
    j_odd = 0.5 * (j - j[::-1])
    lhs = np.abs(raw_ft(j)) ** 2
    rhs = np.abs(raw_ft(j_sym)) ** 2 + np.abs(raw_ft(j_odd)) ** 2
    assert np.max(np.abs(lhs - rhs)) < 1e-12


def test_curve_is_even_in_u() -> None:
    """u → -u 给出同一条曲线（|FT| 的共轭对称），含非对称剖面与 CPR 谐波。"""
    rho = _asym_profile(V_PROD, 0.25)
    for kwargs in ({}, {"c2": 0.2}, {"c2": 0.15, "c3": -0.1}):
        ic = f3.ic_curve_v3(U_PROD, rho, V_PROD, **kwargs)
        assert np.max(np.abs(ic - ic[::-1])) < 1e-12, kwargs
        assert float(ic[N_U // 2]) == pytest.approx(1.0, abs=1e-12)


def test_phase_grid_convergence() -> None:
    """默认 n_phi=128 与 8192 点参考相比 < 1e-4（抛物线细化把 O(Δφ²) 降到 1e-5 量级）。"""
    rho = profiles.ellipse_profile(V_PROD)
    for c2, c3 in ((0.2, 0.0), (0.3, -0.1)):
        ic = f3.ic_curve_v3(U_PROD, rho, V_PROD, c2=c2, c3=c3)
        ref = f3.ic_curve_v3(U_PROD, rho, V_PROD, c2=c2, c3=c3, n_phi=8192)
        assert np.max(np.abs(ic / ref - 1.0)) < 1e-4, (c2, c3)


def test_ic_curve_matches_direct_reference() -> None:
    """与"细 v 网格 × 细 φ0 网格"的暴力实现比较（非对称 + c2 + c3，< 2e-3）。

    暴力式：`I(φ0;u) = Σ_n c_n ∫ j(v) sin[n(π·u·2v + φ0)] dv`，逐点取 |I| 的极大。
    """
    v_fine = np.linspace(-0.5, 0.5, 1021)
    j = _asym_profile(v_fine, 0.2)
    w = forward.trapz_weights(v_fine)
    c = f3.cpr_coefficients(0.2, -0.1)
    n_phi = 1021
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi)

    def brute(u_val: float) -> float:
        phase = np.pi * u_val * 2.0 * v_fine
        total = np.zeros(n_phi)
        for n in range(1, c.size + 1):
            total += c[n - 1] * (
                np.sin(n * phi[:, None] + n * phase[None, :]) @ (j * w)
            )
        return float(np.max(np.abs(total)))

    u_vals = np.array([0.35, 1.0, 1.73])
    ref = np.array([brute(float(x)) / brute(0.0) for x in u_vals])
    got = f3.ic_curve_v3(u_vals, j, v_fine, c2=0.2, c3=-0.1)
    assert np.max(np.abs(got / ref - 1.0)) < 2e-3


def test_cpr_zero_field_normalization_is_analytic() -> None:
    """有 CPR 时零场值 `I_c(0) = max_φ|sin φ + c2 sin 2φ|`，不再是 ∫ρdv = 1。

    c2 = 0.2 时解析解：`0.8c² + c − 0.4 = 0` → `c = cosφ* = 0.31873`，
    `I_c(0) = sinφ* + 0.2·sin2φ* = 1.06869`。归一化曲线在 u=0 仍严格为 1，
    因为归一化除的就是这个数——两条一起验，才能确认归一化没走错。
    """
    rho = np.ones_like(V_PROD)
    raw = f3.ic_curve_v3(np.array([0.0]), rho, V_PROD, c2=0.2, normalize=False)
    assert float(raw[0]) == pytest.approx(1.06869, abs=1e-4)
    # 只有 c1 时同一位置就是 ∫ρdv = 1
    assert float(f3.ic_curve_v3(np.array([0.0]), rho, V_PROD, normalize=False)[0]) == pytest.approx(
        1.0, abs=1e-12
    )
    norm = f3.ic_curve_v3(np.array([0.0, 1.0]), rho, V_PROD, c2=0.2)
    assert float(norm[0]) == pytest.approx(1.0, abs=1e-12)
    assert float(norm[1]) < 1e-12  # 矩形的 u=1 节点仍为零（sinc 各阶同时消失）
    assert np.all(f3.ic_curve_v3(U_PROD, rho, V_PROD, c2=0.3) <= 1.0 + 1e-12)


# ---------------------------------------------------------------------------
# 6) 自场（L4）判据
# ---------------------------------------------------------------------------
def test_self_field_ratio_and_flag() -> None:
    """W/λ_J 与 `applicability.josephson_penetration` 一致；阈值 0.5 判据方向正确。"""
    from jjml.physics.applicability import josephson_penetration

    W, d = 2.9e-6, 102e-9
    j_ghatak = 192.0 * 1e4  # 192 A/cm² → A/m²
    ratio = f3.self_field_ratio(W, j_ghatak, d)
    assert ratio == pytest.approx(W / josephson_penetration(j_ghatak, d), rel=1e-15)
    assert ratio < 0.1  # Ghatak 低 j_c，自场可忽略
    assert f3.self_field_flag(W, j_ghatak, d) == 0
    # Nb 工艺：j_c=1e5 A/cm²、W=2 μm、d_eff=278 nm → W/λ_J ≈ 2，自场不能忽略
    assert f3.self_field_ratio(2e-6, 1e5 * 1e4, 278e-9) > 1.0
    assert f3.self_field_flag(2e-6, 1e5 * 1e4, 278e-9) == 1
    # 判据随 j_c 单调（λ_J ∝ 1/sqrt(j_c)）
    assert f3.self_field_ratio(2e-6, 1e6 * 1e4, 278e-9) > f3.self_field_ratio(2e-6, 1e4 * 1e4, 278e-9)


def test_self_field_solver_is_explicitly_unimplemented() -> None:
    """L4（sine-Gordon）未实现：必须显式报错，避免被误认为已有功能。"""
    with pytest.raises(NotImplementedError):
        f3.solve_self_field()


@pytest.mark.skip(reason="M9: L4 自场（sine-Gordon）未实现，PLAN_v3 §3.1 标为可选；见 M12")
def test_self_field_changes_ic_in_long_junction_limit() -> None:
    """占位：W/λ_J ≫ 1 时 I_c(B) 不再是 Fraunhofer 形（需 L4 求解器）。"""
    raise AssertionError("should never run")


# ---------------------------------------------------------------------------
# 7) 采样接口
# ---------------------------------------------------------------------------
def test_forward_sample_v3_outputs() -> None:
    """采样接口：形状 / 归一化 / 正性 / rho 积分；零场恒为 1。"""
    j_params = {"family": "linear", "coeffs": np.array([[0.2, -0.15], [0.05, 0.1]])}
    ic, rho, v = f3.forward_sample_v3("rect", 2e-6, j_params, U_PROD, c2=0.1, c3=0.05)
    assert ic.shape == (N_U,) and rho.shape == (64,) and v.shape == (64,)
    assert v[0] == pytest.approx(-0.5) and v[-1] == pytest.approx(0.5)
    assert abs(float(forward.trapz_weights(v) @ rho) - 1.0) < 1e-12
    assert rho.min() >= 0.0 and ic.min() >= 0.0
    assert float(ic[N_U // 2]) == pytest.approx(1.0, abs=1e-12)
    # 圆角矩形（M8 形状）也能走通，corner_frac→0 与矩形一致
    flat, _, _ = f3.forward_sample_v3(
        "rounded_rect", 2e-6, {"corner_frac": 1e-12, "W_over_L": 1.0}, U_PROD
    )
    rect, _, _ = f3.forward_sample_v3("rect", 2e-6, None, U_PROD)
    assert np.max(np.abs(flat - rect)) < 1e-10
