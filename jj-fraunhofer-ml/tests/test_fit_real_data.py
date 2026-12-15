"""M10 拟合管线的测试：绝对 B 轴、合成可恢复性、jitter 与模型阶梯。

原则（AGENTS.md）：容差写死在断言里，不靠"看着差不多"。
"""

from __future__ import annotations

import numpy as np
import pytest

from jjml.physics import forward_v3 as f3
from jjml.physics import profiles

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scipy.linalg import cho_factor  # noqa: E402

from fit_real_data import (  # noqa: E402
    DEVICES, MODELS, Curve, _amplitude, _amplitude_gls, _corr_matrix, _d_eff,
    _log_sigma_residual, _sigma_eff, _whiten, estimate_ell, fit_curve, model_ic,
)

V = np.linspace(-0.5, 0.5, 64)


def _synthetic(p_df=1.5, a2=-0.2, b1=0.15, c2=0.0, paper="ghatak2018", noise=0.01,
               seed=7, ell_T=None):
    """用 v3 正演造一条"已知真值"的绝对 B 轴曲线。

    噪声是**绝对**的（`noise × I_peak`，与 M12 修正后的测量模型一致），不是乘性的：
    真实数字化误差在电流上是近似恒定的，不会在节点处缩到零。
    ``ell_T`` 给定时噪声沿 B 轴相关（指数核，单位 T）——用来测相关似然。
    """
    rng = np.random.default_rng(seed)
    dev = dict(DEVICES[paper])
    d_eff = _d_eff(dev)
    theta = p_df * d_eff
    B = np.linspace(0.2e-3, 16e-3, 300)
    v = V
    rho = profiles.rect_profile(v) * profiles.linear_modulation(
        v, np.array([[0.0, b1], [a2, 0.0]]), l1_bound=1.0)
    u = f3.u_from_B(B, dev["W_m"], d_eff=d_eff, eta=theta / d_eff)
    ic = f3.ic_curve_v3(u, rho, v, c2=c2) * 4e-7
    sigma = noise * float(np.max(np.abs(ic)))
    if ell_T is None:
        eps = rng.standard_normal(ic.size)
    else:
        eps = np.linalg.cholesky(_corr_matrix(B, ell_T, "exp")) @ rng.standard_normal(ic.size)
    ic = ic + sigma * eps
    return Curve(name="synthetic", paper=paper, B_m=B, Ic_A=ic, sigma_A=np.full(ic.size, sigma),
                 device=dev, meta=dict(curve=dict(id="syn")))


def test_m0_theta_is_d_eff():
    """M0 必须把 θ 固定在 d_eff（v1 的假设），不能偷偷当自由参数。"""
    c = _synthetic()
    r = fit_curve(c, "M0_v1", V)
    assert r["theta"] == pytest.approx(_d_eff(c.device), rel=1e-12)


def test_absolute_b_axis_matches_flux_per_u():
    """模型必须走 flux_per_u：u=1 的位置就是 B/u 的标度，不能是 ΔB 归一化。"""
    c = _synthetic(p_df=3.0)
    theta = 3.0 * _d_eff(c.device)
    p = dict(ln_theta=np.log(theta), a2=0.0, b1=0.0, c2=0.0)
    M = model_ic(c, p, V)
    # 模型在 B/u = 1 处的 Ic 等于解析 sinc 的第一个零点
    scale = f3.flux_per_u(c.device["W_m"], d_eff=_d_eff(c.device), eta=theta / _d_eff(c.device))
    B_node = np.array([scale])
    c2 = Curve(name="node", paper=c.paper, B_m=B_node,
               Ic_A=np.ones(1), sigma_A=np.ones(1), device=c.device,
               meta=dict(curve=dict(id="node")))
    node_val = model_ic(c2, p, V)[0]
    assert abs(node_val) < 1e-6          # 矩形结在 u=1 处严格为零


def test_synthetic_recovery_theta():
    """合成曲线：已知 θ 必须恢复到 3% 以内（M4，1% 噪声）。"""
    c = _synthetic(p_df=1.5, a2=-0.2, b1=0.15)
    r = fit_curve(c, "M4_asym", V)
    truth = 1.5 * _d_eff(c.device)
    assert r["theta"] == pytest.approx(truth, rel=0.03)


def test_synthetic_recovery_shape():
    """a2 与 |b1| 要恢复对（±0.05）。

    注意 **b1 的符号不可辨识**：`I_c = |Z_1| = sqrt(|Z_sym|² + |Z_odd|²)`，
    b1 只以平方出现；要定符号必须用 Ic+ / Ic− 这种带符号的数据（M10 报告 §残差）。
    """
    c = _synthetic(p_df=1.5, a2=-0.2, b1=0.15)
    r = fit_curve(c, "M4_asym", V)
    assert r["a2"] == pytest.approx(-0.2, abs=0.05)
    assert abs(r["b1"]) == pytest.approx(0.15, abs=0.05)


def test_b1_sign_is_not_identifiable():
    """把真值的 b1 反过来，最好似然几乎不变（符号简并）。

    这是**物理结论的守卫**：将来若有人加了带符号的数据或 CPR 高阶项，这条会失败，
    提醒同步更新 M10 报告里的可辨识性结论。
    """
    a = fit_curve(_synthetic(p_df=1.5, a2=-0.2, b1=0.15, seed=11), "M4_asym", V)
    b = fit_curve(_synthetic(p_df=1.5, a2=-0.2, b1=-0.15, seed=11), "M4_asym", V)
    assert abs(a["chi2"] - b["chi2"]) < 1e-6 * max(a["chi2"], 1.0) + 5.0
    assert abs(abs(a["b1"]) - abs(b["b1"])) < 0.05


def test_jitter_keeps_chi2_dof_near_one():
    """模型故意给错（M0 的 θ 固定）时，jitter 必须把 χ²/dof 拉回 ~1 量级。"""
    c = _synthetic(p_df=3.0)          # 真值 η=3，M0 认为 η=1
    r = fit_curve(c, "M0_v1", V)
    assert 0.2 < r["chi2_dof"] < 3.0
    assert r["jitter"] > 0.02          # 模型误差被识别出来


def test_jitter_is_fitted_not_pinned():
    """M12 回归：jitter 必须落在**内点**，且不能因此滑进错误的 θ 盆地。

    M10 的 `resid()` 少了 `Σ log σ`，把 σ 撑大永远能降目标函数，于是 7 条真实曲线的
    jitter 全部顶在 0.5 上界。修好后它应该由数据定出来——这里故意用缺形状项的 M1
    拟合带边缘增强的曲线，模型误差几个 %，jitter 应落在内点。

    同时守住另一个坑：高 jitter 的宽谷会把优化器拖到 2×θ 的假盆地（M12 实测，
    起点打分用固定 jitter 时 11 个起点全部落在 210–306 nm）。剖掉 jitter 打分后
    θ 必须还是 153 nm。
    """
    c = _synthetic(p_df=1.5, a2=-0.2, b1=0.15)
    r = fit_curve(c, "M1_eta", V)
    assert 0.015 < r["jitter"] < 0.45          # 不在上界，也不塌到下界
    assert r["theta"] == pytest.approx(1.5 * _d_eff(c.device), rel=0.05)


def test_log_sigma_residual_carries_nll_term():
    """`0.5·r_extra²` 必须正好等于 `Σ log(σ_eff/σ_digit)`（缺了它 jitter 必顶界）。"""
    S = np.array([1e-9, 2e-9, 5e-10])
    peak = 1.5e-7
    for jitter in (0.01, 0.05, 0.2):
        sig = _sigma_eff(S, peak, jitter)
        r_extra = _log_sigma_residual(S, peak, jitter)
        assert 0.5 * r_extra**2 == pytest.approx(np.sum(np.log(sig / S)), rel=1e-10)
        # 且它随 jitter 单调增：σ 变大要付代价，这正是 M10 缺的那一项
        assert r_extra > _log_sigma_residual(S, peak, jitter / 2)


def test_log_sigma_residual_is_zero_at_zero_jitter():
    S = np.array([1e-9, 2e-9])
    assert _log_sigma_residual(S, 3e-7, 0.0) == pytest.approx(0.0)


def test_fitted_nll_matches_chi2_plus_log_sigma():
    """返回的 nll 必须就是 `Σ log σ + 0.5χ²`（报告里的 deviance 由它来）。"""
    c = _synthetic(p_df=1.5)
    r = fit_curve(c, "M4_asym", V)
    S, D = c.sigma_A, c.Ic_A
    p = dict(ln_theta=float(np.log(r["theta"])), a2=r["a2"], b1=r["b1"], c2=r["c2"])
    sig = _sigma_eff(S, c.peak, r["jitter"])
    M = model_ic(c, p, V)
    A = r["amplitude"]
    chi2 = float((((A * M - D) / sig) ** 2).sum())
    assert r["nll"] == pytest.approx(float(np.log(sig).sum() + 0.5 * chi2), rel=1e-10)


def test_model_ladder_is_nested():
    """M3/M4/M5 的自由度必须逐级增加（BIC 比较才有意义）。"""
    ks = [MODELS[m] for m in ("M0_v1", "M2_clem", "M3_edge", "M4_asym", "M5_cpr")]
    n_free = [int(s["eta"]) + int(s["edge"]) + int(s["asym"]) + int(s["cpr"]) for s in ks]
    assert n_free == [0, 1, 2, 3, 4]


def test_sigma_eff_uses_peak_not_local_ic():
    """模型误差的尺度是 **I_peak**，不是局部的 |Ic|（M12 修正的物理错误）。

    节点附近 |Ic|→0，但模型误差不跟着消失（节点位置错开一点，残差仍是几个 % 的峰值）。
    用局部 |Ic| 当尺度会让那里 σ→0，把 jitter 顶到上界 0.5。
    """
    S = np.array([1e-9, 1e-9])
    peak = 4e-7
    assert np.allclose(_sigma_eff(S, peak, 0.0), S)
    assert np.allclose(_sigma_eff(S, peak, 0.1), np.sqrt(S**2 + (0.1 * peak) ** 2))
    # 注意签名里**没有 D**：这就是这条修正本身。节点处 |Ic|→0 不会再让 σ→0。


def test_amplitude_is_weighted_least_squares():
    """A 的解析解必须等于加权最小二乘解。"""
    M = np.array([1.0, 2.0, 3.0])
    D = np.array([2.0, 4.0, 6.0])
    S = np.array([1.0, 1.0, 1.0])
    assert _amplitude(M, D, S) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# M13：相关噪声（AR(1) / 指数核 GP）
# ---------------------------------------------------------------------------
def test_corr_matrix_is_a_correlation_matrix():
    """对角为 1、对称、正定；指数核严格按 exp(−|ΔB|/ℓ) 衰减。"""
    B = np.array([0.0, 0.1, 0.3, 1.0])
    R = _corr_matrix(B, 0.5, "exp")
    assert np.allclose(np.diag(R), 1.0, atol=1e-6)
    assert np.allclose(R, R.T)
    assert float(np.min(np.linalg.eigvalsh(R))) > 0
    assert R[0, 1] == pytest.approx(np.exp(-0.1 / 0.5), rel=1e-6)
    assert R[0, 2] < R[0, 1] < R[0, 0]        # 越远越不相关
    # 平方指数核是另一条曲线（同距离下相关更强）
    assert _corr_matrix(B, 0.5, "se")[0, 2] > R[0, 2]


def test_whitening_reproduces_quadratic_form_and_logdet():
    """白化后 0.5·‖u‖² 必须等于 0.5·zᵀR⁻¹z，logdet 也要对上（否则 NLL 是错的）。"""
    rng = np.random.default_rng(0)
    B = np.linspace(0.0, 1.0, 20)
    R = _corr_matrix(B, 0.1, "exp")
    z = rng.standard_normal(B.size)
    c = cho_factor(R, lower=True)
    u = _whiten(z, c)
    assert 0.5 * float(u @ u) == pytest.approx(0.5 * float(z @ np.linalg.solve(R, z)),
                                               rel=1e-9)
    logdet = 2.0 * float(np.sum(np.log(np.diag(c[0]))))
    assert logdet == pytest.approx(float(np.linalg.slogdet(R)[1]), rel=1e-9)


def test_gls_amplitude_matches_dense_solution():
    """相关噪声下 A 必须是 GLS 解 A=(MᵀC⁻¹D)/(MᵀC⁻¹M)，不能沿用 WLS。"""
    rng = np.random.default_rng(1)
    N = 15
    B = np.linspace(0.0, 1.0, N)
    S = np.full(N, 0.1)
    M = rng.standard_normal(N)
    D = 2.0 * M + 0.01 * rng.standard_normal(N)
    c = cho_factor(_corr_matrix(B, 0.2, "exp"), lower=True)
    A = _amplitude_gls(M, D, S, c)
    W = np.linalg.inv(_corr_matrix(B, 0.2, "exp")) / np.outer(S, S)   # C⁻¹ = S⁻¹R⁻¹S⁻¹
    A_ref = float((M @ W @ D) / (M @ W @ M))
    assert A == pytest.approx(A_ref, rel=1e-10)


def test_estimate_ell_recovers_known_length():
    """合成相关噪声（ℓ=1.5 mT）：矩估计要给出正确的**量级**，且不撞边界。

    注意这里只有 ~5 个有效独立样本（ℓ 占扫描窗 1/10），别指望 3 位精度——
    这条测试守的是"能不能定出来"，不是"定得多准"。
    """
    ell_true = 1.5e-3
    c = _synthetic(p_df=1.5, ell_T=ell_true, seed=3)
    r0 = fit_curve(c, "M4_asym", V)
    E = estimate_ell(c, dict(ln_theta=np.log(r0["theta"]), a2=r0["a2"],
                             b1=r0["b1"], c2=r0["c2"]), V, r0["jitter"])
    assert 0.3 * ell_true < E["ell_T"] < 3.0 * ell_true
    assert not E["hits_bound"]
    assert E["tau_int"] > 2.0                 # 明显不是白噪声
    assert E["n_eff"] < c.N / 2               # N_eff 必须显著小于 N
    # 矩估计与边际似然都要在同一量级（差太远说明残差不是平稳的）
    assert 0.25 < E["ell_mle_mT"] / E["ell_mom_mT"] < 4.0


def test_correlated_likelihood_widens_theta_error():
    """相关噪声的**目的**：把被独立同分布似然压小的误差棒放回去。

    合成一条 ℓ=1 mT 的相关噪声曲线（τ≈20 个采样点），相关拟合的 σ_η/η 至少应是
    独立同分布拟合的 1.5 倍。这条测试守着"M13 到底有没有用"。
    """
    c = _synthetic(p_df=1.5, ell_T=1.0e-3, seed=4)
    r_iid = fit_curve(c, "M4_asym", V)
    E = estimate_ell(c, dict(ln_theta=np.log(r_iid["theta"]), a2=r_iid["a2"],
                             b1=r_iid["b1"], c2=r_iid["c2"]), V, r_iid["jitter"])
    r_cor = fit_curve(c, "M4_asym", V, ell=E["ell_T"])
    rel_iid = r_iid["err"]["eta"] / r_iid["theta"]
    rel_cor = r_cor["err"]["eta"] / r_cor["theta"]
    assert rel_cor > 1.5 * rel_iid
    # 点估计不该被噪声模型带跑太远
    assert r_cor["theta"] == pytest.approx(r_iid["theta"], rel=0.15)
