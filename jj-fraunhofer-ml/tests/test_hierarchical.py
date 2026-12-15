"""M14b 分层失配模型的测试。

原则（AGENTS.md）：容差写死在断言里；每个核心线性代数步骤都要有一个"慢但直白"的对照：

* 快速边际似然（块对角 + 秩 M Woodbury）↔ 稠密 N×N 协方差直接求逆；
* 有效自由度（hat 矩阵的迹的解析式）↔ 数值差分 ∂ŷ/∂y 的迹；
* T0 残差矩估计（经验贝叶斯超参）↔ 合成数据里注入的已知 α/λ；
* 合成可恢复性：已知 θ + 已知共享失配时，T2 必须把 θ 恢复到真值附近。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fit_real_data as F  # noqa: E402
import fit_hierarchical as H  # noqa: E402
from jjml.physics import forward_v3 as f3  # noqa: E402

V = np.linspace(-0.5, 0.5, 64)
DEV = dict(F.DEVICES["ghatak2018"])


# ---------------------------------------------------------------------------
# 合成 block：已知 θ、已知共享 f + 每曲线 g + 白噪声
# ---------------------------------------------------------------------------
def _gp_realization(K, seed):
    """由协方差矩阵采一条零均值 GP 实现（``K`` 必须正定）。"""
    rng = np.random.default_rng(seed)
    K = np.asarray(K, float)
    K = K + 1e-10 * np.eye(K.shape[0])
    return np.linalg.cholesky(K) @ rng.standard_normal(K.shape[0])


def _synthetic_block(n_curves=4, theta_true=535e-9, a2=(-0.28, -0.22, -0.25, -0.35),
                     b1=(0.20, 0.13, 0.16, 0.35), n_per_curve=150, n_grid=120,
                     noise=0.003, alpha_f=0.025, lam_f=0.5,
                     alpha_g=0.015, lam_g=0.2, seed=0):
    """返回 (block, truth)。数据 = a·M(θ) + f(u) + g_c(u) + 白噪声，全部按峰值归一化。

    f、g 按**模型自己的定义**生成：先在 ``B_nodes`` 网格上由指数核协方差采样，
    再用同一个线性插值 ``W`` 映到观察点——否则生成端（连续 GP）和拟合端（网格 GP）
    的网格分辨率不一致，会人为制造"模型拟合不了真值"的假失败。
    各曲线共用同一 B 范围，只是模拟裁点删掉几段点。
    """
    rng = np.random.default_rng(seed)
    B = np.linspace(0.2e-3, 10e-3, n_per_curve)
    B_nodes = np.linspace(B[0], B[-1], n_grid)
    scale = f3.flux_per_u(DEV["W_m"], d_eff=F._d_eff(DEV),
                          eta=theta_true / F._d_eff(DEV))      # T/u
    Kf = alpha_f**2 * H.exp_kernel(B_nodes, lam_f * scale)
    beta_f = _gp_realization(Kf, seed=1000)
    curves, gs = [], []
    for c in range(n_curves):
        # 模拟裁点：每条第 c 条去掉不同的小段（但保留两端点，保证 B_nodes 一致）
        keep = np.ones(n_per_curve, dtype=bool)
        lo = max(1, 8 * c)
        keep[lo:lo + 5 * c] = False
        keep[-3 * c - 1:] = False if c else keep[-3 * c - 1:]
        keep[0] = True
        keep[-1] = True
        Bc = B[keep]
        Wc = H.interp_matrix(Bc, B_nodes)
        curve = F.Curve(name=f"syn{c}", paper="ghatak2018", B_m=Bc,
                        Ic_A=np.zeros(Bc.size), sigma_A=np.full(Bc.size, 1.0),
                        device=dict(DEV), meta=dict(curve=dict(id=f"syn{c}")))
        Ky = alpha_g**2 * H.exp_kernel(B_nodes, lam_g * scale)
        g = Wc @ _gp_realization(Ky, seed=2000 + c)
        curves.append(curve)
        gs.append(g)
    W_all = [H.interp_matrix(c.B_m, B_nodes) for c in curves]
    f_shared = [W @ beta_f for W in W_all]
    peak = 4e-7
    for c, curve in enumerate(curves):
        m = F.model_ic(curve, dict(ln_theta=np.log(theta_true), a2=a2[c], b1=b1[c],
                                   c2=0.0), V)
        y = m + f_shared[c] + gs[c] + noise * rng.standard_normal(curve.N)
        curve.Ic_A = peak * y
        curve.sigma_A = np.full(curve.N, 1.0)       # 占位；block 里用 s_noise_override
    block = H.BlockData(curves=curves, n_grid=n_grid, noise="digit",
                        s_noise_override=[np.full(c.N, noise) for c in curves])
    truth = dict(theta_nm=theta_true * 1e9, a2=list(a2), b1=list(b1),
                 alpha_f=alpha_f, lam_f=lam_f, alpha_g=alpha_g, lam_g=lam_g,
                 noise=noise, peak=peak)
    return block, truth


def _physics_x(block, theta, a2, b1, jitter=0.002):
    n = block.n_curves
    x = [np.log(theta)] + list(a2) + list(b1) + list(np.log(np.full(n, jitter)))
    return np.asarray(x, float)


def _fitted_mean(block, yflat, p, tier):
    """给定观测向量，返回模型拟合值 ŷ = X·â + Z·b̂（用于数值 hat 迹）。"""
    ys = np.split(yflat, np.cumsum(block.N)[:-1])
    old = block.y
    block.y = list(ys)
    try:
        d = block.diagnostics(p, tier)
        pc = block._pieces(p, tier)
        fitted = [pc["a_hat"][c] * pc["ms"][c] + np.asarray(d["pred_disc"][c])
                  for c in range(block.n_curves)]
    finally:
        block.y = old
    return np.concatenate(fitted)


# ---------------------------------------------------------------------------
# 1. 线性代数正确性
# ---------------------------------------------------------------------------
def test_interp_matrix_is_linear_and_constant_preserving():
    """W 必须是线性插值：W@nodes = B，行和为 1，端点落在首末结点上。"""
    B = np.linspace(0.0, 1.0, 37)
    nodes = np.linspace(0.0, 1.0, 9)
    W = H.interp_matrix(B, nodes)
    assert W.shape == (B.size, nodes.size)
    assert np.allclose(W @ nodes, B, atol=1e-12)
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(W >= -1e-15)
    assert W[0, 0] == pytest.approx(1.0) and W[-1, -1] == pytest.approx(1.0)


def test_fast_marginal_likelihood_matches_dense():
    """快速（块对角 + Woodbury）NLL 必须与稠密 N×N 协方差直接求逆**一致到机器精度**。

    三档都测：T0（只有白噪声）、T1（+共享 f）、T2（+每曲线 g）。
    """
    block, truth = _synthetic_block(n_curves=3, n_per_curve=40, n_grid=15, seed=3)
    rng = np.random.default_rng(0)
    n = block.n_curves
    for tier in ("T0", "T1", "T2"):
        p = dict(ln_theta=np.log(535e-9),
                 a2=rng.uniform(-0.4, -0.1, n), b1=rng.uniform(0.0, 0.3, n),
                 log_jitter=np.log(rng.uniform(0.005, 0.03, n)))
        if tier in ("T1", "T2"):
            p["ln_alpha_f"] = np.log(rng.uniform(0.01, 0.06))
            p["ln_lambda_f"] = np.log(rng.uniform(0.2, 1.5))
        if tier == "T2":
            p["ln_alpha_g"] = np.log(rng.uniform(0.005, 0.03))
            p["ln_lambda_g"] = np.log(rng.uniform(0.1, 0.5))
        fast = block.nll(p, tier)
        dense = H.dense_nll(block, p, tier)
        assert fast == pytest.approx(dense, rel=1e-9, abs=1e-9)


def test_effective_dof_matches_numerical_hat_trace():
    """有效自由度解析式必须等于数值 hat 矩阵的迹（含固定效应投影）。"""
    block, truth = _synthetic_block(n_curves=3, n_per_curve=25, n_grid=12, seed=5)
    n = block.n_curves
    p = dict(ln_theta=np.log(535e-9),
             a2=np.full(n, -0.25), b1=np.full(n, 0.15),
             log_jitter=np.log(np.full(n, 0.01)),
             ln_alpha_f=np.log(0.03), ln_lambda_f=np.log(0.5),
             ln_alpha_g=np.log(0.015), ln_lambda_g=np.log(0.2))
    d = block.diagnostics(p, "T2")
    y = np.concatenate(block.y)
    eps = 1e-6
    trH = 0.0
    for i in range(y.size):
        e = np.zeros(y.size)
        e[i] = eps
        fp = _fitted_mean(block, y + e, p, "T2")
        fm = _fitted_mean(block, y - e, p, "T2")
        trH += (fp[i] - fm[i]) / (2 * eps)
    assert block.k_fixed + d["df_random"] == pytest.approx(trH, abs=0.05)


# ---------------------------------------------------------------------------
# 2. 白噪声与超参估计
# ---------------------------------------------------------------------------
def test_white_noise_estimate_recovers_injected_noise():
    """``noise="dd"`` 的三阶差分估计要接近注入的 iid 白噪声。"""
    rng = np.random.default_rng(1)
    B = np.linspace(0.0, 1.0, 400)
    y = np.sin(2 * np.pi * B) + 0.01 * rng.standard_normal(B.size)
    curve = F.Curve(name="w", paper="ghatak2018", B_m=B, Ic_A=y,
                    sigma_A=np.full(B.size, 0.05), device=dict(DEV),
                    meta=dict(curve=dict(id="w")))
    block = H.BlockData(curves=[curve], n_grid=13, noise="dd")
    est = np.median(block.s_noise[0])
    assert est == pytest.approx(0.01, rel=0.15)
    # digit 模式则原样用 curve.json 的 σ
    block2 = H.BlockData(curves=[curve], n_grid=13, noise="digit")
    assert np.median(block2.s_noise[0]) == pytest.approx(0.05 / curve.peak)


def test_mom_estimator_recovers_injected_hyperparameters():
    """T0 残差矩估计要能恢复注入的 α_f、λ_f、α_g（量级；相关长度允许 2 倍误差）。"""
    block, truth = _synthetic_block(n_curves=4, n_per_curve=200, n_grid=120, seed=11,
                                    alpha_f=0.025, lam_f=0.5,
                                    alpha_g=0.015, lam_g=0.2)
    x0 = _physics_x(block, 535e-9, truth["a2"], truth["b1"])
    mom = H.estimate_hyper_mom(block, x0)
    assert mom["alpha_f"] == pytest.approx(truth["alpha_f"], rel=0.6)
    assert mom["alpha_g"] == pytest.approx(truth["alpha_g"], rel=0.8)
    assert 0.33 * truth["lam_f"] < mom["lambda_f_u"] < 3.0 * truth["lam_f"]
    assert 0.25 * truth["lam_g"] < mom["lambda_g_u"] < 4.0 * truth["lam_g"]


# ---------------------------------------------------------------------------
# 3. 端到端：合成数据上的 θ 恢复
# ---------------------------------------------------------------------------
def test_t2_recovers_theta_with_shared_discrepancy():
    """已知共享失配时，T2（固定真超参）要把 θ 恢复到 2 % 以内。

    这是 M14b 的核心可恢复性测试：f+g 应该把失配吸收掉，而不是把物理参数带跑。
    """
    block, truth = _synthetic_block(n_curves=4, n_per_curve=150, seed=7)
    fixed = dict(ln_alpha_f=np.log(truth["alpha_f"]),
                 ln_lambda_f=np.log(truth["lam_f"]),
                 ln_alpha_g=np.log(truth["alpha_g"]),
                 ln_lambda_g=np.log(truth["lam_g"]))
    x_phys = _physics_x(block, 535e-9, truth["a2"], truth["b1"])
    r2 = H.fit_tier(block, "T2", starts=[x_phys], fixed_hyper=fixed,
                    maxiter=200, maxfun=3000, hessian=False, verbose=False)
    assert r2["params"]["theta_nm"] == pytest.approx(truth["theta_nm"], rel=0.02)
    # 失配被吸收后，白噪声残差应与注入的噪声水平一致
    assert r2["diagnostics"]["chi2_dof"] == pytest.approx(1.0, abs=0.5)
    # 相关性要明显降下来（T0 的残差是强正相关的）。注意：只要求**没有残留正相关**；
    # 负 ρ₁ 是后验均值把白噪声也拟合掉的一部分（过平滑），报告里会单独说明。
    rho1 = np.asarray(r2["diagnostics"]["rho1"])
    assert np.max(rho1) < 0.35


def test_t0_is_biased_and_badly_calibrated():
    """对照组：不带失配项（T0）时合成数据的 χ²/dof 明显 >1、残差强相关。

    这条守住"M14b 模型真的比 T0 好"，不是靠调参。
    """
    block, truth = _synthetic_block(n_curves=4, n_per_curve=150, seed=7)
    x_phys = _physics_x(block, 535e-9, truth["a2"], truth["b1"])
    r0 = H.fit_tier(block, "T0", starts=[x_phys], maxiter=250, maxfun=3000,
                    hessian=False, verbose=False)
    assert r0["diagnostics"]["chi2_dof"] > 1.5
    assert np.max(np.abs(np.asarray(r0["diagnostics"]["rho1"]))) > 0.7
    # T2 的似然必须显著优于 T0（BIC 里 k_eff 的罚项在小样本上可以反超，
    # 所以这条测的是"数据更支持哪个模型"，BIC 本身放报告里讨论）
    fixed = dict(ln_alpha_f=np.log(truth["alpha_f"]),
                 ln_lambda_f=np.log(truth["lam_f"]),
                 ln_alpha_g=np.log(truth["alpha_g"]),
                 ln_lambda_g=np.log(truth["lam_g"]))
    r2 = H.fit_tier(block, "T2", starts=[x_phys], fixed_hyper=fixed,
                    maxiter=200, maxfun=3000, hessian=False, verbose=False)
    assert r2["nll"] - r0["nll"] < -50.0
    assert abs(r2["diagnostics"]["chi2_dof"] - 1.0) < abs(r0["diagnostics"]["chi2_dof"] - 1.0)


# ---------------------------------------------------------------------------
# 4. M14c：单曲线 block（f≡g 只留一项）
# ---------------------------------------------------------------------------
def test_single_curve_mom_has_only_one_gp_component():
    """单曲线时 f 与 g 不可分辨：矩估计只给一个 GP，g 超参必须是 None。"""
    block, truth = _synthetic_block(n_curves=1, n_per_curve=150, n_grid=80, seed=21)
    x0 = _physics_x(block, 535e-9, truth["a2"], truth["b1"])
    mom = H.estimate_hyper_mom(block, x0)
    assert mom.get("single_gp") is True
    assert mom["alpha_f"] > 0 and mom["lambda_f_u"] > 0
    assert mom["alpha_g"] is None and mom["lambda_g_u"] is None
    assert mom["alpha_f"] == pytest.approx(truth["alpha_f"], rel=0.8)


def test_single_curve_t1_recovers_theta():
    """单曲线合成数据（已知 θ + 已知 GP 失配）：T1（单个 GP）要恢复 θ 到 3 % 以内。"""
    block, truth = _synthetic_block(n_curves=1, n_per_curve=150, n_grid=80,
                                    alpha_f=0.02, lam_f=0.5, seed=22)
    x0 = _physics_x(block, 535e-9, truth["a2"], truth["b1"])
    r0 = H.fit_tier(block, "T0", starts=H.theta_starts(block, "T0"),
                    maxiter=250, maxfun=3000, hessian=False, verbose=False)
    mom = H.estimate_hyper_mom(block, np.asarray(r0["x"]))
    fixed = dict(ln_alpha_f=np.log(mom["alpha_f"]),
                 ln_lambda_f=np.log(mom["lambda_f_u"]))
    r1 = H.fit_tier(block, "T1", starts=[np.asarray(r0["x"])[:1 + 3 * block.n_curves]],
                    fixed_hyper=fixed, maxiter=250, maxfun=3000, hessian=False,
                    verbose=False)
    assert r1["params"]["theta_nm"] == pytest.approx(truth["theta_nm"], rel=0.03)
    assert r1["nll"] < r0["nll"] - 20.0        # GP 把失配吸收掉，似然明显改善
    # 条件残差不应再强正相关
    assert np.max(np.asarray(r1["diagnostics"]["rho1"])) < 0.5


def test_single_curve_runner_skips_t2():
    """run_block 在单曲线 block 上必须自动跳过 T2（f≡g 无独立含义）。"""
    block, truth = _synthetic_block(n_curves=1, n_per_curve=120, n_grid=60, seed=23)
    # 用 monkeypatch 把 load_block 换掉，避免依赖真实数据
    orig = H.load_block
    H.load_block = lambda *a, **kw: block
    try:
        res = H.run_block("synthetic", tiers=("T0", "T1", "T2"), quick=True,
                          out=None, fig=None)
    finally:
        H.load_block = orig
    assert res["single_gp"] is True
    assert "T2" not in res["tiers"]
    assert "T1" in res["tiers"]
    assert res["bic_ref"] == "T1"


# ---------------------------------------------------------------------------
# 5. M14c：Kim Ic− 的数字化缺陷点清理
# ---------------------------------------------------------------------------
def test_kim_block_excludes_icplus_and_cleans_spikes():
    """Kim block 必须排除 Ic+，并去掉 Ic− 的跨支路污染点（否则白噪声虚高 10 倍）。"""
    block = H.load_block("kim2025")
    assert block.n_curves == 1
    assert "Icplus" not in block.names[0]
    assert block.N_total == 350                 # 356 − 6 个缺陷点
    cl = block.cleaning[0]
    assert len(cl["removed_B_mT_and_y"]) == 6
    # 93.25 mT 处有重复点：只删 y=0.925 的污染点，保留 y=0.070 的有效点
    removed_B = [b for b, _ in cl["removed_B_mT_and_y"]]
    removed_y = [y for _, y in cl["removed_B_mT_and_y"]]
    # 93.25 mT 处有重复点：只删 y=0.925 的污染点，保留 y=0.070 的有效点
    assert (93.252, 0.9251) in cl["removed_B_mT_and_y"]
    assert all(not (abs(b - 93.25) < 0.01 and y < 0.5)
               for b, y in cl["removed_B_mT_and_y"])
    assert max(removed_y) > 0.9
    # 清理后点间白噪声应回到数字化量级（<1 %），而不是 4.9 %
    assert np.median(block.s_noise[0]) < 0.01
    assert np.median(block.s_noise[0]) == pytest.approx(0.0054, abs=0.001)


# ---------------------------------------------------------------------------
# 6. M14c：coverage 脚本的冒烟（1 次模拟，小网格）
# ---------------------------------------------------------------------------
def test_coverage_script_smoke():
    """coverage 脚本能跑通，并给出 T0 明显过信、T2 不离谱的 z。"""
    probe = Path(__file__).resolve().parents[1] / "reports" / "M14b_hierarchical_probe.json"
    if not probe.exists():
        pytest.skip("缺 M14b probe JSON")
    import coverage_hierarchical as C
    res = C.run_coverage(probe, n_sims=1, n_grid=40, seed=0, out=None)
    assert res["t2"]["n"] == 1 and res["t0"]["n"] == 1
    assert res["theta_true_nm"] == pytest.approx(532.3, abs=1.0)
    assert abs(res["t2"]["z"][0]) < 10.0        # T2 不应离谱
    assert abs(res["t0"]["z"][0]) > 2.0         # iid 对照应明显过信（M13 的结论）
