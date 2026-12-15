"""M10：真实曲线拟合 —— 绝对 B 轴 + M0–M4 模型比较 + 留一门电压预测。

物理约定（M9 §10.1）
--------------------
* 磁通坐标只有一个：``u = B / flux_per_u(...)``，B 是**绝对**外场，不做 ΔB 归一化；
* 拟合 3 个物理参数：``ln(theta)``（``theta = eta·d_eff``，或 Clem 分支的 ``S(λ)·eta``）、
  非对称系数 ``b1``、CPR 二次谐波 ``c2``；曲线整体幅度 ``A`` 线性、解析消去；
* 正演只给归一化曲线（M9 §9 第 6 条），所以 ``A`` 是必需的自由度，不是作弊。

模型阶梯（``PLAN_v3`` §8.3 / M9 §10.1）
---------------------------------------
M0 = v1（η=1，d_eff 由器件算出，c2=b1=0）
M1 = +η·d_eff 自由
M2 = Clem 弱屏蔽（``screening="clem"``）
M3 = +非对称剖面 b1
M4 = +CPR c2

模型比较用 BIC 与 Laplace 证据（高斯近似，先验体积显式给出）。

似然（M12 修正，2026-11-25）
---------------------------
目标是**完整的高斯负对数似然**，不是裸的 χ²：

    NLL = Σ log σ_eff + 0.5·χ²,      σ_eff² = σ_digit² + (jitter·I_peak)²

两处修正，缺一不可：

1. **`Σ log σ` 项**。M10 的 `resid()` 只返回 `(A·M−D)/σ`；那一项缺失时把 σ 撑大永远能
   降目标函数（σ→∞ ⇒ r→0），于是 jitter 不是被数据定出来的，而是被上界 0.5 截住的。
   实现上不换优化器：把 `Σ log σ` 写成**一行残差**（`_log_sigma_residual`），
   `least_squares` 的 0.5·Σr² 就正好等于 NLL（差一个与参数无关的常数）。
2. **尺度的物理**。M9/M10 用局部的 `|I_c(B)|` 当尺度（`(jitter·D)²`），但模型误差
   （节点位置错开、峰形差异）在节点附近**不消失**，是几个 % 的**峰值**。实测残差
   `|res|/I_peak` 在 0.01–0.09 之间，几乎与 `|I_c|/I_peak` 无关；用局部 |Ic| 当尺度
   会让节点附近的点把 jitter 顶到 0.5。换成峰值尺度后 jitter 落在 3–5 %（可解释）。
   比例项也试过：Ghatak 上最优值为 0，NLL 只差 0.3，不值一个自由度。

相关噪声（M13，可选，`--corr`）
-------------------------------
默认仍是独立同分布（M10/M12 的行为）。加 ``--corr --kernel exp`` 时把模型误差当成沿 B 轴的
平稳高斯过程 ``C = S R S``（指数核 = Matérn-1/2 = 连续 AR(1)），白化后求似然；``ℓ`` 默认用
**积分自相关时间的矩估计**（直接对应 ``N_eff``），``--ell-method mle`` 只作诊断。
**结论是负的**：机制在合成数据上把 coverage 从 42 % 修到 83 %，但真实残差不平稳
（χ²_Q/dof 0.79–2.52、ℓ_MLE/ℓ_MoM=2–7），所以这条路径没有进入 headline，详见
``reports/M13_correlated_noise.md``。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.optimize import least_squares, minimize_scalar

from jjml.physics import forward_v3 as f3
from jjml.physics import profiles

# ---------------------------------------------------------------------------
# 器件（数值与出处全部来自 configs/devices.yaml）
# ---------------------------------------------------------------------------
DEVICES = {
    "ghatak2018": dict(device="ghatak2018_dev1", W_m=2.9e-6, L_j_m=0.070e-6,
                       lambda_L_m=16e-9, shape="rect", l_s_m=0.4e-6),
    "suominen2017": dict(device="suominen2017_dev", W_m=1.5e-6, L_j_m=0.45e-6,
                         lambda_L_m=16e-9, shape="rect", l_s_m=10e-6),
    "kim2025": dict(device="kim2025_nanoribbon_J1", W_m=317e-9, L_j_m=125e-9,
                    lambda_L_m=67e-9, shape="rect", l_s_m=None),
}

MODELS = {
    "M0_v1": dict(eta=False, clem=False, edge=False, asym=False, cpr=False),
    "M1_eta": dict(eta=True, clem=False, edge=False, asym=False, cpr=False),
    "M2_clem": dict(eta=True, clem=True, edge=False, asym=False, cpr=False),
    "M3_edge": dict(eta=True, clem=False, edge=True, asym=False, cpr=False),
    "M4_asym": dict(eta=True, clem=False, edge=True, asym=True, cpr=False),
    "M5_cpr": dict(eta=True, clem=False, edge=True, asym=True, cpr=True),
}

# 先验（也是 Laplace 证据里的先验体积）
# θ = η·d_eff，η 是**磁通聚焦因子**：M9 §2.3 的先验是 η∈[1,5]（90 % 强屏蔽区），
# Suominen 实测 Γ≈3、Ghatak 由周期反推 ≈5、Kim(SEM 宽度) ≈1。这里放宽到 [0.5,10]：
# 再宽的区间会让"θ 小一个量级、根本没有节点"的伪解胜出（M10 实测：θ=40 nm 的
# 伪解 χ² 只比真解差几个百分点，却完全非物理）。
ETA_BOUNDS = (0.5, 10.0)
PRIOR = dict(a2=(-0.45, 0.45), b1=(-0.45, 0.45), c2=(-0.3, 0.3))
LN_A_WIDTH = np.log(30.0)   # A 的先验宽度（log-uniform 一个多量级）
JITTER_RANGE = (1e-3, 0.5)  # jitter 的搜索区间；M10 里全部撞在上界，M12 修正后应落内点
JITTER_SCAN = np.geomspace(JITTER_RANGE[0], JITTER_RANGE[1], 18)  # 粗扫时一维剖 jitter 的网格


def _theta_bounds(dev) -> tuple[float, float]:
    d = _d_eff(dev)
    return float(np.log(ETA_BOUNDS[0] * d)), float(np.log(ETA_BOUNDS[1] * d))


@dataclass
class Curve:
    name: str
    paper: str
    B_m: np.ndarray
    Ic_A: np.ndarray
    sigma_A: np.ndarray
    device: dict
    meta: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return self.B_m.size

    @property
    def peak(self) -> float:
        """峰值 |Ic|：模型误差的**尺度**（见 ``_sigma_eff``）。"""
        return float(np.max(np.abs(self.Ic_A)))


# ---------------------------------------------------------------------------
def load_curves(root: Path, papers=("ghatak2018", "suominen2017", "kim2025")) -> list[Curve]:
    """读 ``data/real/<paper>/*.csv``；只保留未被截顶的点。"""
    out = []
    for paper in papers:
        d = root / paper
        if not d.exists():
            continue
        meta = json.loads((d / "curve.json").read_text(encoding="utf-8"))
        dev = dict(DEVICES[paper])
        for c in meta.get("curves", []):
            arr = np.genfromtxt(d / c["file"], delimiter=",", names=True,
                                encoding="utf-8", dtype=None)
            B = arr["B_mT"] / 1e3                      # mT -> T
            Ic = arr["Ic_nA"] * 1e-9                   # nA -> A
            sig = arr["sigma_nA"] * 1e-9
            ok = (arr["clipped"] == 0) & np.isfinite(Ic) & (sig > 0) & (Ic != 0)
            # 正演只给 |Ic|：Kim 的 Ic− 取绝对值比较，B 保持原样（不折叠）
            out.append(Curve(
                name=f"{paper}:{c['id']}", paper=paper, B_m=B[ok],
                Ic_A=np.abs(Ic[ok]), sigma_A=sig[ok], device=dev,
                meta=dict(curve=c, paper_meta=meta),
            ))
    return out


def _rho(v, a2, b1, shape="rect"):
    """j(v) = shape(v) · [1 + a2·cos(2πv) + b1·sin(πv)]。

    ``a2`` 是**边缘增强**项（a2<0 ⇒ 两端电流密度高、中间低，正是文献 MaxEnt j(x)
    的形状；k=1 的 cos(πv) 在两端为零，表达不了边缘增强，这是 M9 参数化没料到的）。
    ``b1`` 是**非对称**项（M9 §7：节点抬升的主要机制）。
    """
    base = {"rect": profiles.rect_profile, "ellipse": profiles.ellipse_profile}[shape](v)
    if a2 == 0.0 and b1 == 0.0:
        return base
    return base * profiles.linear_modulation(
        v, np.array([[0.0, float(b1)], [float(a2), 0.0]]), l1_bound=1.0)


def model_ic(curve: Curve, params: dict, v_grid: np.ndarray) -> np.ndarray:
    """返回模型 Ic(B)（未乘幅度 A）。B 是绝对场，u 走 flux_per_u。"""
    dev = curve.device
    theta = float(np.exp(params["ln_theta"]))
    a2 = float(params.get("a2", 0.0))
    b1 = float(params.get("b1", 0.0))
    c2 = float(params.get("c2", 0.0))

    if curve.meta.get("model_clem", False):
        # B/u = π³Φ0/(16 S(λ)ηW²)：只有 S(λ)·η 可辨识
        l_over_w = dev["lambda_L_m"] / dev["W_m"]
        eta = theta  # 这里 theta 存的是 (S·η) 的等效值
        u = f3.u_from_B(curve.B_m, dev["W_m"], eta=eta, screening="clem", l_over_w=l_over_w)
    else:
        d_eff = _d_eff(dev)
        eta = theta / d_eff
        u = f3.u_from_B(curve.B_m, dev["W_m"], d_eff=d_eff, eta=eta)

    ic = f3.ic_curve_v3(u, _rho(v_grid, a2, b1, dev["shape"]), v_grid, c2=c2)
    return np.asarray(ic, dtype=float)


def _d_eff(dev) -> float:
    return dev["L_j_m"] + 2.0 * dev["lambda_L_m"]


def _free_names(spec: dict) -> list[str]:
    names = []
    if spec["eta"]:
        names.append("eta")
    if spec["edge"]:
        names.append("a2")
    if spec["asym"]:
        names.append("b1")
    if spec["cpr"]:
        names.append("c2")
    return names


def _x_to_params(x: np.ndarray, spec: dict, dev, theta_fixed: float | None = None) -> dict:
    """自由参数 -> 物理参数字典。

    ``theta_fixed`` 给定时 θ 锁死在该值（留一门电压的"θ 迁移"检验用），否则
    θ 不自由时固定成 v1 的 d_eff（M0）。
    """
    if theta_fixed is not None:
        base_theta = float(np.log(theta_fixed))
    else:
        base_theta = float(np.log(_d_eff(dev)))
    p = {"ln_theta": base_theta, "a2": 0.0, "b1": 0.0, "c2": 0.0}
    i = 0
    if spec["eta"]:
        p["ln_theta"] = float(x[i]); i += 1
    if spec["edge"]:
        p["a2"] = float(x[i]); i += 1
    if spec["asym"]:
        p["b1"] = float(x[i]); i += 1
    if spec["cpr"]:
        p["c2"] = float(x[i]); i += 1
    return p


def _bounds(spec: dict, dev):
    lo, hi = [], []
    if spec["eta"]:
        t0, t1 = _theta_bounds(dev)
        lo.append(t0); hi.append(t1)
    if spec["edge"]:
        lo.append(PRIOR["a2"][0]); hi.append(PRIOR["a2"][1])
    if spec["asym"]:
        lo.append(PRIOR["b1"][0]); hi.append(PRIOR["b1"][1])
    if spec["cpr"]:
        lo.append(PRIOR["c2"][0]); hi.append(PRIOR["c2"][1])
    return np.array(lo, dtype=float), np.array(hi, dtype=float)


def _amplitude(M: np.ndarray, D: np.ndarray, S: np.ndarray) -> float:
    w = 1.0 / S**2
    return float((w * M * D).sum() / (w * M * M).sum())


def _sigma_eff(S: np.ndarray, peak: float, jitter: float) -> np.ndarray:
    """把**模型误差**并进噪声：σ_eff² = σ_digit² + (jitter·I_peak)²。

    尺度是 ``I_peak``，**不是**局部的 ``|I_c|``（M12 修正的第一处物理错误）。

    M10/M9 的写法是 ``σ_eff² = σ_digit² + (jitter·I_c(B))²``。它假设模型误差正比于
    局部信号，但在节点附近 ``I_c→0``，模型误差并不跟着消失——节点位置错开一点点，
    那里的残差就是 O(几个 %·I_peak)。实测（Ghatak fig3a，M4）：``|res|/I_peak``
    在 0.01–0.09 之间，几乎与 ``|I_c|/I_peak``（跨两个量级）无关，而 ``|res|/|I_c|``
    从 0.04 一路涨到 1.4。用局部 |Ic| 当尺度时，节点附近的点数把 jitter 顶到上界 0.5；
    换成峰值尺度后它落到 0.04（3–4 %），即"v3 对这个器件错 4 %"这个可解释的量。

    比例项（``jitter_rel·|I_c|``）也试过：对 Ghatak 最优值就是 0，NLL 只差 0.3，
    加一个自由度不值，所以只用一参数。
    """
    return np.sqrt(S**2 + (jitter * peak) ** 2)


def _log_sigma_residual(S: np.ndarray, peak: float, jitter: float) -> float:
    """把高斯 NLL 的 ``Σ log σ`` 项写成一个残差（M12 修正）。

    ``least_squares`` 最小化 ``0.5·Σr²``。如果残差只有 ``(A·M−D)/σ``，那么目标函数对
    σ 是**单调**的（σ 越大 r 越小，σ→∞ 时趋于 0），jitter 必然顶在上界——这正是 M10
    里 jitter 全部撞 0.5 的原因。补上这一行残差后

        0.5·r_extra² = Σ log(σ_eff/σ_digit)  ≥ 0

    ``0.5·Σr²`` 就等于 ``NLL − Σ log σ_digit``（常数项不影响 argmin）：

        NLL = Σ log σ_eff + 0.5·χ²

    jitter 于是由"拟合变好"与"σ 变大要付 log σ 的代价"之间的平衡定出来。
    """
    sig = _sigma_eff(S, peak, jitter)
    return float(np.sqrt(2.0 * np.log(sig / S).sum()))


# ---------------------------------------------------------------------------
# 相关的模型误差（M13）：残差不是白噪声
# ---------------------------------------------------------------------------
# M12 的残差审计：ρ₁=0.93–0.98，τ_int=20–55 个采样点，N_eff 只有 7–18。独立同分布
# 似然会把误差棒压低 √τ≈2–7 倍，SBC 的 coverage 必然不在名义值上。
#
# 做法：把模型误差看成沿 **B 轴**的一个平稳高斯过程，
#
#     C = S R S,   R_ij = k(|B_i − B_j|; ℓ)
#
# ``S = diag(σ_eff)``（白噪声 + jitter，同上），``R`` 是相关矩阵。
# 核用指数核（Matérn-1/2，等价于连续时间的 AR(1)）：``k(d)=exp(−|d|/ℓ)``；
# 平方指数核 ``exp(−d²/(2ℓ²))`` 作对照。
#
# 关键实现点：``C = (S L_R)(S L_R)ᵀ``，所以白化后的残差是 ``L_R⁻¹ (r/σ)``，
# **与 jitter 无关**——Cholesky 只在 ℓ 变化时重算一次，每次似然求值只是一次三角求解
# （O(N²)），不会把优化器拖慢一个量级。
CORR_KERNELS = ("exp", "se")
CORR_CACHE: dict[tuple, tuple] = {}
CORR_CACHE_MAX = 12


def _corr_matrix(B_m: np.ndarray, ell: float, kernel: str = "exp") -> np.ndarray:
    """相关矩阵 ``R_ij = k(|B_i−B_j|)``（对角 1+1e−8 的 nugget，保证数值正定）。"""
    d = np.abs(np.asarray(B_m, dtype=float)[:, None] - np.asarray(B_m, dtype=float)[None, :])
    if kernel == "exp":
        R = np.exp(-d / ell)
    elif kernel == "se":
        R = np.exp(-0.5 * (d / ell) ** 2)
    else:
        raise ValueError(f"unknown kernel {kernel!r}")
    # ℓ ≫ 采样间隔时 R 接近全 1 矩阵，Cholesky 条件数极差；加 1e−8 的 nugget 不改变物理
    np.fill_diagonal(R, 1.0 + 1e-8)
    return R


def _corr_factor(curve: "Curve", ell: float, kernel: str = "exp"):
    """``R`` 的 Cholesky 分解：返回 ``(cho_factor, log|R|)``。

    缓存**有上限**：profile ℓ 时一次要用 40 个不同的 ℓ，每个 N×N 矩阵 ~1 MB，
    全缓存会吃掉几百 MB。
    """
    key = (curve.name, curve.N, float(curve.B_m[0]), float(curve.B_m[-1]),
           float(ell), kernel)
    if key not in CORR_CACHE:
        if len(CORR_CACHE) >= CORR_CACHE_MAX:
            CORR_CACHE.pop(next(iter(CORR_CACHE)))
        R = _corr_matrix(curve.B_m, ell, kernel)
        c = cho_factor(R, lower=True)
        logdet = 2.0 * float(np.sum(np.log(np.diag(c[0]))))
        CORR_CACHE[key] = (c, logdet)
    return CORR_CACHE[key]


def _amplitude_gls(M: np.ndarray, D: np.ndarray, S: np.ndarray, chol=None) -> float:
    """幅度的**广义最小二乘**解：``A = (uᵀC⁻¹D)/(uᵀC⁻¹u)``，``u=M``。

    ``chol=None`` 时退回独立同分布的加权最小二乘（即 ``_amplitude``）。

    注意必须用**白化后**的点乘（``(L⁻¹u)·(L⁻¹v)``）。若先解 ``R⁻¹u``、``R⁻¹v`` 再点乘，
    算出来的是 ``uᵀR⁻²v``，会给出偏差 ~1e-5 的"差不多对"的 A——M13 第一版就栽在这。
    """
    if chol is None:
        return _amplitude(M, D, S)
    um = _whiten(M / S, chol)
    ud = _whiten(D / S, chol)
    return float(um @ ud / (um @ um))


def _whiten(z: np.ndarray, chol) -> np.ndarray:
    """``L_R⁻¹ z``（三角求解，**不是** ``R⁻¹z``）；于是 ``0.5·‖·‖² = 0.5·zᵀR⁻¹z``。"""
    return solve_triangular(chol[0], z, lower=True, check_finite=False)


def corr_nll(z: np.ndarray, chol, logdet_R: float) -> float:
    """相关噪声下的高斯 NLL（去掉与参数无关的常数）。"""
    x = _whiten(z, chol)
    return float(0.5 * (x @ x) + 0.5 * logdet_R)


def tau_int(z: np.ndarray, kmax: int = 100) -> float:
    """残差的积分自相关时间 ``τ = 1 + 2·Σρ_k``（白噪声 τ=1，AR(1) 有 ``τ = 1+2ℓ/ΔB``）。"""
    N = z.size
    s2 = float(z @ z)
    if s2 <= 0 or N < 8:
        return 1.0
    kk = min(kmax, max(2, N // 10))
    tau = 1.0
    for k in range(1, kk + 1):
        rho = float(z[:-k] @ z[k:]) / s2
        if rho <= 0:
            break
        tau += 2.0 * rho
    return tau


def estimate_ell(curve: "Curve", params: dict, v_grid: np.ndarray, jitter: float,
                 kernel: str = "exp", n_grid: int = 40,
                 method: str = "mom") -> dict:
    """由残差的相关结构估计相关长度 ``ℓ``（单位 T；返回里同时给 mT）。

    两种估计都算，``method`` 决定用哪个作为 ``ell_T``：

    * ``"mom"``（默认，矩估计）：从残差的积分自相关时间反解
      ``ℓ = (τ−1)·ΔB/2``。**它直接对应 N_eff = N/τ**，也就是误差棒放大的倍数，
      所以推断用它；稳健，不会被长程失配带跑。
    * ``"mle"``（profile 似然）：在 ln ℓ 网格上最大化边际似然。注意它会**系统性偏爱
      更长的 ℓ**：模型不匹配留下的低频谱被当成"更长的相关噪声"吸收，ℓ 可以一路推到上界，
      此时相关矩阵接近全 1、``log|R|→−∞``，BIC 会被拉到荒谬的低值。只作诊断/对照。

    ``ℓ`` 限制在 ``[3·ΔB_median, 0.3·span]``。
    """
    B = np.asarray(curve.B_m, dtype=float)
    D, S = curve.Ic_A, curve.sigma_A
    dB = float(np.median(np.diff(np.sort(B))))
    span = float(B.max() - B.min())
    lo = max(3.0 * dB, 1e-6)
    hi = max(0.3 * span, 2.0 * lo)
    M = model_ic(curve, params, v_grid)
    sig = _sigma_eff(S, curve.peak, jitter)

    # --- 矩估计：τ → ℓ ---
    z0 = (M * (D @ M) / (M @ M) - D) / sig          # 用 WLS 幅度粗算残差就够了
    tau = tau_int(z0)
    ell_mom = float(np.clip((tau - 1.0) * dB / 2.0, lo, hi))

    # --- 边际似然（诊断用）---
    grid = np.geomspace(lo, hi, n_grid)

    def profile(log_ell: float) -> float:
        c, logdet = _corr_factor(curve, float(np.exp(log_ell)), kernel)
        A = _amplitude_gls(M, D, sig, c)
        return corr_nll((A * M - D) / sig, c, logdet)

    nlls = np.array([profile(np.log(e)) for e in grid])
    i = int(np.argmin(nlls))
    if 0 < i < len(grid) - 1:
        res = minimize_scalar(profile, bounds=(np.log(grid[i - 1]), np.log(grid[i + 1])),
                              method="bounded", options=dict(xatol=1e-4))
        ell_mle = float(np.exp(res.x))
    else:
        ell_mle = float(grid[i])

    ell = ell_mom if method == "mom" else ell_mle
    return dict(ell_T=float(ell), ell_mT=float(ell * 1e3), kernel=kernel, method=method,
                ell_mom_mT=ell_mom * 1e3, ell_mle_mT=ell_mle * 1e3,
                tau_int=float(tau), n_eff=float(curve.N / max(tau, 1.0)),
                dB_median_mT=dB * 1e3, span_mT=span * 1e3,
                ell_in_samples=float(ell / dB),
                hits_bound=bool(ell <= 1.05 * lo or ell >= 0.95 * hi))


def _cov_guard(jac: np.ndarray, rcond: float = 1e-10):
    """由残差 Jacobian 算协方差，并检测**不可辨方向**。

    ``JᵀJ`` 在 jitter 没有作用时（模型已经拟合到数字化噪声水平）是近奇异的；
    直接 ``inv()`` 会把所有参数的误差放大成 1e5 量级——M13 做 coverage 检验时才发现
    （合成数据里 σ_η 报成 7.8e5，而 θ 明明恢复到了 0.1 %）。

    返回 ``(cov, cond, ok)``；``ok=False`` 表示存在方向 < rcond·λ_max，不能直接求逆。
    """
    H = jac.T @ jac
    n = jac.shape[1]
    if not np.all(np.isfinite(H)):
        return np.full((n, n), np.nan), np.inf, False
    try:
        w = np.linalg.eigvalsh(H)
    except np.linalg.LinAlgError:
        return np.full((n, n), np.nan), np.inf, False
    wmax = float(np.max(w)) if w.size else 0.0
    if not np.isfinite(wmax) or wmax <= 0:
        return np.full((n, n), np.nan), np.inf, False
    cond = wmax / max(float(np.min(w)), 1e-300)
    if cond > 1.0 / rcond:
        return np.full((jac.shape[1], jac.shape[1]), np.nan), cond, False
    cov = np.linalg.inv(H)
    return cov, cond, True


def _node_theta0(curve: Curve) -> float | None:
    """由第一个节点估计 θ：理想图案 u=1 处出第一个零点 ⇒ B₁ = Φ0/(W·θ)。

    这是**物理初始化**，比在 ln θ 上盲扫可靠得多：M10 里盲扫会落在"周期数差很多"
    的伪盆地里，χ² 只差几个百分点，却给出完全非物理的 θ。
    """
    D = np.asarray(curve.Ic_A, dtype=float)
    if D.size < 15:
        return None
    k = max(5, D.size // 40 * 2 + 1)
    pad = np.pad(D, k // 2, mode="edge")
    sm = np.array([np.median(pad[i:i + k]) for i in range(D.size)])
    peak = float(sm.max())
    if not peak > 0:
        return None
    # 只看 B>0 的一侧：曲线常跨 ±B，按数组顺序取会拿到一个很远（甚至负的）节点
    pos = curve.B_m > 0
    if pos.sum() < 10:
        pos = np.ones_like(curve.B_m, dtype=bool)
    idx = np.where(pos)[0]
    below = idx[sm[idx] < 0.15 * peak]
    below = below[below > idx[0]]
    if below.size == 0:
        return None
    B1 = float(abs(curve.B_m[below[0]]))
    if B1 <= 0:
        return None
    theta = f3.PHI0 / (curve.device["W_m"] * abs(B1))
    t0, t1 = _theta_bounds(curve.device)
    if not (t0 < np.log(theta) < t1):
        return None
    return float(np.log(theta))


def _profile_jitter(curves, p: dict, v_grid: np.ndarray,
                    jitter_grid: np.ndarray = JITTER_SCAN):
    """给定物理参数，把 jitter **一维剖掉**：返回 ``(best_jitter, nll)``。

    为什么不干脆固定一个 jitter 做粗扫：jitter 自由时 NLL 面存在一条"高 jitter 宽谷"
    （模型差 → 残差大 → 最优点 j≈残差，撞到上界 0.5）。固定在 0.03 打分则会系统性
    偏向"振荡少"的小 θ（M12 实测：M1 在合成曲线上 11 个起点全部滑进 210–306 nm 的
    假盆地，j=0.5，而真解 153 nm / j=0.29 的 NLL 低 160）。剖掉 j 之后，
    "这个 θ 最好能解释到什么程度"才有可比性。
    """
    if isinstance(curves, Curve):
        curves = [curves]
    models = [(c, model_ic(c, p, v_grid)) for c in curves]
    best_j, best_nll = float(jitter_grid[0]), np.inf
    for j in jitter_grid:
        tot = 0.0
        for c, M in models:
            D, S = c.Ic_A, c.sigma_A
            sig = _sigma_eff(S, c.peak, j)
            A = _amplitude(M, D, sig)
            r = (A * M - D) / sig
            tot += float(np.log(sig).sum() + 0.5 * (r @ r))
        if tot < best_nll:
            best_j, best_nll = float(j), tot
    return best_j, best_nll


def _coarse_starts(curves, spec: dict, v_grid: np.ndarray, n_grid: int = 120,
                   top: int = 8) -> list[tuple[np.ndarray, float]]:
    """在 ln θ 上粗扫 + 物理初始化，返回 ``(物理起点, jitter 起点)`` 列表。

    Ic(B) 对 θ 是**准周期**的（节点位置 ∝ 1/θ），似然面因此有大量局部极小；
    只给几个起点会掉进"周期数差一个"的坑。打分用**剖掉 jitter 的 NLL**，
    起点带上该 θ 自己最优的 j（M12 修正：固定 j=0.03 打分会把起点全推给小 θ）。
    """
    if isinstance(curves, Curve):
        curves = [curves]
    lo, hi = _bounds(spec, curves[0].device)
    lo_t, hi_t = (lo[0], hi[0]) if spec["eta"] else (0.0, 0.0)
    grid = np.linspace(lo_t, hi_t, n_grid)
    scores = np.full(n_grid, np.inf)
    jitters = np.full(n_grid, 0.05)
    for i, ln_t in enumerate(grid):
        base = np.r_[ln_t, np.zeros(lo.size - 1)]
        p = _x_to_params(np.clip(base, lo, hi), spec, curves[0].device)
        jitters[i], scores[i] = _profile_jitter(curves, p, v_grid)
    order = np.argsort(scores)[:top]
    starts = [(np.r_[grid[i], np.zeros(lo.size - 1)], float(jitters[i])) for i in order]
    # 物理起点：第一个节点 → θ；再带两个倍率，防节点识别偏了
    th0 = _node_theta0(curves[0])
    if th0 is not None:
        for f in (1.0, 1.5, 1.0 / 1.5):
            s = np.r_[np.clip(th0 + np.log(f), lo_t, hi_t), np.zeros(lo.size - 1)]
            j, _ = _profile_jitter(curves, _x_to_params(s, spec, curves[0].device), v_grid)
            starts.insert(0, (s, j))
    return starts


def fit_curve(curve: Curve, model: str, v_grid: np.ndarray, starts: int = 6,
              theta_fixed: float | None = None,
              jitter_fixed: float | None = None,
              ell: float | None = None, kernel: str = "exp"):
    """单条曲线的最大似然拟合（A 解析消去、jitter 与物理参数一起优化）。

    ``theta_fixed`` 给定时 θ 锁死（留一门电压的"θ 迁移"检验用）。
    ``jitter_fixed`` 给定时 jitter 冻结（比较不同模型的预测能力时必须这样：
    jitter 自由时它会把 χ²/dof 自动拉回 1，χ²/dof 就失去诊断力）。
    ``ell`` 给定时用**相关噪声**（相关长度 ℓ，单位 T，与 ``B_m`` 一致）；``None`` 即独立
    同分布（M12 的行为，保留作对照与回归）。
    """
    spec = dict(MODELS[model])
    if theta_fixed is not None:
        spec["eta"] = False
    curve.meta = dict(curve.meta, model_clem=spec["clem"])
    D, S = curve.Ic_A, curve.sigma_A
    dev = curve.device
    lo_phys, hi_phys = _bounds(spec, dev)
    free_jitter = jitter_fixed is None
    if free_jitter:
        lo = np.r_[lo_phys, JITTER_RANGE[0]]
        hi = np.r_[hi_phys, JITTER_RANGE[1]]
    else:
        lo, hi = lo_phys, hi_phys
    chol, logdet_R = _corr_factor(curve, ell, kernel) if ell is not None else (None, 0.0)

    def unpack(x):
        jitter = float(x[-1]) if free_jitter else float(jitter_fixed)
        return _x_to_params(x[:lo_phys.size], spec, dev, theta_fixed=theta_fixed), jitter

    def resid(x):
        p, jitter = unpack(x)
        M = model_ic(curve, p, v_grid)
        sig = _sigma_eff(S, curve.peak, jitter)
        A = _amplitude_gls(M, D, sig, chol)
        z = (A * M - D) / sig
        u = z if chol is None else _whiten(z, chol)
        # 最后一行 = sqrt(2·Σlog(σ/S))，使 0.5·Σr² 等于 NLL（见 _log_sigma_residual）
        return np.r_[u, _log_sigma_residual(S, curve.peak, jitter)]

    best = None
    if spec["eta"]:
        starts_list = _coarse_starts(curve, spec, v_grid)
    else:
        starts_list = [(np.zeros(lo_phys.size), 0.03), (np.zeros(lo_phys.size), 0.15)]
    for s0, j0 in starts_list:
        x0 = np.clip(np.r_[s0, j0] if free_jitter else s0, lo, hi)
        try:
            r = least_squares(resid, x0, bounds=(lo, hi), xtol=1e-10, ftol=1e-10,
                              max_nfev=800)
        except Exception:  # noqa: BLE001
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return None
    x, jac = best.x, best.jac
    p, jitter = unpack(x)
    sig = _sigma_eff(S, curve.peak, jitter)
    M = model_ic(curve, p, v_grid)
    A = _amplitude_gls(M, D, sig, chol)
    z = (A * M - D) / sig
    chi2_raw = float(z @ z)                # 未去相关的残差平方和（诊断用）
    if chol is None:
        q = chi2_raw
        nll = float(np.log(sig).sum() + 0.5 * q)
    else:
        u = _whiten(z, chol)
        q = float(u @ u)                   # 广义 χ²：zᵀR⁻¹z
        nll = float(np.log(sig).sum() + 0.5 * q + 0.5 * logdet_R)

    k = x.size + 1 + (0 if ell is None else 1)   # +1 = 幅度 A；+1 = 相关长度 ℓ
    N = curve.N
    names = _free_names(spec) + (["jitter"] if free_jitter else [])
    cov, cond, ok = _cov_guard(jac)
    if not ok and free_jitter:
        # jitter 不可辨（模型已到数字化噪声水平）→ **条件化在 jitter 上**重算协方差：
        # 把它冻在当前值，只对物理参数求逆。否则 inv() 的方差是数值垃圾。
        fixed_jit = float(jitter)
        xp0 = np.clip(x[:-1], lo[:-1], hi[:-1])

        def resid_fixed(xp):
            p = _x_to_params(xp, spec, dev, theta_fixed=theta_fixed)
            M = model_ic(curve, p, v_grid)
            sig = _sigma_eff(S, curve.peak, fixed_jit)
            A = _amplitude_gls(M, D, sig, chol)
            z = (A * M - D) / sig
            u = z if chol is None else _whiten(z, chol)
            return np.r_[u, _log_sigma_residual(S, curve.peak, fixed_jit)]

        try:
            r2 = least_squares(resid_fixed, xp0, bounds=(lo[:-1], hi[:-1]),
                               xtol=1e-10, ftol=1e-10, max_nfev=800)
            cov, cond, ok = _cov_guard(r2.jac)
            if ok:
                err = np.r_[np.sqrt(np.clip(np.diag(cov), 0, None)), np.nan]
                ln_det = float(np.linalg.slogdet(cov)[1])
                cov_note = "jitter 不可辨，误差棒条件化在 jitter 上"
            else:
                err = np.full(x.size, np.nan)
                ln_det, cov_note = 0.0, "协方差矩阵近奇异，误差棒不可用"
        except Exception:  # noqa: BLE001
            err = np.full(x.size, np.nan)
            ln_det, cov_note = 0.0, "条件化重拟合失败"
    elif not ok:
        err = np.full(x.size, np.nan)
        ln_det, cov_note = 0.0, "协方差矩阵近奇异，误差棒不可用"
    else:
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
        ln_det = float(np.linalg.slogdet(cov)[1])
        cov_note = "full"

    # Laplace 证据（高斯近似，先验盒体积显式）
    ln_prior_vol = 0.0
    if spec["eta"]:
        t0, t1 = _theta_bounds(dev)
        ln_prior_vol += t1 - t0
    if spec["edge"]:
        ln_prior_vol += np.log(PRIOR["a2"][1] - PRIOR["a2"][0])
    if spec["asym"]:
        ln_prior_vol += np.log(PRIOR["b1"][1] - PRIOR["b1"][0])
    if spec["cpr"]:
        ln_prior_vol += np.log(PRIOR["c2"][1] - PRIOR["c2"][0])
    ln_prior_vol += LN_A_WIDTH
    if free_jitter:
        ln_prior_vol += np.log(JITTER_RANGE[1] - JITTER_RANGE[0])
    ln_evidence = (-nll + 0.5 * x.size * np.log(2 * np.pi)
                   + 0.5 * ln_det - ln_prior_vol)

    # deviance = −2lnL（差一个与曲线无关的常数）；BIC 用它，不再用裸 χ²。
    # 注意绝对值跟电流单位有关（σ 有量纲），只在**同一条曲线内**可比 → 报告里一律用 ΔBIC。
    deviance = 2.0 * nll + N * np.log(2 * np.pi)
    return dict(model=model, chi2=float(q), chi2_raw=float(chi2_raw),
                chi2_dof=float(q / max(N - k, 1)),
                nll=float(nll), deviance=float(deviance), N=N, k=k,
                bic=float(deviance + k * np.log(N)), ln_evidence=float(ln_evidence),
                amplitude=float(A), theta=float(np.exp(p["ln_theta"])),
                a2=float(p["a2"]), b1=float(p["b1"]), c2=float(p["c2"]),
                jitter=float(jitter), ell=(None if ell is None else float(ell)),
                kernel=(None if ell is None else kernel),
                cov_note=cov_note, cov_cond=float(cond),
                err=dict(zip(names, [float(e) for e in err])))


# ---------------------------------------------------------------------------
def fit_shared(curves: list[Curve], model: str, v_grid: np.ndarray):
    """多条曲线共享物理参数、各自有幅度与 jitter（留一法用）。"""
    spec = MODELS[model]
    for c in curves:
        c.meta = dict(c.meta, model_clem=spec["clem"])
    dev = curves[0].device
    lo_phys, hi_phys = _bounds(spec, dev)
    lo = np.r_[lo_phys, np.full(len(curves), JITTER_RANGE[0])]
    hi = np.r_[hi_phys, np.full(len(curves), JITTER_RANGE[1])]

    def resid(x):
        p = _x_to_params(x[:lo_phys.size], spec, dev)
        out = []
        for i, c in enumerate(curves):
            jitter = x[lo_phys.size + i]
            sig = _sigma_eff(c.sigma_A, c.peak, jitter)
            M = model_ic(c, p, v_grid)
            A = _amplitude(M, c.Ic_A, sig)
            out.append(np.r_[(A * M - c.Ic_A) / sig,
                             _log_sigma_residual(c.sigma_A, c.peak, jitter)])
        return np.concatenate(out)

    best = None
    if spec["eta"]:
        starts_list = _coarse_starts(curves, spec, v_grid)
    else:
        starts_list = [(np.zeros(lo_phys.size), 0.03)]
    for s0, j0 in starts_list:
        x0 = np.r_[s0, np.full(len(curves), j0)]
        r = least_squares(resid, np.clip(x0, lo, hi), bounds=(lo, hi),
                          xtol=1e-9, ftol=1e-9, max_nfev=800)
        if best is None or r.cost < best.cost:
            best = r
    p = _x_to_params(best.x[:lo_phys.size], spec, dev)
    per, chi2 = {}, 0.0
    for i, c in enumerate(curves):
        sig = _sigma_eff(c.sigma_A, c.peak, best.x[lo_phys.size + i])
        M = model_ic(c, p, v_grid)
        A = _amplitude(M, c.Ic_A, sig)
        r = (A * M - c.Ic_A) / sig
        chi2 += float(r @ r)
        per[c.name] = float((r**2).mean())
    return dict(model=model, theta=float(np.exp(p["ln_theta"])), a2=float(p["a2"]),
                b1=float(p["b1"]), c2=float(p["c2"]),
                chi2=chi2, N=sum(c.N for c in curves),
                jitter=best.x[lo_phys.size:].tolist(), chi2_mean_per_curve=per)


def predict_curve(curve: Curve, params: dict, v_grid: np.ndarray, model: str,
                  jitter: float = 0.15, ell: float | None = None, kernel: str = "exp"):
    """给定物理参数，只用该曲线自己的幅度 A 做预测（留一法）。

    ``ell`` 与 ``fit_curve`` 一致：给定即用相关噪声（同一套 ℓ / 核），保证"自拟合"与
    "迁移"的 χ² 在同一个噪声模型下可比。
    """
    curve.meta = dict(curve.meta, model_clem=MODELS[model]["clem"])
    sig = _sigma_eff(curve.sigma_A, curve.peak, jitter)
    M = model_ic(curve, params, v_grid)
    chol = _corr_factor(curve, ell, kernel)[0] if ell is not None else None
    A = _amplitude_gls(M, curve.Ic_A, sig, chol)
    z = (A * M - curve.Ic_A) / sig
    if chol is None:
        q = float(z @ z)
    else:
        u = _whiten(z, chol)
        q = float(u @ u)
    return dict(chi2=q, chi2_dof=q / max(curve.N, 1),
                amp=A, model_M=M, pred=A * M, resid=z)


def _maxent_compare(curve: Curve, fit: dict, v_grid: np.ndarray, path: Path):
    """与论文 Fig.3(f) 的 MaxEnt j(x)/j_avg 对照（同一 W=2.9 μm、Vg=40 V）。"""
    if not path.exists():
        return None
    arr = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
    x = arr["x_um"]
    j_paper = arr["j_over_javg_percent"] / 100.0
    dev = curve.device
    v = np.linspace(-0.5, 0.5, v_grid.size)
    rho = _rho(v_grid, fit["a2"], fit["b1"], dev["shape"])
    rho = rho / np.trapezoid(rho, v)               # j/j_avg
    x_ours = (v + 0.5) * dev["W_m"] * 1e6          # 0..W in μm
    j_ours = np.interp(x * 1e-6, x_ours * 1e-6, rho)
    m = np.isfinite(j_paper)
    corr = float(np.corrcoef(j_ours[m], j_paper[m])[0, 1])
    return dict(corr=corr, rms_frac=float(np.sqrt(np.mean((j_ours[m] - j_paper[m]) ** 2))),
                paper_edge_max=float(j_paper.max()), ours_edge_max=float(rho.max()),
                paper_center=float(j_paper[np.argmin(np.abs(x - dev["W_m"] * 1e6 / 2))]),
                ours_center=float(rho[v_grid.size // 2]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/real"))
    ap.add_argument("--out", type=Path, default=Path("data/real/fit_results"))
    ap.add_argument("--n-rho", type=int, default=64)
    ap.add_argument("--loo-model", default="M4_asym")
    ap.add_argument("--kernel", default="exp", choices=list(CORR_KERNELS),
                    help="模型误差的相关核：exp（Matérn-1/2，默认）或 se（平方指数）")
    ap.add_argument("--corr", action="store_true",
                    help="启用相关噪声（M13，需配合 --kernel/--ell-method）；默认独立同分布（M10/M12）")
    ap.add_argument("--ell-method", default="mom", choices=("mom", "mle"),
                    help="相关长度估计：mom=积分自相关时间（默认，推断用）/ mle=边际似然（诊断）")
    args = ap.parse_args(argv)

    v = np.linspace(-0.5, 0.5, args.n_rho)
    curves = load_curves(args.data)
    print(f"读到 {len(curves)} 条曲线：", [c.name for c in curves])
    args.out.mkdir(parents=True, exist_ok=True)

    results, results_iid, best, ell_by_curve = {}, {}, {}, {}
    for c in curves:
        print(f"\n=== {c.name}  N={c.N}")
        best[c.name] = None
        # ---- 第一遍：独立同分布（M12 的似然），用来定位盆地 ----
        iid = {}
        for model in MODELS:
            r = fit_curve(c, model, v)
            if r is None:
                print(f"  {model:9s} 拟合失败")
                continue
            iid[model] = r
            results_iid[f"{c.name}|{model}"] = r
        # ---- 估 ℓ：用 iid 里 BIC 最好的模型当参考，**一条曲线只估一次** ----
        # 不按模型各估一个：越差的模型会把长程失配"吸收"成更长的 ℓ，于是 BIC 反而偏爱它
        # （M13 第一版实测：fig3b/c 的 M2 把 ℓ 推到 8 mT，χ²/dof=3.2 却"胜出"）。
        E = None
        jit_fix = None
        if args.corr and iid:
            ref = min(iid, key=lambda m: iid[m]["bic"])
            r0 = iid[ref]
            c.meta = dict(c.meta, model_clem=MODELS[ref]["clem"])
            p0 = dict(ln_theta=float(np.log(r0["theta"])), a2=r0["a2"],
                      b1=r0["b1"], c2=r0["c2"])
            E = estimate_ell(c, p0, v, r0["jitter"], kernel=args.kernel,
                             method=args.ell_method)
            ell_by_curve[c.name] = dict(E, ref_model=ref)
            # jitter 必须在**相关似然**下重定：iid 的 jitter 是按"点数全独立"标定的，
            # 直接拿来冻结会让 χ²/dof≈0.3（噪声模型过保守），模型之间的 ΔBIC 也被压扁。
            r_ref = (fit_curve(c, ref, v, ell=E["ell_T"], kernel=args.kernel)
                     if E["ell_T"] else None)
            jit_fix = float(r_ref["jitter"]) if r_ref else float(r0["jitter"])
            print(f"  [ell] 参考 {ref}: {E['ell_mT']:.3f} mT "
                  f"(MoM {E['ell_mom_mT']:.2f} / MLE {E['ell_mle_mT']:.2f} mT, "
                  f"τ={E['tau_int']:.1f}, N_eff≈{E['n_eff']:.1f}, jitter 冻结 {jit_fix:.3f})"
                  + ("  ⚠撞边界" if E["hits_bound"] else ""))
        # ---- 第二遍：所有模型共用同一套 C（同一个 ℓ 与 jitter）重拟合 ----
        for model in MODELS:
            r0 = iid.get(model)
            if r0 is None:
                continue
            if E is None:
                r = r0
            else:
                c.meta = dict(c.meta, model_clem=MODELS[model]["clem"])
                r = fit_curve(c, model, v, ell=E["ell_T"], jitter_fixed=jit_fix,
                              kernel=args.kernel) or r0
            results[f"{c.name}|{model}"] = r
            if best[c.name] is None or r["bic"] < results[f"{c.name}|{best[c.name]}"]["bic"]:
                best[c.name] = model
            print(f"  {model:9s} chi2={r['chi2']:9.1f}  chi2/dof={r['chi2_dof']:7.2f}  "
                  f"BIC={r['bic']:9.1f}  theta={r['theta'] * 1e9:7.1f} nm  "
                  f"a2={r['a2']:+.3f}  b1={r['b1']:+.3f}  c2={r['c2']:+.3f}"
                  f"  jitter={r['jitter']:.3f}")
        print(f"  -> BIC 最优: {best[c.name]}")

    # ---- 留一门电压：Ghatak 的 (a,b,c) 共享 θ/a2/b1，预测被留出的那门 ----
    gate = [c for c in curves
            if c.paper == "ghatak2018" and c.meta["curve"]["id"] != "ghatak2018_fig3d"]
    loo = {}
    if len(gate) >= 3:
        print(f"\n=== 留一门电压（{args.loo_model}）")
        for hold in gate:
            train = [c for c in gate if c is not hold]
            fits = [results[f"{c.name}|{args.loo_model}"] for c in train]
            theta_med = float(np.median([f["theta"] for f in fits]))
            own = results[f"{hold.name}|{args.loo_model}"]
            # 三个数必须共用**同一个**噪声模型才可比：jitter 自由时它会把 χ²/dof
            # 自动拉回 1（M12 之前 6.0 vs 21.2 那组数字就是靠固定 jitter 才有诊断力的）。
            # 这里取被留出曲线自己的拟合值，再看"迁移"要付出多少 χ²。
            jit = float(own["jitter"])
            ell_own = own.get("ell")
            # (1) θ 迁移：θ 锁死在其它门的中值，只重拟合该门自己的形状与幅度
            r_theta = fit_curve(hold, args.loo_model, v, theta_fixed=theta_med,
                                jitter_fixed=jit, ell=ell_own, kernel=args.kernel)
            # (2) 全参数迁移：连形状也直接用其它门的中值，只定幅度（最严的预测）
            params = dict(ln_theta=float(np.log(theta_med)),
                          a2=float(np.median([f["a2"] for f in fits])),
                          b1=float(np.median([f["b1"] for f in fits])),
                          c2=float(np.median([f["c2"] for f in fits])))
            r_full = predict_curve(hold, params, v, args.loo_model, jitter=jit,
                                   ell=ell_own, kernel=args.kernel)
            loo[hold.name] = dict(
                held_out=hold.name, train=[c.name for c in train],
                theta_median_nm=theta_med * 1e9, jitter_used=jit,
                chi2_dof_own=own["chi2_dof"],
                chi2_dof_theta_transfer=r_theta["chi2_dof"],
                chi2_dof_full_transfer=r_full["chi2_dof"],
                dchi2_theta=float(r_theta["chi2"] - own["chi2"]),
                dchi2_full=float(r_full["chi2"] - own["chi2"]),
                a2=params["a2"], b1=params["b1"], n=hold.N)
            print(f"  留出 {hold.name}: 自己拟合 {own['chi2_dof']:5.2f} | "
                  f"只迁 θ {r_theta['chi2_dof']:5.2f} | 连形状一起迁 {r_full['chi2_dof']:6.2f}"
                  f"   (θ_med={theta_med * 1e9:.0f} nm, jitter={jit:.3f})")

    # ---- 与论文 MaxEnt j(x) 对比（Vg=40 V 那条） ----
    maxent = None
    for c in curves:
        if c.meta["curve"]["id"] == "ghatak2018_fig3a":
            maxent = _maxent_compare(c, results[f"{c.name}|{best[c.name]}"], v,
                                     Path("literature/ghatak2018_fig3f_jx.csv"))
            if maxent:
                print(f"\n=== 与论文 MaxEnt j(x) 对比：corr={maxent['corr']:+.3f}  "
                      f"RMS={maxent['rms_frac']*100:.1f}%  "
                      f"边缘 j/j_avg: 论文 {maxent['paper_edge_max']:.2f} / 我们 {maxent['ours_edge_max']:.2f}")

    summary = dict(best_model=best, loo=loo, maxent=maxent,
                   n_curves=len(curves), papers=sorted({c.paper for c in curves}),
                   models=list(MODELS), kernel=(args.kernel if args.corr else None),
                   corr=bool(args.corr), corr_length=ell_by_curve)
    (args.out / "fits.json").write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    (args.out / "fits_iid.json").write_text(
        json.dumps(results_iid, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    print(f"\n写出 {args.out / 'fits.json'} / fits_iid.json / summary.json")


if __name__ == "__main__":
    main()
