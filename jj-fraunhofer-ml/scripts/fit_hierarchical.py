"""M14b：分层失配模型 —— 共享 f(u) + 每曲线 g_c(u) + 白噪声。

背景（`reports/M14_discrepancy_diagnosis.md`）
--------------------------------------------
M13 把残差当成每条曲线独立的平稳 GP，合成数据上 coverage 修好了，真实数据上却失败
（`χ²_Q/dof` 0.79–2.5、`ℓ_MLE/ℓ_MoM`=2–7、jitter 撞边界）。M14 查明原因：**残差主要不是
噪声，而是同一器件在不同栅压下重复出现的模型失配**（跨曲线相关 0.34–0.80、留一 R²
0.28–0.70）。所以正确的模型不是"每曲线一个 GP"，而是**分层失配**：

    y_c(B) = a_c · m_c(B; θ, a2_c, b1_c) + f(u) + g_c(u) + ε_c

    f(u)      ~ GP(0, α_f² · k(u, u'; λ_f))        器件级共享失配（同一 paper 的曲线共同约束）
    g_c(u)    ~ GP(0, α_g² · k(u, u'; λ_g))        每曲线残余失配（幅度小、相关长度短）
    ε_c       ~ N(0, S_c² + (jitter_c · I_peak,c)²) 数字化噪声 + 白噪声

三点约定（都有 M10–M14 的依据，不要随手改）：

1. **按峰值归一化**：`y_c = I_c / I_peak,c`。M12 已确认残差是峰值的百分之几，几乎与局部
   `|I_c|/I_peak` 无关（节点附近不消失）。归一化后 f 可以跨曲线共享，且 α_f 是"百分比"。
2. **指数核**（Matérn-1/2）。M13 用 `χ²_Q/dof` 10³–10⁷ 否掉了平方指数核。
3. **GP 定义在 u 空间**：`u = B·W·θ/Φ0`，所以 B 上的相关长度是 `ℓ_B = λ·(B/u)`。
   因为四条 Ghatak 曲线的 B 网格相同、θ 共享，f 在 B 网格结点上的先验协方差直接可算。

两个必须显式处理的建模前提（M14b 实测，见 `reports/M14b_hierarchical_discrepancy.md`）
--------------------------------------------------------------------------------------
* **白噪声**：`--noise dd`（默认）用数据三阶差分估计点间白噪声（Ghatak 0.36–1.61 %），
  `--noise digit` 用 M10 的数字化 σ（0.88–2.08 %，是 red/dark 系统差、保守 2–3 倍）。
  用保守 σ 会把 χ²/dof 压到 0.4，看起来像过拟合，其实是分母错了。
* **超参**：`--hyper mom`（默认）用 T0 残差的**矩估计**固定超参（经验贝叶斯，与 M13 的
  τ_int→ℓ 同源）；`--hyper ml` 与物理参数一起做最大边际似然——M14b 实测会 (a) 沿"高 jitter
  宽谷"滑进 θ=329 nm 的假盆地，(b) 把 λ_f 顶到上界 3 u。只作负结果复现。

求解方法（为什么能跑得动）
--------------------------
给定物理参数与超参，`a_c` 是**固定效应**（平坦先验，解析 profile），`f`、`g_c` 的网格系数
是**随机效应**（高斯先验，解析积分）。把 g 先积掉得到**块对角** `C_g`，再用秩 M 的
Woodbury 把共享 f 加上去：

    C = C_g + Z_f G_f Z_fᵀ,   C_g = blockdiag_c(σ_c² I + Z_g,c G_g Z_g,cᵀ)

于是每步只有 O(M²N) 的矩阵乘法（M = 网格结点数，N = 总点数），外层 L-BFGS-B 只优化
13 个物理参数。完整的边际似然（profile 掉 a 之后）：

    −2 ln p(y|η) = ln|C| + ln|XᵀC⁻¹X| + rᵀC⁻¹r + (N−K)·ln 2π,  r = y − X·â

实现要害：`G = L Lᵀ`（L 是下三角），所以所有 Woodbury 修正项都是 `Lᵀ A L`，不是 `L A L`。

三档模型（M14 §6 实施计划第 1–2 步）
-----------------------------------
    T0  无失配项                —— 基准：把失配当有界白噪声（但 θ 跨曲线共享）
    T1  只有共享 f(u)           —— 检验"跨栅压共享"这一条
    T2  共享 f(u) + 每曲线 g_c  —— 本里程碑的完整模型

用法（在 `jj-fraunhofer-ml/` 下）::

    & .\\.venv\\Scripts\\python scripts\\fit_hierarchical.py                 # 主结果（~2 min）
    & .\\.venv\\Scripts\\python scripts\\fit_hierarchical.py --quick         # 冒烟
    & .\\.venv\\Scripts\\python scripts\\fit_hierarchical.py --noise digit   # 对照（M10 的 σ）
    & .\\.venv\\Scripts\\python scripts\\fit_hierarchical.py --hyper ml      # 负结果复现

M14c 单曲线扩展（本模块同时被 `scripts/coverage_hierarchical.py` 复用）::

    & .\\.venv\\Scripts\\python scripts\\fit_hierarchical.py --block suominen2017
    & .\\.venv\\Scripts\\python scripts\\fit_hierarchical.py --block kim2025

单曲线 block（`n_curves==1`）时 T2 自动降为 T1：`f`（跨曲线共享）与 `g`（每曲线）不可分辨，
只保留一个 GP。Kim 2025 自动排除 Ic+（M10 §6.7 数字化污染）并去掉 Ic− 的 6 个跨支路缺陷点
（`KIM_ICMINUS_BAD_B_MT`，证据见 `reports/M14c_single_curve_and_coverage.md` §3）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fit_real_data as F  # noqa: E402
from jjml.physics import forward_v3 as f3  # noqa: E402

V_RHO = np.linspace(-0.5, 0.5, 64)

# 参数边界（自然单位；ln 参数只给边界）
THETA_ETA_BOUNDS = F.ETA_BOUNDS          # η ∈ [0.5, 10]（与 M10/M12 一致）
A2_BOUNDS = F.PRIOR["a2"]                # ±0.45
B1_BOUNDS = F.PRIOR["b1"]                # ±0.45
JITTER_BOUNDS = (1e-4, 0.5)              # 白噪声（峰值的比例）；下界接近 0 = 只允许数字化底噪
# M14b 的白噪声上限：M10 的 jitter 3–7 % 主要是**失配**（M14 已证），不是白噪声；
# 白噪声只该是数字化 + 少量白模型误差，所以把它限制在 2 %·I_peak 以内。
JITTER_BOUNDS_M14B = (1e-4, 0.02)
ALPHA_F_BOUNDS = (1e-3, 0.5)             # 共享失配幅度（峰值的比例）
LAMBDA_F_BOUNDS = (0.03, 3.0)            # u 空间相关长度
ALPHA_G_BOUNDS = (1e-3, 0.5)
LAMBDA_G_BOUNDS = (0.02, 2.0)

TIERS = ("T0", "T1", "T2")
TIER_NUM = {"T0": 0, "T1": 1, "T2": 2}
TIER_NAMES = {"T0": "无失配", "T1": "共享 f", "T2": "共享 f + 每曲线 g"}


# ---------------------------------------------------------------------------
# 数据块：把若干条曲线归一化、放到共同 B 网格结点上
# ---------------------------------------------------------------------------
def interp_matrix(B: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """线性插值矩阵：``W[i, k]`` 把结点值映到观测点 B_i（端点处自动落在首/末结点）。

    四条 Ghatak 曲线共用同一个 B 采样网格，结点取 B 范围内的等距网格；相邻结点上的
    线性插值是模型定义的一部分（f 在结点之间线性），实现简单、无插值参数。
    """
    B = np.asarray(B, dtype=float)
    nodes = np.asarray(nodes, dtype=float)
    M = nodes.size
    j = np.searchsorted(nodes, B, side="right") - 1
    j = np.clip(j, 0, M - 2)
    t = (B - nodes[j]) / (nodes[j + 1] - nodes[j])
    t = np.clip(t, 0.0, 1.0)
    W = np.zeros((B.size, M))
    W[np.arange(B.size), j] = 1.0 - t
    W[np.arange(B.size), j + 1] = t
    return W


def exp_kernel(nodes: np.ndarray, ell_B: float) -> np.ndarray:
    """指数核（Matérn-1/2）协方差矩阵，单位与 ``nodes`` 一致（这里都是 T）。

    对角加 1e-8 的 nugget：网格加密时指数核矩阵接近奇异，Cholesky 需要数值兜底；
    nugget 的方差是幅度的 1e-8 倍，对物理结论无影响。
    """
    d = np.abs(nodes[:, None] - nodes[None, :])
    K = np.exp(-d / float(ell_B))
    K[np.diag_indices_from(K)] += 1e-8
    return K


@dataclass
class BlockData:
    """一个"器件 block"：同一 paper 的多条曲线，共享 θ 与失配超参。

    白噪声模型 ``noise``：

    * ``"dd"``（默认）：用**数据本身的点间白噪声**估计（三阶差分，
      ``σ = std(y_{i+3}−3y_{i+2}+3y_{i+1}−y_i)/√20``）。理由：Ghatak 的数字化 σ 是
      red/dark 两条曲线的**系统差**（M10 §1.1），是保守的"制图不确定度"，不是 iid 点噪声。
      实测三阶差分给出 0.36–0.49 %·I_peak（fig3a/b/c）与 1.61 %（fig3d），而数字化 σ 是
      0.88–2.08 %。用保守 σ 会把白噪声高估 2–3 倍，残差里本来该归失配的结构会被当成噪声。
    * ``"digit"``：用 ``curve.json`` 里的数字化 σ（M10/M12/M13 的行为），保留作对照。
    """

    curves: list
    n_grid: int = 160
    tier: str = "T2"
    noise: str = "dd"
    s_noise_override: list | None = None

    def __post_init__(self):
        self.n_curves = len(self.curves)
        self.names = [c.name for c in self.curves]
        # 峰值归一化：y = Ic/I_peak，m = M（正演已归一），σ 也除以峰值
        self.peaks = np.array([c.peak for c in self.curves])
        self.y = [np.asarray(c.Ic_A, float) / p for c, p in zip(self.curves, self.peaks)]
        self.s_dig = [np.asarray(c.sigma_A, float) / p for c, p in zip(self.curves, self.peaks)]
        if self.s_noise_override is not None:
            self.s_noise = [np.asarray(v, float) for v in self.s_noise_override]
        elif self.noise == "digit":
            self.s_noise = self.s_dig
        elif self.noise == "dd":
            self.s_noise = []
            for y in self.y:
                d3 = np.diff(np.asarray(y, float), 3)
                est = float(np.std(d3) / np.sqrt(20.0)) if d3.size > 3 else 0.0
                self.s_noise.append(np.full(np.size(y), max(est, 1e-6)))
        else:
            raise ValueError(f"未知 noise={self.noise!r}（可选 dd/digit）")
        self.N = np.array([c.N for c in self.curves])
        self.N_total = int(self.N.sum())
        self.k_fixed = self.n_curves          # 每条曲线一个幅度 a_c（固定效应）
        lo = min(float(np.min(c.B_m)) for c in self.curves)
        hi = max(float(np.max(c.B_m)) for c in self.curves)
        self.B_nodes = np.linspace(lo, hi, int(self.n_grid))
        self.W = [interp_matrix(c.B_m, self.B_nodes) for c in self.curves]
        # 模型正演的 v 网格（与 M10 一致）
        self.v_rho = V_RHO

    # -- 物理正演 ---------------------------------------------------------
    def deviation_scale(self, theta: float) -> float:
        """B/u = Φ0/(W·θ) [T/u]；θ = η·d_eff。走 forward_v3 的唯一磁通换算入口。"""
        dev = self.curves[0].device
        d_eff = F._d_eff(dev)
        return float(f3.flux_per_u(dev["W_m"], d_eff=d_eff, eta=theta / d_eff))

    def models(self, p: dict) -> list[np.ndarray]:
        """返回每条曲线的归一化**形状** ``m_c = M_c``（正演输出 O(1)）。

        注意：正演只给归一化曲线（M9 §9 第 6 条），整体幅度 ``a_c`` 是固定效应
        （``a_c = A_c / I_peak,c``）。所以这里**不要**除以峰值——峰值只在 y 与 σ 上出现。
        """
        out = []
        for c in self.curves:
            params = dict(ln_theta=p["ln_theta"], a2=float(p["a2"][len(out)]),
                          b1=float(p["b1"][len(out)]), c2=0.0)
            out.append(np.asarray(F.model_ic(c, params, self.v_rho), float))
        return out

    def theta_nm(self, p: dict) -> float:
        return float(np.exp(p["ln_theta"]))

    # -- 协方差零件 -------------------------------------------------------
    def _pieces(self, p: dict, tier: str) -> dict:
        """给定参数，算出边际似然所需的全部线性代数零件（块对角 + 秩 M 修正）。

        记号：
            sig_c² = s_noise,c² + jitter_c²            白噪声（已按峰值归一化）
            C_g,c  = V_c + W_c G_g W_cᵀ                积掉 g_c 之后的块（无 f）
            R      = C_g⁻¹ W                            （按块算，N×M）
            A_f    = Wᵀ C_g⁻¹ W = Σ_c W_cᵀ R_c          （M×M）
            H      = I + G_f^{1/2} A_f G_f^{1/2}        （M×M）
            C      = C_g + Z_f G_f Z_fᵀ
        """
        theta = self.theta_nm(p)
        scale = self.deviation_scale(theta)          # T/u
        jitter = np.exp(np.asarray(p["log_jitter"], float))
        sig = [np.sqrt(sn**2 + j**2) for sn, j in zip(self.s_noise, jitter)]
        M = int(self.B_nodes.size)

        pieces: dict = dict(theta=theta, scale=scale, jitter=jitter, sig=sig, tier=tier)
        # --- 块对角 C_g ---
        Bc = []            # (W_c/σ_c) G_g^{1/2}，tier<2 时全零
        T_chol = []        # I + BcᵀBc 的 Cholesky
        logdet_Cg = 0.0
        Gg_half = None
        tn = TIER_NUM[tier]
        if tn >= 2:
            alpha_g = float(np.exp(p["ln_alpha_g"]))
            lam_g = float(np.exp(p["ln_lambda_g"]))
            ell_Bg = lam_g * scale
            Gg_half = alpha_g * np.linalg.cholesky(exp_kernel(self.B_nodes, ell_Bg))
            pieces.update(alpha_g=alpha_g, lam_g=lam_g, ell_Bg_mT=ell_Bg * 1e3,
                          Gg_half=Gg_half)
        for c in range(self.n_curves):
            Wc = self.W[c]
            sc = sig[c]
            logdet_Cg += 2.0 * float(np.log(sc).sum())
            if Gg_half is None:
                Bc.append(None)
                T_chol.append(None)
            else:
                Bmat = (Wc / sc[:, None]) @ Gg_half
                T = np.eye(M) + Bmat.T @ Bmat
                chol = cho_factor(T, lower=True)
                logdet_Cg += 2.0 * float(np.sum(np.log(np.diag(chol[0]))))
                Bc.append(Bmat)
                T_chol.append(chol)
        pieces.update(Bc=Bc, T_chol=T_chol, logdet_Cg=logdet_Cg)

        # --- 块对角求逆（对任意 RHS 批量） ---
        def cg_inv(c: int, Z: np.ndarray) -> np.ndarray:
            """``C_g,c⁻¹ Z``；Z 可以是 (N_c,) 或 (N_c, m)。"""
            sc = sig[c]
            Z2 = np.asarray(Z, float)
            single = Z2.ndim == 1
            if single:
                Z2 = Z2[:, None]
            t = Z2 / sc[:, None]
            if Bc[c] is None:
                # 没有 g 时 C_g,c = diag(σ²) ⇒ C_g,c⁻¹ = diag(1/σ²)，注意要除两次 σ
                out = t / sc[:, None]
            else:
                u = Bc[c].T @ t
                w = cho_solve(T_chol[c], u)
                out = (t - Bc[c] @ w) / sc[:, None]
            return out[:, 0] if single else out

        # R = C_g⁻¹ W（整块）
        R = [cg_inv(c, self.W[c]) for c in range(self.n_curves)]
        A_f = sum(self.W[c].T @ R[c] for c in range(self.n_curves))
        # A_fc = W_cᵀ R_c（后面算有效自由度用）
        A_fc = [self.W[c].T @ R[c] for c in range(self.n_curves)]

        v0 = [cg_inv(c, self.y[c]) for c in range(self.n_curves)]
        quad_y = sum(float(y @ v) for y, v in zip(self.y, v0))
        w0 = sum(self.W[c].T @ v0[c] for c in range(self.n_curves))       # Wᵀ C_g⁻¹ y

        # X = [m_c]：逐曲线解 C_g⁻¹X_c（只有本曲线非零）
        ms = self.models(p)
        vx = [cg_inv(c, ms[c]) for c in range(self.n_curves)]
        Xvx = np.zeros((self.k_fixed, self.k_fixed))
        Xv0 = np.zeros(self.k_fixed)
        XR = np.zeros((self.k_fixed, M))       # Xᵀ C_g⁻¹ W
        XRc = []
        for c in range(self.n_curves):
            Xvx[c, c] = float(ms[c] @ vx[c])
            Xv0[c] = float(ms[c] @ v0[c])
            XRc.append(ms[c] @ R[c])
            XR[c, :] += XRc[c]

        if tn >= 1:
            alpha_f = float(np.exp(p["ln_alpha_f"]))
            lam_f = float(np.exp(p["ln_lambda_f"]))
            ell_Bf = lam_f * scale
            # G_f = Gf_half @ Gf_halfᵀ（Cholesky 因子是下三角，**不是**对称矩阵）
            Gf_half = alpha_f * np.linalg.cholesky(exp_kernel(self.B_nodes, ell_Bf))
            Amat = Gf_half.T @ A_f @ Gf_half          # Mᵀ A_f M（M×M，对称）
            H = np.eye(M) + Amat
            H_chol = cho_factor(H, lower=True)
            logdet_H = 2.0 * float(np.sum(np.log(np.diag(H_chol[0]))))
            # f 的修正项：t0 = Mᵀ WᵀC_g⁻¹y；P4 = Xᵀ C_g⁻¹ W M
            t0 = Gf_half.T @ w0
            P4 = XR @ Gf_half
            zt = cho_solve(H_chol, t0)
            quad_y_adjust = float(t0 @ zt)
            # XᵀC⁻¹X = XᵀC_g⁻¹X − P4 H⁻¹ P4ᵀ
            PR = cho_solve(H_chol, P4.T)          # M×K
            Bmat = Xvx - P4 @ PR
            bvec = Xv0 - P4 @ zt
            logdet_C = logdet_Cg + logdet_H
            pieces.update(alpha_f=alpha_f, lam_f=lam_f, ell_Bf_mT=ell_Bf * 1e3,
                          Gf_half=Gf_half, H_chol=H_chol, logdet_H=logdet_H,
                          Amat=Amat, t0=t0, P4=P4, quad_y_adjust=quad_y_adjust,
                          M1tAf=Gf_half.T @ A_f)
        else:
            Bmat = Xvx
            bvec = Xv0
            logdet_C = logdet_Cg

        # 对数边际似然（[profile] 掉固定效应 a_c）：
        #     −2 ln p = ln|C| + ln|XᵀC⁻¹X| + rᵀC⁻¹r + (N−K)ln2π
        #   rᵀC⁻¹r = yᵀC⁻¹y − b_vecᵀ B⁻¹ b_vec,   yᵀC⁻¹y = quad_y − t0ᵀH⁻¹t0
        quad_y_corr = quad_y - quad_y_adjust if tn >= 1 else quad_y
        quad_r = quad_y_corr - float(bvec @ np.linalg.solve(Bmat, bvec))
        logdet_B = float(np.linalg.slogdet(Bmat)[1])
        nll = 0.5 * (logdet_C + logdet_B + quad_r)

        pieces.update(ms=ms, R=R, A_f=A_f, A_fc=A_fc, v0=v0, vx=vx, XR=XR, XRc=XRc,
                      Bmat=Bmat, bvec=bvec, logdet_B=logdet_B, logdet_C=logdet_C,
                      quad_y=quad_y, quad_r=quad_r, nll=nll,
                      a_hat=np.linalg.solve(Bmat, bvec))
        return pieces

    def nll(self, p: dict, tier: str) -> float:
        return float(self._pieces(p, tier)["nll"])

    # -- 诊断：BLUP + 条件残差 + 有效自由度 --------------------------------
    def diagnostics(self, p: dict, tier: str) -> dict:
        """把失配的**后验均值**扣掉，报告白噪声 χ²、有效自由度与残差的一阶自相关。

        失配的 BLUP（把固定效应条件化在 â 上）：

            E[b | y] = G Zᵀ C⁻¹ r,     r = y − X·â

        有效自由度用 hat 矩阵的迹（含固定效应投影）：

            df_random = tr(G Zᵀ P Z),  P = C⁻¹ − C⁻¹X (XᵀC⁻¹X)⁻¹ XᵀC⁻¹

        条件残差 ``r_cond = r − Z·E[b|y]``，白噪声 χ² = ``r_condᵀ V⁻¹ r_cond``，
        dof = N − K − df_random（K = 每条曲线一个幅度）。
        """
        pc = self._pieces(p, tier)
        r = [self.y[c] - pc["a_hat"][c] * pc["ms"][c] for c in range(self.n_curves)]
        sig = pc["sig"]
        out: dict = dict(theta_nm=self.theta_nm(p) * 1e9, tier=tier,
                         jitter=[float(v) for v in pc["jitter"]],
                         a_hat=[float(v) for v in pc["a_hat"]],
                         a2=[float(v) for v in p["a2"]], b1=[float(v) for v in p["b1"]])
        if tier == "T0":
            chi2 = float(sum(((r[c] / sig[c]) ** 2).sum() for c in range(self.n_curves)))
            dof = self.N_total - self.k_fixed
            out.update(chi2_white=chi2, dof=float(dof), chi2_dof=chi2 / max(dof, 1),
                       rho1=[_rho1(r[c] / sig[c]) for c in range(self.n_curves)],
                       rho1_before=None, df_random=0.0,
                       pred_disc=[np.zeros_like(r[c]) for c in range(self.n_curves)],
                       pred_disc_grid=np.zeros(int(self.B_nodes.size)))
            return out

        Gf_half, H_chol = pc["Gf_half"], pc["H_chol"]
        Gg_half = pc.get("Gg_half")
        Amat, M1tAf = pc["Amat"], pc["M1tAf"]
        M = int(self.B_nodes.size)
        # --- 共享 f 的 BLUP ---
        # q = WᵀC_g⁻¹r, t_r = Mᵀq, z = H⁻¹t_r
        # β_f = M Mᵀ (q − A_f M z) = M (t_r − Amat z)
        q = sum(pc["R"][c].T @ r[c] for c in range(self.n_curves))
        t_r = Gf_half.T @ q
        z = cho_solve(H_chol, t_r)
        beta_f = Gf_half @ (t_r - Amat @ z)
        pred_disc = [self.W[c] @ beta_f for c in range(self.n_curves)]
        pred_grid = [np.asarray(beta_f)]

        # --- 有效自由度 ---
        # f：tr(G_f A_all) = tr(Amat) − tr(Amat H⁻¹ Amat)，A_all = A_f − A_f M H⁻¹ Mᵀ A_f
        df_random = float(np.trace(Amat)) - float(np.trace(Amat @ cho_solve(H_chol, Amat)))
        # 固定效应投影：XᵀC⁻¹W = XR − (XR M) H⁻¹ (Mᵀ A_f)
        ZX_f = pc["XR"] - pc["P4"] @ cho_solve(H_chol, M1tAf)               # K×M
        ZM = ZX_f @ Gf_half                                                # K×M
        df_corr = float(np.trace(np.linalg.solve(pc["Bmat"], ZM @ ZM.T)))

        if tier == "T2":
            P_HT = cho_solve(H_chol, pc["P4"].T)          # H⁻¹ P4ᵀ（M×K）
            for c in range(self.n_curves):
                # (C⁻¹r)_c = C_g,c⁻¹r_c − R_c M H⁻¹ (Mᵀ q)
                rc = r[c]
                sc = sig[c]
                tt = rc / sc
                if pc["Bc"][c] is not None:
                    uu = pc["Bc"][c].T @ tt
                    ww = cho_solve(pc["T_chol"][c], uu)
                    cginv_rc = (tt - pc["Bc"][c] @ ww) / sc
                else:
                    cginv_rc = tt / sc
                Cinv_r_c = cginv_rc - pc["R"][c] @ (Gf_half @ z)
                Wt = self.W[c].T @ Cinv_r_c                                # W_cᵀ(C⁻¹r)_c
                beta_g = Gg_half @ (Gg_half.T @ Wt)
                pred_disc[c] = pred_disc[c] + self.W[c] @ beta_g
                pred_grid.append(np.asarray(beta_g))
                # g：A_all,c = A_fc − A_fc M H⁻¹ Mᵀ A_fc（注意两边都是 A_fc）
                M1tAfc = Gf_half.T @ pc["A_fc"][c]
                A_all_c = pc["A_fc"][c] - pc["A_fc"][c] @ Gf_half @ cho_solve(
                    H_chol, M1tAfc)
                df_random += float(np.trace(Gg_half.T @ A_all_c @ Gg_half))
                # 固定效应投影（c 块）：Xc_ = W_cᵀ(C⁻¹X)_c (M×K)
                #   = E_c(W_cᵀ vx_c) − A_fc M H⁻¹ P4ᵀ
                Xc_ = np.zeros((M, self.k_fixed))
                Xc_[:, c] = pc["XRc"][c]
                Xc_ = Xc_ - pc["A_fc"][c] @ Gf_half @ P_HT                  # M×K
                Lc = Gg_half.T @ Xc_                                         # M×K
                df_corr += float(np.trace(np.linalg.solve(pc["Bmat"], Lc.T @ Lc)))
        df_random -= df_corr

        # 条件残差 = 观测 − 固定效应 − 失配后验均值
        resid = [r[c] - pred_disc[c] for c in range(self.n_curves)]
        chi2 = float(sum(((resid[c] / sig[c]) ** 2).sum() for c in range(self.n_curves)))
        dof = self.N_total - self.k_fixed - df_random
        out.update(chi2_white=chi2, dof=float(dof),
                   chi2_dof=float(chi2 / max(dof, 1.0)),
                   rho1=[_rho1(resid[c] / sig[c]) for c in range(self.n_curves)],
                   rho1_before=[_rho1(r[c] / sig[c]) for c in range(self.n_curves)],
                   df_random=float(df_random),
                   pred_disc=[pred_disc[c] for c in range(self.n_curves)],
                   pred_disc_grid=np.asarray(pred_grid))
        return out


def _rho1(z: np.ndarray) -> float:
    """一阶自相关（与 M12/M13/M14 一致的定义）。"""
    z = np.asarray(z, float) - np.mean(z)
    denom = float(z @ z)
    if denom <= 0:
        return 0.0
    return float(z[:-1] @ z[1:] / denom)


# ---------------------------------------------------------------------------
# 参数打包
# ---------------------------------------------------------------------------
def param_names(n_curves: int, tier: str) -> list[str]:
    names = (["ln_theta"]
             + [f"a2_{i}" for i in range(n_curves)]
             + [f"b1_{i}" for i in range(n_curves)]
             + [f"log_jitter_{i}" for i in range(n_curves)])
    if tier in ("T1", "T2"):
        names += ["ln_alpha_f", "ln_lambda_f"]
    if tier == "T2":
        names += ["ln_alpha_g", "ln_lambda_g"]
    return names


def unpack(x: np.ndarray, n_curves: int, tier: str) -> dict:
    i = 1
    p = dict(ln_theta=float(x[0]),
             a2=np.asarray(x[i:i + n_curves], float))
    i += n_curves
    p["b1"] = np.asarray(x[i:i + n_curves], float); i += n_curves
    p["log_jitter"] = np.asarray(x[i:i + n_curves], float); i += n_curves
    if tier in ("T1", "T2"):
        p["ln_alpha_f"] = float(x[i]); p["ln_lambda_f"] = float(x[i + 1]); i += 2
    if tier == "T2":
        p["ln_alpha_g"] = float(x[i]); p["ln_lambda_g"] = float(x[i + 1]); i += 2
    return p


def default_x(block: BlockData, tier: str) -> np.ndarray:
    """物理上合理的起点：θ 取 M10 四条 Ghatak 的中值附近，形状/幅度用 M10 的拟合值。"""
    n = block.n_curves
    theta0 = 535e-9
    a2_0 = np.full(n, -0.26)
    b1_0 = np.full(n, 0.15)
    jit0 = np.full(n, 0.03)
    # 若能读到 M10 的拟合结果，用它的形状做更聪明的起点
    fits_path = ROOT / "data" / "real" / "fit_results" / "fits.json"
    if fits_path.exists():
        try:
            fits = json.loads(fits_path.read_text(encoding="utf-8"))
            for c in range(n):
                rec = fits.get(f"{block.names[c]}|M4_asym")
                if rec:
                    a2_0[c] = rec["a2"]; b1_0[c] = rec["b1"]
                    if np.isfinite(rec["jitter"]):
                        jit0[c] = float(np.clip(rec["jitter"], 1e-3, 0.3))
        except Exception:  # noqa: BLE001
            pass
    theta_med = []
    if fits_path.exists():
        try:
            fits = json.loads(fits_path.read_text(encoding="utf-8"))
            theta_med = [fits[f"{nm}|M4_asym"]["theta"] for nm in block.names
                         if f"{nm}|M4_asym" in fits]
        except Exception:  # noqa: BLE001
            pass
    if theta_med:
        theta0 = float(np.median(theta_med))
    x = [np.log(theta0)]
    x += list(a2_0) + list(b1_0) + list(np.log(jit0))
    if tier in ("T1", "T2"):
        x += [np.log(0.03), np.log(0.5)]     # α_f ≈ 3 % 峰值，λ_f ≈ 0.5 u
    if tier == "T2":
        x += [np.log(0.015), np.log(0.25)]   # α_g 小、λ_g 短
    return np.asarray(x, float)


def bounds(block: BlockData, tier: str):
    dev = block.curves[0].device
    d_eff = F._d_eff(dev)
    lo_t = np.log(THETA_ETA_BOUNDS[0] * d_eff)
    hi_t = np.log(THETA_ETA_BOUNDS[1] * d_eff)
    n = block.n_curves
    lo = [lo_t] + [A2_BOUNDS[0]] * n + [B1_BOUNDS[0]] * n + [np.log(JITTER_BOUNDS_M14B[0])] * n
    hi = [hi_t] + [A2_BOUNDS[1]] * n + [B1_BOUNDS[1]] * n + [np.log(JITTER_BOUNDS_M14B[1])] * n
    if tier in ("T1", "T2"):
        lo += [np.log(ALPHA_F_BOUNDS[0]), np.log(LAMBDA_F_BOUNDS[0])]
        hi += [np.log(ALPHA_F_BOUNDS[1]), np.log(LAMBDA_F_BOUNDS[1])]
    if tier == "T2":
        lo += [np.log(ALPHA_G_BOUNDS[0]), np.log(LAMBDA_G_BOUNDS[0])]
        hi += [np.log(ALPHA_G_BOUNDS[1]), np.log(LAMBDA_G_BOUNDS[1])]
    return np.asarray(lo, float), np.asarray(hi, float)


# ---------------------------------------------------------------------------
# 拟合
# ---------------------------------------------------------------------------
def numer_hessian(fun, x: np.ndarray, h: float = 2e-4) -> np.ndarray:
    """中心差分 Hessian（只用于最后算一次 θ 的误差棒）。"""
    n = x.size
    H = np.zeros((n, n))
    f0 = fun(x)
    for i in range(n):
        ei = np.zeros(n); ei[i] = h
        fp, fm = fun(x + ei), fun(x - ei)
        H[i, i] = (fp - 2.0 * f0 + fm) / h**2
        for j in range(i + 1, n):
            ej = np.zeros(n); ej[j] = h
            fpp = fun(x + ei + ej)
            fpm = fun(x + ei - ej)
            fmp = fun(x - ei + ej)
            fmm = fun(x - ei - ej)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * h**2)
    return H


def _tau_int_nan(z: np.ndarray, kmax: int = 100) -> float:
    """积分自相关时间 ``τ = 1 + 2Σρ_k``，容忍 NaN（与 M13 的 ``tau_int`` 同一定义）。"""
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    z = z - z.mean()
    s2 = float(z @ z)
    if s2 <= 0 or z.size < 8:
        return 1.0
    kk = min(kmax, max(2, z.size // 10))
    tau = 1.0
    for k in range(1, kk + 1):
        rho = float(z[:-k] @ z[k:]) / s2
        if rho <= 0:
            break
        tau += 2.0 * rho
    return tau


def estimate_hyper_mom(block: BlockData, x_t0: np.ndarray) -> dict:
    """由 T0（无失配）残差做**矩估计**，得到分层失配的超参 —— 经验贝叶斯。

    为什么要固定超参、不用边际似然联合估：M14 §6 已经预警 ``f`` 与 ``θ`` 可能简并；
    M14b 实测确认了这一点——**若把 α_f/λ_f/α_g/λ_g 与物理参数一起做最大边际似然**，
    模型会用一个大幅度的 f/g 把物理信号整个吸收掉，θ 直接滑到先验边界（见报告 §"ML 超参失败"）。
    所以超参走经验贝叶斯：
      1. 用 T0（失配当白噪声）拟合，取残差 ``r_c = y_c − a_c·m_c``（按峰值归一化）；
      2. 换到共同 B 结点（四条曲线的 B 网格相同，θ 共享），``f = 各曲线残差均值``，
         ``g_c = r_c − f``；
      3. α_f = rms(f)（扣掉白噪声贡献）、λ_f 由 f 的积分自相关时间反解（与 M13 的
         ``ℓ = (τ−1)ΔB/2`` 一致）；g_c 同理。这是 M13/M14 诊断的直接延续。
    """
    n = block.n_curves
    p = unpack(np.asarray(x_t0, float)[:1 + 3 * n], n, "T0")
    pc = block._pieces(p, "T0")
    r = [block.y[c] - pc["a_hat"][c] * pc["ms"][c] for c in range(n)]
    M = int(block.B_nodes.size)
    Bn = block.B_nodes
    R = np.full((n, M), np.nan)
    S2 = np.full((n, M), np.nan)
    for c in range(n):
        Bc = block.curves[c].B_m
        ok = (Bn >= Bc.min()) & (Bn <= Bc.max())
        R[c, ok] = np.interp(Bn[ok], Bc, r[c])
        S2[c, ok] = np.interp(Bn[ok], Bc, block.s_noise[c] ** 2)
    # 相关长度（u 空间）：τ_int → λ_u = (τ−1)·Δu/2（M13 的矩估计）
    scale = block.deviation_scale(block.theta_nm(p))     # T/u
    du = float(Bn[1] - Bn[0]) / scale

    if n == 1:
        # 单曲线 block：f（跨曲线共享）与 g（每曲线）**不可分辨**，只保留一个 GP
        # （统一记在 f 上；T1 就退化成"单曲线一个 GP"）。g 的超参没有意义，置 None。
        mean_s2 = float(np.nanmean(S2))
        var = float(np.nanmean(R[0] ** 2)) - mean_s2
        alpha = float(np.sqrt(max(var, 1e-12)))
        tau = _tau_int_nan(R[0])
        lam = float(np.clip((tau - 1.0) * du / 2.0, *LAMBDA_F_BOUNDS))
        return dict(alpha_f=alpha, lambda_f_u=lam,
                    alpha_g=None, lambda_g_u=None,
                    tau_f=tau, taus_g=[], tau_g=None,
                    du_u=du, scale_T_per_u=scale,
                    ell_f_mT=lam * scale * 1e3, ell_g_mT=None,
                    white_median=[float(np.median(block.s_noise[0]))],
                    digit_median=[float(np.median(block.s_dig[0]))],
                    single_gp=True)

    valid = np.sum(np.isfinite(R), axis=0)
    with np.errstate(invalid="ignore"):
        f_hat = np.where(valid > 0, np.nansum(R, axis=0) / np.maximum(valid, 1), np.nan)
    G = R - f_hat[None, :]
    # 幅度：扣掉白噪声对样本方差的贡献（f 是 valid 条曲线的均值，g 是减去均值后的残差）
    mean_s2 = np.nanmean(S2, axis=0)
    var_f = np.nanmean(f_hat**2) - np.nanmean(mean_s2 / np.maximum(valid, 1))
    var_g = np.nanmean(G**2) - np.nanmean(mean_s2 * (1.0 - 1.0 / np.maximum(valid, 1)))
    alpha_f = float(np.sqrt(max(var_f, 1e-12)))
    alpha_g = float(np.sqrt(max(var_g, 1e-12)))
    tau_f = _tau_int_nan(f_hat)
    taus_g = [_tau_int_nan(G[c]) for c in range(n)]
    tau_g = float(np.mean(taus_g))
    lam_f = float(np.clip((tau_f - 1.0) * du / 2.0, *LAMBDA_F_BOUNDS))
    lam_g = float(np.clip((tau_g - 1.0) * du / 2.0, *LAMBDA_G_BOUNDS))
    return dict(alpha_f=alpha_f, lambda_f_u=lam_f, alpha_g=alpha_g, lambda_g_u=lam_g,
                tau_f=tau_f, taus_g=[float(v) for v in taus_g],
                tau_g=tau_g, du_u=du, scale_T_per_u=scale,
                ell_f_mT=lam_f * scale * 1e3, ell_g_mT=lam_g * scale * 1e3,
                white_median=[float(np.median(block.s_noise[c])) for c in range(n)],
                digit_median=[float(np.median(block.s_dig[c])) for c in range(n)])


# ---------------------------------------------------------------------------
# 拟合
# ---------------------------------------------------------------------------
def _hyper_keys(tier: str) -> tuple[str, ...]:
    tn = TIER_NUM[tier]
    if tn == 0:
        return ()
    if tn == 1:
        return ("ln_alpha_f", "ln_lambda_f")
    return ("ln_alpha_f", "ln_lambda_f", "ln_alpha_g", "ln_lambda_g")


def fit_tier(block: BlockData, tier: str, starts: list | None = None,
             fixed_hyper: dict | None = None,
             maxiter: int = 400, maxfun: int = 12000, hessian: bool = True,
             verbose: bool = True) -> dict:
    """最大边际似然（或固定超参时的 profile 似然）拟合。

    ``fixed_hyper`` 给定时超参固定（经验贝叶斯），只优化物理参数；
    否则超参与物理参数一起优化（``--hyper ml``，会与 θ 简并，见模块 docstring）。
    ``starts`` 是若干起点（可以是完整参数向量，也可以只给物理参数），用于多起点。
    """
    n = block.n_curves
    lo, hi = bounds(block, tier)
    names = param_names(n, tier)
    n_phys = 1 + 3 * n
    t_hyper = TIER_NUM[tier]
    hyper_keys = _hyper_keys(tier)
    fixed = None
    if fixed_hyper is not None:
        missing = [k for k in hyper_keys if k not in fixed_hyper]
        assert not missing, f"fixed_hyper 缺少 {missing}（tier={tier}）"
        fixed = np.array([float(fixed_hyper[k]) for k in hyper_keys], float)
        lo_opt, hi_opt = lo[:n_phys], hi[:n_phys]
    else:
        lo_opt, hi_opt = lo, hi
    if starts is None:
        starts = [default_x(block, tier)]
    x_default = default_x(block, tier)
    starts_full = []
    for s in starts:
        s = np.asarray(s, float)
        if s.size == n_phys and fixed is not None:
            s = np.r_[s, fixed]
        elif s.size < len(names):
            s = np.r_[s, x_default[s.size:]]
        starts_full.append(np.clip(s, lo + 1e-9, hi - 1e-9))

    t0 = time.time()
    nfev_tot = 0
    best_val, best_x = np.inf, None
    for s in starts_full:
        if fixed is not None:
            def obj(z):
                x = np.r_[np.clip(z, lo_opt, hi_opt), fixed]
                return block.nll(unpack(x, n, tier), tier)
            res = minimize(obj, s[:n_phys], method="L-BFGS-B",
                           bounds=list(zip(lo_opt, hi_opt)),
                           options=dict(maxiter=maxiter, maxfun=maxfun, ftol=1e-10,
                                        gtol=1e-7, eps=1e-7))
            x = np.r_[np.clip(res.x, lo_opt, hi_opt), fixed]
        else:
            def obj(z):
                return block.nll(unpack(np.clip(z, lo, hi), n, tier), tier)
            res = minimize(obj, s, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                           options=dict(maxiter=maxiter, maxfun=maxfun, ftol=1e-10,
                                        gtol=1e-7, eps=1e-7))
            x = np.clip(res.x, lo, hi)
        nfev_tot += int(res.nfev)
        val = block.nll(unpack(x, n, tier), tier)
        if val < best_val:
            best_val, best_x = val, x
    x = best_x
    p = unpack(x, n, tier)
    nll = float(best_val)
    diag = block.diagnostics(p, tier)
    scale = block.deviation_scale(float(np.exp(p["ln_theta"])))
    out = dict(tier=tier, tier_name=TIER_NAMES[tier], maxiter=maxiter,
               fixed_hyper=(None if fixed_hyper is None else dict(fixed_hyper)),
               nll=float(nll), nfev=int(nfev_tot), seconds=float(time.time() - t0),
               params=dict(ln_theta=float(p["ln_theta"]),
                           theta_nm=float(np.exp(p["ln_theta"]) * 1e9),
                           a2=[float(v) for v in p["a2"]],
                           b1=[float(v) for v in p["b1"]],
                           jitter=[float(v) for v in np.exp(p["log_jitter"])]),
               diagnostics={k: v for k, v in diag.items()
                            if k not in ("pred_disc", "pred_disc_grid",
                                         "pred_disc_grid_f", "pred_disc_grid_g")})
    if t_hyper >= 1:
        out["params"].update(alpha_f=float(np.exp(p["ln_alpha_f"])),
                             lambda_f_u=float(np.exp(p["ln_lambda_f"])),
                             ell_f_mT=float(np.exp(p["ln_lambda_f"]) * scale * 1e3))
    if t_hyper >= 2:
        out["params"].update(alpha_g=float(np.exp(p["ln_alpha_g"])),
                             lambda_g_u=float(np.exp(p["ln_lambda_g"])),
                             ell_g_mT=float(np.exp(p["ln_lambda_g"]) * scale * 1e3))
    # 参数个数：固定效应 a_c + 物理参数 + 超参（随机效应系数已解析积分掉）；
    # BIC 用**有效参数个数** k_eff = k_free + df_random（hat 矩阵的迹），
    # 这样 f/g 的灵活度被显式计入复杂度。
    k_free = n_phys + block.k_fixed + (0 if fixed_hyper is not None else len(hyper_keys))
    k_eff = k_free + (float(diag.get("df_random", 0.0)) if t_hyper >= 1 else 0.0)
    out["k_free"] = int(k_free)
    out["k_eff"] = float(k_eff)
    deviance = float(2.0 * nll + (block.N_total - block.k_fixed) * np.log(2 * np.pi))
    out["deviance"] = deviance
    out["bic"] = float(deviance + k_eff * np.log(block.N_total))
    out["x"] = [float(v) for v in x]

    # θ 的误差棒：在**被优化的子空间**上做 Laplace 近似（固定超参时只对物理参数求逆）
    if hessian:
        if fixed is not None:
            def f_scalar(z):
                xf = np.r_[np.clip(z, lo_opt, hi_opt), fixed]
                return block.nll(unpack(xf, n, tier), tier)
            x_opt = x[:n_phys]
        else:
            def f_scalar(z):
                return block.nll(unpack(np.clip(z, lo, hi), n, tier), tier)
            x_opt = x
        try:
            Hm = numer_hessian(f_scalar, x_opt, h=2e-4)
            cov = np.linalg.inv(Hm)
            var_ln_theta = float(cov[0, 0])
            if var_ln_theta > 0 and np.isfinite(var_ln_theta):
                out["sigma_ln_theta"] = float(np.sqrt(var_ln_theta))
                out["sigma_theta_nm"] = float(np.exp(p["ln_theta"]) *
                                              out["sigma_ln_theta"] * 1e9)
                out["cov_cond"] = float(np.linalg.cond(Hm))
            else:
                out["sigma_ln_theta"] = float("nan")
                out["sigma_theta_nm"] = float("nan")
        except (np.linalg.LinAlgError, ValueError):
            out["sigma_ln_theta"] = float("nan")
            out["sigma_theta_nm"] = float("nan")
    else:
        out["sigma_ln_theta"] = float("nan")
        out["sigma_theta_nm"] = float("nan")
    out["diagnostics_full"] = diag
    if verbose:
        d = out["diagnostics"]
        print(f"  [{tier}] nll={out['nll']:.2f}  θ={out['params']['theta_nm']:.1f} nm"
              f"  σ_θ={out.get('sigma_theta_nm', float('nan')):.1f} nm"
              f"  χ²/dof={d.get('chi2_dof', float('nan')):.2f}"
              f"  ρ₁={np.round(d.get('rho1', []), 2)}"
              f"  BIC={out['bic']:.0f}  {out['seconds']:.1f}s")
    return out


# ---------------------------------------------------------------------------
# 稠密参考实现（测试用：小规模下直接构造 N×N 协方差验证快速公式）
# ---------------------------------------------------------------------------
def dense_nll(block: BlockData, p: dict, tier: str) -> float:
    """直接构造 N×N 协方差的对数边际似然（慢，仅用于校验 Woodbury 公式）。"""
    M = int(block.B_nodes.size)
    theta = block.theta_nm(p)
    scale = block.deviation_scale(theta)
    jitter = np.exp(np.asarray(p["log_jitter"], float))
    sig = [np.sqrt(sn**2 + j**2) for sn, j in zip(block.s_noise, jitter)]
    Nt = block.N_total
    C = np.zeros((Nt, Nt))
    off = 0
    X = np.zeros((Nt, block.k_fixed))
    yv = np.zeros(Nt)
    for c in range(block.n_curves):
        sl = slice(off, off + block.N[c])
        Wc = block.W[c]
        C[sl, sl] += np.diag(sig[c] ** 2)
        X[sl, c] = block.models(p)[c]
        yv[sl] = block.y[c]
        off += block.N[c]
    if tier == "T2":
        a_g = float(np.exp(p["ln_alpha_g"])); lam_g = float(np.exp(p["ln_lambda_g"]))
        Gg = a_g**2 * exp_kernel(block.B_nodes, lam_g * scale)
        Zg = np.zeros((Nt, block.n_curves * M))
        off = 0
        for c in range(block.n_curves):
            Zg[off:off + block.N[c], c * M:(c + 1) * M] = block.W[c]
            off += block.N[c]
        C += Zg @ np.kron(np.eye(block.n_curves), Gg) @ Zg.T
    if tier in ("T1", "T2"):
        a_f = float(np.exp(p["ln_alpha_f"])); lam_f = float(np.exp(p["ln_lambda_f"]))
        Gf = a_f**2 * exp_kernel(block.B_nodes, lam_f * scale)
        Zf = np.zeros((Nt, M))
        off = 0
        for c in range(block.n_curves):
            Zf[off:off + block.N[c], :] = block.W[c]
            off += block.N[c]
        C += Zf @ Gf @ Zf.T
    Ci = np.linalg.inv(C)
    XtCX = X.T @ Ci @ X
    bvec = X.T @ Ci @ yv
    a_hat = np.linalg.solve(XtCX, bvec)
    r = yv - X @ a_hat
    chi = float(r @ Ci @ r)
    logdet = float(np.linalg.slogdet(C)[1])
    logdetB = float(np.linalg.slogdet(XtCX)[1])
    return 0.5 * (logdet + logdetB + chi)


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
# Kim 2025 的 Ic+ 曲线有数字化污染（M10 §6.7：jitter 42 %、曲线被截顶），不进任何结论；
# 只保留 Ic−（同一器件、绝对 B 轴）。
EXCLUDED_CURVE_IDS = {"kim2025": ("kim2025_Icplus",)}

# M14c 数据清理：M10 §6.7 记录了 Kim Ic+ 的高场数字化污染；M14c 复查发现 Ic− 也有同类
# "跨支路 marker 误取"的孤立点——把它们算进去会把三阶差分白噪声从 0.54 % 虚高到 4.9 %，
# 把整条曲线的似然带歪。下面 6 个 B（mT）处的点比相邻有效曲线高 2–13 倍，且与 Ic+ 标记
# 同源（例如 B=93.25 处 y=0.925 而邻点 y≈0.07）。下一轮按颜色/符号重做 Kim 数字化后，
# 这个清洗列表应删除。
KIM_ICMINUS_BAD_B_MT = (62.28, 62.51, 62.73, 62.94, 63.17, 93.25)


def _drop_bad_points(curve, bad_B_mT, tol_mT: float = 0.06):
    """去掉已知数字化缺陷点（返回新 Curve 与被删点列表）。

    同一 B 处若有多个点（Kim 在 93.25 mT 就有 2 个），**保留 |y| 最小的那个**——跨支路
    污染点总是大幅偏离（y=0.925 vs 有效点 0.070）。
    """
    BmT = curve.B_m * 1e3
    y = curve.Ic_A / curve.peak
    keep = np.ones(BmT.size, dtype=bool)
    for b in np.asarray(bad_B_mT, float):
        idx = np.where(np.abs(BmT - b) < tol_mT)[0]
        if idx.size == 0:
            continue
        if idx.size > 1:
            idx = idx[np.argsort(np.abs(y[idx]))[1:]]
        keep[idx] = False
    if keep.all():
        return curve, []
    removed = [(round(float(BmT[i]), 3), round(float(y[i]), 4))
               for i in np.where(~keep)[0]]
    new = F.Curve(name=curve.name, paper=curve.paper, B_m=curve.B_m[keep],
                  Ic_A=curve.Ic_A[keep], sigma_A=curve.sigma_A[keep],
                  device=curve.device, meta=dict(curve.meta))
    return new, removed


def load_block(paper: str = "ghatak2018", data_root: Path | None = None,
               n_grid: int = 160, noise: str = "dd") -> BlockData:
    data_root = data_root or (ROOT / "data" / "real")
    curves = [c for c in F.load_curves(data_root) if c.paper == paper]
    excluded = EXCLUDED_CURVE_IDS.get(paper, ())
    curves = [c for c in curves
              if not any(str(c.meta.get("curve", {}).get("id", "")) == e for e in excluded)]
    if not curves:
        raise SystemExit(f"没有找到 paper={paper} 的曲线")
    cleaning = []
    if paper == "kim2025":
        for i, c in enumerate(curves):
            if str(c.meta.get("curve", {}).get("id", "")) == "kim2025_Icminus":
                curves[i], removed = _drop_bad_points(c, KIM_ICMINUS_BAD_B_MT)
                if removed:
                    cleaning.append(dict(curve=c.name, removed_B_mT_and_y=removed,
                                         n_before=int(c.N), n_after=int(curves[i].N)))
    for c in curves:                      # 统一用 M4（eta + edge + asym）
        c.meta = dict(c.meta, model_clem=False)
    block = BlockData(curves=curves, n_grid=n_grid, noise=noise)
    block.cleaning = cleaning
    block.excluded_ids = list(excluded)
    return block


def theta_starts(block: BlockData, tier: str,
                 etas=(1.0, 1.5, 2.7, 3.0, 5.2, 7.0, 9.0)) -> list:
    """按 θ = η·d_eff 给一组物理起点（η 覆盖 M8/M9 先验 1–5 的两侧）。

    Ic(B) 对 θ 是准周期的，似然面有大量局部极小（M10 的教训）；单起点会掉进
    "周期数差一个"的坑。T0 便宜，直接用多起点；T1/T2 用 T0 的解热启动。
    不同器件的 M10 拟合 η 不同（Ghatak≈5.2、Suominen≈2.7、Kim≈1.0），所以网格含 1.0/2.7。
    """
    base = default_x(block, tier)
    d_eff = F._d_eff(block.curves[0].device)
    out = []
    for eta in etas:
        x = base.copy()
        x[0] = np.log(eta * d_eff)
        out.append(x)
    return out


def evaluate_acceptance(result: dict) -> dict:
    """按 M14 §6 实施计划第 1–2 步的判据逐条打分（不是硬测试，是为了报告里写清楚）。"""
    tiers = result["tiers"]
    acc: dict = {}
    # θ 漂移的参照：多曲线看 T2 的 σ；单曲线没有 T2，用 T1 的 σ
    ref = "T2" if "T2" in tiers else ("T1" if "T1" in tiers else "T0")
    sig_ref = tiers[ref].get("sigma_theta_nm", float("nan"))
    for t in tiers:
        d = tiers[t]["diagnostics"]
        rho1 = np.asarray(d.get("rho1", []), float)
        jit = np.asarray(d.get("jitter", []), float)
        lo, hi = JITTER_BOUNDS_M14B
        acc[t] = dict(
            chi2_dof=float(d.get("chi2_dof", float("nan"))),
            chi2_in_range=bool(0.8 <= d.get("chi2_dof", np.nan) <= 1.2),
            rho1=[float(v) for v in rho1],
            max_positive_rho1=float(np.max(rho1)) if rho1.size else None,
            rho1_ok=bool(rho1.size and np.max(rho1) < 0.3),
            jitter=[float(v) for v in jit],
            jitter_ok=bool(jit.size and np.all(jit > 1.5 * lo) and np.all(jit < 0.9 * hi)),
        )
    for t in tiers:
        if t == ref or not (np.isfinite(sig_ref) and sig_ref > 0):
            continue
        dth = tiers[t]["params"]["theta_nm"] - tiers[ref]["params"]["theta_nm"]
        acc[f"theta_drift_{t}_{ref}"] = dict(dtheta_nm=float(dth),
                                             dsigma=float(dth / sig_ref),
                                             ok=bool(abs(dth / sig_ref) < 2.0))
    return acc


def run_block(paper: str = "ghatak2018", tiers=TIERS, n_grid: int = 160,
              quick: bool = False, noise: str = "dd", hyper: str = "mom",
              out: Path | None = None, fig: Path | None = None) -> dict:
    """跑一个 block 的 T0 → 矩估计超参 → T1/T2（经验贝叶斯）。

    ``hyper="mom"``（默认）：T0 残差矩估计固定超参，只优化物理参数（推荐）。
    ``hyper="ml"``：超参与物理参数一起做最大边际似然——M14b 实测会与 θ 简并，
    只用于复现/报告这个负结果。
    """
    block = load_block(paper, n_grid=n_grid, noise=noise)
    n_grid = int(block.B_nodes.size)
    tiers = tuple(tiers)
    if block.n_curves == 1:
        # 单曲线：f（共享）与 g（每曲线）不可分辨 → 只保留一个 GP；T2 没有独立含义
        single_gp = True
        if "T2" in tiers:
            print("    单曲线 block：f≡g，T2 无独立含义，降为只跑 T0/T1")
            tiers = tuple(t for t in tiers if t != "T2")
    else:
        single_gp = False
    print(f"\n=== block {paper}: {len(block.curves)} 条曲线，N_total={block.N_total}，"
          f"网格 M={n_grid}，白噪声={noise}，超参={hyper}"
          + ("，单曲线（只保留一个 GP）" if single_gp else ""))
    print(f"   白噪声中位数（相对峰值）: {np.round([np.median(s) for s in block.s_noise], 4)}")
    result: dict = dict(paper=paper, n_curves=block.n_curves, n_grid=n_grid,
                        n_total=block.N_total, noise=noise, hyper=hyper,
                        single_gp=single_gp,
                        cleaning=getattr(block, "cleaning", []),
                        excluded_curves=getattr(block, "excluded_ids", []),
                        B_range_mT=[block.B_nodes[0] * 1e3, block.B_nodes[-1] * 1e3],
                        tiers={})
    for cl in result["cleaning"]:
        print(f"    数据清理: {cl['curve']} 去掉 {len(cl['removed_B_mT_and_y'])} 个数字化缺陷点"
              f"（{cl['n_before']}→{cl['n_after']}）")
    maxiter = 150 if quick else 400
    maxfun = 1500 if quick else 12000

    # ---- T0：无失配（失配当有界白噪声） ----
    r0 = fit_tier(block, "T0", starts=theta_starts(block, "T0"),
                  maxiter=maxiter, maxfun=maxfun, hessian=not quick)
    result["tiers"]["T0"] = r0
    x0_prev = np.asarray(r0["x"], float)

    # ---- 超参：T0 残差的矩估计（经验贝叶斯） ----
    mom = estimate_hyper_mom(block, x0_prev)
    result["mom"] = mom
    if mom.get("single_gp"):
        print(f"    单曲线矩估计: α={mom['alpha_f']*100:.2f}%  λ={mom['lambda_f_u']:.3f} u"
              f"（ℓ={mom['ell_f_mT']:.2f} mT, τ={mom['tau_f']:.1f}）")
        # 单曲线只有 f（≡g）一项，没有 g 超参
        fixed_hyper = dict(ln_alpha_f=float(np.log(mom["alpha_f"])),
                           ln_lambda_f=float(np.log(mom["lambda_f_u"])))
    else:
        print(f"    矩估计超参: α_f={mom['alpha_f']*100:.2f}%  λ_f={mom['lambda_f_u']:.3f} u"
              f"（ℓ_f={mom['ell_f_mT']:.2f} mT, τ_f={mom['tau_f']:.1f}）; "
              f"α_g={mom['alpha_g']*100:.2f}%  λ_g={mom['lambda_g_u']:.3f} u"
              f"（ℓ_g={mom['ell_g_mT']:.2f} mT）")
        fixed_hyper = dict(ln_alpha_f=float(np.log(mom["alpha_f"])),
                           ln_lambda_f=float(np.log(mom["lambda_f_u"])),
                           ln_alpha_g=float(np.log(mom["alpha_g"])),
                           ln_lambda_g=float(np.log(mom["lambda_g_u"])))

    x_phys0 = x0_prev[:1 + 3 * block.n_curves]
    n = block.n_curves

    def _with_jitter(x_phys, jit):
        """把物理起点里的 jitter 换成给定值（T2 的 jitter 起点要小：见下）。"""
        x = np.array(x_phys, float).copy()
        x[1 + 2 * n:1 + 3 * n] = np.log(jit)
        return x

    if "T1" in tiers:
        if hyper == "mom":
            r1 = fit_tier(block, "T1", starts=[x_phys0], fixed_hyper=fixed_hyper,
                          maxiter=maxiter, maxfun=maxfun, hessian=not quick)
        else:
            r1 = fit_tier(block, "T1",
                          starts=[x0_prev, default_x(block, "T1")],
                          maxiter=maxiter, maxfun=maxfun, hessian=False)
        result["tiers"]["T1"] = r1
        x1_prev = np.asarray(r1["x"], float)
    else:
        x1_prev = None
    if "T2" in tiers:
        # 关键：T2 里模型误差由 f/g 承担，**白噪声退到 1 % 以下**。若从 T1 的
        # jitter=2 %（上界）热启动，L-BFGS 会沿"高 jitter 宽谷"滑到错误的 θ 盆地
        # （实测 θ→329 nm）；把起点的 jitter 换成 0.3 % 才能落到 θ≈531 nm 的正解。
        starts2 = [_with_jitter(x_phys0, 3e-3)]
        if x1_prev is not None:
            starts2.insert(0, _with_jitter(x1_prev[:1 + 3 * n], 3e-3))
        if hyper == "mom":
            r2 = fit_tier(block, "T2", starts=starts2, fixed_hyper=fixed_hyper,
                          maxiter=maxiter, maxfun=maxfun, hessian=not quick)
        else:
            r2 = fit_tier(block, "T2",
                          starts=[np.r_[x0_prev[:1 + 3 * n],
                                        default_x(block, "T2")[1 + 3 * n:]],
                                  x0_prev, default_x(block, "T2")],
                          maxiter=maxiter, maxfun=maxfun, hessian=False)
        result["tiers"]["T2"] = r2

    # ---- θ 漂移 / 验收判据 ----
    ref = result["tiers"].get("T1", result["tiers"]["T0"])
    sig_ref = ref.get("sigma_theta_nm", float("nan"))
    result["theta_ref_nm"] = ref["params"]["theta_nm"]
    drift = {}
    for t in tiers:
        dth = result["tiers"][t]["params"]["theta_nm"] - result["theta_ref_nm"]
        drift[t] = dict(dtheta_nm=float(dth),
                        dsigma=(float(dth / sig_ref) if np.isfinite(sig_ref) and sig_ref > 0
                                else None))
    result["theta_drift"] = drift
    result["acceptance"] = evaluate_acceptance(result)
    bic_ref = "T2" if "T2" in tiers else tiers[-1]
    result["delta_bic"] = {t: float(result["tiers"][t]["bic"] -
                                    result["tiers"][bic_ref]["bic"]) for t in tiers}
    result["bic_ref"] = bic_ref
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        # diagnostics_full 里有逐点数组（画图用），不写进 JSON 底稿
        serial = dict(result)
        serial["tiers"] = {t: {k: v for k, v in r.items() if k != "diagnostics_full"}
                           for t, r in result["tiers"].items()}
        out.write_text(json.dumps(serial, indent=2, ensure_ascii=False,
                                  default=_json_default), encoding="utf-8")
        print(f"\n写出 {out}")
    if fig is not None:
        try:
            ok = make_figure(block, result, fig)
            print(f"写出 {fig}" if ok else f"未画图（缺 T2 档位）：{fig}")
        except Exception as e:  # noqa: BLE001
            print(f"画图失败（不影响结果）: {e}")
    return result


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"不可序列化: {type(o)}")


def _make_single_curve_figure(block: BlockData, result: dict, path: Path) -> bool:
    """单曲线 block 的图：T0/T1 残差、单 GP 后验均值、判据。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    t0 = result["tiers"].get("T0")
    t1 = result["tiers"].get("T1")
    if t0 is None or t1 is None:
        return False
    d0, d1 = t0["diagnostics_full"], t1["diagnostics_full"]
    p1 = unpack(np.asarray(t1["x"], float), 1, "T1")
    ms0 = block.models(unpack(np.asarray(t0["x"], float), 1, "T0"))[0]
    ms1 = block.models(p1)[0]
    scale = block.deviation_scale(block.theta_nm(p1))
    u = block.curves[0].B_m / scale
    r0 = block.y[0] - d0["a_hat"][0] * ms0
    r1 = block.y[0] - d1["a_hat"][0] * ms1 - np.asarray(d1["pred_disc"][0])
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    ax = axes[0]
    ax.plot(u, r0, color="#999999", lw=0.9, label="T0 残差（无失配）")
    ax.plot(u, r1, color="#4c72b0", lw=1.2, label="T1 条件残差（单 GP 扣除后）")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("u = B·W·θ/Φ0")
    ax.set_ylabel("残差 / I_peak")
    ax.set_title("A. 单曲线残差：失配扣除前/后")
    ax.legend(fontsize=8)
    ax = axes[1]
    grids = np.asarray(d1["pred_disc_grid"])
    if grids.ndim == 1:
        grids = grids[None, :]
    u_nodes = block.B_nodes / scale
    alpha = float(np.exp(p1["ln_alpha_f"]))
    ax.plot(u_nodes, grids[0], "k-", lw=1.8, label="GP 后验均值")
    ax.axhspan(-alpha, alpha, color="green", alpha=0.12, label=f"先验 ±α (α={alpha*100:.1f}%)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("u")
    ax.set_ylabel("失配 / I_peak")
    ax.set_title("B. 单曲线 GP 失配（f≡g）")
    ax.legend(fontsize=8)
    ax = axes[2]
    tl = ["T0", "T1"]
    chi2 = [result["tiers"][t]["diagnostics"].get("chi2_dof", np.nan) for t in tl]
    bars = ax.bar([0, 1], chi2, color=["#b0b0b0", "#4c72b0"])
    ax.axhspan(0.8, 1.2, color="green", alpha=0.15, label="验收区 0.8–1.2")
    for b, v in zip(bars, chi2):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(tl)
    ax.set_ylabel("chi2_Q / dof")
    ax.set_title("C. 白噪声 chi2")
    ax.legend(fontsize=8)
    ttl = (f"M14c 单曲线 block（{result['paper']}，θ={t1['params']['theta_nm']:.1f} nm，"
           f"α={alpha*100:.1f}% → χ²/dof {chi2[0]:.2f}→{chi2[1]:.2f}）")
    fig.suptitle(ttl, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return True


def make_figure(block: BlockData, result: dict, path: Path) -> bool:
    """报告用图：失配前后的残差、共享失配 f(u)/每曲线 g_c(u)、判据汇总与 θ。

    单曲线 block（没有 T2）走 ``_make_single_curve_figure``。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 中文标签：优先 Windows 自带的中文字体（DejaVu 没有 CJK 字形）
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    t2 = result["tiers"].get("T2")
    t0 = result["tiers"].get("T0")
    if t0 is None:
        return False
    if t2 is None:
        return _make_single_curve_figure(block, result, path)
    d0 = t0["diagnostics_full"]
    d2 = t2["diagnostics_full"]
    p0 = unpack(np.asarray(t0["x"], float), block.n_curves, "T0")
    p2 = unpack(np.asarray(t2["x"], float), block.n_curves, "T2")
    ms0 = block.models(p0)
    ms2 = block.models(p2)
    scale2 = block.deviation_scale(block.theta_nm(p2))
    u_nodes = block.B_nodes / scale2
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6))

    # A. T0 残差（按峰值归一化）：失配的跨曲线共享结构
    ax = axes[0, 0]
    for c in range(block.n_curves):
        u = block.curves[c].B_m / scale2
        r0 = (block.y[c] - d0["a_hat"][c] * ms0[c])
        ax.plot(u, r0, color=colors[c], lw=0.9,
                label=block.names[c].split(":")[-1])
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("u = B·W·θ/Φ0")
    ax.set_ylabel("残差 / I_peak")
    ax.set_title("A. T0 残差（无失配）：跨曲线同形")
    ax.legend(fontsize=7, ncol=2)

    # B. T2 条件残差（按白噪声 σ 归一化）：应回到白噪声
    ax = axes[0, 1]
    for c in range(block.n_curves):
        u = block.curves[c].B_m / scale2
        r2 = (block.y[c] - d2["a_hat"][c] * ms2[c]
              - np.asarray(d2["pred_disc"][c])) / block.s_noise[c]
        ax.plot(u, r2, color=colors[c], lw=0.8, alpha=0.85,
                label=block.names[c].split(":")[-1])
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("u")
    ax.set_ylabel("条件残差 / σ_white")
    ax.set_title("B. T2 条件残差：χ²/dof≈1")
    ax.legend(fontsize=7, ncol=2)

    # C. 共享失配 f(u) 与每曲线 g_c(u) 的后验均值
    ax = axes[0, 2]
    grids = d2.get("pred_disc_grid")
    if grids is not None:
        grids = list(grids)
        ax.plot(u_nodes, grids[0], "k-", lw=2.2, label="f(u) 共享")
        for c in range(1, min(len(grids), block.n_curves + 1)):
            ax.plot(u_nodes, grids[c], color=colors[c - 1], lw=1.0,
                    label=f"g{c - 1}(u)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("u")
    ax.set_ylabel("失配 / I_peak")
    ax.set_title("C. 失配场后验均值（经验贝叶斯超参）")
    ax.legend(fontsize=7, ncol=2)

    # D. χ²/dof
    ax = axes[1, 0]
    tl = [t for t in ("T0", "T1", "T2") if t in result["tiers"]]
    chi2 = [result["tiers"][t]["diagnostics"].get("chi2_dof", np.nan) for t in tl]
    xs = np.arange(len(tl))
    bars = ax.bar(xs, chi2, color=["#b0b0b0", "#4c72b0", "#dd8452"][:len(tl)], alpha=0.9)
    ax.axhspan(0.8, 1.2, color="green", alpha=0.15, label="验收区 0.8–1.2")
    for b, v in zip(bars, chi2):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}",
                ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(tl)
    ax.set_ylabel("chi2_Q / dof")
    ax.set_title("D. 白噪声 chi2（计及有效自由度）")
    ax.legend(fontsize=8)

    # E. ρ1
    ax = axes[1, 1]
    for i, t in enumerate(tl):
        rho1 = np.asarray(result["tiers"][t]["diagnostics"].get("rho1", []), float)
        ax.scatter(np.full(rho1.size, i) + np.linspace(-0.15, 0.15, rho1.size), rho1,
                   s=26, color=["#999999", "#4c72b0", "#dd8452"][i % 3], zorder=3)
    ax.axhspan(-0.3, 0.3, color="green", alpha=0.15, label="|rho1| < 0.3")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(np.arange(len(tl)))
    ax.set_xticklabels(tl)
    ax.set_ylabel("一阶自相关 rho1（每点=一条曲线）")
    ax.set_title("E. 条件残差相关性")
    ax.legend(fontsize=8)

    # F. θ（带 Laplace 误差棒）
    ax = axes[1, 2]
    th = [result["tiers"][t]["params"]["theta_nm"] for t in tl]
    sg = [result["tiers"][t].get("sigma_theta_nm", np.nan) for t in tl]
    sg = [s if np.isfinite(s) else 0.0 for s in sg]
    ax.errorbar(xs, th, yerr=sg, fmt="o", color="#4c72b0", capsize=4, ms=7,
                label="θ = η·d_eff（共享）")
    for i, (x, v) in enumerate(zip(xs, th)):
        ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(tl)
    ax.set_ylabel("θ [nm]")
    ax.set_title("F. θ：T1→T2 移动 < 2σ")
    ax.legend(fontsize=8)
    fig.suptitle(f"M14b 分层失配模型（{result['paper']}，白噪声={result['noise']}，"
                 f"超参={result['hyper']}；M={block.B_nodes.size}）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", default="ghatak2018", help="paper 名（data/real 下的目录名）")
    ap.add_argument("--n-grid", type=int, default=160, help="失配场的结点数（默认 160）")
    ap.add_argument("--tiers", default="T0,T1,T2", help="要跑的档位，逗号分隔")
    ap.add_argument("--noise", default="dd", choices=("dd", "digit"),
                    help="白噪声模型：dd=数据点间估计（默认）/ digit=curve.json 的数字化 σ")
    ap.add_argument("--hyper", default="mom", choices=("mom", "ml"),
                    help="超参：mom=T0 残差矩估计后固定（默认，推荐）/ ml=最大边际似然（会与 θ 简并）")
    ap.add_argument("--quick", action="store_true", help="冒烟模式：小迭代数、不算 Hessian")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "reports" / "M14b_hierarchical_probe.json")
    ap.add_argument("--fig", type=Path,
                    default=ROOT / "reports" / "figs" / "M14b_hierarchical.png")
    args = ap.parse_args(argv)
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    t0 = time.time()
    res = run_block(args.block, tiers=tiers, n_grid=args.n_grid, quick=args.quick,
                    noise=args.noise, hyper=args.hyper, out=args.out, fig=args.fig)
    print(f"\n总用时 {time.time() - t0:.1f}s")
    print("\n验收判据（M14 §6 实施计划第 1–2 步）：")
    acc = res["acceptance"]
    for t, a in acc.items():
        if not isinstance(a, dict) or "chi2_dof" not in a:
            continue
        print(f"  {t}: χ²_Q/dof={a['chi2_dof']:.2f} [{'OK' if a['chi2_in_range'] else 'X'}]"
              f"  max ρ₁={a['max_positive_rho1']:+.2f} [{'OK' if a['rho1_ok'] else 'X'}]"
              f"  jitter={np.round(a['jitter'], 4)} [{'OK' if a['jitter_ok'] else 'X'}]"
              f"  θ={res['tiers'][t]['params']['theta_nm']:.1f} nm"
              f"  ΔBIC/{res.get('bic_ref', 'T2')}={res['delta_bic'][t]:+.0f}")
    for k, v in acc.items():
        if isinstance(v, dict) and "dsigma" in v:
            print(f"  {k}: Δθ={v['dtheta_nm']:+.1f} nm = {v['dsigma']:+.1f}σ"
                  f" [{'OK' if v['ok'] else 'X'}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
