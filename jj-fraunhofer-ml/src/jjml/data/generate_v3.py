"""数据集 v3 主生成流程（M9）。对应 PLAN_v3.md §4.2 的 dataset v3 规格。

与 v1/v2 生成器的分工
---------------------
- `generate.py`（v1）/`generate_v2.py`（Clem）：曲线存成**无量纲 u**，物理轴由固定的
  `d_eff` 或 `(W, L)` 反推。v3 沿用它，但同时把**每样本的物理场标度** `b_per_u_T` 存下来，
  于是绝对 B 轴 `B = u·b_per_u_T` 是精确可重建的（M8 的教训："不得用观测 ΔB 归一化"）。
- `generate_reality.py`（M8）：每层只改一件事的 holdout，用于 before/after 归因。
- 本文件（v3）：**所有现实项同时打开**的数据集（η、d_eff(T)、非对称、CPR、V(I) 测量），
  外加适用域诊断与自场标记，供 M11 的 NPE 与 M10 的模型比较使用。

每个样本的自由度（全部显式、可追溯）
------------------------------------
    geom      shape, W, L_j, L_s, corner_frac          ← configs/dataset_v3.yaml::geometry
    material  material_id, λ_L(0), Tc, d_sc, j_c, T    ← devices.yaml::materials + temperature
    stack     λ2/λ1（两侧电极不同）                     ← electrode.lambda2_over_lambda1
    optics    η（磁通聚焦）                             ← flux_focusing
    profile   a_k, b_k（K≤3，Σ|a|+|b|≤0.4）             ← profile
    cpr       c2, c3                                    ← cpr
    measure   α, β（cooldown 共享）, I_n, σ_I            ← noise
派生量（不独立采样，AGENTS.md 约定 12）：d_eff = L_j + λ1(T) + λ2(T)、
b_per_u_T = Φ0/(η·W·d_eff)（screening="clem" 时 = π³Φ0/(16·S(λ)·η·W²)）。

HDF5 layout
-----------
    u / B          (N, N_pts) float32   无量纲磁通 / 物理磁通密度 [T]
    Ic             (N, N_pts) float32   含噪（"测"到的）归一化临界电流
    Ic_clean       (N, N_pts) float32   干净曲线
    rho            (N, J)     float32   归一化电流剖面标签 ∫ρdv = 1
    theta          (N, K)     float32   THETA_NAMES 顺序
    meta/
      shape_id, geom_id, W, L_j, L_s, L_over_W, corner_frac, W_over_L
      material_id, d_sc, lambda_L1, lambda_L2, d_eff, eta, T, T_over_Tc
      j_c, c_n (N,3), j_family, j_params (N,17), slope, asym
      ratio_pearl, ratio_self_field, ratio_ell, self_field_flag
      b_per_u_T, noise_params (N,6 = MEASURE_PARAM_NAMES), cooldown_id, split, ood
    attrs: version, seed, git_hash, forward_model, parameter_prior, axis,
           u_grid_spec / B_grid_spec, rho_grid_spec, theta_names, measure_layout,
           material_names, points_per_period, generation_seconds, notes...

shape_id vs geom_id（M8 约定 14）：`shape_id` 是模型输入用的版图类别（圆角矩形 → 0），
`geom_id` 是几何真值（4 = 圆角矩形）。评估必须用 `geom_id`。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ..physics import applicability as ap
from ..physics import forward_v3 as f3
from ..physics.constants import N_RHO
from ..physics.forward import trapz_weights
from .devices import load_registry, material_priors
from .generate import _git_hash
from .measure import MEASURE_PARAM_NAMES, measure_curve
from .realistic_prior import (
    _allocate,
    _draw,
    draw_cooldowns,
    sample_geometry,
    sample_profiles,
)

__all__ = ["THETA_NAMES", "generate_dataset_v3", "summarize_v3", "v3_prior_summary"]

# theta 向量的列（M11 的 NPE 目标；d_eff 由 λ1+λ2+L_j 派生，见模块文档）
THETA_NAMES = ("eta", "d_eff_m", "lambda_L1_m", "lambda_L2_m", "T_K", "c2", "c3")

_DATASET_VERSION = "3.0"


# ---------------------------------------------------------------------------
# 先验采样
# ---------------------------------------------------------------------------
def _sample_materials(
    n: int,
    mat_cfg: dict[str, Any],
    priors: dict[str, dict[str, Any]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """按材料权重与材料先验采样材料栈 / 温度 / λ_L(T) / j_c / d_sc。

    材料参数**只从** `devices.material_priors()` 取（AGENTS.md 约定 15），
    本函数只负责组合：λ_L(0) 乘文献散度因子、两侧电极乘比值、T = f·Tc。
    """
    names = list(mat_cfg["weights"])
    for name in names:
        if name not in priors:
            raise KeyError(f"材料 {name!r} 不在注册表里（可选 {sorted(priors)}）")
        if priors[name]["lambda_L_nm"] is None or priors[name]["Tc_K"] is None:
            raise ValueError(f"材料 {name!r} 缺 λ_L(0) 或 Tc，无法生成 v3 数据")
    blocks = _allocate(n, {k: float(v) for k, v in mat_cfg["weights"].items()})
    ids: list[str] = []
    for name, count in blocks:
        ids.extend([name] * int(count))
    material = np.asarray(ids)
    rng.shuffle(material)

    lambda_scale = _draw(rng, n, mat_cfg["lambda_scale"], "lambda_scale")
    ratio = _draw(rng, n, mat_cfg["lambda2_over_lambda1"], "lambda2_over_lambda1")

    lam0 = np.array([priors[m]["lambda_L_nm"] for m in material], dtype=float) * 1e-9
    tc = np.array([priors[m]["Tc_K"] for m in material], dtype=float)
    j_lo = np.array([priors[m]["j_c_A_m2_span"][0] for m in material], dtype=float)
    j_hi = np.array([priors[m]["j_c_A_m2_span"][1] for m in material], dtype=float)
    d_lo = np.array([priors[m]["d_sc_nm_span"][0] for m in material], dtype=float) * 1e-9
    d_hi = np.array([priors[m]["d_sc_nm_span"][1] for m in material], dtype=float) * 1e-9

    lambda_L1_0 = lam0 * lambda_scale
    lambda_L2_0 = lambda_L1_0 * ratio
    # j_c 在材料区间内按对数均匀取（A/m²）；只影响 λ_J/ℓ/自场判据，不影响图案形状
    j_c = np.exp(rng.uniform(np.log(j_lo), np.log(j_hi)))
    d_sc = np.exp(rng.uniform(np.log(d_lo), np.log(d_hi)))

    return {
        "material": material,
        "names": names,
        "lambda_L1_0": lambda_L1_0,
        "lambda_L2_0": lambda_L2_0,
        "Tc": tc,
        "j_c": j_c,
        "d_sc": d_sc,
    }


def _sample_temperature(
    n: int,
    temp_cfg: dict[str, Any],
    tc: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """T = f·Tc，f = T/Tc ~ U[lo, hi]（上界保住 λ_L(T) 不发散）。"""
    f = _draw(rng, n, temp_cfg["T_over_Tc"], "T_over_Tc")
    return f * tc, f


def _sample_cpr(n: int, cpr_cfg: dict[str, Any], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """c2, c3 ~ U[lo, hi]，并强制 |c2|+|c3| ≤ coeff_l1_bound（超出的按比例缩）。"""
    c2 = _draw(rng, n, cpr_cfg["c2"], "c2")
    c3 = _draw(rng, n, cpr_cfg["c3"], "c3")
    bound = float(cpr_cfg.get("coeff_l1_bound", 1.0))
    l1 = np.abs(c2) + np.abs(c3)
    over = l1 > bound
    if np.any(over):
        scale = bound / l1[over]
        c2[over] *= scale
        c3[over] *= scale
    return c2, c3


def _subset(d: dict[str, Any], keep: np.ndarray, n_orig: int) -> dict[str, Any]:
    """按索引 `keep` 裁剪一个"逐样本"字典（list / 长度 n 的 ndarray；标量原样保留）。"""
    out: dict[str, Any] = {}
    for key, value in d.items():
        if isinstance(value, list):
            out[key] = [value[i] for i in keep]
        elif isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n_orig:
            out[key] = value[keep]
        else:
            out[key] = value
    return out


def _ood_mask(
    cfg: dict[str, Any],
    geo: dict[str, Any],
    material: np.ndarray,
) -> np.ndarray:
    """OOD 标记：指定材料，或 W 超过阈值（PLAN_v3 §4.2「按器件/材料分组」）。"""
    n = material.size
    mask = np.zeros(n, dtype=np.uint8)
    ood_mat = cfg.get("split", {}).get("ood_material")
    if ood_mat:
        mask[material == str(ood_mat)] = 1
    w_hi = cfg.get("split", {}).get("ood_W_um_min")
    if w_hi is not None:
        mask[geo["W"] * 1e6 > float(w_hi)] = 1
    return mask


def _split_v3(
    n: int,
    cfg: dict[str, Any],
    ood: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """随机分 train/val/test，但 OOD 样本一律进 test（split=2）。"""
    frac = cfg.get("split", {})
    keys = ("train", "val", "test")
    weights = np.array([float(frac.get(k, 0.0)) for k in keys], dtype=float)
    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError("split 比例之和须为 1")
    idx = np.where(ood == 0)[0]
    split = np.full(n, 2, dtype=np.uint8)
    perm = rng.permutation(idx)
    counts = np.floor(weights * idx.size).astype(int)
    counts[np.argmax(weights)] += idx.size - int(counts.sum())
    start = 0
    for value, count in enumerate(counts):
        split[perm[start : start + int(count)]] = value
        start += int(count)
    return split


# ---------------------------------------------------------------------------
# 主生成流程
# ---------------------------------------------------------------------------
def generate_dataset_v3(cfg: dict[str, Any], *, verbose: bool = True) -> str:
    """按配置生成 v3 数据集，返回输出路径。"""
    n = int(cfg["n_samples"])
    seed = int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)
    axis = str(cfg.get("grid", {}).get("axis", "u")).lower()
    if axis not in ("u", "b"):
        raise ValueError(f"未知 grid.axis: {axis!r}（可选 u / B）")
    n_points = int(cfg["grid"]["n_points"])
    n_rho = int(cfg.get("rho_grid", {}).get("n_points", N_RHO))
    screening = str(cfg.get("screening", "none"))

    # ---- 先验 ----
    registry = load_registry(cfg["materials"]["registry"])
    priors = material_priors(registry)
    geo = sample_geometry(n, cfg["geometry"], rng)
    prof = sample_profiles(geo["shape"], cfg["profile"], {}, rng)
    mat = _sample_materials(n, cfg["materials"], priors, rng)
    mat_names = mat.pop("names")  # 材料名表不属于"逐样本"字段，_subset 不能动它
    temp, t_frac = _sample_temperature(n, cfg["temperature"], mat["Tc"], rng)
    c2, c3 = _sample_cpr(n, cfg["cpr"], rng)
    eta = _draw(rng, n, cfg["flux_focusing"]["eta"], "eta")
    eta_model = str(cfg["flux_focusing"].get("model", "constant"))

    # 圆角/宽长比是几何量，但 _shape_profile 从 j_params 读，故合并进去
    for i in range(n):
        jp = prof["j_params_list"][i]
        if geo["shape"][i] == "rounded_rect":
            jp["corner_frac"] = float(geo["corner_frac"][i])
            jp["W_over_L"] = float(geo["W_over_L"][i])

    # ---- 派生量（不独立采样）----
    lambda_L1 = np.array(
        [f3.lambda_london(mat["lambda_L1_0"][i], temp[i], mat["Tc"][i]) for i in range(n)]
    )
    lambda_L2 = np.array(
        [f3.lambda_london(mat["lambda_L2_0"][i], temp[i], mat["Tc"][i]) for i in range(n)]
    )
    d_eff = geo["L_j"] + lambda_L1 + lambda_L2
    l_over_w = geo["L_s"] / geo["W"]
    b_per_u = np.array(
        [
            f3.flux_per_u(
                float(geo["W"][i]), float(d_eff[i]), eta=float(eta[i]),
                screening=screening, l_over_w=float(l_over_w[i]),
            )
            for i in range(n)
        ]
    )

    # ---- 磁通网格：u 轴（固定 u）或 B 轴（固定 B，真实数据式）----
    if axis == "u":
        u_grid = np.linspace(float(cfg["grid"]["u_min"]), float(cfg["grid"]["u_max"]), n_points)
        b_grid = None
        u_all = np.tile(u_grid.astype(np.float32), (n, 1))
        b_all = (u_grid[None, :] * b_per_u[:, None]).astype(np.float32)
    else:
        b_grid = np.linspace(
            float(cfg["grid"]["B_min_mT"]) * 1e-3, float(cfg["grid"]["B_max_mT"]) * 1e-3, n_points
        )
        b_all = np.tile(b_grid.astype(np.float32), (n, 1))
        u_all = (b_grid[None, :] / b_per_u[:, None]).astype(np.float32)

    # ---- 自场判据（L4 不求解，只标记）----
    lam_j = np.array([ap.josephson_penetration(float(mat["j_c"][i]), float(d_eff[i])) for i in range(n)])
    ratio_self = geo["W"] / lam_j
    threshold = float(cfg.get("self_field", {}).get("flag_threshold", ap.SELF_FIELD_MAX_W_OVER_LAMBDA_J))
    self_flag = (ratio_self > threshold).astype(np.uint8)
    pearl = ap.pearl_length(lambda_L1, mat["d_sc"])
    ratio_pearl = pearl / np.minimum(geo["L_s"], geo["W"])
    ell = ap.clem_length(lambda_L1, mat["j_c"])
    ratio_ell = geo["W"] / ell
    n_dropped = 0

    # ---- 测量系统误差：cooldown 块共享 α、β ----
    noise_cfg = dict(cfg["noise"])
    alpha, beta_u, cooldown_id = draw_cooldowns(n, noise_cfg, rng)

    # ---- 可选：剔除自场不可忽略的样本（"不要全局打开"的落实）----
    if bool(cfg.get("self_field", {}).get("exclude", False)):
        keep = np.flatnonzero(self_flag == 0)
        n_dropped = int(n - keep.size)
        if keep.size < 4:
            raise ValueError("self_field.exclude=True 后样本太少，请放宽 j_c 先验或关闭剔除")
        n_orig = n
        geo = _subset(geo, keep, n_orig)
        prof = _subset(prof, keep, n_orig)
        mat = _subset(mat, keep, n_orig)
        temp, t_frac = temp[keep], t_frac[keep]
        c2, c3, eta = c2[keep], c3[keep], eta[keep]
        lambda_L1, lambda_L2, d_eff = lambda_L1[keep], lambda_L2[keep], d_eff[keep]
        l_over_w, b_per_u = l_over_w[keep], b_per_u[keep]
        u_all, b_all = u_all[keep], b_all[keep]
        ratio_self, self_flag, ratio_pearl, ratio_ell = (
            ratio_self[keep], self_flag[keep], ratio_pearl[keep], ratio_ell[keep],
        )
        alpha, beta_u, cooldown_id = alpha[keep], beta_u[keep], cooldown_id[keep]
        n = int(keep.size)
        if verbose:
            print(f"  [info] 剔除 W/λ_J > {threshold} 的样本 {n_dropped} 个，保留 {n}", flush=True)

    # ---- 逐样本正演 + 测量 ----
    ic_all = np.zeros((n, n_points), dtype=np.float32)
    clean_all = np.zeros((n, n_points), dtype=np.float32)
    rho_all = np.zeros((n, n_rho), dtype=np.float32)
    noise_all = np.zeros((n, len(MEASURE_PARAM_NAMES)), dtype=np.float32)

    t0 = time.perf_counter()
    for i in range(n):
        u_i = u_all[i].astype(np.float64)
        ic, rho, _ = f3.forward_sample_v3(
            geo["shape"][i],
            float(geo["W"][i]),
            prof["j_params_list"][i],
            u_i,
            d_eff=float(d_eff[i]),
            c2=float(c2[i]),
            c3=float(c3[i]),
            screening=screening,
            l_over_w=float(l_over_w[i]),
            n_rho=n_rho,
        )
        # 场标定 β 的单位：u 轴模式下 β 以 u 计；B 轴模式下换算成等量的场偏移
        beta_axis = float(beta_u[i]) * (2.0 * b_per_u[i] if axis == "b" else 1.0)
        ic_obs, nparams = measure_curve(
            ic,
            b_all[i].astype(np.float64) if axis == "b" else u_i,
            noise_cfg,
            rng,
            alpha=float(alpha[i]),
            beta_u=beta_axis,
        )
        clean_all[i] = ic
        ic_all[i] = ic_obs
        rho_all[i] = rho
        noise_all[i] = nparams
        if verbose and (i + 1) % 1000 == 0:
            print(f"  v3: {i + 1}/{n} ({time.perf_counter() - t0:.1f}s)", flush=True)
    elapsed = time.perf_counter() - t0

    # ---- 剖面不对称度（与 M8 summarize_reality 同一指标）----
    asym = np.linalg.norm(rho_all - rho_all[:, ::-1], axis=1) / np.maximum(
        np.linalg.norm(rho_all, axis=1), 1e-12
    )

    # ---- split（OOD 强制进 test）----
    ood = _ood_mask(cfg, geo, mat["material"])
    split = _split_v3(n, cfg, ood, rng)

    # ---- 采样充分性（混叠判据）----
    u_max_eff = float(np.max(np.abs(u_all.astype(np.float64))))
    points_per_period = float(n_points * 2.0 / u_max_eff) if u_max_eff > 0 else float("inf")
    if points_per_period < 8.0 and verbose:
        print(
            f"  [warn] points_per_period = {points_per_period:.1f} < 8："
            "曲线在节点附近欠采样，请减小 geometry.W_um 上限或增大 grid.n_points",
            flush=True,
        )

    # ---- 写 HDF5 ----
    material_ids = {name: i for i, name in enumerate(mat_names)}
    out_path = Path(cfg["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    compression = {"compression": "gzip", "compression_opts": 4}
    theta = np.stack([eta, d_eff, lambda_L1, lambda_L2, temp, c2, c3], axis=1).astype(np.float32)

    with h5py.File(out_path, "w") as f:
        f.create_dataset("u", data=u_all, **compression)
        f.create_dataset("B", data=b_all, **compression)
        f.create_dataset("Ic", data=ic_all, **compression)
        f.create_dataset("Ic_clean", data=clean_all, **compression)
        f.create_dataset("rho", data=rho_all, **compression)
        f.create_dataset("theta", data=theta, **compression)
        meta = f.create_group("meta")
        meta.create_dataset("shape_id", data=geo["shape_id"])
        meta.create_dataset("geom_id", data=geo["geom_id"])
        meta.create_dataset("W", data=geo["W"].astype(np.float32))
        meta.create_dataset("L_j", data=geo["L_j"].astype(np.float32))
        meta.create_dataset("L_s", data=geo["L_s"].astype(np.float32))
        meta.create_dataset("L_over_W", data=l_over_w.astype(np.float32))
        meta.create_dataset("corner_frac", data=geo["corner_frac"].astype(np.float32))
        meta.create_dataset("W_over_L", data=geo["W_over_L"].astype(np.float32))
        meta.create_dataset(
            "material_id",
            data=np.array([material_ids[m] for m in mat["material"]], dtype=np.uint8),
        )
        meta.create_dataset("d_sc", data=mat["d_sc"].astype(np.float32))
        meta.create_dataset("lambda_L1", data=lambda_L1.astype(np.float32))
        meta.create_dataset("lambda_L2", data=lambda_L2.astype(np.float32))
        meta.create_dataset("d_eff", data=d_eff.astype(np.float32))
        meta.create_dataset("eta", data=eta.astype(np.float32))
        meta.create_dataset("T", data=temp.astype(np.float32))
        meta.create_dataset("T_over_Tc", data=t_frac.astype(np.float32))
        meta.create_dataset("j_c", data=mat["j_c"].astype(np.float32))
        meta.create_dataset(
            "c_n", data=np.stack([np.ones(n), c2, c3], axis=1).astype(np.float32)
        )
        meta.create_dataset("j_family", data=prof["family"])
        meta.create_dataset("j_params", data=prof["j_params_matrix"])
        meta.create_dataset("slope", data=prof["slope"].astype(np.float32))
        meta.create_dataset("asym", data=asym.astype(np.float32))
        meta.create_dataset("ratio_pearl", data=ratio_pearl.astype(np.float32))
        meta.create_dataset("ratio_self_field", data=ratio_self.astype(np.float32))
        meta.create_dataset("ratio_ell", data=ratio_ell.astype(np.float32))
        meta.create_dataset("self_field_flag", data=self_flag)
        meta.create_dataset("b_per_u_T", data=b_per_u.astype(np.float32))
        meta.create_dataset("noise_params", data=noise_all)
        meta.create_dataset("cooldown_id", data=cooldown_id)
        meta.create_dataset("split", data=split)
        meta.create_dataset("ood", data=ood)
        f.attrs.update(
            version=str(cfg.get("version", _DATASET_VERSION)),
            seed=seed,
            git_hash=_git_hash(),
            forward_model=f"v3(screening={screening},eta={eta_model})",
            axis=axis,
            n_samples=n,
            u_grid_spec=(
                f"linspace({cfg['grid']['u_min']},{cfg['grid']['u_max']},{n_points})"
                if axis == "u"
                else f"B/u per-sample via b_per_u_T; B=linspace("
                f"{cfg['grid']['B_min_mT']},{cfg['grid']['B_max_mT']},{n_points}) mT"
            ),
            B_grid_spec=(
                "per-sample u*b_per_u_T" if axis == "u"
                else f"linspace({cfg['grid']['B_min_mT']},{cfg['grid']['B_max_mT']},{n_points}) mT"
            ),
            rho_grid_spec=f"linspace(-0.5,0.5,{n_rho})",
            theta_names=",".join(THETA_NAMES),
            measure_layout=",".join(MEASURE_PARAM_NAMES),
            material_names=",".join(mat_names),
            j_params_layout=(
                "linear:[K,a1,b1,..,a8,b8];fourier:[K,a1,b1,..,a8,b8];"
                "gmm:[M,A1..A4,m1..m4,s1..s4,0,0,0,0]"
            ),
            parameter_prior=str(Path(cfg.get("_config_path", "configs/dataset_v3.yaml"))),
            points_per_period=points_per_period,
            self_field_excluded=n_dropped,
            d_eff_note=(
                "d_eff = L_j + lambda_L1(T) + lambda_L2(T)（垂直膜面场，M8 定案）；"
                "由材料算出，不独立采样。b_per_u_T = Φ0/(η·W·d_eff) 给出绝对 B 轴。"
            ),
            shape_note=(
                "meta/shape_id 是模型输入用的版图类别（rounded_rect→0）；"
                "meta/geom_id 是几何真值（4=rounded_rect）"
            ),
            screening_note=(
                "screening='none' 时图案只依赖 η·W·d_eff，故 η 与 d_eff 单曲线不可辨识；"
                "screening='clem' 时 d_eff 不进入图案（见 reports/M9_physics_v3.md）"
            ),
            self_field_note=(
                "self_field_flag=1 表示 W/λ_J > 阈值：L4（sine-Gordon）本轮未实现，"
                "这类样本不要用于 headline（PLAN_v3 §3.1 把 L4 标为可选）"
            ),
            generation_seconds=round(elapsed, 2),
        )
    return str(out_path)


# ---------------------------------------------------------------------------
# QC
# ---------------------------------------------------------------------------
def summarize_v3(path: str) -> dict[str, Any]:
    """数值摘要（供 QC 报告与脚本输出）。"""
    p = Path(path)
    with h5py.File(p, "r") as f:
        ic = f["Ic"][:]
        clean = f["Ic_clean"][:]
        rho = f["rho"][:]
        meta = f["meta"]
        split = meta["split"][:]
        ood = meta["ood"][:]
        mat = meta["material_id"][:]
        w_um = meta["W"][:] * 1e6
        r_pearl = meta["ratio_pearl"][:]
        r_self = meta["ratio_self_field"][:]
        r_ell = meta["ratio_ell"][:]
        flag = meta["self_field_flag"][:]
        asym = meta["asym"][:]
        eta = meta["eta"][:]
        d_eff_nm = meta["d_eff"][:] * 1e9
        t_frac = meta["T_over_Tc"][:]
        c_n = meta["c_n"][:]
        b_per_u = meta["b_per_u_T"][:]
        attrs = dict(f.attrs)

    v = np.linspace(-0.5, 0.5, rho.shape[1])
    wq = trapz_weights(v)
    return {
        "path": str(p.resolve()),
        "file_mb": round(p.stat().st_size / 1e6, 2),
        "version": str(attrs.get("version")),
        "forward_model": str(attrs.get("forward_model")),
        "axis": str(attrs.get("axis")),
        "n_samples": int(ic.shape[0]),
        "split": {"train": int((split == 0).sum()), "val": int((split == 1).sum()), "test": int((split == 2).sum())},
        "ood": int(ood.sum()),
        "materials": {str(int(k)): int((mat == k).sum()) for k in np.unique(mat)},
        "W_um": [round(float(w_um.min()), 3), round(float(np.median(w_um)), 3), round(float(w_um.max()), 3)],
        "d_eff_nm_median": round(float(np.median(d_eff_nm)), 1),
        "eta_median": round(float(np.median(eta)), 3),
        "T_over_Tc_range": [round(float(t_frac.min()), 3), round(float(t_frac.max()), 3)],
        "c2_abs_median": round(float(np.median(np.abs(c_n[:, 1]))), 4),
        "c3_abs_median": round(float(np.median(np.abs(c_n[:, 2]))), 4),
        "min_Ic": float(ic.min()),
        "min_Ic_clean": float(clean.min()),
        "max_abs_rho_integral_error": float(np.max(np.abs(rho @ wq - 1.0))),
        "asymmetry_median": round(float(np.median(asym)), 4),
        "asymmetry_p90": round(float(np.percentile(asym, 90)), 4),
        "b_per_u_T_median_mT": round(float(np.median(b_per_u) * 1e3), 5),
        "applicability": {
            "pearl_min_ratio_median": round(float(np.median(r_pearl)), 4),
            "pearl_frac_weak_screening": round(float(np.mean(r_pearl >= ap.CLEM_WEAK_SCREENING_MIN)), 4),
            "self_field_median": round(float(np.median(r_self)), 3),
            "self_field_frac_flagged": round(float(np.mean(flag)), 4),
            "ell_median": round(float(np.median(r_ell)), 3),
            "ell_frac_ok": round(float(np.mean(r_ell <= ap.ORDER_PARAMETER_MAX_W_OVER_ELL)), 4),
        },
        "points_per_period": round(float(attrs.get("points_per_period", -1.0)), 2),
        "generation_seconds": float(attrs.get("generation_seconds", -1.0)),
    }


def v3_prior_summary(cfg: dict[str, Any], n: int = 4000, seed: int = 0) -> dict[str, Any]:
    """只跑先验 + 适用域，不生成曲线：给报告用的分布/适用域统计（快，~0.1 s）。

    用途：回答"这个先验里的器件有多少落在 v1/v2 的适用域内"——
    M8 只算了具体器件，这里给**先验级**的结论。
    """
    rng = np.random.default_rng(seed)
    registry = load_registry(cfg["materials"]["registry"])
    priors = material_priors(registry)
    geo = sample_geometry(n, cfg["geometry"], rng)
    mat = _sample_materials(n, cfg["materials"], priors, rng)
    temp, t_frac = _sample_temperature(n, cfg["temperature"], mat["Tc"], rng)
    eta = _draw(rng, n, cfg["flux_focusing"]["eta"], "eta")
    lambda_L1 = np.array([f3.lambda_london(mat["lambda_L1_0"][i], temp[i], mat["Tc"][i]) for i in range(n)])
    lambda_L2 = np.array([f3.lambda_london(mat["lambda_L2_0"][i], temp[i], mat["Tc"][i]) for i in range(n)])
    d_eff = geo["L_j"] + lambda_L1 + lambda_L2
    lam_j = np.array([ap.josephson_penetration(float(mat["j_c"][i]), float(d_eff[i])) for i in range(n)])
    pearl = ap.pearl_length(lambda_L1, mat["d_sc"])
    ell = ap.clem_length(lambda_L1, mat["j_c"])
    r_pearl = pearl / np.minimum(geo["L_s"], geo["W"])
    r_self = geo["W"] / lam_j
    r_ell = geo["W"] / ell
    b_per_u = np.array([
        f3.flux_per_u(float(geo["W"][i]), float(d_eff[i]), eta=float(eta[i]))
        for i in range(n)
    ])
    return {
        "n": int(n),
        "ratio_pearl": {
            "median": float(np.median(r_pearl)),
            "p05": float(np.percentile(r_pearl, 5)),
            "p95": float(np.percentile(r_pearl, 95)),
            "frac_weak_screening": float(np.mean(r_pearl >= ap.CLEM_WEAK_SCREENING_MIN)),
            "frac_marginal": float(np.mean((r_pearl >= ap.CLEM_MARGINAL_MIN) & (r_pearl < ap.CLEM_WEAK_SCREENING_MIN))),
            "frac_strong": float(np.mean(r_pearl < ap.CLEM_MARGINAL_MIN)),
        },
        "ratio_self_field": {
            "median": float(np.median(r_self)),
            "p95": float(np.percentile(r_self, 95)),
            "frac_flagged": float(np.mean(r_self > ap.SELF_FIELD_MAX_W_OVER_LAMBDA_J)),
        },
        "ratio_ell": {
            "median": float(np.median(r_ell)),
            "frac_ok": float(np.mean(r_ell <= ap.ORDER_PARAMETER_MAX_W_OVER_ELL)),
        },
        "W_um": {
            "p05": float(np.percentile(geo["W"] * 1e6, 5)),
            "median": float(np.median(geo["W"] * 1e6)),
            "p95": float(np.percentile(geo["W"] * 1e6, 95)),
        },
        "d_eff_nm": {
            "p05": float(np.percentile(d_eff * 1e9, 5)),
            "median": float(np.median(d_eff * 1e9)),
            "p95": float(np.percentile(d_eff * 1e9, 95)),
        },
        "eta": {"median": float(np.median(eta)), "p95": float(np.percentile(eta, 95))},
        "b_per_u_T": {
            "p05_mT": float(np.percentile(b_per_u * 1e3, 5)),
            "median_mT": float(np.median(b_per_u * 1e3)),
            "p95_mT": float(np.percentile(b_per_u * 1e3, 95)),
        },
        "T_over_Tc": {"min": float(t_frac.min()), "median": float(np.median(t_frac)), "max": float(t_frac.max())},
        "material_counts": {k: int(v) for k, v in zip(*np.unique(mat["material"], return_counts=True))},
    }
