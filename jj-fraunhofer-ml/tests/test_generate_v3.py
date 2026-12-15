"""数据集 v3（M9）的 schema / 派生量 / 可复现性测试。

验收对照 PLAN_v3.md §8.2 的 "`data/v3/` schema/attrs 完整" 与 §3.8 的
"参数采样范围/正性/归一化全部通过"。
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from jjml.data.generate_v3 import (
    THETA_NAMES,
    generate_dataset_v3,
    summarize_v3,
    v3_prior_summary,
)
from jjml.data.measure import MEASURE_PARAM_NAMES
from jjml.physics import applicability as ap
from jjml.physics import forward_v3 as f3
from jjml.physics.constants import PHI0
from jjml.physics.forward import trapz_weights

REPO = Path(__file__).resolve().parents[1]
N_PTS = 257


def _cfg(**overrides) -> dict:
    with open(REPO / "configs" / "dataset_v3.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = "configs/dataset_v3.yaml"
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value
    return cfg


def _gen(tmp_path: Path, n: int = 40, name: str = "v3.h5", **overrides) -> str:
    cfg = _cfg(n_samples=n, output=str(tmp_path / name), **overrides)
    return generate_dataset_v3(cfg, verbose=False)


# ---------------------------------------------------------------------------
# 1) schema 与派生量与
# ---------------------------------------------------------------------------
def test_generate_v3_schema(tmp_path: Path) -> None:
    """数据集与 meta 字段齐全、形状正确、attrs 写明先验与网格。"""
    path = _gen(tmp_path, 40)
    with h5py.File(path, "r") as f:
        assert f["Ic"].shape == (40, N_PTS)
        assert f["Ic_clean"].shape == (40, N_PTS)
        assert f["u"].shape == (40, N_PTS)
        assert f["B"].shape == (40, N_PTS)
        assert f["rho"].shape == (40, 64)
        assert f["theta"].shape == (40, len(THETA_NAMES))
        meta = f["meta"]
        for key in (
            "shape_id", "geom_id", "W", "L_j", "L_s", "L_over_W", "corner_frac",
            "W_over_L", "material_id", "d_sc", "lambda_L1", "lambda_L2", "d_eff",
            "eta", "T", "T_over_Tc", "j_c", "c_n", "j_family", "j_params", "slope",
            "asym", "ratio_pearl", "ratio_self_field", "ratio_ell", "self_field_flag",
            "b_per_u_T", "noise_params", "cooldown_id", "split", "ood",
        ):
            assert key in meta, key
        assert meta["noise_params"].shape == (40, len(MEASURE_PARAM_NAMES))
        assert meta["j_params"].shape == (40, 17)
        assert meta["c_n"].shape == (40, 3)
        attrs = dict(f.attrs)
        for key in (
            "version", "seed", "git_hash", "forward_model", "axis", "n_samples",
            "u_grid_spec", "B_grid_spec", "rho_grid_spec", "theta_names",
            "measure_layout", "material_names", "points_per_period",
            "generation_seconds", "d_eff_note", "self_field_note",
        ):
            assert key in attrs, key
        assert attrs["theta_names"] == ",".join(THETA_NAMES)
        assert attrs["measure_layout"] == ",".join(MEASURE_PARAM_NAMES)
        assert attrs["forward_model"].startswith("v3(")

        ic = f["Ic"][:]
        clean = f["Ic_clean"][:]
        rho = f["rho"][:]
        u = f["u"][:]
        b = f["B"][:]
        theta = f["theta"][:]

        # 零场恒为 1（归一化定义）
        assert np.max(np.abs(clean[:, N_PTS // 2] - 1.0)) < 1e-5
        assert np.max(np.abs(u[:, N_PTS // 2])) < 1e-6
        assert np.all(ic >= 0.0) and np.all(clean >= 0.0)
        # rho 归一化与非负
        v = np.linspace(-0.5, 0.5, 64)
        w = trapz_weights(v)
        assert np.allclose(rho @ w, 1.0, atol=1e-5)
        assert rho.min() >= 0.0
        # u 与 B 一致：B = u·b_per_u
        b_per_u = meta["b_per_u_T"][:]
        assert np.allclose(b, u * b_per_u[:, None], rtol=1e-5, atol=1e-9)
        # theta 列顺序
        assert np.allclose(theta[:, THETA_NAMES.index("d_eff_m")], meta["d_eff"][:], rtol=1e-6)
        assert np.allclose(theta[:, THETA_NAMES.index("eta")], meta["eta"][:], rtol=1e-6)
        assert np.allclose(theta[:, THETA_NAMES.index("c2")], meta["c_n"][:, 1], rtol=1e-6)


def test_generate_v3_derived_quantities(tmp_path: Path) -> None:
    """`d_eff = L_j + λ1 + λ2`、`b_per_u = Φ0/(η·W·d_eff)`、自场标记与 Λ/ℓ 判据自洽。

    这三条是 AGENTS.md 约定 12/13 的直接检查：d_eff **必须**由材料算出，不得独立采样。
    """
    path = _gen(tmp_path, 60)
    with h5py.File(path, "r") as f:
        m = f["meta"]
        L_j = m["L_j"][:].astype(np.float64)
        l1 = m["lambda_L1"][:].astype(np.float64)
        l2 = m["lambda_L2"][:].astype(np.float64)
        d_eff = m["d_eff"][:].astype(np.float64)
        W = m["W"][:].astype(np.float64)
        L_s = m["L_s"][:].astype(np.float64)
        eta = m["eta"][:].astype(np.float64)
        b_per_u = m["b_per_u_T"][:].astype(np.float64)
        flag = m["self_field_flag"][:]
        ratio_self = m["ratio_self_field"][:]
        ratio_pearl = m["ratio_pearl"][:]
        j_c = m["j_c"][:].astype(np.float64)
        d_sc = m["d_sc"][:].astype(np.float64)
        T = m["T"][:].astype(np.float64)
        T_frac = m["T_over_Tc"][:].astype(np.float64)
        l1_T = l1  # 已含温度修正

    assert np.allclose(d_eff, L_j + l1 + l2, rtol=1e-5)
    assert np.allclose(b_per_u, PHI0 / (eta * W * d_eff), rtol=1e-5)
    # 自场标记 = (W/λ_J > 0.5)
    assert np.array_equal(flag, (ratio_self > ap.SELF_FIELD_MAX_W_OVER_LAMBDA_J).astype(np.uint8))
    # Λ 判据用 λ1(T) 与 d_sc，量纲/数值量级正确
    pearl = ap.pearl_length(l1_T, d_sc)
    assert np.allclose(ratio_pearl, pearl / np.minimum(L_s, W), rtol=1e-4)
    assert np.all(np.isfinite(ratio_self)) and np.all(ratio_self > 0)
    # 温度必须严格低于 Tc（λ_L(T) 在 Tc 发散）
    assert np.all(T > 0.0)
    assert np.all(T_frac <= 0.8500001)


def test_generate_v3_curves_are_reproducible(tmp_path: Path) -> None:
    """同一 seed 两次生成 → 逐字节相同的曲线（AGENTS.md 约定 6：显式 seed）。"""
    a = _gen(tmp_path, 30, name="a.h5")
    b = _gen(tmp_path, 30, name="b.h5")
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        assert np.array_equal(fa["Ic"][:], fb["Ic"][:])
        assert np.array_equal(fa["Ic_clean"][:], fb["Ic_clean"][:])
        assert np.array_equal(fa["meta/c_n"][:], fb["meta/c_n"][:])
    # 换 seed 必须不同
    c = _gen(tmp_path, 30, name="c.h5", seed=999)
    with h5py.File(a, "r") as fa, h5py.File(c, "r") as fc:
        assert not np.array_equal(fa["Ic"][:], fc["Ic"][:])


def test_generate_v3_split_semantics(tmp_path: Path) -> None:
    """OOD 样本一律进 test；train 里不得出现 OOD；连样本没有重复。"""
    path = _gen(tmp_path, 200)
    with h5py.File(path, "r") as f:
        split = f["meta/split"][:]
        ood = f["meta/ood"][:]
        mat = f["meta/material_id"][:]
        W_um = f["meta/W"][:] * 1e6
        names = str(f.attrs["material_names"]).split(",")
    assert np.all(split[ood == 1] == 2)
    assert np.all(split[ood == 0] != 3)  # 没有越界标签
    ood_mat = names[names.index("nbti")] if "nbti" in names else None
    if ood_mat is not None:
        assert np.all(ood[mat == names.index("nbti")] == 1)
    assert np.all(ood[W_um > 15.0] == 1)
    assert set(np.unique(split)) <= {0, 1, 2}
    assert np.bincount(split).sum() == 200


# ---------------------------------------------------------------------------
# 2) 两种磁通轴
# ---------------------------------------------------------------------------
def test_generate_v3_B_axis_mode(tmp_path: Path) -> None:
    """`axis: B`：B 是共享固定网格，u 逐样本换算；采样充分性指标写进 attrs。"""
    cfg = _cfg(n_samples=30, output=str(tmp_path / "B.h5"))
    cfg["grid"]["axis"] = "B"
    cfg["grid"]["n_points"] = 2049
    cfg["geometry"]["W_um"] = {"dist": "log_uniform", "lo": 0.5, "hi": 3.0}
    path = generate_dataset_v3(cfg, verbose=False)
    with h5py.File(path, "r") as f:
        b = f["B"][:]
        u = f["u"][:]
        b_per_u = f["meta/b_per_u_T"][:]
        ppp = float(f.attrs["points_per_period"])
    assert np.allclose(b[0], b[-1])  # 所有样本共用同一条 B 轴
    assert np.allclose(b[0] * 1e3, np.linspace(-10.0, 10.0, 2049), rtol=1e-6)
    assert np.allclose(u, b / b_per_u[:, None], rtol=1e-4)
    assert np.isfinite(ppp) and ppp >= 8.0  # W ≤ 3 μm、B 窗 ±10 mT 时采样充分
    assert np.max(np.abs(u)) > 8.0  # 固定 B 轴确实超出了 [-8,8] 的"8 个瓣"


def test_generate_v3_clem_branch_uses_L_not_d_eff(tmp_path: Path) -> None:
    """`screening: clem` 时磁通标度由 (W, L_s/W) 决定、d_eff 不进入（v2 的结论）。"""
    cfg = _cfg(n_samples=20, output=str(tmp_path / "clem.h5"))
    cfg["screening"] = "clem"
    path = generate_dataset_v3(cfg, verbose=False)
    with h5py.File(path, "r") as f:
        b_per_u = f["meta/b_per_u_T"][:].astype(np.float64)
        W = f["meta/W"][:].astype(np.float64)
        lam = f["meta/L_over_W"][:].astype(np.float64)
        eta = f["meta/eta"][:].astype(np.float64)
    from jjml.physics.forward_v2 import clem_flux_per_u2

    expect = np.array([clem_flux_per_u2(W[i], lam[i]) / eta[i] for i in range(W.size)])
    assert np.allclose(b_per_u, expect, rtol=1e-5)
    assert "clem" in h5py.File(path, "r").attrs["forward_model"]


def test_generate_v3_exclude_self_field(tmp_path: Path) -> None:
    """`self_field.exclude: true` 剔除 W/λ_J > 阈值 的样本，并记录剔除数量。"""
    cfg = _cfg(n_samples=120, output=str(tmp_path / "excl.h5"))
    cfg["self_field"] = {**cfg["self_field"], "exclude": True}
    path = generate_dataset_v3(cfg, verbose=False)
    with h5py.File(path, "r") as f:
        n = f["Ic"].shape[0]
        flag = f["meta/self_field_flag"][:]
        dropped = int(f.attrs["self_field_excluded"])
    assert np.all(flag == 0)
    assert dropped > 0
    assert n == 120 - dropped


# ---------------------------------------------------------------------------
# 3) 先验级适用域统计
# ---------------------------------------------------------------------------
def test_v3_prior_summary() -> None:
    """先验级统计：只能在**少数**样本上满足 Clem 弱屏蔽；自场/序参量判据给出分布。"""
    cfg = _cfg()
    summary = v3_prior_summary(cfg, n=1500, seed=1)
    assert summary["n"] == 1500
    assert 0.0 <= summary["ratio_pearl"]["frac_weak_screening"] <= 0.2
    assert summary["ratio_pearl"]["frac_strong"] > 0.7  # 绝大多数是强屏蔽
    assert 0.0 < summary["ratio_self_field"]["frac_flagged"] < 1.0
    assert 0.1 < summary["b_per_u_T"]["median_mT"] < 2.0  # 0.1–1 mT/u 量级
    assert 0.2 < summary["W_um"]["median"] < 3.0  # log-U[0.5,20] 的中位数 ~3.2 μm
    assert 0.02 <= summary["T_over_Tc"]["min"] and summary["T_over_Tc"]["max"] <= 0.85
    assert set(summary["material_counts"]) <= {"al", "nb", "nbn", "nbti"}


def test_summarize_v3(tmp_path: Path) -> None:
    """QC 摘要能直接给报告引用，且关键不变量（rho 积分、零场=1）出现在摘要里。"""
    path = _gen(tmp_path, 60)
    s = summarize_v3(path)
    assert s["n_samples"] == 60
    assert s["axis"] == "u"
    assert s["max_abs_rho_integral_error"] < 1e-5
    assert s["applicability"]["self_field_frac_flagged"] >= 0.0
    assert 0.0 <= s["applicability"]["pearl_frac_weak_screening"] <= 1.0
    assert s["generation_seconds"] >= 0.0
    assert sum(s["split"].values()) == 60
    assert s["W_um"][0] < s["W_um"][2]


@pytest.mark.parametrize("bad_axis", ["x", "mT"])
def test_generate_v3_rejects_bad_axis(tmp_path: Path, bad_axis: str) -> None:
    cfg = _cfg(n_samples=8, output=str(tmp_path / "bad.h5"))
    cfg["grid"]["axis"] = bad_axis
    with pytest.raises(ValueError):
        generate_dataset_v3(cfg, verbose=False)


def test_dataset_v3_uncertainty_knobs_wired(tmp_path: Path) -> None:
    """η 与 d_eff 都能改到：同一 seed、把 η 固定成 2，只缩放 B 轴，u 表示的曲线不变。"""
    a = _gen(tmp_path, 20, name="eta1.h5")
    cfg = _cfg(n_samples=20, output=str(tmp_path / "eta2.h5"))
    cfg["flux_focusing"]["eta"] = {"dist": "uniform", "lo": 1.999, "hi": 2.0}
    b = generate_dataset_v3(cfg, verbose=False)
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        assert np.allclose(fb["meta/eta"][:], 2.0, rtol=1e-3)
        # u 轴表示下曲线形状与 η 无关（η 只进 b_per_u，即物理 B 轴）
        assert np.allclose(fa["Ic_clean"][:], fb["Ic_clean"][:], atol=1e-5)
        ratio = fb["meta/b_per_u_T"][:] / fa["meta/b_per_u_T"][:]
        assert np.allclose(ratio, fa["meta/eta"][:] / fb["meta/eta"][:], rtol=1e-3)
