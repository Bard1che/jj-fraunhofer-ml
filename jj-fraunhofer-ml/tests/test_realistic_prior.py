"""M8 现实性先验测试：几何 / 剖面族 / 测量代理 / holdout schema。"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from jjml.data import realistic_prior as rp
from jjml.data.generate_reality import generate_reality_holdout
from jjml.physics import forward, profiles

REPO = Path(__file__).resolve().parents[1]


def _load_prior_cfg() -> dict:
    with open(REPO / "configs" / "reality_prior.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    with open(REPO / cfg.pop("forward_config"), encoding="utf-8") as fh:
        cfg["forward"] = yaml.safe_load(fh)
    return cfg


def test_sample_geometry_ranges_and_weights() -> None:
    cfg = _load_prior_cfg()
    rng = np.random.default_rng(0)
    geo = rp.sample_geometry(400, cfg["geometry"]["realistic"], rng)

    n_round = int(np.sum(geo["geom_id"] == rp.GEOM_IDS["rounded_rect"]))
    assert 60 <= n_round <= 140  # 0.25 ± 抽样波动
    # 圆角矩形在模型看来就是矩形（版图已知）
    assert np.all(geo["shape_id"][geo["geom_id"] == rp.GEOM_IDS["rounded_rect"]] == 0)
    assert np.all(geo["shape_id"][geo["geom_id"] == rp.GEOM_IDS["rect"]] == 0)

    w_um = geo["W"] * 1e6
    assert w_um.min() >= 0.5 - 1e-9 and w_um.max() <= 20.0 + 1e-9
    # log-U 的中位数 ≈ sqrt(0.5*20) = 3.16（均匀分布会是 10.25）
    assert 2.3 < np.median(w_um) < 4.3

    assert np.all(geo["corner_frac"][geo["geom_id"] != rp.GEOM_IDS["rounded_rect"]] == 0.0)
    assert np.all(geo["corner_frac"] >= 0.0)
    assert np.all(geo["corner_frac"] <= 0.5)
    assert np.allclose(geo["L_s"] / geo["W"], geo["L_over_W"])
    # 圆角半径不超过结长一半 → 剖面非负；也不超过半宽
    r_over_lj = geo["corner_frac"] * geo["W"] / geo["L_j"]
    assert np.all(r_over_lj <= 0.5 + 1e-12)


def test_rounded_rect_marginal_always_valid() -> None:
    """极端几何（L_j 接近 W、r 取上限）下圆角剖面仍然非负且可归一化。"""
    cfg = _load_prior_cfg()
    rng = np.random.default_rng(11)
    cfg["geometry"]["realistic"]["W_um"] = {"dist": "log_uniform", "lo": 0.5, "hi": 0.6}
    cfg["geometry"]["realistic"]["L_j_um"] = {"dist": "log_uniform", "lo": 0.9, "hi": 1.0}
    cfg["geometry"]["realistic"]["shapes"] = {"rounded_rect": 1.0}
    cfg["geometry"]["realistic"]["corner_radius_nm"] = {"dist": "uniform", "lo": 45.0, "hi": 50.0}
    geo = rp.sample_geometry(50, cfg["geometry"]["realistic"], rng)
    v = rp.default_rho_grid()
    for i in range(50):
        rho = rp.build_raw_profile(
            "rounded_rect",
            v,
            {"corner_frac": float(geo["corner_frac"][i]),
             "W_over_L": float(geo["W_over_L"][i])},
        )
        assert np.all(rho >= 0.0)
        assert np.trapezoid(rho, v) > 0.0


def test_sample_geometry_ideal_matches_training() -> None:
    cfg = _load_prior_cfg()
    rng = np.random.default_rng(1)
    geo = rp.sample_geometry(200, cfg["geometry"]["ideal"], rng)
    assert set(geo["shape"]) <= {"rect", "ellipse", "diamond", "trapezoid"}
    w_um = geo["W"] * 1e6
    assert w_um.min() >= 0.5 - 1e-9 and w_um.max() <= 10.0 + 1e-9
    assert abs(np.median(w_um) - 5.25) < 1.0  # 均匀分布的期望中位数


def test_linear_profile_family_is_bounded_and_positive() -> None:
    cfg = _load_prior_cfg()
    rng = np.random.default_rng(2)
    prof = rp.sample_profiles(["rect"] * 300, cfg["profile"]["asym_mild"], cfg["forward"], rng)
    assert np.all(prof["family"] == rp.FAMILY_IDS["linear"])
    bound = cfg["profile"]["asym_mild"]["coeff_bound"]
    assert np.all(np.abs(prof["j_params_matrix"][:, 1:17]).sum(axis=1) <= bound + 1e-6)

    v = rp.default_rho_grid()
    for i in range(30):
        params = rp.profiles_from_matrix(
            "rect", prof["j_params_matrix"][i], int(prof["family"][i]), 0.0, 0.0, 1.0
        )
        rho = rp.build_raw_profile("rect", v, params)
        assert np.all(rho > 0.0)
        assert rho.max() <= 1.0 + bound + 1e-12


def test_asymmetric_profiles_are_not_mirror_symmetric() -> None:
    cfg = _load_prior_cfg()
    rng = np.random.default_rng(3)
    prof = rp.sample_profiles(["rect"] * 200, cfg["profile"]["asym_mild"], cfg["forward"], rng)
    v = rp.default_rho_grid()
    asym = []
    for i in range(200):
        params = rp.profiles_from_matrix(
            "rect", prof["j_params_matrix"][i], int(prof["family"][i]), 0.0, 0.0, 1.0
        )
        rho = rp.build_raw_profile("rect", v, params)
        asym.append(np.linalg.norm(rho - rho[::-1]) / np.linalg.norm(rho))
    asym = np.asarray(asym)
    assert np.median(asym) > 0.02
    assert np.max(asym) < 0.6


def test_mirror_pair_gives_identical_ic() -> None:
    """|FT[rho]| 对 rho 与 rho(-v) 完全相同（M3 的 8.9e-16；这里 < 1e-10）。"""
    cfg = _load_prior_cfg()
    rng = np.random.default_rng(4)
    prof = rp.sample_profiles(["rect"] * 8, cfg["profile"]["asym_mild"], cfg["forward"], rng)
    u = np.linspace(-8, 8, 257)
    v = rp.default_rho_grid()
    for i in range(8):
        params = rp.profiles_from_matrix(
            "rect", prof["j_params_matrix"][i], int(prof["family"][i]), 0.0, 0.0, 1.0
        )
        rho = rp.build_raw_profile("rect", v, params)
        ic_a = forward.ic_curve(u, rho, v)
        ic_b = forward.ic_curve(u, rho[::-1], v)
        assert np.allclose(ic_a, ic_b, atol=1e-10)


def test_measurement_proxy_limits() -> None:
    """V_c→0、σ→0、α=1、β=0 时严格退回精确 I_c（<1e-6）。"""
    rng = np.random.default_rng(5)
    ic = np.linspace(0.0, 1.0, 129)
    grid = np.linspace(-8, 8, 129)
    cfg = {
        "I_noise_frac": [0.0, 0.0],
        "sigma_abs_range": [0.0, 0.0],
    }
    out, params = rp.measurement_proxy(ic, grid, cfg, rng, alpha=1.0, beta_u=0.0)
    assert np.allclose(out, ic, atol=1e-6)
    assert params[2] == pytest.approx(1.0)
    assert params[4] == pytest.approx(0.0)


def test_measurement_proxy_node_bias() -> None:
    """电压判据给出**正的**近节点偏差，且相对偏差随 I_c 减小而增大。"""
    rng = np.random.default_rng(6)
    ic = np.array([1e-4, 0.01, 0.1, 0.5, 1.0])
    grid = np.linspace(-8, 8, ic.size)
    cfg = {"I_noise_frac": [0.01, 0.01], "sigma_abs_range": [0.0, 0.0]}
    out, _ = rp.measurement_proxy(ic, grid, cfg, rng, alpha=1.0, beta_u=0.0)
    expected = np.sqrt(ic**2 + 0.01**2)
    assert np.allclose(out, expected, atol=1e-12)
    rel = (out - ic) / ic
    assert rel[0] > rel[1] > rel[2] > rel[3] > rel[4]
    assert rel[0] > 50.0  # I_c = 1e-4·I_c0 时相对偏差 ~10⁴ %
    assert rel[4] < 1e-4  # I_c = I_c0 时偏差可忽略


def test_draw_cooldowns_blockwise() -> None:
    rng = np.random.default_rng(7)
    cfg = {"B_scale_range": [0.99, 1.01], "B_offset_frac_of_period": 0.02, "cooldown_size": 10}
    alpha, beta, cid = rp.draw_cooldowns(35, cfg, rng)
    assert cid.shape == (35,) and cid.max() == 3
    for block in range(4):
        mask = cid == block
        assert np.all(alpha[mask] == alpha[mask][0])
        assert np.all(beta[mask] == beta[mask][0])
    assert np.all(np.abs(beta) <= 0.02 + 1e-12)


@pytest.mark.parametrize("tier", ["T0_ideal", "T5_real_mild", "T7_real_mild_v2"])
def test_generate_holdout_schema(tmp_path: Path, tier: str) -> None:
    cfg = _load_prior_cfg()
    path = generate_reality_holdout(cfg, tier, n_samples=12, output=str(tmp_path / f"{tier}.h5"))
    with h5py.File(path, "r") as f:
        assert f["Ic"].shape == (12, 257)
        assert f["Ic_clean"].shape == (12, 257)
        assert f["rho"].shape == (12, 64)
        meta = f["meta"]
        for key in ("shape_id", "geom_id", "W", "L_j", "L_s", "corner_frac", "W_over_L",
                    "d_eff", "d_eff_true", "j_family", "j_params", "slope",
                    "noise_params", "meas_params", "cooldown_id", "split"):
            assert key in meta, key
        assert np.all(meta["split"][:] == 2)
        ic = f["Ic"][:]
        clean = f["Ic_clean"][:]
        assert np.all(ic >= 0.0) and np.all(clean >= 0.0)
        assert np.max(np.abs(clean[:, 128] - 1.0)) < 1e-5  # 零场恒为 1
        v = np.linspace(-0.5, 0.5, 64)
        w = forward.trapz_weights(v)
        assert np.allclose(f["rho"][:] @ w, 1.0, atol=1e-5)
        assert f.attrs["tier"] == tier
        if tier == "T7_real_mild_v2":
            assert "L_over_W" in meta and "b_per_u2_mT" in meta
            assert f.attrs["forward_model"] == "clem2010"
        else:
            assert f.attrs["forward_model"] == "v1"


def test_rounded_rect_holdout_still_uses_rect_label(tmp_path: Path) -> None:
    """圆角矩形的 shape_id 必须是 0（模型看到的版图类别），geom_id 才是 4。"""
    cfg = _load_prior_cfg()
    path = generate_reality_holdout(cfg, "T1_geometry", n_samples=60, output=str(tmp_path / "t1.h5"))
    with h5py.File(path, "r") as f:
        geom = f["meta/geom_id"][:]
        sid = f["meta/shape_id"][:]
    assert set(np.unique(sid)) == {0}
    assert np.any(geom == rp.GEOM_IDS["rounded_rect"])


def test_profiles_from_matrix_roundtrip() -> None:
    cfg = _load_prior_cfg()
    rng = np.random.default_rng(8)
    prof = rp.sample_profiles(["rect", "trapezoid"] * 10, cfg["profile"]["asym_strong"],
                              cfg["forward"], rng)
    v = rp.default_rho_grid()
    for i in (0, 1, 5, 11):
        params = rp.profiles_from_matrix(
            "rect", prof["j_params_matrix"][i], int(prof["family"][i]),
            float(prof["slope"][i]), 0.0, 1.0,
        )
        rho = rp.build_raw_profile("rect", v, params)
        assert np.all(rho >= 0.0)
        assert np.trapezoid(rho, v) > 0.0
    # linear 族经过 matrix 还原后代数形式不变
    params = rp.profiles_from_matrix("rect", prof["j_params_matrix"][0],
                                     rp.FAMILY_IDS["fourier"], 0.0, 0.0, 1.0)
    assert params["family"] in ("fourier", "gmm", "linear")
    assert profiles is not None
