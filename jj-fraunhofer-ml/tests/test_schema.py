"""包版本与数据集 schema 测试。对应 PLAN_v2.md §3.3。"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

import jjml
from jjml.data import generate as gen
from jjml.physics import forward
from jjml.physics.constants import N_RHO

REPO = Path(__file__).resolve().parents[1]


def test_version() -> None:
    assert jjml.__version__ == "0.1.0"


def _tiny_cfg(tmp_path: Path, n_samples: int = 32, noise_enabled: bool = False) -> dict:
    with open(REPO / "configs" / "forward_v1.yaml", encoding="utf-8") as fh:
        fwd = yaml.safe_load(fh)
    with open(REPO / "configs" / "dataset_v1.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg.pop("forward_config", None)
    cfg["forward"] = fwd
    cfg["n_samples"] = n_samples
    cfg["noise"]["enabled"] = noise_enabled
    cfg["output"] = str(tmp_path / "tiny.h5")
    return cfg


def test_hdf5_schema_and_consistency(tmp_path: Path) -> None:
    """schema 完整、rho 归一化且非负、split 覆盖三档、干净数据曲线与标签自洽。"""
    n_samples = 32
    cfg = _tiny_cfg(tmp_path, n_samples=n_samples)
    path = gen.generate_dataset(cfg)

    with h5py.File(path, "r") as f:
        assert f["u"].shape == (n_samples, 257)
        assert f["Ic"].shape == (n_samples, 257)
        assert f["rho"].shape == (n_samples, N_RHO)

        meta = f["meta"]
        for key in ("shape_id", "W", "d_eff", "j_family", "j_params", "slope", "noise_params", "split"):
            assert key in meta, key
        assert meta["j_params"].shape == (n_samples, 17)
        assert meta["noise_params"].shape == (n_samples, 5)
        assert meta["W"].dtype == np.float32
        assert float(meta["d_eff"][()]) == pytest.approx(1e-7)
        assert f.attrs["seed"] == 0
        assert f.attrs["version"] == "1.0"
        assert "u_grid_spec" in f.attrs

        split = meta["split"][:]
        assert set(np.unique(split)) == {0, 1, 2}
        assert np.bincount(split, minlength=3).sum() == n_samples

        rho = f["rho"][:]
        ic = f["Ic"][:]
        assert np.all(rho >= 0.0)
        assert np.all(ic >= 0.0)
        v = np.linspace(-0.5, 0.5, N_RHO)
        weights = forward.trapz_weights(v)
        integrals = rho @ weights
        assert np.allclose(integrals, 1.0, atol=1e-5)

        u = f["u"][0]
        for i in range(4):
            recomputed = forward.ic_curve(u, rho[i], v)
            assert np.allclose(recomputed, ic[i], atol=1e-5)


def test_sampling_balance_and_bounds(tmp_path: Path) -> None:
    """4 类形状均衡；W 在范围内；傅里叶系数满足约束；梯形 slope 在范围内。"""
    cfg = _tiny_cfg(tmp_path, n_samples=40)
    rng = np.random.default_rng(0)
    params = gen.sample_parameters(40, cfg, rng)

    counts = np.bincount(params["shape_id"], minlength=4)
    assert counts.sum() == 40
    assert counts.min() >= 8

    w_um = params["W"] * 1e6
    assert w_um.min() >= 0.5 - 1e-9 and w_um.max() <= 10.0 + 1e-9

    bound = cfg["forward"]["modulation"]["fourier"]["coeff_bound"]
    fourier = params["family"] == 0
    matrix = params["j_params_matrix"]
    sums = np.abs(matrix[:, 1:17]).sum(axis=1)
    assert np.all(sums[fourier] <= bound + 1e-6)
    assert np.all(sums[~fourier] > 0.0)

    trap = params["shape_id"] == 3
    slope = params["slope"]
    smin = cfg["forward"]["trapezoid"]["min_slope"]
    smax = cfg["forward"]["trapezoid"]["max_slope"]
    assert np.all(slope[trap] >= smin - 1e-9)
    assert np.all(slope[trap] <= smax + 1e-9)
    assert np.all(slope[~trap] == 0.0)


def test_summarize_dataset(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path, n_samples=24)
    path = gen.generate_dataset(cfg)
    summary = gen.summarize_dataset(path)
    assert summary["n_samples"] == 24
    assert sum(summary["split"].values()) == 24
    assert summary["min_Ic"] >= 0.0
    assert summary["max_abs_rho_integral_error"] < 1e-5


def _tiny_cfg_v11(tmp_path: Path, n_samples: int = 24) -> dict:
    with open(REPO / "configs" / "forward_v1.yaml", encoding="utf-8") as fh:
        fwd = yaml.safe_load(fh)
    with open(REPO / "configs" / "dataset_v1_1.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg.pop("forward_config", None)
    cfg["forward"] = fwd
    cfg["n_samples"] = n_samples
    cfg["noise"]["enabled"] = False
    cfg["output"] = str(tmp_path / "tiny_v11.h5")
    return cfg


def test_symmetric_dataset_v11(tmp_path: Path) -> None:
    """v1.1：所有剖面镜像对称；Fourier 族正弦系数为 0。"""
    cfg = _tiny_cfg_v11(tmp_path)
    path = gen.generate_dataset(cfg)
    with h5py.File(path, "r") as f:
        rho = f["rho"][:]
        asym = np.linalg.norm(rho - rho[:, ::-1], axis=1) / np.linalg.norm(rho, axis=1)
        assert float(asym.max()) < 1e-6
        assert f.attrs["symmetry"] == "mirror"
        assert f.attrs["version"] == "1.1"
        jp = f["meta/j_params"][:]
        fam = f["meta/j_family"][:]
        for row, family_id in zip(jp, fam):
            if int(family_id) == 0:
                k = int(row[0])
                assert np.allclose(row[2 : 1 + 2 * k : 2], 0.0)
