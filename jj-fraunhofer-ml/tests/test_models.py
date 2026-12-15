"""M4/M5 模型与数据管道测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from jjml.data import generate as gen
from jjml.data.fixed_b import generate_fixed_b_dataset
from jjml.data.torch_data import JJTaskDataset, build_input, load_task_dataset
from jjml.physics import forward
from jjml.physics.constants import N_RHO

torch = pytest.importorskip("torch")

from jjml.models.cnn1d import build_classifier, build_ic_inverter, build_regressor
from jjml.models.torch_forward import ICForward
from jjml.train import train_task

REPO = Path(__file__).resolve().parents[1]


def _tiny_cfg(tmp_path: Path, n_samples: int = 24) -> dict:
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


def _tiny_fixed_b(tmp_path: Path, src_path: str, n_points: int = 257) -> str:
    return generate_fixed_b_dataset(
        src_path,
        str(tmp_path / "tiny_tc.h5"),
        B_max_mT=150.0,
        n_points=n_points,
        noise_cfg={
            "sigma_mult_range": [0.005, 0.05],
            "offset_frac": 0.02,
            "B_scale_range": [0.98, 1.02],
            "B_offset_frac_of_period": 0.05,
        },
        seed=0,
    )


def test_inverter_output_is_normalized_profile() -> None:
    model = build_ic_inverter({"channels": [8, 16], "dropout": 0.0, "in_channels": 7})
    x = torch.randn(4, 7, 257)
    with torch.no_grad():
        rho = model(x)
    assert tuple(rho.shape) == (4, N_RHO)
    assert bool((rho >= 0).all())
    integrals = (rho * model.rho_w).sum(dim=1)
    assert torch.allclose(integrals, torch.ones_like(integrals), atol=1e-5)


def test_classifier_and_regressor_shapes() -> None:
    clf = build_classifier({"channels": [8, 16], "dropout": 0.0})
    reg = build_regressor({"channels": [8, 16], "dropout": 0.0})
    with torch.no_grad():
        assert tuple(clf(torch.randn(3, 2, 257)).shape) == (3, 4)
        pred = reg(torch.randn(3, 3, 257))
    assert tuple(pred.shape) == (3,)
    assert bool((pred > 0).all())


def test_torch_forward_matches_numpy() -> None:
    u = np.linspace(-8.0, 8.0, 257)
    v = np.linspace(-0.5, 0.5, N_RHO)
    rng = np.random.default_rng(0)
    rho = np.abs(rng.normal(size=(4, N_RHO)))
    rho /= rho.sum(axis=1, keepdims=True)
    fwd = ICForward(u, v)
    with torch.no_grad():
        torch_out = fwd(torch.from_numpy(rho.astype(np.float32))).numpy()
    numpy_out = np.stack([forward.ic_curve(u, rho[i], v) for i in range(4)])
    assert np.allclose(torch_out, numpy_out, atol=1e-5)


def test_ic_curve_fine_high_frequency() -> None:
    v = np.linspace(-0.5, 0.5, 64)
    rho = np.ones(64)
    u = np.linspace(-8.0, 8.0, 129)
    assert np.max(np.abs(forward.ic_curve_fine(u, rho, v) - forward.ic_curve(u, rho, v))) < 0.01
    u2 = np.linspace(0.05, 40.0, 400)
    err = np.max(np.abs(forward.ic_curve_fine(u2, rho, v) - np.abs(np.sinc(u2))))
    assert err < 0.01


def test_input_builder_channels() -> None:
    u = np.linspace(-8.0, 8.0, 257)
    n = 3
    ic = np.abs(np.random.default_rng(1).normal(size=(n, 257)))
    shape = np.array([0, 1, 2])
    W = np.array([1e-6, 2e-6, 5e-6])
    assert build_input("A", u, ic, shape, W, 1e-7).shape == (n, 7, 257)
    assert build_input("B", u, ic, shape, W, 1e-7).shape == (n, 2, 257)
    assert build_input("C", u, ic, shape, W, 1e-7).shape == (n, 3, 257)


def test_dataset_ab_and_fixed_b_c(tmp_path: Path) -> None:
    src = gen.generate_dataset(_tiny_cfg(tmp_path))
    for task, channels in (("A", 7), ("B", 2)):
        ds = JJTaskDataset(src, task, split=2)
        assert ds.x.shape[1:] == (channels, 257)
        assert ds.x_clean.shape == ds.x.shape
        x, y = ds[0]
        assert tuple(x.shape) == (channels, 257)
    tc_path = _tiny_fixed_b(tmp_path, src)
    ds_c = load_task_dataset("C", tc_path, 2)
    assert ds_c.x.shape[1:] == (3, 257)
    assert np.isclose(float(np.max(np.abs(ds_c.B))), 150.0)
    x, y = ds_c[0]
    assert tuple(x.shape) == (3, 257)
    assert tuple(y.shape) == ()


def test_dataset_clean_curves_match_forward(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    path = gen.generate_dataset(cfg)
    ds = JJTaskDataset(path, "A", split=0)
    for i in range(min(3, len(ds))):
        ic = forward.ic_curve(ds.u, ds.rho[i], ds.v)
        assert np.allclose(ic, ds.clean[i], atol=1e-5)


def test_dataset_training_augmentation(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    path = gen.generate_dataset(cfg)
    ds = JJTaskDataset(
        path, "A", split=0, augment=True, seed=0,
        aug_cfg={
            "sigma_mult_range": [0.01, 0.05],
            "offset_frac": 0.02,
            "B_scale_range": [0.99, 1.01],
            "B_offset_range": [-0.02, 0.02],
        },
    )
    x1, y1 = ds[0]
    x2, _ = ds[0]
    assert tuple(x1.shape) == (7, 257)
    assert tuple(y1.shape) == (N_RHO,)
    assert not np.allclose(x1.numpy(), x2.numpy())


def test_train_task_smoke(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path, n_samples=24)
    data_path = gen.generate_dataset(cfg)
    run_cfg = {
        "task": "A",
        "dataset": str(data_path),
        "model": {"in_channels": 7, "channels": [8, 16], "dropout": 0.0},
        "training": {
            "epochs": 2, "batch_size": 8, "lr": 1e-3,
            "weight_decay": 1e-4, "early_stop_patience": 5, "seed": 0,
        },
        "loss": {"mse_weight": 1.0, "forward_weight": 0.1},
        "output": str(tmp_path / "runA"),
    }
    cfg_path = tmp_path / "taskA_test.yaml"
    cfg_path.write_text(yaml.safe_dump(run_cfg, allow_unicode=True), encoding="utf-8")
    metrics = train_task(str(cfg_path))
    assert metrics["task"] == "A"
    assert metrics["epochs_run"] == 2
    assert "rel_l2_clean_median" in metrics
    assert (tmp_path / "runA" / "best.pt").exists()
    assert (tmp_path / "runA" / "metrics.json").exists()


def test_train_task_smoke_tc(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path, n_samples=24)
    src = gen.generate_dataset(cfg)
    tc_path = _tiny_fixed_b(tmp_path, src)
    run_cfg = {
        "task": "C",
        "dataset": tc_path,
        "model": {"in_channels": 3, "channels": [8, 16], "dropout": 0.0},
        "training": {
            "epochs": 2, "batch_size": 8, "lr": 1e-3,
            "weight_decay": 1e-4, "early_stop_patience": 5, "seed": 0,
        },
        "output": str(tmp_path / "runC"),
    }
    cfg_path = tmp_path / "taskC_test.yaml"
    cfg_path.write_text(yaml.safe_dump(run_cfg, allow_unicode=True), encoding="utf-8")
    metrics = train_task(str(cfg_path))
    assert metrics["task"] == "C"
    assert metrics["epochs_run"] == 2
    assert "rel_err_median" in metrics
