"""PyTorch 数据集：把 v1.1 HDF5 转成三个任务的输入/目标。

任务输入
--------
- T-A：I_c(u) + log10(I_c) + 形状 one-hot(4) + W/10μm（广播成通道）→ 7 通道
- T-B：I_c(u) + log10(I_c) → 2 通道，目标 = 形状类别
- T-C：B/100mT + I_c + log10(I_c) → 3 通道，目标 = W/10μm

说明：T-C 使用物理 B 轴（由 u、W、d_eff 换算），d_eff 固定；T-A 的几何已知。
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from ..physics.constants import PHI0
from ..physics.forward import trapz_weights

__all__ = ["JJTaskDataset", "JJSizeDataset", "load_task_dataset", "build_input", "TASKS"]

TASKS = ("A", "B", "C")
N_SHAPES = 4


def _clean_curves(u: np.ndarray, rho: np.ndarray, v: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """向量化干净曲线：I_c(u) = |FT[rho]| / ∫rho。"""
    w = trapz_weights(v)
    phase = 2.0 * np.pi * np.outer(u, v)
    cos = np.cos(phase)
    sin = np.sin(phase)
    out = np.empty((rho.shape[0], u.size), dtype=np.float32)
    for start in range(0, rho.shape[0], chunk):
        rw = rho[start : start + chunk].astype(np.float64) * w[None, :]
        total = rw.sum(axis=1)
        re = rw @ cos.T
        im = rw @ sin.T
        out[start : start + chunk] = (np.hypot(re, im) / total[:, None]).astype(np.float32)
    return out


def build_input(
    task: str,
    u: np.ndarray,
    ic: np.ndarray,
    shape_id: np.ndarray,
    W: np.ndarray,
    d_eff: float,
    log_eps: float = 1e-3,
    b_scale_mT: float = 100.0,
    w_scale_um: float = 10.0,
) -> np.ndarray:
    """由曲线与几何构造模型输入，返回 (N, C, L) float32。

    ic : (N, L)；shape_id : (N,)；W : (N,) 米。
    """
    ic = np.asarray(ic, dtype=np.float32)
    log_ic = np.log10(np.maximum(ic, 0.0) + log_eps).astype(np.float32)
    n, length = ic.shape
    if task == "A":
        onehot = np.zeros((n, N_SHAPES), dtype=np.float32)
        onehot[np.arange(n), np.asarray(shape_id, dtype=int)] = 1.0
        w_norm = (np.asarray(W, dtype=np.float32) * 1e6 / w_scale_um)[:, None]
        cond = np.concatenate([onehot, w_norm], axis=1)
        cond = np.repeat(cond[:, :, None], length, axis=2)
        x = np.concatenate([ic[:, None, :], log_ic[:, None, :], cond], axis=1)
    elif task == "B":
        x = np.stack([ic, log_ic], axis=1)
    elif task == "C":
        b = u[None, :] * (PHI0 / (np.asarray(W, dtype=np.float64)[:, None] * d_eff) * 1000.0)
        x = np.stack([(b / b_scale_mT).astype(np.float32), ic, log_ic], axis=1)
    else:
        raise ValueError(f"未知任务: {task!r}")
    return x.astype(np.float32)


class JJTaskDataset(Dataset):
    """某个 split 上的任务数据集（预先把输入拼好，训练时零额外开销）。

    augment=True 时（仅训练集使用），每次取样本都从干净曲线重新注入噪声
    （乘性噪声/基线偏移/可选 B 轴标定），以提升含噪输入的鲁棒性。
    """

    def __init__(
        self,
        path: str,
        task: str,
        split: int,
        log_eps: float = 1e-3,
        b_scale_mT: float = 100.0,
        w_scale_um: float = 10.0,
        augment: bool = False,
        aug_cfg: dict | None = None,
        seed: int = 0,
        families: list[int] | None = None,
        only_shape: int | None = None,
        exclude_shape: int | None = None,
        min_w_um: float | None = None,
        max_w_um: float | None = None,
    ) -> None:
        if task not in TASKS:
            raise ValueError(f"未知任务: {task!r}")
        self.task = task
        self.path = str(path)
        self.log_eps = float(log_eps)
        self.b_scale_mT = float(b_scale_mT)
        self.w_scale_um = float(w_scale_um)
        self.augment = bool(augment)
        self.aug_cfg = dict(aug_cfg or {})
        self.rng = np.random.default_rng(seed)
        with h5py.File(path, "r") as f:
            split_arr = f["meta/split"][:]
            family_arr = f["meta/j_family"][:]
            shape_arr = f["meta/shape_id"][:]
            w_arr = f["meta/W"][:].astype(np.float64)
            mask = split_arr == split
            if families is not None:
                mask &= np.isin(family_arr, np.asarray(families, dtype=np.int64))
            if only_shape is not None:
                mask &= shape_arr == int(only_shape)
            if exclude_shape is not None:
                mask &= shape_arr != int(exclude_shape)
            if min_w_um is not None:
                mask &= w_arr >= float(min_w_um) * 1e-6
            if max_w_um is not None:
                mask &= w_arr <= float(max_w_um) * 1e-6
            if not np.any(mask):
                raise ValueError("数据过滤后为空，请检查 data_filter 条件")
            self.u = f["u"][0].astype(np.float32)
            self.ic = f["Ic"][:][mask].astype(np.float32)
            self.rho = f["rho"][:][mask].astype(np.float32)
            self.shape = f["meta/shape_id"][:][mask].astype(np.int64)
            self.W = f["meta/W"][:][mask].astype(np.float32)
            self.d_eff = float(f["meta/d_eff"][()])
            self.split = int(split)
            # v2（Clem 屏蔽修正）数据集自带干净曲线与 λ=L/W；v1.1 没有这两个字段，
            # 干净曲线仍由 v1 解析正演重建（行为与 M4 完全一致）。
            self.l_over_w = (
                f["meta/L_over_W"][:][mask].astype(np.float32)
                if "meta/L_over_W" in f
                else None
            )
            self.ic_clean_stored = (
                f["Ic_clean"][:][mask].astype(np.float32) if "Ic_clean" in f else None
            )
        self.v = np.linspace(-0.5, 0.5, self.rho.shape[1], dtype=np.float32)
        self.clean = (
            self.ic_clean_stored
            if self.ic_clean_stored is not None
            else _clean_curves(self.u, self.rho, self.v)
        )
        self.x = build_input(
            task, self.u, self.ic, self.shape, self.W, self.d_eff,
            log_eps=self.log_eps, b_scale_mT=self.b_scale_mT, w_scale_um=self.w_scale_um,
        )
        self.x_clean = build_input(
            task, self.u, self.clean, self.shape, self.W, self.d_eff,
            log_eps=self.log_eps, b_scale_mT=self.b_scale_mT, w_scale_um=self.w_scale_um,
        )
        if task == "A":
            self.y = self.rho
        elif task == "B":
            self.y = self.shape.astype(np.int64)
        else:
            self.y = (self.W * 1e6 / w_scale_um).astype(np.float32)

    def _augment_curve(self, i: int) -> np.ndarray:
        cfg = self.aug_cfg
        ic = self.clean[i].astype(np.float64)
        sigma = float(self.rng.uniform(*cfg.get("sigma_mult_range", (0.0, 0.0))))
        if sigma > 0:
            ic = ic * (1.0 + sigma * self.rng.standard_normal(ic.size))
        offset = float(cfg.get("offset_frac", 0.0))
        if offset > 0:
            ic = ic + self.rng.uniform(-offset, offset)
        scale_range = cfg.get("B_scale_range")
        if scale_range is not None:
            alpha = float(self.rng.uniform(*scale_range))
            beta = float(self.rng.uniform(*cfg.get("B_offset_range", (0.0, 0.0))))
            ic = np.interp((self.u - beta) / alpha, self.u, ic)
        return np.clip(ic, 0.0, None).astype(np.float32)

    def _build_one(self, ic: np.ndarray, i: int) -> np.ndarray:
        return build_input(
            self.task, self.u, ic[None, :], self.shape[i : i + 1], self.W[i : i + 1],
            self.d_eff, log_eps=self.log_eps, b_scale_mT=self.b_scale_mT,
            w_scale_um=self.w_scale_um,
        )[0]

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i: int):
        if self.augment:
            x = torch.from_numpy(self._build_one(self._augment_curve(i), i))
        else:
            x = torch.from_numpy(self.x[i])
        if self.task == "A":
            y = torch.from_numpy(self.y[i])
        elif self.task == "B":
            y = torch.tensor(int(self.y[i]), dtype=torch.long)
        else:
            y = torch.tensor(float(self.y[i]), dtype=torch.float32)
        return x, y


class JJSizeDataset(Dataset):
    """T-C 固定 B 轴数据集（v1.2-tc）。

    输入：B/150mT + Ic(B) + log10(Ic(B))；目标：W/10μm。
    augment=True 时从干净曲线重新注入噪声（乘性/基线/B 轴标定）。
    """

    def __init__(
        self,
        path: str,
        split: int,
        log_eps: float = 1e-3,
        b_scale_mT: float | None = None,
        augment: bool = False,
        aug_cfg: dict | None = None,
        seed: int = 0,
        families: list[int] | None = None,
        only_shape: int | None = None,
        exclude_shape: int | None = None,
        min_w_um: float | None = None,
        max_w_um: float | None = None,
    ) -> None:
        self.task = "C"
        self.path = str(path)
        self.log_eps = float(log_eps)
        self.augment = bool(augment)
        self.aug_cfg = dict(aug_cfg or {})
        self.rng = np.random.default_rng(seed)
        with h5py.File(path, "r") as f:
            split_arr = f["meta/split"][:]
            family_arr = f["meta/j_family"][:]
            shape_arr = f["meta/shape_id"][:]
            w_arr = f["meta/W"][:].astype(np.float64)
            mask = split_arr == split
            if families is not None:
                mask &= np.isin(family_arr, np.asarray(families, dtype=np.int64))
            if only_shape is not None:
                mask &= shape_arr == int(only_shape)
            if exclude_shape is not None:
                mask &= shape_arr != int(exclude_shape)
            if min_w_um is not None:
                mask &= w_arr >= float(min_w_um) * 1e-6
            if max_w_um is not None:
                mask &= w_arr <= float(max_w_um) * 1e-6
            if not np.any(mask):
                raise ValueError("数据过滤后为空，请检查 data_filter 条件")
            self.B = f["B"][:].astype(np.float32)
            self.ic = f["Ic"][:][mask].astype(np.float32)
            self.clean = f["Ic_clean"][:][mask].astype(np.float32)
            self.rho = f["rho"][:][mask].astype(np.float32)
            self.W = f["meta/W"][:][mask].astype(np.float32)
            self.shape = shape_arr[mask].astype(np.int64)
            self.d_eff = float(f["meta/d_eff"][()])
            self.split = int(split)
        self.b_scale = float(b_scale_mT) if b_scale_mT is not None else float(
            np.max(np.abs(self.B))
        )
        self.x = self._build(self.ic)
        self.x_clean = self._build(self.clean)
        self.y = (self.W * 1e6 / 10.0).astype(np.float32)

    def _build(self, ic: np.ndarray) -> np.ndarray:
        ic = np.asarray(ic, dtype=np.float32)
        log_ic = np.log10(np.maximum(ic, 0.0) + self.log_eps).astype(np.float32)
        b = np.repeat((self.B / self.b_scale)[None, :], ic.shape[0], axis=0)
        return np.stack([b, ic, log_ic], axis=1).astype(np.float32)

    def build_x(self, ic: np.ndarray) -> np.ndarray:
        ic = np.asarray(ic, dtype=np.float32)
        if ic.ndim == 1:
            ic = ic[None, :]
        return self._build(ic)

    def _augment_curve(self, i: int) -> np.ndarray:
        cfg = self.aug_cfg
        ic = self.clean[i].astype(np.float64)
        B = self.B.astype(np.float64)
        sigma = float(self.rng.uniform(*cfg.get("sigma_mult_range", (0.0, 0.0))))
        if sigma > 0:
            ic = ic * (1.0 + sigma * self.rng.standard_normal(ic.size))
        offset = float(cfg.get("offset_frac", 0.0))
        if offset > 0:
            ic = ic + self.rng.uniform(-offset, offset)
        scale_range = cfg.get("B_scale_range")
        if scale_range is not None:
            alpha = float(self.rng.uniform(*scale_range))
            frac = float(cfg.get("B_offset_frac_of_period", cfg.get("B_offset_frac", 0.05)))
            b0 = PHI0 / (self.W[i] * self.d_eff) * 1000.0
            beta = float(self.rng.uniform(-frac, frac)) * b0
            ic = np.interp((B - beta) / alpha, B, ic)
        return np.clip(ic, 0.0, None).astype(np.float32)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i: int):
        if self.augment:
            x = torch.from_numpy(self._build(self._augment_curve(i)[None, :])[0])
        else:
            x = torch.from_numpy(self.x[i])
        y = torch.tensor(float(self.y[i]), dtype=torch.float32)
        return x, y


def load_task_dataset(task: str, path: str, split: int, **kwargs):
    """按任务返回数据集：T-C 使用固定 B 轴表示，其余使用 u 网格表示。"""
    if task == "C":
        return JJSizeDataset(path, split, **kwargs)
    return JJTaskDataset(path, task, split, **kwargs)
