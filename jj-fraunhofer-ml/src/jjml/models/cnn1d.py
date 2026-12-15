"""1D CNN 模型：T-A 剖面反演 / T-B 形状分类 / T-C 尺寸回归。

对应 PLAN_v2.md §2（M4）。设计要点：
- 共享 1D CNN 编码器（stride=2 卷积 + BN + ReLU + 全局池化）；
- T-A 输出经 softplus + 梯形归一化，保证 rho >= 0 且 ∫rho = 1（物理约束）；
- T-C 输出 softplus（W > 0），目标为 W/10μm；
- 输入通道与 T-A 的条件信息见 data.torch_data.build_input。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..physics.constants import N_RHO
from ..physics.forward import trapz_weights

__all__ = ["ICInverter", "ShapeClassifier", "SizeRegressor",
           "build_ic_inverter", "build_classifier", "build_regressor"]


def _encoder(
    in_channels: int,
    channels: tuple[int, ...],
    dropout: float,
    kernel_size: int = 7,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    c_in = in_channels
    for i, c_out in enumerate(channels):
        kernel = kernel_size if i == 0 else 5
        layers += [
            nn.Conv1d(c_in, c_out, kernel, stride=2, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        c_in = c_out
    return nn.Sequential(*layers)


class ICInverter(nn.Module):
    """T-A：曲线 + 几何 -> 归一化剖面 rho(v)（J=64）。"""

    def __init__(
        self,
        in_channels: int = 7,
        out_dim: int = N_RHO,
        channels: tuple[int, ...] = (32, 64, 96),
        dropout: float = 0.1,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.encoder = _encoder(in_channels, channels, dropout, kernel_size)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(channels[-1], 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, out_dim),
        )
        v = np.linspace(-0.5, 0.5, out_dim)
        self.register_buffer("rho_w", torch.tensor(trapz_weights(v), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(self.encoder(x)).flatten(1)
        rho = F.softplus(self.head(z))
        return rho / (rho * self.rho_w).sum(dim=1, keepdim=True).clamp_min(1e-8)


class ShapeClassifier(nn.Module):
    """T-B：曲线 -> 4 类形状。"""

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 4,
        channels: tuple[int, ...] = (32, 64, 96),
        dropout: float = 0.1,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.encoder = _encoder(in_channels, channels, dropout, kernel_size)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(channels[-1], 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(self.encoder(x)).flatten(1)
        return self.head(z)


class SizeRegressor(nn.Module):
    """T-C：I_c(B) -> W/10μm（softplus 保证正）。"""

    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, ...] = (32, 64, 96),
        dropout: float = 0.1,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.encoder = _encoder(in_channels, channels, dropout, kernel_size)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(channels[-1], 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(self.encoder(x)).flatten(1)
        return F.softplus(self.head(z)).squeeze(1)


def build_ic_inverter(cfg: dict[str, Any]) -> ICInverter:
    return ICInverter(
        in_channels=int(cfg.get("in_channels", 7)),
        out_dim=int(cfg.get("out_dim", N_RHO)),
        channels=tuple(cfg.get("channels", (32, 64, 96))),
        dropout=float(cfg.get("dropout", 0.1)),
        kernel_size=int(cfg.get("kernel_size", 7)),
    )


def build_classifier(cfg: dict[str, Any]) -> ShapeClassifier:
    return ShapeClassifier(
        in_channels=int(cfg.get("in_channels", 2)),
        num_classes=int(cfg.get("num_classes", 4)),
        channels=tuple(cfg.get("channels", (32, 64, 96))),
        dropout=float(cfg.get("dropout", 0.1)),
        kernel_size=int(cfg.get("kernel_size", 7)),
    )


def build_regressor(cfg: dict[str, Any]) -> SizeRegressor:
    return SizeRegressor(
        in_channels=int(cfg.get("in_channels", 3)),
        channels=tuple(cfg.get("channels", (32, 64, 96))),
        dropout=float(cfg.get("dropout", 0.1)),
        kernel_size=int(cfg.get("kernel_size", 7)),
    )
