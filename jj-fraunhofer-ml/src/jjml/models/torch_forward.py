"""可微正演算子：I_c(u) = |FT[rho]| / ∫rho（用于物理一致性损失与自洽评估）。

在构造时缓存 cos/sin 矩阵与梯形权重，forward 对 (B, J) 的 rho 批量计算 (B, N_u)。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..physics.forward import trapz_weights

__all__ = ["ICForward"]


class ICForward(nn.Module):
    def __init__(self, u: np.ndarray, v: np.ndarray) -> None:
        super().__init__()
        w = trapz_weights(v)
        phase = 2.0 * np.pi * np.outer(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        self.register_buffer("cos", torch.tensor(np.cos(phase), dtype=torch.float32))
        self.register_buffer("sin", torch.tensor(np.sin(phase), dtype=torch.float32))
        self.register_buffer("w", torch.tensor(w, dtype=torch.float32))

    def forward(self, rho: torch.Tensor) -> torch.Tensor:
        rw = rho * self.w
        total = rw.sum(dim=1, keepdim=True).clamp_min(1e-8)
        re = rw @ self.cos.T
        im = rw @ self.sin.T
        return torch.hypot(re, im) / total
