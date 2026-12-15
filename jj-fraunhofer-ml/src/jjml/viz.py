"""可视化工具：I_c 曲线、rho 剖面、QC 图。对应 PLAN_v2.md §3.1 的 QC 要求。

图内文字使用英文，避免默认字体缺中文的问题。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["plot_ic", "plot_dataset_qc"]

_SHAPE_LABELS = {0: "rect", 1: "ellipse", 2: "diamond", 3: "trapezoid"}
_SHAPE_COLORS = {0: "C0", 1: "C1", 2: "C2", 3: "C3"}


def plot_ic(u: np.ndarray, ic: np.ndarray, ax=None, label: str | None = None, color=None):
    """绘制单条归一化 I_c(u) 曲线（供 QC 与报告复用），返回 ax。"""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 3.5))
    ax.plot(np.asarray(u), np.asarray(ic), lw=0.9, label=label, color=color)
    ax.set_xlabel("u = Phi/Phi0")
    ax.set_ylabel("Ic / Ic0")
    ax.grid(alpha=0.3)
    return ax


def plot_dataset_qc(dataset_path: str, out_path: str, n_curves: int = 8, seed: int = 0) -> str:
    """生成 QC 四联图并保存为 PNG，返回图片路径。

    面板：随机 I_c(u) 曲线（按形状着色）/ 每个形状一条 rho(v) / W 分布 / 样本数统计。
    """
    import h5py
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    with h5py.File(dataset_path, "r") as f:
        n = f["Ic"].shape[0]
        idx = rng.choice(n, size=min(n_curves, n), replace=False)
        u = f["u"][idx[0]]
        fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.0))

        seen = set()
        for i in idx:
            sid = int(f["meta/shape_id"][i])
            label = _SHAPE_LABELS[sid] if sid not in seen else None
            seen.add(sid)
            axes[0, 0].plot(u, f["Ic"][i], lw=0.8, alpha=0.8,
                            color=_SHAPE_COLORS[sid], label=label)
        axes[0, 0].set_title("Random I_c(u) curves (by shape)")
        axes[0, 0].set_xlabel("u = Phi/Phi0")
        axes[0, 0].set_ylabel("Ic / Ic0")
        axes[0, 0].grid(alpha=0.3)
        axes[0, 0].legend(fontsize=7)

        v = np.linspace(-0.5, 0.5, f["rho"].shape[1])
        chosen: dict[int, int] = {}
        for i in rng.permutation(n):
            sid = int(f["meta/shape_id"][i])
            if sid not in chosen:
                chosen[sid] = int(i)
            if len(chosen) == len(_SHAPE_LABELS):
                break
        for sid, i in sorted(chosen.items()):
            axes[0, 1].plot(v, f["rho"][i], lw=1.2,
                            color=_SHAPE_COLORS[sid], label=_SHAPE_LABELS[sid])
        axes[0, 1].set_title("Normalized profiles rho(v)")
        axes[0, 1].set_xlabel("v = y/W")
        axes[0, 1].set_ylabel("rho")
        axes[0, 1].grid(alpha=0.3)
        axes[0, 1].legend(fontsize=7)

        w_um = f["meta/W"][:] * 1e6
        axes[1, 0].hist(w_um, bins=40, color="C0", alpha=0.8)
        axes[1, 0].set_title(f"W distribution (um), n={n}")
        axes[1, 0].set_xlabel("W (um)")
        axes[1, 0].grid(alpha=0.3)

        shape_id = f["meta/shape_id"][:]
        counts = [int((shape_id == k).sum()) for k in _SHAPE_LABELS]
        axes[1, 1].bar(list(_SHAPE_LABELS.values()), counts, color=[_SHAPE_COLORS[k] for k in _SHAPE_LABELS])
        for x, c in enumerate(counts):
            axes[1, 1].text(x, c, str(c), ha="center", va="bottom", fontsize=8)
        axes[1, 1].set_title("Samples per shape")
        axes[1, 1].grid(alpha=0.3, axis="y")

        fig.tight_layout()
        out = str(Path(out_path).resolve())
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
    return out
