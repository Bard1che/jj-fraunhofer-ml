"""生成 T-C 固定 B 轴数据集（v1.2-tc）。

用法：python scripts/make_dataset_tc.py --config configs/dataset_tc.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from jjml.data.fixed_b import generate_fixed_b_dataset

SHAPES = {0: "rect", 1: "ellipse", 2: "diamond", 3: "trapezoid"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dataset_tc.yaml")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    path = generate_fixed_b_dataset(
        cfg["source_dataset"],
        cfg["output"],
        B_max_mT=float(cfg["B_max_mT"]),
        n_points=int(cfg["n_points"]),
        noise_cfg=cfg["noise"],
        seed=int(cfg["seed"]),
        verbose=True,
    )
    print(f"written: {Path(path).resolve()}")

    with h5py.File(path, "r") as f:
        B = f["B"][:].astype(float)
        clean = f["Ic_clean"][:]
        noisy = f["Ic"][:]
        W = f["meta/W"][:].astype(float)
        shape = f["meta/shape_id"][:]
    targets = (0.6, 1.5, 3.0, 6.0, 9.5)
    idx = [int(np.argmin(np.abs(W * 1e6 - t))) for t in targets]
    fig, axes = plt.subplots(len(idx), 1, figsize=(9.0, 2.0 * len(idx)))
    for ax, i in zip(axes, idx):
        ax.plot(B, clean[i], lw=1.0, label="clean")
        ax.plot(B, noisy[i], lw=0.6, alpha=0.6, label="noisy")
        ax.set_title(f"{SHAPES[int(shape[i])]}, W={W[i] * 1e6:.2f} um", fontsize=9)
        ax.set_ylabel("Ic/Ic0")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("B (mT)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig_path = Path("reports") / "figs" / "v1_1_tc_qc.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"qc figure: {fig_path.resolve()}")


if __name__ == "__main__":
    main()
