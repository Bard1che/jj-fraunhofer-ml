"""M17：从偏压剖面 CSV 和留出预测 JSON 绘图，不重新拟合。"""

import json

import matplotlib
import numpy as np

from fit_ghatak_readout import FOLDS, GATE, ROOT, load_profiles

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    reports = ROOT / "reports"
    data = json.loads((reports / "M17_profiles.json").read_text(encoding="utf-8"))
    gaussian = data["gaussian"]
    panels = load_profiles()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4), layout="constrained")
    blue, red, teal, ink = "#2864ae", "#be4836", "#0a8475", "#202e40"
    ax = axes[0, 0]
    names = ("common", "vary", "common_floor", "vary_floor", "vary_local")
    labels = ("共序，无背景", "自由，无背景", "共序，加背景", "自由，加背景", "自由，逐窗展宽和背景")
    for model, label, color, shift in [("thermal", "热相位扩散", blue, -.18),
                                        ("gaussian", "高斯偏流展宽", teal, .18)]:
        errors = [100 * np.mean([data[model][k][f]["mae"] for f in FOLDS]) for k in names]
        bars = ax.barh(np.arange(len(names)) + shift, errors, .32, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    ax.set(yticks=range(len(names)), yticklabels=labels, xlim=(0, 12.5),
           xlabel="三段留出平均绝对误差（色条满量程 %）", title="a   允许背景随磁场变化后，预测明显改善")
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=9)

    ax = axes[0, 1]
    idx = np.arange(len(GATE))
    observed = [np.diff(np.nanmedian(p.y[:2, p.split("low")[1]], axis=1)).item() * p.white for p in panels]
    ax.axhline(0, lw=1, color="#697587")
    ax.scatter(idx - .15, observed, s=45, color=ink, label="热图", zorder=3)
    for k, marker, label, color, dx in [("common", "s", "共序，无背景", blue, 0),
                                         ("common_floor", "D", "共序，加背景", teal, .15)]:
        ax.scatter(idx + dx, gaussian[k]["low"]["low_B_minus_A_ohm"], marker=marker, s=38,
                   label=label, color=color, zorder=3)
    ax.set(xticks=idx, xticklabels=[f"{g} V" for g in GATE], xlim=(-.45, 2.45), ylim=(-75, 60),
           ylabel="B 窗 − A 窗的微分电阻中位数 (Ω)", title="b   不交换超流强弱，也能预测 10–20 nA 的反转")
    ax.legend(loc="upper center", ncol=3, fontsize=9)

    panel = panels[-1]
    low, peak = (gaussian["vary_floor"][key] for key in ("low", "peak"))
    ax = axes[1, 0]
    ax.axvspan(70, 100, color="#f4e9db", label="额外检查段")
    ax.axvspan(10, 20, color="#e4ecf6", label="低偏压留出")
    ax.plot(panel.current, panel.y[0] * panel.white, ".", color=ink, ms=4, label="热图", zorder=3)
    ax.plot(low["external"]["I_nA"], low["external"]["observed_ohm"], ".", color=ink, ms=4, zorder=3)
    for fit, label, color in ((low, "自由比例", red), (low["transfer"], "迁移比例", teal)):
        ax.plot(panel.current, fit["A_prediction_ohm"], color=color, label=label, lw=1.7)
        ax.plot(fit["external"]["I_nA"], np.minimum(panel.white, fit["external"]["predicted_ohm"]),
                color=color, lw=2)
    ax.set(xlabel="偏压电流 (nA)", ylabel="微分电阻 (Ω)", ylim=(138, 275),
           title="c   −60 V，A 窗：外推的大峰在图中不存在")
    ax.legend(ncol=3, loc="upper left", fontsize=8)

    ax = axes[1, 1]
    ax.axvspan(.105 * panel.full_scale, .21 * panel.full_scale, color="#e4ecf6", label="跃迁留出")
    ax.plot(panel.current, panel.y[2] * panel.white, ".", color=ink, ms=5, label="热图", zorder=3)
    for fit, label, color in ((peak, "自由比例", red), (peak["transfer"], "迁移比例", teal)):
        ax.plot(panel.current, fit["C_prediction_ohm"], color=color, label=label, lw=1.8)
    ax.set(xlabel="偏压电流 (nA)", ylabel="微分电阻 (Ω)", ylim=(50, 272),
           title="d   −60 V，C 窗：沿用高栅压比例会错估峰位")
    ax.legend(loc="upper left", ncol=4, fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is axes[0, 0] else "y", alpha=.17)
        ax.set_axisbelow(True)
    fig.savefig(reports / "figs" / "M17_profiles.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
