"""M16：对 Fig.3 的微分电阻色阶积分；只约束图像代理量，不反解真实 Ic。"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from analyze_ghatak_lobes import GATES, WINDOWS
from ghatak_contrast import ROOT, figure3, green_pixels
from jjml.data.measure import extract_crossing

VOLTAGE = np.arange(10, 101) / 20  # μV
ANCHOR = np.flatnonzero(VOLTAGE == 2.).item()
TICK_OHMS = {40: [0, 50, 100], 0: [0, 50, 100, 150], -60: [0, 100, 200]}
BANDS = ((6, 16), (10, 20), (15, 25), (20, 30))
CHECKS = {
    "nominal": {}, "green_3": dict(error=3), "green_5": dict(error=5),
    "left_px": dict(shift=-1), "right_px": dict(shift=1),
    "zero_minus_px": dict(offset=-1), "zero_plus_px": dict(offset=1),
    "mask_plus_px": dict(erode=True), "hidden_125pct": dict(ceiling=1.25),
    "reference": dict(normalize=True),
}


def color_scale(image, gate):
    """以色条的实际刻度拟合 R = kG，返回白色对应的 Ω 及最大拟合色差。"""
    ticks = np.flatnonzero((image[145:151, 180:330].max(axis=2) < 70).sum(axis=0) >= 4) + 180
    groups = np.split(ticks, np.flatnonzero(np.diff(ticks) > 1) + 1)
    values = TICK_OHMS[gate]
    if len(groups) != len(values):
        raise ValueError(f"{gate} V：色条刻度数量错误")
    x = np.array([g.mean() for g in groups])
    if not np.allclose(np.diff(x), np.mean(np.diff(x)), atol=1):
        raise ValueError(f"{gate} V：色条刻度间距异常")
    cols = np.arange(int(np.ceil(x[0])), int(x[-1]) + 1)
    green = np.median(image[130:139, cols, 1], axis=0)
    resistance = np.interp(cols, x, values)
    if green.max() - green.min() < 150:
        raise ValueError(f"{gate} V：色条动态范围不足")
    k = (green @ resistance) / (green @ green)
    error = float(np.max(abs(green - resistance / k)))
    if error > 5:
        raise ValueError(f"{gate} V：色条非线性，最大色差 {error:.2f}")
    return float(255 * k), error


def resistance_bounds(green, valid, white_ohm, error, ceiling=1.):
    if green.shape != valid.shape or green.ndim != 2 or not green.size:
        raise ValueError("需要同形的非空二维色阶和掩膜")
    if white_ohm <= 0 or error < 0 or ceiling < 1:
        raise ValueError("色条或误差范围无效")
    g = green.astype(float)
    return (np.where(valid, np.maximum(g - error, 0) / 255, 0.) * white_ohm,
            np.where(valid, np.minimum(g + error, 255) / 255, ceiling) * white_ohm)


def crossing_bounds(green, valid, voltage, white_ohm, step_nA, blind_nA, *, error=0, ceiling=1.):
    """按列积分。未达到判据的列右删失；返回两组 (场列, 电压判据) 电流界。"""
    if step_nA <= 0 or blind_nA < 0:
        raise ValueError("电流刻度无效")
    edges = np.r_[0., blind_nA + np.arange(len(green) + 1) * step_nA]
    low, high = resistance_bounds(green, valid, white_ohm, error, ceiling)

    def crossing(resistance, blind_ohm, censored):
        r = np.vstack([np.full(green.shape[1], blind_ohm), resistance])
        dv = r * np.diff(edges)[:, None] / 1000
        v = np.cumsum(np.vstack([np.zeros(green.shape[1]), dv]), axis=0).T
        # 像素内 dV/dI 为常数，故电压分段线性；这里不能预先强加待检验的 RSJ。
        current = np.column_stack([extract_crossing(edges, v, t, interp_on="v") for t in voltage])
        return np.where(np.isnan(current), censored, current)

    return crossing(high, white_ohm * ceiling, edges[-1]), crossing(low, 0., np.inf)


def incremental_voltage(green, valid, white_ohm, step_nA, blind_nA, start, stop, error=0):
    """固定偏压段的增量电压中位数包络（μV）；积分时保留两端的部分像素。"""
    edges = blind_nA + np.arange(len(green) + 1) * step_nA
    if not edges[0] <= start < stop <= edges[-1]:
        raise ValueError("积分段触及盲区或超出图幅")
    widths = np.diff(np.clip(edges, start, stop))
    bounds = resistance_bounds(green, valid, white_ohm, error)
    return np.array([np.median(widths @ r) / 1000 for r in bounds])


def bias_check(field, image, white, step, zero):
    """同时扰动两轴、掩膜和色阶；同一面板的两个窗口共享标定。"""
    green, valid = green_pixels(image, erode=True)
    trials = []
    for dx, dy in itertools.product((-1, 0, 1), repeat=2):
        B = field + dx * np.median(np.diff(field))
        blind = (zero + dy - .5) * step
        by_window = []
        for left, right in WINDOWS[1][:2]:
            cols = (B >= left) & (B < right)
            by_window.append(np.stack([
                incremental_voltage(green[:, cols], valid[:, cols], white, step, blind, lo, hi, error=5)
                for lo, hi in BANDS
            ]))
        trials.append(by_window[1] - by_window[0][:, ::-1])
    bounds = np.stack(trials)
    return {f"{lo}_{hi}": [float(row[:, 0].min()), float(row[:, 1].max())]
            for (lo, hi), row in zip(BANDS, bounds.transpose(1, 0, 2), strict=True)}


def rsj_feasible(voltage, low, high, pad_nA=0.):
    """是否存在 a≥0、b>0 令每个判据的下界² ≤ a+bV² ≤ 上界²？"""
    if len(voltage) < 2 or not np.all(np.diff(voltage) > 0) or voltage[0] <= 0:
        raise ValueError("RSJ 需要至少两个严格递增的正电压判据")
    t = np.square(voltage)
    lower = np.maximum(0., low - pad_nA) ** 2
    upper = (high + pad_nA) ** 2
    i, j = np.triu_indices(len(t), 1)
    # 消去共享截距：任一判据的截距下界都不能大于其他判据的截距上界。
    slope_min = np.max((lower[:, j] - upper[:, i]) / (t[j] - t[i]), axis=1)
    slope_max = np.min((upper[:, j] - lower[:, i]) / (t[j] - t[i]), axis=1)
    slope_max = np.minimum(slope_max, np.min(upper / t, axis=1))
    equal = np.isclose(slope_min, slope_max, rtol=1e-12, atol=0)
    return (slope_max > 0) & ((slope_min <= slope_max) | equal)


def separation(windows):
    """B − A 的保守差值区间，正值表示第二窗在相同判据下读出的电流更大。"""
    a, b, _ = windows
    return np.stack([b[0] - a[1], b[1] - a[0]])


def analyze_panel(field, image, white, step, zero, *, shift=0, offset=0, erode=False,
                  normalize=False, error=0, ceiling=1.):
    green, valid = green_pixels(image, erode=erode)
    field = field + shift * np.median(np.diff(field))
    masks = [(field >= left) & (field < right) for left, right in WINDOWS[1]]
    ref = slice(int(np.ceil(.26 * len(green))), int(np.ceil(.34 * len(green))))
    references = []
    for cols in masks:
        mask = valid[ref, cols]
        if not mask.size or mask.mean() < .5:
            raise ValueError("参考偏压带有效像素不足")
        references.append(float(np.median(green[ref, cols][mask])))
    bounds, diagnostics = [], []
    for cols, level in zip(masks, references, strict=True):
        threshold = VOLTAGE * (level / np.median(references)) if normalize else VOLTAGE
        region = np.s_[:ref.stop, cols]
        lo, hi = crossing_bounds(green[region], valid[region], threshold, white, step,
                                 (zero + offset - .5) * step, error=error, ceiling=ceiling)
        bounds.append([np.median(lo, axis=0), np.median(hi, axis=0)])
        diagnostics.append(dict(columns=len(lo), reference_ohm=level * white / 255,
                                masked_fraction=float(1 - valid[region].mean()),
                                rsj=int(rsj_feasible(threshold, lo, hi).sum()),
                                rsj_padded=int(rsj_feasible(threshold, lo, hi, pad_nA=1.).sum())))
    return np.array(bounds), diagnostics


def ranges(mask):
    """仅汇报通过的连续网格段，不能跨越中间失败点。"""
    indices = np.flatnonzero(mask)
    if not indices.size:
        return []
    return [[float(VOLTAGE[group[0]]), float(VOLTAGE[group[-1]])]
            for group in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)]


def analyze(directory):
    panels, summary = {}, {}
    for gate, field, img, full_scale, zero, height in figure3(directory):
        if gate not in GATES[1]:
            continue
        white, residual = color_scale(img, gate)
        panels[gate] = field, img, white, full_scale / height, zero
        summary[gate] = dict(white_ohm=white, max_color_error=residual,
                             nA_per_px=full_scale / height, blind_px=zero - .5,
                             increment_B_minus_A_uV=bias_check(*panels[gate]))
    results, sensitivity = {}, {}
    for key, options in CHECKS.items():
        ok = np.ones(len(VOLTAGE), bool)
        margins = {}
        for gate in GATES[1]:
            bounds, diag = analyze_panel(*panels[gate], **options)
            if key == "nominal":
                results[gate] = bounds
                summary[gate]["windows"] = diag
            diff = separation(bounds)
            margin = diff[0] if gate == -60 else -diff[1]
            ok &= margin > 0
            margins[gate] = float(margin[ANCHOR])
            if key == "green_5":
                summary[gate]["rsj_color5_padded"] = [d["rsj_padded"] for d in diag]
        sensitivity[key] = dict(reversal_grid_uV=ranges(ok), margin_at_2uV_nA=margins)
    return results, dict(panels=summary, sensitivity=sensitivity)


def plot(results, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.3), sharex="row", layout="constrained")
    for ax, bottom, gate in zip(axes[0], axes[1], GATES[1], strict=True):
        low, high = separation(results[gate])
        color = "#2166ac" if gate != -60 else "#b74c33"
        ax.fill_between(VOLTAGE, low, high, color=color, alpha=.18)
        ax.plot(VOLTAGE, low, color=color, lw=1.4)
        ax.plot(VOLTAGE, high, color=color, lw=1.4)
        ax.axhline(0, color="#273446", lw=1)
        ax.axvline(2, ls="--", color="#596579", lw=1)
        ax.plot([2, 2], [low[ANCHOR], high[ANCHOR]], "o-", color=color, ms=5, lw=2.8)
        ax.set_title(f"{gate} V   |   2 μV：[{low[ANCHOR]:.1f}, {high[ANCHOR]:.1f}] nA", color=color)
        ax.set(xlabel="图像积分电压判据 (μV)", xlim=(.5, 5))
        bottom.axhline(0, color="#273446", lw=1)
        items = summary["panels"][gate]["increment_B_minus_A_uV"]
        for j, (lo, hi) in enumerate(items.values()):
            bottom.plot([j, j], [lo, hi], "_-", color=color if j == 1 else "#758496", lw=3,
                        ms=13, markeredgewidth=2)
        bottom.set(xticks=np.arange(len(BANDS)), xticklabels=[f"{a}–{b}" for a, b in BANDS],
                   xlabel="固定偏压段 (nA)", xlim=(-.5, len(BANDS) - .5))
        bottom.set_title(f"{gate} V   |   10–20 nA：[{items['10_20'][0]:.3f}, {items['10_20'][1]:.3f}] μV",
                         color=color, fontsize=11)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    axes[0, 0].set_ylabel("B 窗 − A 窗的判据电流 (nA)")
    axes[1, 0].set_ylabel("B 窗 − A 窗的增量电压 (μV)")
    fig.suptitle("Ghatak 器件 1  |  上：遮挡包络　下：联合扰动包络（非置信区间，纵轴不同）", fontsize=14)
    fig.savefig(ROOT / "reports" / "figs" / "M16_readout.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="包含 New-Fig3.pdf 的目录")
    results, summary = analyze(parser.parse_args().directory)
    reports = ROOT / "reports"
    with (reports / "M16_readout.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["gate_V", "threshold_uV", *[f"{w}_{side}_nA"
                         for w in ("A", "B", "C", "B_minus_A") for side in ("lo", "hi")]])
        for gate, bounds in results.items():
            table = np.vstack([*bounds, separation(bounds)]).T
            for t, row in zip(VOLTAGE, table, strict=True):
                writer.writerow([gate, t, *(f"{v:.5f}" if np.isfinite(v) else "" for v in row)])
    (reports / "M16_readout.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    plot(results, summary)
    print(summary["sensitivity"]["nominal"])


if __name__ == "__main__":
    main()
