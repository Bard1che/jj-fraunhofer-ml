"""M15：按整段绝对场留出，在训练段内学习干涉幅度到颜色对比的单调映射。"""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.stats import rankdata

from ghatak_contrast import CENTERS, DATA, ROOT
from jjml.data.devices import device_domain_rows, load_registry
from jjml.physics import forward_v3 as f3

GATES = {1: (40, 0, -60), 2: (60, 20, 0)}
WINDOWS = {1: ((4.6, 5.2), (6., 6.6), (7.4, 8.)), 2: ((6.4, 7.2), (8.4, 9.2), (10.6, 11.4))}
LABELS = {
    "geometry": "几何面积", "uniform": "共享标度", "dilation": "逐栅压标度",
    "fixed": "固定双通道", "drift": "固定双通道 + 标度漂移",
    "single": "单通道变权", "pair": "双通道变权",
}


def interference(u, position, weight, *, single=False):
    """均匀背景 + 总权重 w 的窄通道。位置为相位坐标，镜像不可区分。"""
    phase = 2 * np.pi * position * u
    real = (1 - weight) * np.sinc(u) + weight * np.cos(phase)
    return np.hypot(real, weight * np.sin(phase)) if single else np.abs(real)


def candidates(u, scales, positions, weights):
    """返回形状 (标度, 位置, 权重, 场) 的穷举网格；u 仅用独立的几何面积换算。"""
    args = u / scales[:, None, None, None], positions[:, None, None], weights[:, None]
    return dict(scales=scales, positions=positions, weights=weights,
                pair=interference(*args), single=interference(*args, single=True))


def split_block(B, left, right):
    test = (B >= left) & (B < right)
    train = (B < left - .2) | (B >= right + .2)
    return train, test


def rank_score(curves, y, train):
    """各栅压等权；不让某个面板的缺测删掉其他栅压的观测。"""
    scores = []
    for row in y:
        use = train & np.isfinite(row)
        if use.sum() < 3 or np.ptp(row[use]) == 0:
            raise ValueError("训练段没有足够的可排序读数")
        ranks = rankdata(curves[..., use], axis=-1)
        ranks -= ranks.mean(axis=-1, keepdims=True)
        target = rankdata(row[use])
        target -= target.mean()
        scores.append(np.einsum("...i,i->...", ranks, target)
                      / (np.linalg.norm(ranks, axis=-1) * np.linalg.norm(target)))
    return np.stack(scores)


def readout(shape, contrast, train):
    use = train & np.isfinite(contrast)
    x, group, n = np.unique(shape[use], return_inverse=True, return_counts=True)
    means = np.bincount(group, weights=contrast[use]) / n
    fit = isotonic_regression(means, weights=n)
    return np.interp(shape, x, fit.x)


def fit_fold(grid, y, train):
    """只用训练段的秩相关选形状，再按栅压独立校准读出。"""
    scales, positions, weights = grid["scales"], grid["positions"], grid["weights"]
    fits = {}

    def save(name, s, q, w):
        s, q, w = (np.broadcast_to(index, (len(y),)) for index in (s, q, w))
        z = grid["single" if name == "single" else "pair"][s, q, w]
        pred = np.stack([readout(a, b, train) for a, b in zip(z, y, strict=True)])
        fits[name] = dict(scale=scales[s].tolist(), position=positions[q].tolist(),
                          weight=weights[w].tolist(), prediction=pred, shape=z)

    pair = rank_score(grid["pair"], y, train)
    uniform = pair[:, :, 0, 0]
    save("geometry", np.flatnonzero(scales == 1).item(), 0, 0)
    save("uniform", uniform.mean(0).argmax(), 0, 0)
    save("dilation", uniform.argmax(1), 0, 0)
    mean = pair.mean(0)
    save("fixed", *np.unravel_index(mean.argmax(), mean.shape))
    drift = pair.max(axis=1).mean(0)
    q, w = np.unravel_index(drift.argmax(), drift.shape)
    save("drift", pair[:, :, q, w].argmax(1), q, w)
    for name, score in (("pair", pair), ("single", rank_score(grid["single"], y, train))):
        best = score.max(axis=3).mean(0)
        s, q = np.unravel_index(best.argmax(), best.shape)
        save(name, s, q, score[:, s, q, :].argmax(1))
    return fits


def windows(B, y, device):
    result = []
    for row in y:
        values = []
        for left, right in WINDOWS[device]:
            use = (B >= left) & (B < right) & np.isfinite(row)
            values.append(round(float(np.median(row[use])), 5) if use.sum() >= 2 else None)
        result.append(values)
    return result


def reversal_bound(medians):
    """A、B 同为三个有效箱时，任何共序读出至少有一个窗口偏离这么多。"""
    delta = np.diff(np.asarray(medians)[:, :2], axis=1)
    return max(0., float(min(delta.max(), -delta.min())) / 2)


def load_signals(data, device):
    rows = [data[(data["device"] == device) & (data["gate_V"] == g)] for g in GATES[device]]
    B = rows[0]["B_mT"]
    if any(not np.array_equal(row["B_mT"], CENTERS[device]) for row in rows):
        raise ValueError("各栅压必须共用等间距 0.2 mT 场箱，缺测值保留为空")
    return B, {key: np.stack([r[key] for r in rows]) for key in data.dtype.names[3:]
               if device == 1 or not key.startswith("nA")}


def evaluate(grid, B, y, device):
    edges = np.arange(1, 10) * 1.4 if device == 1 else np.arange(2, 13, 2)
    errors = {name: [] for name in LABELS}
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        train, test = split_block(B, left, right)
        for name, fit in fit_fold(grid, y, train).items():
            err = abs(y[:, test] - fit["prediction"][:, test])
            if not np.isfinite(err).any(axis=1).all():
                raise ValueError(f"{left:g}–{right:g} mT 内有栅压无可用验证点")
            errors[name].append(np.nanmean(err, axis=1))
    return {name: dict(mae=float(np.mean(v)), by_gate=np.mean(v, axis=0).tolist(),
                       by_block=np.mean(v, axis=1).tolist()) for name, v in errors.items()}


def challenge(grid, B, y):
    train, test = split_block(B, 4.2, 8.4)
    results = {}
    for name, fit in fit_fold(grid, y, train).items():
        pred, shape = fit.pop("prediction"), fit.pop("shape")
        results[name] = dict(**fit, median=windows(B, pred, 1), amplitude=windows(B, shape, 1),
                             predictions=pred[:, test].round(6).tolist(),
                             mae=float(np.nanmean(abs(pred[:, test] - y[:, test]), axis=1).mean()))
    return results


def analyze(device, row, B, signals):
    w = row["W_um"] * 1e-6
    d = row["d_eff_nm"] * 1e-9
    # 两个等宽电极各贡献一半。d 只作 v3 坐标换算，不再叠加 London 穿透长度。
    eta = (row["L_j_um"] + row["L_s_um"]) * 1e-6 / d
    u = f3.u_from_B(B * 1e-3, w, d_eff=d, eta=eta)
    period = float(f3.flux_per_u(w, d, eta=eta) * 1e3)
    grid = candidates(u, np.linspace(.85, 1.15, 31), np.linspace(0, .5, 21), np.arange(26) / 100)
    y = signals["contrast"]
    cv = evaluate(grid, B, y, device)
    result = dict(gates=GATES[device], geometry_mT=period,
                  screening_ratio=row["ratio_pearl"], self_field_ratio=row["ratio_self_field_span"][1],
                  windows_mT=WINDOWS[device], sensitivity={k: windows(B, v, device) for k, v in signals.items()},
                  cv=cv)
    if device == 1:
        if any(not np.isfinite(y[:, (B >= lo) & (B < hi)]).all() for lo, hi in WINDOWS[1][:2]):
            raise ValueError("主分析 A、B 窗有缺测，不能对三个等长箱使用共序界")
        result["common_order_min_error"] = reversal_bound(result["sensitivity"]["contrast"])
        result["challenge"] = challenge(grid, B, y)
        checks = {}
        for key, signal in signals.items():
            if key == "contrast":
                continue
            pair = challenge(grid, B, signal)["pair"]
            checks[key] = dict(position=pair["position"][0], weight=pair["weight"],
                               median=pair["median"][-1])
        result["pair_sensitivity"] = checks
    print(f"Device {device} ({period:.4f} mT), CV MAE:",
          {name: round(fit["mae"], 4) for name, fit in cv.items()})
    return result


def plot(data, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    colors = ["#2166ac", "#12826c", "#bb4136"]
    B, signals = load_signals(data, 1)
    ax = axes[0, 0]
    for gate, signal, color in zip(GATES[1], signals["contrast"], colors, strict=True):
        ax.plot(B, signal, ".-", lw=1.5, color=color, label=f"{gate} V")
    ax.set(title="a   器件 1  |  低偏压颜色对比（非临界电流）", ylabel="对比度", xlabel="磁场 (mT)")
    ax.legend(ncol=3, loc="upper right")
    ax = axes[0, 1]
    u = np.linspace(3, 6, 501)
    w = 1 / (1 + 3.5 * np.pi / np.sqrt(2))
    ax.plot(u, interference(u, .25, 0), "--", color="#64748b", label="均匀背景")
    ax.plot(u, interference(u, .25, w, single=True), color=colors[0], label="单侧窄通道")
    ax.plot(u, interference(u, .25, w), color=colors[1], label="对称双通道")
    ax.set(title="b   解析示例  |  选择性抵消并不要求电流反向", xlabel="无量纲磁通 u",
           ylabel="归一化临界电流", ylim=(-.01, .23))
    ax.legend(ncol=3, loc="upper right")
    ax = axes[1, 0]
    _, test = split_block(B, 4.2, 8.4)
    ax.plot(B[test], signals["contrast"][-1, test], "o-", color=colors[-1], label="热图", ms=4)
    for name, color in (("fixed", colors[0]), ("pair", colors[1])):
        pred = results[1]["challenge"][name]["predictions"][-1]
        ax.plot(B[test], pred, "--", color=color, lw=2, label=LABELS[name])
    ax.set(title="c   −60 V  |  同时留出 4.2–8.4 mT 后的预测", xlabel="磁场 (mT)", ylabel="对比度")
    ax.legend(ncol=3, loc="upper right")
    for ax in axes[:, 0]:
        ax.set_ylim(-.24, 1.23 if ax is axes[0, 0] else .84)
        for letter, (lo, hi) in zip("ABC", WINDOWS[1], strict=True):
            ax.axvspan(lo, hi, color="#dbe3ec", alpha=.52, lw=0, zorder=0)
            ax.text((lo + hi) / 2, -.19, letter, ha="center", color="#37475d", weight="bold")
    ax = axes[1, 1]
    idx = np.arange(len(LABELS))
    for device, color, shift in ((1, colors[0], -.18), (2, colors[1], .18)):
        errors = [results[device]["cv"][name]["mae"] for name in LABELS]
        bars = ax.barh(idx + shift, errors, .34, color=color, label=f"器件 {device}")
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set(yticks=idx, yticklabels=list(LABELS.values()), xlim=(0, .295),
           title="d   整段留出  |  变权通道没有稳定降低误差", xlabel="对比度平均绝对误差（越小越好）")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(alpha=.18, axis="x" if ax is axes[1, 1] else "y")
    fig.savefig(ROOT / "reports" / "figs" / "M15_ghatak.png", dpi=160)
    plt.close(fig)


def main():
    registry = load_registry(ROOT / "configs" / "devices.yaml")
    rows = {r["id"]: r for r in device_domain_rows(registry)}
    data = np.genfromtxt(DATA, names=True, delimiter=",")
    results = {}
    for device in GATES:
        B, signals = load_signals(data, device)
        results[device] = analyze(device, rows[f"ghatak2018_dev{device}"], B, signals)
    path = ROOT / "reports" / "M15_ghatak.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    plot(data, results)


if __name__ == "__main__":
    main()
