"""M17：直接预测 Ghatak 各场窗留出的偏压剖面，不读作者红线或 M14 的拟合参数。"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import theilslopes

from analyze_ghatak_lobes import GATES, WINDOWS
from ghatak_contrast import DATA, ROOT, figure3, green_pixels
from ghatak_readout import color_scale
from jjml.data.devices import load_registry
from jjml.data.phase_diffusion import lockin_response, thermal_current

PROFILES = DATA.with_name("bias_profiles.csv")
FOLDS = ("low", "peak", "tail")
GATE = GATES[1]


@dataclass
class Profile:
    current: np.ndarray
    full_scale: float
    white: float
    y: np.ndarray  # 三个场窗，单位为各自面板的色条满量程

    @property
    def step(self):
        return float(np.median(np.diff(self.current)))

    def split(self, fold):
        i, band, gap = self.current, self.full_scale, 2 * self.step
        if fold == "low":
            return i > 20 + gap, (i >= 10) & (i <= 20)
        if fold == "peak":
            return ((i < .105 * band - gap) | (i > .21 * band + gap),
                    (i >= .105 * band) & (i <= .21 * band))
        if fold == "tail":
            return i < .26 * band - gap, i >= .26 * band
        if fold == "all":
            return np.ones(len(i), bool), np.ones(len(i), bool)
        raise ValueError(f"未知留出段：{fold}")


def extract_profiles(directory):
    rows = []
    for gate, field, img, full, zero, height in figure3(directory):
        if gate not in GATE:
            continue
        white, _ = color_scale(img, gate)
        current = (zero + np.arange(len(img))) * full / height
        signals = []
        for erode in (False, True):
            green, valid = green_pixels(img, erode=erode)
            for left, right in (*WINDOWS[1], (.2, .6)):
                cols = (field >= left) & (field < right)
                mask = valid[:, cols]
                median = np.ma.median(np.ma.array(green[:, cols], mask=~mask), axis=1).filled(np.nan)
                signals.append(np.where(mask.mean(1) >= .5, median * white / 255, np.nan))
        for index, i in enumerate(current):
            if 4 <= i <= .34 * full:
                keep = range(8)
            elif gate == -60 and 70 <= i <= 100:
                keep = (0, 4)  # A 窗外推，避开右侧色标
            elif gate == -60 and .60 * full <= i <= .85 * full:
                keep = (1, 2, 5, 6)  # B/C 窗独立估计高偏压背景漂移
            else:
                continue
            rows.append([gate, i, full, white, *(f"{s[index]:.6f}" if k in keep and np.isfinite(s[index])
                                                 else "" for k, s in enumerate(signals))])
    with PROFILES.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["gate_V", "I_nA", "full_nA", "white_ohm",
                         *(f"{w}{mask}_ohm" for mask in ("", "_guard") for w in ("A", "B", "C", "center"))])
        writer.writerows(rows)


def load_profiles(guard=False):
    data = np.genfromtxt(PROFILES, delimiter=",", names=True)
    out = []
    for gate in GATE:
        a = data[(data["gate_V"] == gate) & (data["I_nA"] <= .34 * data["full_nA"])]
        steps = np.diff(a["I_nA"])
        if not steps.size or steps[0] <= 0 or not np.allclose(steps, steps[0]):
            raise ValueError(f"{gate} V 偏压轴不完整，缺测行应留空")
        white = np.unique(a["white_ohm"]).item()
        suffix = "_guard_ohm" if guard else "_ohm"
        y = np.stack([a[w + suffix] for w in "ABC"]) / white
        out.append(Profile(a["I_nA"], np.unique(a["full_nA"]).item(), white, y))
    return out


def response_grid(panel, model, noise, critical, ac):
    edges = np.r_[panel.current - .5 * panel.step, panel.current[-1] + .5 * panel.step]
    return np.stack([lockin_response(edges, critical, n, ac, model) for n in noise])


def linear_fit(x, y, cap):
    """对所有候选形状 x 一次求解 y = floor + gain*x，两个电阻均非负。

    零偏压的附加背景不能超过总电阻的 cap，总电阻不超过色条白端。
    最优点在无约束解或可行三角形的三条边上。
    """
    if not 0 <= cap <= 1:
        raise ValueError("背景比例上限必须在 [0,1]")
    mx, my = x.mean(-1), y.mean()
    xx = np.mean(x * x, axis=-1)
    xy = np.mean(x * y, axis=-1)
    yy = np.mean(y * y)

    def candidate(a, b):
        mse = yy - 2 * (a * my + b * xy) + a * a + 2 * a * b * mx + b * b * xx
        return np.stack([np.maximum(mse, 0.), a, b])

    def ratio(n, d):
        return np.divide(n, d, out=np.zeros_like(d), where=d > 1e-14)

    best = candidate(np.zeros_like(mx), np.clip(ratio(xy, xx), 0, 1))
    if cap == 0:
        return best
    scale = np.clip(ratio(cap * my + (1 - cap) * xy,
                          cap**2 + 2 * cap * (1 - cap) * mx + (1 - cap)**2 * xx), 0, 1)
    edge = candidate(cap * scale, (1 - cap) * scale)
    best = np.where(edge[0] < best[0], edge, best)
    gain = np.clip(ratio(xy - mx - my + 1, xx - 2 * mx + 1), 1 - cap, 1)
    edge = candidate(1 - gain, gain)
    best = np.where(edge[0] < best[0], edge, best)
    b = ratio(xy - mx * my, xx - mx**2)
    a = my - b * mx
    interior = candidate(a, b)
    valid = (a >= 0) & (b >= 0) & (a + b <= 1) & (a <= cap * (a + b))
    return np.where(valid & (interior[0] < best[0]), interior, best)


def select_indices(costs, ordered, local):
    """在 (栅压, 窗, 噪声, J) 上精确选点。共序模型必须跨栅压选择同一方向。"""
    scores = costs.min(2, keepdims=True) if local else costs
    best = None
    for direction in ((1, -1) if ordered else (0,)):
        indices = []
        total = 0.
        for score in scores:
            if direction == 0:
                t = score.min(2).sum(0).argmin()
                j = score[:, t].argmin(1)
            else:
                # 固定较大 J 后，较小 J 的最优代价即前缀最小值。
                large, small = (0, 1) if direction == 1 else (1, 0)
                pair = score[large] + np.minimum.accumulate(score[small], axis=1)
                combined = pair + score[2].min(1)[:, None]
                t, high = np.unravel_index(combined.argmin(), combined.shape)
                j = np.empty(3, int)
                j[large], j[small] = high, score[small, t, :high + 1].argmin()
                j[2] = score[2, t].argmin()
            total += score[np.arange(3), t, j].sum()
            indices.append((t, j))
        if best is None or total < best[0]:
            best = total, indices
    noise = np.array([np.repeat(t, 3) for t, _ in best[1]])
    j = np.stack([critical for _, critical in best[1]])
    if local:
        noise = costs.argmin(2)[np.arange(len(costs))[:, None], np.arange(3), j]
    return noise, j


def fit(panels, banks, noise, critical, fold, *, cap, ordered, local):
    coefficients = []
    for panel, bank in zip(panels, banks, strict=True):
        train, test = panel.split(fold)
        by_window = []
        for y in panel.y:
            use = train & np.isfinite(y)
            if use.sum() < 3 or not np.isfinite(y[test]).any():
                raise ValueError(f"{fold} 的训练或评价偏压不足")
            by_window.append(linear_fit(bank[..., use], y[use], cap))
        coefficients.append(np.stack(by_window, axis=1))
    costs, floor, gain = np.stack(coefficients, axis=1)
    t, j = select_indices(costs, ordered, local)
    choice = np.arange(len(panels))[:, None], np.arange(3), t, j
    a, b = floor[choice], gain[choice]
    predictions, errors, clipped, delta = [], [], [], []
    for k, (panel, bank) in enumerate(zip(panels, banks, strict=True)):
        pred = a[k, :, None] + b[k, :, None] * bank[t[k], j[k]]
        predictions.append(pred)
        test = panel.split(fold)[1]
        errors.append(np.nanmean(abs(pred[:, test] - panel.y[:, test]), axis=1))
        clipped.append(np.nanmean(abs(np.clip(pred[:, test], 0, 1) - panel.y[:, test]), axis=1))
        low = panel.split("low")[1]
        delta.append(float(np.diff(np.median(pred[:2, low], axis=1)).item() * panel.white))
    return dict(mae=float(np.mean(errors)), clipped_mae=float(np.mean(clipped)),
                by_window=np.asarray(errors).tolist(),
                train_rmse=float(np.sqrt(costs[choice].mean())),
                J_nA=critical[j].tolist(), noise_nA=noise[t].tolist(),
                floor_ohm=(a * np.array([p.white for p in panels])[:, None]).tolist(),
                gain_ohm=(b * np.array([p.white for p in panels])[:, None]).tolist(),
                low_B_minus_A_ohm=delta, prediction=predictions)


def transfer(panel, bank, noise, critical, references, fold, *, local=False):
    """从另两门提取固定形状；目标门只拟合一个 J 尺度、展宽和各窗电阻。"""
    maxima = references.max(axis=1, keepdims=True)
    if np.any(maxima <= 0):
        raise ValueError("参考门的临界电流无法定义形状")
    shape = np.mean(references / maxima, axis=0)
    shape /= shape.max()
    train, test = panel.split(fold)
    coefficients, responses = [], []
    for q, y in zip(shape, panel.y, strict=True):
        index = np.interp(q * critical, critical, np.arange(len(critical)))
        i = index.astype(int)
        fraction = (index - i)[None, :, None]
        x = bank[:, i] * (1 - fraction) + bank[:, np.ceil(index).astype(int)] * fraction
        use = train & np.isfinite(y)
        coefficients.append(linear_fit(x[..., use], y[use], 1.))
        responses.append(x)
    costs, a, b = np.stack(coefficients, axis=1)
    if local:
        j = costs.min(1).mean(0).argmin()
        t = costs[:, :, j].argmin(1)
    else:
        total = costs.mean(0)
        best, j = np.unravel_index(total.argmin(), total.shape)
        t = np.repeat(best, 3)
    r = np.arange(3)
    floor, gain = a[r, t, j], b[r, t, j]
    pred = floor[:, None] + gain[:, None] * np.array([x[k, j] for x, k in zip(responses, t, strict=True)])
    low = panel.split("low")[1]
    errors = np.nanmean(abs(pred[:, test] - panel.y[:, test]), axis=1)
    return dict(mae=float(errors.mean()), by_window=errors.tolist(),
                shape=shape.tolist(), J_nA=(shape * critical[j]).tolist(),
                noise_nA=noise[t].tolist(), floor_ohm=(floor * panel.white).tolist(),
                gain_ohm=(gain * panel.white).tolist(), prediction=pred,
                low_B_minus_A_ohm=float(np.diff(np.median(pred[:2, low], axis=1)).item() * panel.white))


def extrapolate(model, ac, j, noise, floor, gain, slope=0.):
    """在 70–100 nA 直接检查低偏压留出解是否预言了未出现的峰。"""
    data = np.genfromtxt(PROFILES, names=True, delimiter=",")
    a = data[(data["gate_V"] == -60) & (data["I_nA"] >= 70) & (data["I_nA"] <= 100)]
    i, y = a["I_nA"], a["A_ohm"]
    step = np.median(np.diff(i))
    edges = np.r_[i - step / 2, i[-1] + step / 2]
    pred = floor + gain * lockin_response(edges, [j], noise, ac, model)[0] + slope * i
    clipped = np.minimum(pred, a["white_ohm"])
    return dict(I_nA=i.tolist(), observed_ohm=y.tolist(), predicted_ohm=pred.tolist(),
                clipped_mae_ohm=float(np.nanmean(abs(clipped - y))))


def grids(model, bath, refine=False):
    factor = 2 if refine else 1
    critical = np.arange(160 * factor + 1) / factor
    limits = (bath, 42.) if model == "thermal" else (1., 55.)
    return np.geomspace(*limits, 20 * factor + 1), critical


def compare(panels, banks, model, noise, critical, ac):
    models = {
        "common": (0., True, False), "vary": (0., False, False),
        "common_floor": (1., True, False), "vary_floor": (1., False, False),
        "common_local": (1., True, True), "vary_local": (1., False, True),
    }
    if model == "thermal":
        models.update(bath=(0., False, False), bath_floor=(1., False, False), ohmic=(0., False, False))
    results = {}
    for name, (cap, ordered, local) in models.items():
        fits = {}
        grid = banks
        if name.startswith("bath"):
            grid = [x[:1] for x in banks]
        elif name == "ohmic":
            grid = [x[:1, :1] for x in banks]
        for fold in (*FOLDS, "all"):
            result = fit(panels, grid, noise, critical, fold, cap=cap, ordered=ordered, local=local)
            pred = result.pop("prediction")
            if name in ("vary_floor", "vary_local"):
                ref = transfer(panels[-1], banks[-1], noise, critical,
                               np.array(result["J_nA"][:2]), fold, local=local)
                ref_pred = ref.pop("prediction")
                result["transfer"] = ref
                if fold == "low" and not local:
                    keys = ("J_nA", "noise_nA", "floor_ohm", "gain_ohm")
                    result["external"] = extrapolate(model, ac, *(result[k][-1][0] for k in keys))
                    ref["external"] = extrapolate(model, ac, *(ref[k][0] for k in keys))
                    result["A_prediction_ohm"] = (pred[-1][0] * panels[-1].white).tolist()
                    ref["A_prediction_ohm"] = (ref_pred[0] * panels[-1].white).tolist()
                if fold == "peak" and not local:
                    result["C_prediction_ohm"] = (pred[-1][2] * panels[-1].white).tolist()
                    ref["C_prediction_ohm"] = (ref_pred[2] * panels[-1].white).tolist()
            fits[fold] = result
        results[name] = fits
        print(model, name, np.round([fits[f]["mae"] for f in (*FOLDS, "all")], 4))
    return results


def stress(panels, banks, noise, critical, cap=1.):
    """报告留出误差、低偏压方向与全剖面解，避免把留出折的参数混作最终估计。"""
    summary = {}
    for ordered in (True, False):
        fits = [fit(panels, banks, noise, critical, fold, cap=cap, ordered=ordered, local=False)
                for fold in (*FOLDS, "all")]
        low, full = fits[0], fits[-1]
        summary["common" if ordered else "vary"] = dict(
            mae=float(np.mean([r["mae"] for r in fits[:-1]])),
            low_delta=low["low_B_minus_A_ohm"], low_J=low["J_nA"][-1],
            full_J=full["J_nA"][-1], full_rmse=full["train_rmse"])
    return summary


def alternatives(panel, bank, noise, critical, ac):
    """−60 V：仅用低偏压折训练段，比较固定 A 窗 J 后重新优化的竞争解。"""
    train, _ = panel.split("low")
    tables = []
    for y in panel.y:
        use = train & np.isfinite(y)
        tables.append(linear_fit(bank[..., use], y[use], 1.))
    costs, floors, gains = np.stack(tables, axis=1)
    profile = costs[0] + costs[1:].min(2).sum(0)[:, None]
    score = np.sqrt(profile.min(0) / 3) * panel.white
    cases = {}
    for j in (0, np.flatnonzero(critical == 30).item(), int(score.argmin())):
        t = profile[:, j].argmin()
        a, b = floors[0, t, j] * panel.white, gains[0, t, j] * panel.white
        ext = extrapolate("gaussian", ac, critical[j], noise[t], a, b)
        cases[int(critical[j])] = dict(rmse_ohm=float(score[j]), external_mae=ext["clipped_mae_ohm"],
                                      main_ohm=(a + b * bank[t, j]).tolist(), extra_ohm=ext["predicted_ohm"])
    data = np.genfromtxt(PROFILES, names=True, delimiter=",")
    high = data[(data["gate_V"] == -60) & (data["I_nA"] >= .6 * data["full_nA"])]
    slope = np.mean([theilslopes(high[key], high["I_nA"]).slope for key in ("B_ohm", "C_ohm")])
    corrected = Profile(panel.current, panel.full_scale, panel.white, panel.y - slope * panel.current / panel.white)
    fit_drift = fit([corrected], [bank], noise, critical, "low", cap=1., ordered=False, local=False)
    keys = ("J_nA", "noise_nA", "floor_ohm", "gain_ohm")
    ext = extrapolate("gaussian", ac, *(fit_drift[k][0][0] for k in keys), slope=slope)
    return dict(cases=cases, drift_ohm_per_nA=float(slope), drift_J=fit_drift["J_nA"][0],
                drift_external_mae=ext["clipped_mae_ohm"])


def sensitivity(panels, banks, noise, critical, bath, ac):
    checks = {"guard": stress(load_profiles(guard=True), banks, noise, critical)}
    for name, rms, refine in (("rms", True, False), ("dense", False, True)):
        n, j = grids("gaussian", bath, refine=refine)
        trial = [response_grid(p, "gaussian", n, j, ac * np.sqrt(2) if rms else ac) for p in panels]
        checks[name] = stress(panels, trial, n, j)
    checks["floor_caps"] = {str(cap): stress(panels, banks, noise, critical, cap)
                            for cap in (0, .05, .25, .5, .7, .9, 1)}
    checks["profile"] = alternatives(panels[-1], banks[-1], noise, critical, ac)
    return checks


def peak_ratios(panels):
    """B/C 窗各自可见行的峰位比；正增益和常数背景不能移动峰位。"""
    ratios = {}
    for gate, panel in zip(GATE, panels, strict=True):
        b, c = panel.y[1:]
        peaks = [float(panel.current[np.nanargmax(y)]) for y in (b, c)]
        result = dict(peak_nA=peaks, ratio=peaks[0] / peaks[1])
        for error in (3, 5):
            bp, cp = [panel.current[y >= np.nanmax(y) - 2 * error / 255] for y in (b, c)]
            result[f"green_{error}"] = [float(bp.min() / cp.max()), float(bp.max() / cp.min())]
        ratios[gate] = result
    return ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="从含 New-Fig3.pdf 的目录重取偏压剖面")
    args = parser.parse_args()
    if args.source:
        extract_profiles(args.source)
    panels = load_profiles()
    device = load_registry(ROOT / "configs" / "devices.yaml")["devices"]["ghatak2018_dev1"]
    bath = thermal_current(device["params"]["T_K"]["value"]) * 1e9
    ac = device["measured"]["lockin_nA"]["value"]
    output = {"peaks": peak_ratios(panels), "gates": GATE, "windows_mT": WINDOWS[1],
              "ac_nA": ac, "bath_noise_nA": bath}
    for model in ("thermal", "gaussian"):
        noise, critical = grids(model, bath)
        banks = [response_grid(p, model, noise, critical, ac) for p in panels]
        output[model] = compare(panels, banks, model, noise, critical, ac)
        if model == "gaussian":
            output["sensitivity"] = sensitivity(panels, banks, noise, critical, bath, ac)
    (ROOT / "reports" / "M17_profiles.json").write_text(
        json.dumps(output, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
