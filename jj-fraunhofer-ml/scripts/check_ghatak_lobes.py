"""只读核对 Ghatak Fig.3：-60 V 下，物理项能否解释侧瓣消失又恢复？

默认只读 CSV（标准库）。--model 复用 M14b 的正演和已存参数，不重拟合；
--pdf New-Fig3.pdf 在原图上取固定电流切片，不使用插值后的暗区边界。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "real" / "ghatak2018"
WINDOWS = ((4.6, 4.8), (5.9, 6.1), (7.3, 7.5))  # mT，所有栅压共用


def current_ranges(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    ranges = []
    for lo, hi in WINDOWS:
        values = [y for x, y in points if lo <= x <= hi]
        if not values or not all(math.isfinite(y) for y in values):
            raise ValueError(f"{lo}–{hi} mT 缺少有效电流，不能当成缺瓣")
        ranges.append((min(values), max(values)))
    return ranges


def flat_tail(points: list[tuple[float, float]]) -> tuple[float, int]:
    start = len(points) - 1
    while start > 0 and points[start - 1][1] == points[-1][1]:
        start -= 1
    return points[start][0], len(points) - start


def central_channel_bound(points: list[tuple[float, float]]) -> tuple[float, float]:
    """均匀背景 + 非负且递减的中心通道振幅。条件与推导见 M14d §2。"""
    zero = [y for x, y in points if x == 0]
    if len(zero) != 1 or not math.isfinite(zero[0]) or zero[0] <= 0:
        raise ValueError("需要唯一、有限且为正的零场电流")
    third, _, fifth = current_ranges(points)
    return third[1] + zero[0] / (3 * math.pi), fifth[0]


def print_ranges(gate, source, points):
    spans = [f"{a:.2f}–{b:.2f}".rjust(13) for a, b in current_ranges(points)]
    print(f"{gate:+4d} V  {source:16s}  " + "  ".join(spans))


def check_csv():
    meta = json.loads((DATA / "curve.json").read_text(encoding="utf-8"))
    for curve in sorted(meta["curves"], key=lambda c: -c["Vg_V"]):
        with (DATA / curve["file"]).open(encoding="utf-8-sig", newline="") as f:
            points = [(float(r["B_mT"]), float(r["Ic_nA"])) for r in csv.DictReader(f)
                      if r["clipped"] == "0"]
        if not points:
            raise ValueError(f"{curve['file']} 没有未截顶的读数")
        gate = curve["Vg_V"]
        if gate == -80:
            start, n = flat_tail(points)
            print(f"-80 V  仅质检：从 {start:.4f} mT 起末尾 {n}/{len(points)} 点"
                  f"同为 {points[-1][1]:.3f} nA，不参与缺瓣判断。")
        else:
            print_ranges(gate, curve["source"], points)
            if gate == -60:
                upper, lower = central_channel_bound(points)
                print(f"  若首末窗分别在 3<u<4、5<u<6，均匀背景加中心窄通道（见 M14d）"
                      f"给出末窗上限 {upper:.2f} nA；曲线最低 {lower:.2f} nA。")


def check_model():
    from fit_hierarchical import load_block

    report = ROOT / "reports" / "M14b_hierarchical_probe.json"
    run = json.loads(report.read_text(encoding="utf-8"))
    block = load_block("ghatak2018")
    gates = [c.meta["curve"]["Vg_V"] for c in block.curves]
    # 旧报告按 Fig.3 a,c,b,d 存数组而不存曲线 ID；不能自动排序后再套参数。
    if gates != [40, -60, 0, -80] or block.N_total != run["n_total"] or run["paper"] != "ghatak2018":
        raise ValueError("曲线顺序、点数或器件与 M14b 原报告不符，不能按位置套用参数")
    t2 = run["tiers"]["T2"]
    models = block.models(t2["params"])
    amps = t2["diagnostics"]["a_hat"]
    for gate, curve, shape, amp in zip(gates, block.curves, models, amps, strict=True):
        if gate != -80:
            current = amp * curve.peak * shape * 1e9
            print_ranges(gate, "T2 physics only", list(zip(curve.B_m * 1e3, current, strict=True)))


def blue_slice(fields, image, nA_per_px: float):
    """在 -60 V 图上取最接近 8 nA 的行；返回实际电流及每窗的蓝色、红色、总列数。"""
    offset = round(8.0 / nA_per_px)
    if not 0 < offset < len(image):
        raise ValueError("8 nA 超出图像可分辨范围")
    # 与 digitize_real_data.extract_ghatak 同一坐标原点、同一颜色判据。
    row = image[-1 - offset]
    counts = []
    for lo, hi in WINDOWS:
        pixels = [rgb for x, rgb in zip(fields, row, strict=True) if lo <= x <= hi]
        if not pixels:
            raise ValueError(f"图像没有覆盖 {lo}–{hi} mT")
        red = blue = 0
        for r, g, b in pixels:
            if r > 150 and g < 120 and b < 120:
                red += 1
            elif int(b) - int(g) > 85:
                blue += 1
        counts.append((blue, red, len(pixels)))
    return offset * nA_per_px, counts


def check_pdf(path: Path):
    from digitize_real_data import extract_ghatak

    panel = extract_ghatak(path)["fig3c"]
    if panel["Vg"] != -60:
        raise ValueError("Fig.3(c) 的栅压不是 -60 V，请检查图源")
    current, counts = blue_slice(panel["B"], panel["img"], panel["i_per_px"])
    print(f"Fig.3(c) -60 V，原图 {current:.2f} nA 切片（蓝色是低阻区代理，不是原始输运值）")
    for (lo, hi), (blue, red, total) in zip(WINDOWS, counts, strict=True):
        print(f"{lo}–{hi} mT：蓝色 {blue} 列，红线遮挡 {red} 列，共 {total} 列")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true", help="比较 T2 物理项，不加 f、g")
    parser.add_argument("--pdf", type=Path, help="Ghatak 的 New-Fig3.pdf（不是整篇论文）")
    args = parser.parse_args()
    headers = [f"{lo}–{hi} mT".rjust(13) for lo, hi in WINDOWS]
    print("栅压    来源              " + "  ".join(headers) + "   窗内电流范围 (nA)")
    print("历史复现：M10 把右框误作 16 mT；请用 M15 做绝对场分析。")
    print("red_fit 是作者的 MaxEnt 拟合线，不是原始实验点。")
    check_csv()
    try:
        if args.model:
            check_model()
        if args.pdf:
            check_pdf(args.pdf)
    except ModuleNotFoundError as exc:
        parser.error(f"缺少 {exc.name}，请用已配置的项目虚拟环境运行可选项")
