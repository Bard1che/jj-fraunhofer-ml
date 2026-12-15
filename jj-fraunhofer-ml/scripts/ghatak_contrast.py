"""M15：从 arXiv:1803.09976v2 的两张单页图提取低偏压颜色对比，不提取 Ic。"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "real" / "ghatak2018" / "contrast.csv"
CENTERS = {1: np.arange(15, 126, 2) / 10, 2: np.arange(21, 120, 2) / 10}
PDF_HASHES = {
    "New-Fig3.pdf": "4c3b8c17964a2c1dc6aac57f7b775987329a2e729242a8157f0caa2f0631c436",
    "FigS3.pdf": "ebe1903a5dda86e56835676e4c1b4c711509d4374a604717f459f4c28729effb",
}


def field_axis(image: np.ndarray) -> np.ndarray:
    """Fig.3 顶框向下的长刻度分别是 4、8、12、16 mT，右框不是 16 mT。"""
    dark = image[:16].max(axis=2) < 70
    columns = np.flatnonzero(dark.sum(axis=0) >= 10)
    groups = np.split(columns, np.where(np.diff(columns) > 1)[0] + 1)
    if len(groups) != 4:
        raise ValueError("Fig.3 未找到四个主刻度，请核对图源和 300 dpi 标定")
    ticks = np.array([g.mean() for g in groups])
    if not np.allclose(np.diff(ticks), 94, atol=1) or abs(ticks[0] - 91) > 1:
        raise ValueError(f"Fig.3 刻度位置异常：{ticks}")
    return 4 + (np.arange(image.shape[1]) - ticks[0]) * 12 / (ticks[-1] - ticks[0])


def green_pixels(image, *, erode=False):
    """由低到高偏压返回绿色分量及色条内的可见像素掩膜。"""
    r, g, b = image[::-1].astype(np.int16).transpose(2, 0, 1)
    # 色条从 (0,0,128) 到白色。排除红线、文字和黑色刻度，容许 JPEG 色偏。
    valid = (abs(r - g) <= 18) & (abs(2 * b - g - 255) <= 35)
    if erode:
        valid = binary_erosion(valid, structure=np.ones((3, 3), bool))
    return g, valid


def read_bands(image, field, centers, band=(.035, .065), *, erode=False):
    """按面板高度比例取两条带；有效像素不足整块一半时保留缺测。"""
    g, valid = green_pixels(image, erode=erode)

    def medians(lo, hi):
        rows = slice(int(np.ceil(lo * len(g))), int(np.ceil(hi * len(g))))
        out = np.full(len(centers), np.nan)
        for i, x in enumerate(centers):
            cols = (field >= round(x - .1, 6)) & (field < round(x + .1, 6))
            mask = valid[rows, cols]
            if mask.size and mask.mean() >= .5:
                out[i] = np.median(g[rows, cols][mask])
        return out

    low = medians(*band)
    ref = medians(.26, .34)
    return 1 - np.divide(low, ref, out=np.full_like(low, np.nan), where=ref > 0), 1 - low / 255


def checked_pdf(directory: Path, name: str) -> Path:
    pdf = directory / name
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_HASHES[name]:
        raise ValueError(f"{name} 不是 arXiv:1803.09976v2 的原始单页，不能套用版面标定")
    return pdf


def figure3(directory: Path):
    from digitize_real_data import GHATAK_PANELS, _panel_bounds, load_ghatak_column

    pdf = checked_pdf(directory, "New-Fig3.pdf")
    for col in (1, 2):
        a, rows, xlr = load_ghatak_column(pdf, col)
        for cfg in GHATAK_PANELS.values():
            if cfg["col"] == col:
                top, bottom, left, right = _panel_bounds(rows, cfg["order"], xlr)
                img = a[top:bottom + 1, left:right + 1]
                y_max, y_zero = map(np.mean, rows[2 * cfg["order"]:2 * cfg["order"] + 2])
                yield cfg["Vg"], field_axis(img), img, cfg["i_max"], y_zero - bottom, y_zero - y_max


def panels(directory: Path):
    from digitize_real_data import extract_ghatak_si

    for gate, field, img, full_scale, _, _ in figure3(directory):
        yield 1, gate, field, img, full_scale
    for panel in extract_ghatak_si(checked_pdf(directory, "FigS3.pdf")).values():
        # SI 的 img 从 xl 起，B 从 xl+2 起；不使用旧的 Ic 和电流满刻度。
        yield 2, panel["Vg"], panel["B"], panel["img"][:, 2:], None


def extract(directory: Path, output: Path = DATA):
    records = []
    for device, gate, field, img, full_scale in panels(directory):
        if img.shape[1] != len(field) or not np.all(np.diff(field) > 0):
            raise ValueError(f"器件 {device}、{gate} V：场轴与图像不匹配")
        centers = CENTERS[device]
        primary, raw = read_bands(img, field, centers)
        step = np.median(np.diff(field))
        variants = [
            read_bands(img, field, centers, band)[0]
            for band in ((.025, .055), (.05, .08), (.07, .10))
        ]
        variants.append(read_bands(img, field, centers, erode=True)[0])
        variants.extend(read_bands(img, field + dx, centers)[0] for dx in (-step, step))
        for lo in (10, 15):
            if full_scale is None:
                variants.append(np.full_like(centers, np.nan))
            else:
                variants.append(read_bands(img, field, centers, (lo / full_scale, (lo + 5) / full_scale))[0])
        for x, *values in zip(centers, primary, raw, *variants, strict=True):
            records.append([device, gate, x, *(f"{v:.6f}" if np.isfinite(v) else "" for v in values)])
        print(f"device {device}, {gate:+d} V: {np.isfinite(primary).sum()}/{len(centers)}")
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["device", "gate_V", "B_mT", "contrast", "raw", "lower", "higher",
                         "highest", "eroded", "left_px", "right_px", "nA10_15", "nA15_20"])
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="包含 New-Fig3.pdf 和 FigS3.pdf 的目录")
    extract(parser.parse_args().directory)
