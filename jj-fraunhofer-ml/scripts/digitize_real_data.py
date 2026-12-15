"""M10：真实数据数字化（Ghatak 2018 Fig.3 + Suominen 2017 Fig.1c）。

设计原则
--------
1. **只从原始 figure 取数**，不从报告/旧 CSV 抄数；每列像素都对应一个 (B, I) 点。
2. **两种独立估计互校**：
   - ``red``  —— 作者画在数据上的 MaxEnt 拟合虚线（平滑、连续，覆盖节点）；
   - ``dark`` —— dV/dI=0 的零电压区的边界（不依赖作者模型，但节点附近会断）。
   M10 报告里把 ``red`` 当主曲线、``dark`` 当**系统误差诊断**：两者之差就是"数字化 +
   作者拟合"的合并系统偏差，直接进似然的 σ。
3. M10 历史复现：Fig.3 的右框并非 16 mT，旧轴仅用于复现归档结果。
   新分析用 ghatak_contrast.py 按实际刻度标定，见 M15 报告。

运行（需要本地 PDF，不入库）::

    python scripts/digitize_real_data.py --ghatak .tmp_arxiv/ghatak_src/New-Fig3.pdf \\
        --suominen .tmp_arxiv/suo_src/fig1ed9.pdf --out data/real
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pymupdf as fitz

# ---------------------------------------------------------------------------
# Ghatak 2018 Fig.3：三个栅压有作者拟合线（a/b/c），d 只有数据
# ---------------------------------------------------------------------------
# 列 clip（pt）：来自 New-Fig3.pdf 里 6 张光栅图的 placement
GHATAK_COLS = {1: (7.2, 129.6), 2: (127.2, 249.6)}
# 每个 panel：所在列、纵轴满量程（由左轴刻度线间距反推，见 assert_axis）
GHATAK_PANELS = {
    "fig3a": dict(col=1, order=0, Vg=40, i_max=600.0, has_fit=True),
    "fig3c": dict(col=1, order=1, Vg=-60, i_max=200.0, has_fit=True),
    "fig3b": dict(col=2, order=0, Vg=0, i_max=500.0, has_fit=True),
    "fig3d": dict(col=2, order=1, Vg=-80, i_max=120.0, has_fit=False),
}


def _maxrun(mask: np.ndarray) -> np.ndarray:
    out = np.zeros(mask.shape[0], int)
    for i in range(mask.shape[0]):
        best = cur = 0
        for v in mask[i]:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        out[i] = best
    return out


def _runs(idx: np.ndarray, gap: int = 1) -> list[tuple[int, int]]:
    """把升序行/列号聚成连续段 [(start, end), ...]；gap>1 时把相距 < gap 的并起来。"""
    if idx.size == 0:
        return []
    brk = np.where(np.diff(idx) > gap)[0]
    starts = np.r_[idx[0], idx[brk + 1]]
    ends = np.r_[idx[brk], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def load_ghatak_column(pdf: Path, col: int, dpi: int = 300):
    """渲染一列，返回 (RGB 数组, 四条横框线, 左右框线)。"""
    d = fitz.open(pdf)
    x0, x1 = GHATAK_COLS[col]
    pix = d[0].get_pixmap(dpi=dpi, clip=fitz.Rect(x0, 0.4, x1, 164.09))
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].astype(int)
    dark = a.max(axis=2) < 70
    rows = _runs(np.where(_maxrun(dark) > 0.55 * a.shape[1])[0])
    top = rows[0][0]
    # 顶框那一行里还有左侧的刻度数字，取最长的连续黑段才是框线
    xs = np.where(dark[top + 1])[0]
    seg = max(_runs(xs), key=lambda t: t[1] - t[0])
    xl, xr = int(seg[0]), int(seg[1])
    return a, rows, (xl, xr)


def _med(x: np.ndarray, k: int = 5) -> np.ndarray:
    pad = np.pad(x, k // 2, mode="edge")
    return np.array([np.median(pad[i:i + k]) for i in range(x.size)])


def despike(y: np.ndarray, k: int = 9, n_sigma: float = 3.0) -> np.ndarray:
    """去掉红色箭头尖戳进曲线造成的孤立尖刺（真实节点是平滑的 V 形，不会被误杀）。"""
    y = np.asarray(y, dtype=float)
    good = np.isfinite(y)
    if good.sum() < k + 2:
        return y
    base = np.interp(np.arange(y.size), np.where(good)[0], y[good])
    med = _med(base, k)
    dev = base - med
    mad = 1.4826 * np.median(np.abs(dev[good])) or 1.0
    bad = good & (np.abs(dev) > n_sigma * mad) & (np.abs(dev) > 0.03 * np.nanmax(y))
    if bad.sum() == 0:
        return y
    out = y.copy()
    out[bad] = np.nan
    return out


def _panel_bounds(rows, order: int, xlr):
    xl, xr = xlr
    top_group, bot_group = rows[2 * order], rows[2 * order + 1]
    y0 = top_group[1] + 1          # 上框线之下
    y1 = bot_group[0] - 1          # 下框线之上
    return y0, y1, xl + 3, xr - 3


def extract_ghatak(pdf: Path, dpi: int = 300):
    out = {}
    cols = {c: load_ghatak_column(pdf, c, dpi) for c in (1, 2)}
    for name, cfg in GHATAK_PANELS.items():
        a, rows, xlr = cols[cfg["col"]]
        y0, y1, xi0, xi1 = _panel_bounds(rows, cfg["order"], xlr)
        R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
        red = (R > 150) & (G < 120) & (B < 120)
        blue = (B - G) > 85

        # --- 纵轴：框 = 0..i_max；用左轴刻度线做一致性检查 ---
        band = a[y0:y1 + 1, xi0:xi0 + 8].max(axis=2) < 70
        tick_rows = np.where(band.sum(axis=1) >= 3)[0]
        i_per_px = cfg["i_max"] / float(y1 - y0)
        centers = np.array([(s + e) / 2 for s, e in _runs(tick_rows)], dtype=float)
        if centers.size >= 2:
            gaps = np.diff(centers)
            if np.any(np.abs(gaps - np.median(gaps)) > 3.5):
                raise RuntimeError(f"{name}: 左轴刻度不等距 {centers}，纵轴标定不可信")
            step_nA = float(np.median(gaps)) * i_per_px
            if not (20.0 <= step_nA <= 250.0):
                raise RuntimeError(f"{name}: 刻度间距 {step_nA:.1f} nA 不合理（i_max 可能写错）")
        i_zero_row = float(y1)

        n = y1 - y0 + 1
        cols_idx = np.arange(xi0, xi1 + 1)
        B = (cols_idx - xi0) / (xi1 - xi0) * 16.0

        ic_red = np.full(cols_idx.size, np.nan)
        ic_dark = np.full(cols_idx.size, np.nan)
        for j, x in enumerate(cols_idx):
            if cfg["has_fit"]:
                rr = np.where(red[y0:y1 + 1, x])[0]
                if rr.size:
                    ic_red[j] = (i_zero_row - (y0 + rr.max())) * i_per_px
            # 深蓝块：从 I=0 往上走（底部 5 行有坐标刻度线，跳过；允许 ≤3 行缺口）
            yb = y1 - 5
            m = blue[y0:yb + 1, x][::-1]
            if m[:6].any():
                i = last = miss = 0
                while i < m.size:
                    if m[i]:
                        last, miss = i, 0
                    else:
                        miss += 1
                        if miss > 3:
                            break
                    i += 1
                if last > 0:
                    ic_dark[j] = (i_zero_row - (yb - last)) * i_per_px

        # 红线是虚线、且箭头尖会戳进曲线：先补缺列，再按局部中值去尖刺
        idx = np.arange(ic_red.size)
        if np.isfinite(ic_red).any():
            good = np.isfinite(ic_red)
            ic_red = np.interp(idx, idx[good], ic_red[good])
            ic_red = despike(ic_red)
            good = np.isfinite(ic_red)
            ic_red = np.interp(idx, idx[good], ic_red[good])
        if np.isfinite(ic_dark).any():
            good = np.isfinite(ic_dark)
            ic_dark = np.interp(idx, idx[good], ic_dark[good]) if good.sum() > 2 else ic_dark
        out[name] = dict(B=B, Ic_red=ic_red, Ic_dark=ic_dark, i_per_px=i_per_px,
                         Vg=cfg["Vg"], has_fit=cfg["has_fit"], i_max=cfg["i_max"],
                         frame=(xi0, xi1, y0, y1), img=a[y0:y1 + 1, xi0:xi1 + 1])
    return out


# ---------------------------------------------------------------------------
# Ghatak 2018 Fig.S3：另一器件（device 2）的四张 I_c(B) 图，色标在框外，最干净
# ---------------------------------------------------------------------------
# 版面（300 dpi，px）：2×2；列框线已核对为 222/1389 与 1940/3107
SI_LAYOUT = [
    dict(row=(46, 649), col=(222, 1389), Vg=60, i_max_ua=0.4),
    dict(row=(46, 649), col=(1940, 3107), Vg=20, i_max_ua=0.3),
    dict(row=(880, 1484), col=(226, 1393), Vg=0, i_max_ua=0.2),
    dict(row=(880, 1484), col=(1952, 3119), Vg=-20, i_max_ua=0.1),
]


def _b_axis_from_ticks(dark, x0, x1, y_frame):
    """图 S3 的刻度线朝外：在下框线下方 6–18 px 找刻度，按第一个=0 标定 B 轴。"""
    band = dark[y_frame:y_frame + 18, x0:x1 + 1]
    cols = np.where(band.sum(axis=0) >= 6)[0] + x0
    groups = _runs(cols, gap=4)
    if len(groups) < 3:
        raise RuntimeError(f"Fig.S3 B 轴刻度识别失败: {groups}")
    centers = np.array([(a + b) / 2 for a, b in groups])
    n = centers.size
    step_mT = 14.0 / (n - 1) if n >= 7 else 12.0 / (n - 1)
    scale = float(np.median(np.diff(centers))) / step_mT
    if not (20.0 < scale < 200.0):
        raise RuntimeError(f"Fig.S3 B 轴标度异常: {scale:.2f} px/mT")
    return float(centers[0]), scale


def extract_ghatak_si(pdf: Path, dpi: int = 300):
    d = fitz.open(pdf)
    pix = d[0].get_pixmap(dpi=dpi)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].astype(int)
    dark = a.max(axis=2) < 70
    blue = (a[:, :, 2] - a[:, :, 1]) > 85

    out = {}
    for cfg in SI_LAYOUT:
        (yt, yb), (xl, xr) = cfg["row"], cfg["col"]
        # 版面核对：左右框线必须在面板高度上几乎全是黑的
        for xf in (xl, xr):
            if dark[yt:yb, xf].mean() < 0.9:
                raise RuntimeError(f"Fig.S3 框线 {xf} 不是竖线，版面假设失效")
        x_b0, px_per_mT = _b_axis_from_ticks(dark, xl, xr, yb + 2)
        y0, y1 = yt + 2, yb - 2
        i_max = cfg["i_max_ua"] * 1e3  # nA
        i_per_px = i_max / float(y1 - y0)

        ncol = len(range(xl + 2, xr))
        ic = np.full(ncol, np.nan)
        for j, x in enumerate(range(xl + 2, xr)):
            yy = y1 - 5
            m = blue[y0:yy + 1, x][::-1]
            if not m[:6].any():
                continue
            i = last = miss = 0
            while i < m.size:
                if m[i]:
                    last, miss = i, 0
                else:
                    miss += 1
                    if miss > 3:
                        break
                i += 1
            if last > 0:
                # m[0] 对应行 yy（I=0 附近），所以暗区顶端距 I=0 正好 last 个像素
                ic[j] = last * i_per_px

        xs = np.arange(xl + 2, xr)
        B = (xs - x_b0) / px_per_mT
        out[f"figS3_vg{cfg['Vg']:+d}"] = dict(
            B=B, Ic=ic, Vg=cfg["Vg"], i_max=i_max, px_per_mT=px_per_mT,
            frame=(xl, xr, y0, y1), img=a[y0:y1 + 1, xl:xr],
        )
    return out


# ---------------------------------------------------------------------------
# Kim 2025 Fig.4(a)：Ic+（红）与 Ic−（蓝）两个临界电流，标记是矢量圆点
# ---------------------------------------------------------------------------
# 轴标定来自 PDF 文字层的刻度标签位置（精确，无需识别像素）
KIM_AXES = dict(x_of_b0=143.0, pt_per_mT=1.2346, y_of_i0=242.0, pt_per_uA=33.72)
KIM_PANEL = (110, 300, 150, 320)  # panel (a) 的 (x0, x1, y0, y1) pt，用于筛掉其他 panel 的点
# panel (a) 里还有插图（右上）和图例（右下），它们的彩色标记也是 fill 路径，必须排除
KIM_EXCLUDE = [(193, 252, 163, 232), (262, 294, 256, 314)]


def extract_kim(pdf: Path):
    d = fitz.open(pdf)
    p = d[17]
    x0, x1, y0, y1 = KIM_PANEL
    ax = KIM_AXES
    out = {}
    for name, colour in (("Icplus", (1.0, 0.0, 0.0)), ("Icminus", (0.0, 0.0, 1.0))):
        pts = []
        for dr in p.get_drawings():
            if dr.get("fill") != colour:
                continue
            r = dr["rect"]
            if not (x0 <= r.x0 and r.x1 <= x1 and y0 <= r.y0 and r.y1 <= y1):
                continue
            cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            # 图例里的两个彩色线段也在 panel 内：宽高比 >2 的细长条剔除
            if max(r.width, r.height) / max(min(r.width, r.height), 1e-6) > 2.5:
                continue
            if any(ex0 <= cx <= ex1 and ey0 <= cy <= ey1
                   for (ex0, ex1, ey0, ey1) in KIM_EXCLUDE):
                continue
            pts.append(((cx - ax["x_of_b0"]) / ax["pt_per_mT"],
                        (ax["y_of_i0"] - cy) / ax["pt_per_uA"]))
        pts.sort()
        arr = np.array(pts)
        B, I = arr[:, 0], arr[:, 1]
        # 物理解理过滤：Ic+ 必须 ≥0、Ic− 必须 ≤0，且都不超过纵轴 ±2 μA；
        # 图例里的两个彩色圆点与插图里的灰色小点由此被剔掉。
        if name == "Icplus":
            keep = (I >= 0.0) & (I <= 2.0) & (B >= -20.0) & (B <= 120.0)
        else:
            keep = (I <= 0.0) & (I >= -2.0) & (B >= -20.0) & (B <= 120.0)
        B, I = B[keep], I[keep]
        # 同一个 B 有多点时取中值（数据点本身是按 B 扫描的，重复是渲染重叠）
        ub, inv = np.unique(np.round(B, 3), return_inverse=True)
        ui = np.array([np.median(I[inv == k]) for k in range(ub.size)])
        out[name] = dict(B=ub, Ic_uA=ui)
    return out


# ---------------------------------------------------------------------------
# Suominen 2017 Fig.1(c)：光栅图是"转置"的（行 = B，列 = I）
# ---------------------------------------------------------------------------
def extract_suominen(pdf: Path):
    d = fitz.open(pdf)
    p = d[0]
    pix = p.get_pixmap(dpi=300)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].astype(int)
    dark = a.max(axis=2) < 70
    rows = _runs(np.where(_maxrun(dark) > 0.7 * a.shape[1])[0])
    # panel (c) 是最后一段大方框
    y0g, y1g = rows[-2], rows[-1]
    line = np.where(dark[y0g[0] + 1])[0]
    xi0, xi1 = int(line.min()), int(line.max())

    # 直接取原始光栅（比 300 dpi 渲染更干净）
    xref = p.get_images(full=True)[0][0]
    pm = fitz.Pixmap(d, xref)
    if pm.n - pm.alpha >= 4:
        pm = fitz.Pixmap(fitz.csRGB, pm)
    m = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3].astype(int)
    lum = m.mean(axis=2)
    H, W = lum.shape
    # 光栅是转置的：行 = I（-400..400 nA），列 = B（-10..10 mT）
    b_of_col = -10.0 + (np.arange(W) + 0.5) / W * 20.0
    i_of_row = -400.0 + (np.arange(H) + 0.5) / H * 800.0
    r0 = int(np.argmin(np.abs(i_of_row)))  # I=0 那一行

    ic = np.full(W, np.nan)
    for c in range(W):
        seg = lum[:, c] < 60
        # I=0 附近有一条合并四个象限留下的亮缝：找最近的一段暗区，允许 ≤3 行缺口
        near = np.where(seg[max(0, r0 - 4):r0 + 5])[0]
        if near.size == 0:
            continue
        start = max(0, r0 - 4) + int(near[np.argmin(np.abs(near + max(0, r0 - 4) - r0))])
        i = j = start
        k = start
        miss = 0
        while k - 1 >= 0:            # 往上：k 负责跨缺口，i 只记真正的暗行
            if seg[k - 1]:
                k -= 1
                i = k
                miss = 0
            else:
                miss += 1
                if miss > 3:
                    break
                k -= 1
        k = start
        miss = 0
        while k + 1 < H:
            if seg[k + 1]:
                k += 1
                j = k
                miss = 0
            else:
                miss += 1
                if miss > 3:
                    break
                k += 1
        ic[c] = (j - i + 1) / 2.0 * (800.0 / H)
    return dict(B=b_of_col, Ic_nA=ic, frame=(xi0, xi1, int(y0g[0]), int(y1g[0])),
                raster=(H, W), px_mT=20.0 / W)


# ---------------------------------------------------------------------------
# 写出数据产品 + QC 图
# ---------------------------------------------------------------------------
GHATAK_META = dict(
    paper="S. Ghatak et al., Nano Lett. 2018, DOI 10.1021/acs.nanolett.8b02029 (arXiv:1803.09976)",
    device="ghatak2018_dev1", figure="Fig.3",
    W_um=2.9, L_j_um=0.070, lambda_L_nm=16.0, T_K=0.008,
    field_orientation="perpendicular to film (inferred, see configs/devices.yaml notes)",
    digitization=(
        "New-Fig3.pdf（arXiv e-print 源）300 dpi 渲染；panel 由黑色框线定位（x:83..476 ↔ 0–16 mT，"
        "y: 框底=0、框顶=i_max）；Ic 取作者红色 MaxEnt 拟合虚线的每列最低点（避箭头），"
        "虚线缺口插值 + 局部中值去尖刺；另用 dV/dI=0 的深蓝块上边界（dark）作独立诊断。"
    ),
)
SUOMINEN_META = dict(
    paper="H. J. Suominen et al., PRB 95, 035307 (2017), arXiv:1611.00190",
    device="suominen2017_dev", figure="Fig.1(c)",
    W_um=1.5, L_j_um=0.45, lambda_L_nm=16.0, T_K=0.030,
    field_orientation="perpendicular to film (B_z)",
    digitization=(
        "fig1ed9.pdf（e-print 源）里的 200×201 光栅热图；光栅是转置的：列=B(−10..10 mT)、行=I(−400..400 nA)；"
        "每列从 I=0 向上找连续暗区（R≈0）的半宽，即 Ic。像素分辨率 0.1 mT。"
    ),
)


def _sigma_red(ic, i_per_px, ic_dark, i_max):
    """主曲线不确定度：像素量化 + 相对标定 + 与 dark 边界之差的系统项。"""
    ic = np.asarray(ic, dtype=float)
    px = 1.5 * i_per_px
    rel = 0.02
    both = np.isfinite(ic_dark) & (ic > 0.1 * i_max) & np.isfinite(ic)
    if both.sum() > 5:
        r = ic_dark[both] / ic[both] - 1.0
        sys_rel = float(np.clip(np.nanpercentile(np.abs(r), 75), 0.05, 0.25))
    else:
        sys_rel = 0.10
    sig = np.sqrt(px**2 + (np.hypot(rel, sys_rel) * ic) ** 2)
    return sig, sys_rel


def _write_curve(path: Path, B, Ic, sigma, src, clip):
    """CSV：B_mT, Ic_nA, Ic_norm, sigma_nA, sigma_rel, src, clipped。"""
    Ic = np.asarray(Ic, dtype=float)
    norm = Ic / np.nanmax(Ic)
    srcs = [src] * Ic.size if isinstance(src, str) else list(src)
    lines = ["B_mT,Ic_nA,Ic_norm,sigma_nA,sigma_rel,src,clipped"]
    for b, ic, n, s_, sg, c in zip(B, Ic, norm, sigma, srcs, clip):
        rel = s_ / ic if ic > 0 else 1.0
        lines.append(f"{b:.4f},{ic:.3f},{n:.6f},{s_:.3f},{rel:.4f},{sg},{int(c)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ghatak", type=Path, required=True, help="New-Fig3.pdf")
    ap.add_argument("--suominen", type=Path, required=True, help="fig1ed9.pdf")
    ap.add_argument("--kim", type=Path, required=True, help="arXiv 2510.03736 PDF（第 18 页为 Fig.4）")
    ap.add_argument("--out", type=Path, default=Path("data/real"))
    ap.add_argument("--no-fig", action="store_true", help="跳过 QC 图")
    args = ap.parse_args(argv)

    g = extract_ghatak(args.ghatak)
    s = extract_suominen(args.suominen)
    gdir = args.out / "ghatak2018"
    sdir = args.out / "suominen2017"
    gdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)

    manifest = {"n_curves": 0, "papers": [], "generated_by": "scripts/digitize_real_data.py"}
    curves_meta = []
    for name, d in g.items():
        ic = d["Ic_red"] if d["has_fit"] else d["Ic_dark"]
        src = "red_fit" if d["has_fit"] else "dark_boundary"
        sigma, sys_rel = _sigma_red(ic, d["i_per_px"], d["Ic_dark"], d["i_max"])
        clipped = (ic > 0.97 * d["i_max"]).astype(int)
        fname = f"{name}_vg{d['Vg']:+d}.csv".replace("+", "p").replace("-", "m")
        _write_curve(gdir / fname, d["B"], ic, sigma, src, clipped)
        curves_meta.append(dict(
            id=f"ghatak2018_{name}", file=fname, Vg_V=d["Vg"], source=src,
            B_mT=[float(d["B"][0]), float(d["B"][-1])], n=len(d["B"]),
            i_max_nA=d["i_max"], ic_max_nA=float(np.nanmax(ic)),
            sigma_model=f"sqrt((1.5px*{d['i_per_px']:.3f})^2 + (hypot(0.02,{sys_rel:.3f})*Ic)^2)",
            n_clipped=int(clipped.sum()),
            dark_boundary_median_dev=(
                float(np.nanmedian(d["Ic_dark"][ic > 0.1 * d["i_max"]] / ic[ic > 0.1 * d["i_max"]] - 1))
                if np.isfinite(d["Ic_dark"]).any() else None),
        ))
        print(f"{name}: Vg={d['Vg']:+4d} V  n={len(d['B']):3d}  Ic_max={np.nanmax(ic):6.1f} nA  "
              f"sys={sys_rel * 100:.1f}%  clipped={clipped.sum()}")

    (gdir / "curve.json").write_text(
        json.dumps({**GHATAK_META, "curves": curves_meta}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    # --- Suominen ---
    ic = s["Ic_nA"]
    ok = np.isfinite(ic)
    B, ic = s["B"][ok], ic[ok]
    sig = np.sqrt((800.0 / s["raster"][0] / 2) ** 2 + (0.05 * ic) ** 2)
    _write_curve(sdir / "fig1c.csv", B, ic, sig, "dark_boundary", np.zeros(B.size, int))
    (sdir / "curve.json").write_text(json.dumps({
        **SUOMINEN_META,
        "curves": [dict(id="suominen2017_fig1c", file="fig1c.csv", Vg_V=None,
                        source="dark_boundary", B_mT=[float(B[0]), float(B[-1])], n=int(B.size),
                        px_mT=s["px_mT"], ic_max_nA=float(ic.max()),
                        sigma_model="sqrt((4 nA)^2 + (0.05*Ic)^2)")],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"suominen: n={B.size}  Ic_max={ic.max():.1f} nA  B=[{B[0]:.2f},{B[-1]:.2f}] mT")

    manifest["papers"] = ["ghatak2018", "suominen2017", "kim2025"]
    manifest["n_curves"] = len(curves_meta) + 1 + 2
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- Kim 2025（第三篇）：Fig.4(a) 的 Ic+ / Ic− ---
    kim = extract_kim(args.kim)
    kdir = args.out / "kim2025"
    kdir.mkdir(parents=True, exist_ok=True)
    kim_meta = []
    for name, d in kim.items():
        ic = d["Ic_uA"] * 1e3  # nA
        sig = np.sqrt((10.0) ** 2 + (0.03 * np.abs(ic)) ** 2)
        fname = f"fig4a_{name.lower()}.csv"
        _write_curve(kdir / fname, d["B"], ic, sig, "vector_marker", np.zeros(ic.size, int))
        kim_meta.append(dict(id=f"kim2025_{name}", file=fname, source="vector_marker",
                             B_mT=[float(d["B"][0]), float(d["B"][-1])], n=int(ic.size),
                             ic_max_nA=float(np.abs(ic).max()),
                             sigma_model="sqrt((10 nA)^2 + (0.03 Ic)^2)"))
        print(f"kim {name}: n={ic.size}  Ic_max={np.abs(ic).max():.0f} nA  "
              f"B=[{d['B'][0]:.1f},{d['B'][-1]:.1f}] mT")
    (kdir / "curve.json").write_text(json.dumps({
        "paper": "R.-H. Kim et al., arXiv:2510.03736 (2025)",
        "device": "kim2025_nanoribbon_J1",
        "figure": "Fig.4(a)",
        "W_nm": 317.0, "L_j_nm": 125.0, "lambda_L_nm": 67.0, "d_eff_nm": 258.0,
        "T_K": 2.7,
        "field_orientation": "perpendicular to substrate (B_z)",
        "digitization": (
            "PDF 第 18 页的矢量圆点（fill=red/blue 的填充路径）取中心，"
            "轴标定来自文字层刻度标签（x: 0/50/100 mT → 143.0/204.7/266.5 pt；"
            "y: 2/1/0/−1/−2 μA → 174.5/208.2/242.0/275.7/309.4 pt）。"
            "Ic+ 必须 ≥0、Ic− 必须 ≤0 作为物理解理过滤（剔除图例与插图点）。"
        ),
        "caveat": ("Ic+ 与 Ic− 是同一 B 下的两个临界电流；本项目 v3 正演只给单条 "
                   "Ic(B)，且严格满足 Ic+ = |Ic−|，因此 Ic+/Ic− 的劈裂是本轮模型"
                   "解释不了的部分（报告里作为模型残差单独报）。"),
        "curves": kim_meta,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.no_fig:
        _make_qc_figure(g, s, args.out)
    print(f"写出 {args.out}（{manifest['n_curves']} 条曲线 / {len(manifest['papers'])} 篇论文）")


def _make_qc_figure(g, s, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, (name, d) in zip(axes.ravel(), g.items()):
        ax.imshow(d["img"], extent=[0, 16, 0, d["i_max"]], aspect="auto")
        ax.plot(d["B"], d["Ic_red"], "r.", ms=1.2, label="red fit")
        ax.plot(d["B"], d["Ic_dark"], "c.", ms=1.0, label="dark boundary")
        ax.set_title(f"{name}  Vg={d['Vg']:+d} V")
        ax.set_xlabel("B (mT)")
        ax.set_ylabel("Ic (nA)")
    ax = axes[1, 2]
    ax.plot(s["B"], s["Ic_nA"], "k.-", ms=4, lw=0.8)
    ax.set_title("suominen fig1c Ic(B)")
    ax.set_xlabel("B (mT)")
    ax.set_ylabel("Ic (nA)")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out / "digitization_qc.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
