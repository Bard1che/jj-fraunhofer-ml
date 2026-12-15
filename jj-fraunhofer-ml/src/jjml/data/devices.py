"""器件/材料注册表的加载与适用域表（M8 现实性审计）。

数据源：`configs/devices.yaml`（每个参数带 grade 与 source，见文件头说明）。
本模块只做三件事：

1. 读 YAML → 结构化 dict（`load_registry`）；
2. 把 nm/μm/mT 统一换成 SI，算 Λ、ℓ、λ_J、d_eff、Fraunhofer 周期（`device_domain_rows`）；
3. 给出材料栈的采样先验（`material_priors`），供 M9 的 v3 数据生成直接用。

不做的事：不给缺项插值。缺几何参数的器件返回 `status="incomplete"`，
并把缺的字段列出来——"器件参数缺失"本身就是 M8 的结论之一。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..physics import applicability as ap

__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "GRADE_ORDER",
    "load_registry",
    "param_value",
    "param_span",
    "device_domain_rows",
    "material_priors",
]

DEFAULT_REGISTRY_PATH = "configs/devices.yaml"
GRADE_ORDER = {"A": 0, "B": 1, "C": 2, "n/a": 3}

_UM = 1e-6
_NM = 1e-9


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    """读取器件/材料注册表。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到器件注册表: {p}")
    with open(p, encoding="utf-8") as fh:
        reg = yaml.safe_load(fh)
    if not isinstance(reg, dict) or "devices" not in reg or "materials" not in reg:
        raise ValueError("devices.yaml 必须含 materials 与 devices 两节")
    return reg


def param_value(entry: dict | None) -> float | None:
    """取参数的标称值（value 或 range 的几何中值），缺项返回 None。"""
    if not entry:
        return None
    value = entry.get("value")
    if value is not None:
        return float(value)
    rng = entry.get("range")
    if rng:
        lo, hi = float(rng[0]), float(rng[1])
        return float(np.sqrt(lo * hi))
    return None


def param_span(entry: dict | None) -> tuple[float, float] | None:
    """取参数的 (下限, 上限)；单值视为退化区间，缺项返回 None。"""
    if not entry:
        return None
    rng = entry.get("range")
    if rng:
        return (float(rng[0]), float(rng[1]))
    value = entry.get("value")
    if value is None:
        return None
    return (float(value), float(value))


def _worst_grade(*grades: str | None) -> str:
    known = [g for g in grades if g]
    if not known:
        return "n/a"
    return max(known, key=lambda g: GRADE_ORDER.get(g, 9))


def device_domain_rows(registry: dict[str, Any]) -> list[dict[str, Any]]:
    """对每个器件/archetype 计算适用域，返回 JSON 友好的行。

    - `pearl_nm` 用超导电极厚度 `d_sc`（Clem 的 d 是电极膜厚）；
    - `d_eff` 优先用显式 `d_eff_nm`，否则 `L_j + 2λ_L`；
    - Clem 判据里的 `min(L, W)` 用**条带/电极长度 `L_s`**，不是结长 `L_j`
      （Clem 2010 的条带长 L 是电极沿电流方向的延伸；`L_j` 是势垒间隙，只进 d_eff）。
      缺 `L_s` 时退化为 W；
    - j_c 为区间时按两端各算一次，`*_lo` 用低 j_c、`*_hi` 用高 j_c；
      自场/序参量判据取**最坏**端（高 j_c → 更小的 λ_J、ℓ）。
    """
    rows: list[dict[str, Any]] = []
    for dev_id, dev in (registry.get("devices") or {}).items():
        params = dev.get("params") or {}
        measured = dev.get("measured") or {}
        W_um = param_value(params.get("W_um"))
        L_j_um = param_value(params.get("L_j_um"))
        L_s_um = param_value(params.get("L_s_um"))
        d_eff_nm = param_value(params.get("d_eff_nm"))
        d_film_nm = param_value(params.get("d_film_nm"))
        d_sc_nm = param_value(params.get("d_sc_nm")) or d_film_nm
        lam_nm = param_value(params.get("lambda_L_nm"))
        j_span = param_span(params.get("j_c_A_cm2"))

        row: dict[str, Any] = {
            "id": dev_id,
            "label": dev.get("label", dev_id),
            "kind": dev.get("kind", "device"),
            "material": dev.get("material"),
            "reference": dev.get("reference"),
            "grades": {
                "W": (params.get("W_um") or {}).get("grade"),
                "L_j": (params.get("L_j_um") or {}).get("grade"),
                "L_s": (params.get("L_s_um") or {}).get("grade"),
                "d_sc": (params.get("d_sc_nm") or {}).get("grade"),
                "lambda_L": (params.get("lambda_L_nm") or {}).get("grade"),
                "j_c": (params.get("j_c_A_cm2") or {}).get("grade"),
            },
            "status": "ok",
        }

        missing = [name for name, val in (("W_um", W_um), ("lambda_L_nm", lam_nm)) if val is None]
        if d_eff_nm is None and L_j_um is None:
            missing.append("L_j_um 或 d_eff_nm")
        if j_span is None:
            missing.append("j_c_A_cm2")
        if missing:
            row["status"] = "incomplete"
            row["missing"] = missing
            row["W_um"] = W_um
            row["L_j_um"] = L_j_um
            row["lambda_L_nm"] = lam_nm
            row["j_c_span_A_cm2"] = list(j_span) if j_span else None
            rows.append(row)
            continue

        lam = float(lam_nm) * _NM
        W = float(W_um) * _UM
        L_j = float(L_j_um) * _UM if L_j_um is not None else None
        L_s = float(L_s_um) * _UM if L_s_um is not None else None
        d_eff = float(d_eff_nm) * _NM if d_eff_nm is not None else ap.magnetic_thickness(L_j, lam)
        d_sc = float(d_sc_nm) * _NM
        # Clem 判据用条带长 L_s（缺省退化为 W），与结长 L_j 分开
        L_char = min(L_s, W) if L_s is not None else W

        pearl = ap.pearl_length(lam, d_sc)
        period = ap.fraunhofer_period(W, d_eff)
        j_lo = j_span[0] * ap.j_c_a_cm2(1.0)
        j_hi = j_span[1] * ap.j_c_a_cm2(1.0)
        ell_lo = ap.clem_length(lam, j_hi)  # 高 j_c → 更小的 ℓ（最坏）
        ell_hi = ap.clem_length(lam, j_lo)
        lj_lo = ap.josephson_penetration(j_hi, d_eff)
        lj_hi = ap.josephson_penetration(j_lo, d_eff)

        r_screen = pearl / L_char
        r_self_lo = W / lj_hi
        r_self_hi = W / lj_lo
        r_ell_lo = W / ell_hi
        r_ell_hi = W / ell_lo

        row.update(
            {
                "W_um": W * 1e6,
                "L_j_um": None if L_j is None else L_j * 1e6,
                "L_s_um": None if L_s is None else L_s * 1e6,
                "L_char_um": L_char * 1e6,
                "lambda_clem": None if L_s is None else L_s / W,
                "d_sc_nm": d_sc * 1e9,
                "lambda_L_nm": lam_nm,
                "d_eff_nm": d_eff * 1e9,
                "d_eff_source": "explicit" if d_eff_nm is not None else "L_j+2λ_L",
                "j_c_span_A_cm2": list(j_span),
                "pearl_nm": pearl * 1e9,
                "clem_span_um": [ell_hi * 1e6, ell_lo * 1e6],
                "lambdaJ_span_um": [lj_hi * 1e6, lj_lo * 1e6],
                "fraunhofer_period_mT": period * 1e3,
                "ratio_pearl": float(r_screen),
                "ratio_self_field_span": [float(r_self_lo), float(r_self_hi)],
                "ratio_order_parameter_span": [float(r_ell_lo), float(r_ell_hi)],
                "screening": ap.screening_verdict(r_screen),
                "self_field": ap.self_field_verdict(r_self_hi),
                "order_parameter": ap.order_parameter_verdict(r_ell_hi),
                "grade_overall": _worst_grade(
                    (params.get("W_um") or {}).get("grade"),
                    (params.get("L_j_um") or {}).get("grade"),
                    (params.get("L_s_um") or {}).get("grade"),
                    (params.get("d_sc_nm") or {}).get("grade"),
                    (params.get("lambda_L_nm") or {}).get("grade"),
                    (params.get("j_c_A_cm2") or {}).get("grade"),
                ),
            }
        )
        if L_j is not None:
            row["flux_focusing_gu"] = ap.gu_flux_focusing(W, L_j)
        measured_db = (measured.get("dI_dB_mT") or {}).get("value")
        if measured_db:
            row["measured_dI_dB_mT"] = float(measured_db)
            row["measured_over_expected"] = float(measured_db) / (period * 1e3)
        rows.append(row)
    return rows


def material_priors(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """材料栈先验（SI 单位，供 M9 采样用）。

    每个材料给出 `lambda_L`（m）、`d_sc` 区间（m）、`j_c` 区间（A/m²）、Tc（K）
    以及各项 grade/source，便于 v3 数据集在 HDF5 attrs 里写清先验出处。
    """
    out: dict[str, dict[str, Any]] = {}
    for name, mat in (registry.get("materials") or {}).items():
        d_span = param_span(mat.get("d_sc_nm")) or (50.0, 50.0)
        j_span = param_span(mat.get("j_c_A_cm2")) or (1e3, 1e3)
        out[name] = {
            "label": mat.get("label", name),
            "lambda_L_nm": param_value(mat.get("lambda_L_0_nm")),
            "Tc_K": param_value(mat.get("Tc_K")),
            "d_sc_nm_span": list(d_span),
            "j_c_A_cm2_span": list(j_span),
            "j_c_A_m2_span": [j_span[0] * 1e4, j_span[1] * 1e4],
            "sources": {
                key: (mat.get(key) or {}).get("source")
                for key in ("lambda_L_0_nm", "Tc_K", "d_sc_nm", "j_c_A_cm2")
            },
            "grades": {
                key: (mat.get(key) or {}).get("grade")
                for key in ("lambda_L_0_nm", "Tc_K", "d_sc_nm", "j_c_A_cm2")
            },
        }
    return out
