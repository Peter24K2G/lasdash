"""CCUS Well Suitability Index (WSI) — 100 % LAS-data-driven scoring.

Computes a multi-criteria index to rank each well for geological CO₂
storage using **only** information already present in the LAS files
(curves + headers).  No external / manual parameters are required
beyond a small set of petrophysical constants that the user may tune
(Vsh method, matrix density, Vsh cutoff, Sw_irr).

Sub-indices
-----------
I_cap   — Reservoir capacity & injectivity
            (φ_e, k_Coates, h_net, depth suitability for supercritical CO₂)
I_seal  — Containment / seal quality
            (max continuous shale thickness, seal-to-reservoir ratio,
             Vsh intensity in seal intervals, number of seal barriers)
I_well  — Wellbore condition & data quality
            (caliper washout %, well vintage from header/filename,
             CBL availability, curve-family completeness)
I_pres  — Pressure & fluid indicators
            (has direct pressure measurements, Sw from Archie if Rt
             available, sub-hydrostatic bonus for depleted reservoirs)

Final index
-----------
WSI = DCS × (w₁·I_cap + w₂·I_seal + w₃·I_well + w₄·I_pres)

Default weights (adapted from Bachu 2003; IEAGHG 2009):
  w₁ = 0.30   (capacity)
  w₂ = 0.35   (seal / containment — most critical for safety)
  w₃ = 0.15   (wellbore condition)
  w₄ = 0.20   (pressure / fluid)

DCS ∈ [0.5, 1.0] penalises wells with sparse log suites.

Categories
----------
  Excelente    WSI ≥ 0.80
  Bueno        WSI ≥ 0.60
  Moderado     WSI ≥ 0.40
  Pobre        WSI ≥ 0.20
  No viable    WSI < 0.20
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from lasdash.petrophysics import (
    vshale_gr,
    porosity_density,
    porosity_neutron_density,
    porosity_effective,
    permeability_coates,
    net_to_gross,
    seal_thickness,
    archie_sw,
)

# ===================================================================
# Utility
# ===================================================================

def _linear_score(value: float, bad: float, good: float) -> float:
    """Map *value* linearly to [0, 1] where *bad* → 0 and *good* → 1."""
    if good == bad:
        return 0.5
    score = (value - bad) / (good - bad)
    return float(np.clip(score, 0.0, 1.0))


def _depth_to_metres(depth: np.ndarray, unit: str) -> np.ndarray:
    """Convert depth array to metres if in feet."""
    if unit.strip().upper() in ("F", "FT", "FEET"):
        return depth * 0.3048
    return depth


# ===================================================================
# Sub-index 1: Reservoir Capacity & Injectivity  (I_cap)
# ===================================================================

def score_capacity(
    phi_e_avg: float,
    perm_avg_md: float,
    h_net_m: float,
    max_depth_m: float,
) -> dict:
    """I_cap ∈ [0, 1] — derived entirely from LAS petrophysics.

    Component scoring (linear interpolation):
    ──────────────────────────────────────────
    Porosity         poor < 5 %  …  excellent > 20 %
    Permeability     poor < 1 mD …  excellent > 100 mD  (log-scale)
    Net thickness    poor < 5 m  …  excellent > 40 m
    Depth suitability
        Supercritical CO₂ window: 800 – 3 000 m → score = 1.0
        < 800 m → linearly 300→0, 800→1
        > 3 000 m → linearly 3 000→1, 5 000→0
    """
    s_phi  = _linear_score(phi_e_avg * 100, 5, 20)
    s_perm = _linear_score(
        np.log10(max(perm_avg_md, 0.01)),
        np.log10(1), np.log10(100),
    )
    s_hnet = _linear_score(h_net_m, 5, 40)

    # Depth window for supercritical CO₂
    if 800 <= max_depth_m <= 3000:
        s_depth = 1.0
    elif max_depth_m < 800:
        s_depth = _linear_score(max_depth_m, 300, 800)
    else:
        s_depth = 1.0 - _linear_score(max_depth_m, 3000, 5000)

    i_cap = (
        0.30 * s_phi
        + 0.25 * s_perm
        + 0.25 * s_hnet
        + 0.20 * s_depth
    )
    return {
        "I_cap": round(float(np.clip(i_cap, 0, 1)), 4),
        "detail": {
            "porosity_score": round(s_phi, 3),
            "permeability_score": round(s_perm, 3),
            "net_thickness_score": round(s_hnet, 3),
            "depth_score": round(s_depth, 3),
            "phi_e_avg": round(phi_e_avg, 4),
            "perm_avg_mD": round(perm_avg_md, 2),
            "h_net_m": round(h_net_m, 1),
            "max_depth_m": round(max_depth_m, 1),
        },
    }


# ===================================================================
# Sub-index 2: Seal / Containment Quality  (I_seal)
# ===================================================================

def score_seal(
    h_seal_max_m: float,
    n_seal_barriers: int,
    seal_to_total_ratio: float,
    vsh_seal_avg: float,
) -> dict:
    """I_seal ∈ [0, 1] — derived from Vsh-based seal analysis.

    Component scoring:
    ──────────────────
    Max seal thickness      poor < 10 m  …  excellent > 80 m
    Number of barriers      1 → 0.3, 2 → 0.6, ≥ 3 → 1.0
    Seal fraction           poor < 0.20  …  excellent > 0.60
    Vsh of seal             poor < 0.60  …  excellent > 0.85
    """
    s_hseal = _linear_score(h_seal_max_m, 10, 80)

    if n_seal_barriers >= 3:
        s_nbar = 1.0
    elif n_seal_barriers == 2:
        s_nbar = 0.6
    elif n_seal_barriers == 1:
        s_nbar = 0.3
    else:
        s_nbar = 0.0

    s_ratio = _linear_score(seal_to_total_ratio, 0.20, 0.60)
    s_vsh   = _linear_score(vsh_seal_avg, 0.60, 0.85)

    i_seal = (
        0.35 * s_hseal
        + 0.20 * s_nbar
        + 0.25 * s_ratio
        + 0.20 * s_vsh
    )
    return {
        "I_seal": round(float(np.clip(i_seal, 0, 1)), 4),
        "detail": {
            "seal_thickness_score": round(s_hseal, 3),
            "n_barriers_score": round(s_nbar, 3),
            "seal_ratio_score": round(s_ratio, 3),
            "vsh_seal_score": round(s_vsh, 3),
            "h_seal_max_m": round(h_seal_max_m, 1),
            "n_seal_barriers": n_seal_barriers,
            "seal_to_total_ratio": round(seal_to_total_ratio, 3),
            "vsh_seal_avg": round(vsh_seal_avg, 3),
        },
    }


# ===================================================================
# Sub-index 3: Wellbore Condition  (I_well)
# ===================================================================

def score_wellbore(
    washout_pct: float,
    well_year: int | None,
    has_cbl: bool,
    n_key_families: int,
    total_key_families: int = 7,
) -> dict:
    """I_well ∈ [0, 1] — derived from caliper, header, curve suite.

    Component scoring:
    ──────────────────
    Washout %        0 % → 1.0  …  > 40 % → 0.0  (inverted; less = better)
    Well vintage     ≥ 2000 → 1.0,  1990-2000 → 0.8,  1970-1990 → 0.5,  < 1970 → 0.3
    CBL available    True → 1.0,  False → 0.4
    Curve coverage   (n_key / 7)  [GR, RHOB, NPHI, DT, RT, PRES, CALI]

    Washout %  is derived from caliper vs bit size when both are
    available; when caliper is absent the score defaults to a neutral 0.6.
    """
    # Washout (lower is better)
    if washout_pct < 0:
        s_wash = 0.6  # no caliper data → neutral
    else:
        s_wash = 1.0 - _linear_score(washout_pct, 0, 40)

    # Vintage
    if well_year is None:
        s_age = 0.5  # unknown → neutral
    elif well_year >= 2000:
        s_age = 1.0
    elif well_year >= 1990:
        s_age = 0.8
    elif well_year >= 1970:
        s_age = 0.5
    else:
        s_age = 0.3

    s_cbl = 1.0 if has_cbl else 0.4
    s_curves = min(n_key_families / max(total_key_families, 1), 1.0)

    i_well = (
        0.30 * s_wash
        + 0.25 * s_age
        + 0.20 * s_cbl
        + 0.25 * s_curves
    )
    return {
        "I_well": round(float(np.clip(i_well, 0, 1)), 4),
        "detail": {
            "washout_score": round(s_wash, 3),
            "vintage_score": round(s_age, 3),
            "cbl_score": round(s_cbl, 3),
            "curve_coverage_score": round(s_curves, 3),
            "washout_pct": round(washout_pct, 1),
            "well_year": well_year,
            "has_cbl": has_cbl,
            "n_key_families": n_key_families,
        },
    }


# ===================================================================
# Sub-index 4: Pressure & Fluid  (I_pres)
# ===================================================================

def score_pressure_fluid(
    has_pressure: bool,
    sw_avg_reservoir: float | None,
    pressure_status: str = "UNKNOWN",
) -> dict:
    """I_pres ∈ [0, 1] — derived from pressure curves & Archie Sw.

    Component scoring:
    ──────────────────
    Direct pressure   True → 1.0,  False → 0.3
    Sw (reservoir)    Higher Sw → more aquifer support → better for CCUS
                      Sw < 0.3 → 0.2 (oil-saturated, less room for CO₂)
                      Sw ∈ 0.3–0.7 → linear 0.2–0.8
                      Sw > 0.7 → 1.0 (aquifer)
    Pressure status   DEPLETED → 0.9 (bonus: room for injection)
                      NORMAL → 0.7
                      OVERPRESSURED → 0.4 (injection harder)
                      UNKNOWN → 0.5

    When Sw is unavailable (no resistivity), a neutral 0.5 is used.
    """
    s_pres = 1.0 if has_pressure else 0.3

    if sw_avg_reservoir is not None:
        if sw_avg_reservoir >= 0.7:
            s_sw = 1.0
        elif sw_avg_reservoir >= 0.3:
            s_sw = _linear_score(sw_avg_reservoir, 0.3, 0.7) * 0.6 + 0.2
        else:
            s_sw = 0.2
    else:
        s_sw = 0.5  # neutral — no resistivity data

    status_map = {
        "DEPLETED": 0.9, "SUB-HYDROSTATIC": 0.9, "SUBHYDROSTATIC": 0.9,
        "NORMAL": 0.7, "HYDROSTATIC": 0.7,
        "OVERPRESSURED": 0.4, "SUPER-HYDROSTATIC": 0.4,
        "UNKNOWN": 0.5,
    }
    s_status = status_map.get(pressure_status.upper().strip(), 0.5)

    i_pres = 0.35 * s_pres + 0.35 * s_sw + 0.30 * s_status
    return {
        "I_pres": round(float(np.clip(i_pres, 0, 1)), 4),
        "detail": {
            "direct_pressure_score": round(s_pres, 3),
            "sw_score": round(s_sw, 3),
            "pressure_status_score": round(s_status, 3),
            "has_pressure": has_pressure,
            "sw_avg_reservoir": round(sw_avg_reservoir, 3) if sw_avg_reservoir is not None else None,
            "pressure_status": pressure_status,
        },
    }


# ===================================================================
# Data Confidence Score  (DCS)
# ===================================================================

_KEY_FAMILIES = ("gamma_ray", "density", "neutron", "sonic",
                 "resistivity", "pressure", "caliper")


def data_confidence_score(
    n_curves: int,
    families_present: set[str],
    well_year: int | None = None,
    nan_fraction: float = 0.0,
) -> dict:
    """DCS ∈ [0.5, 1.0].

    Assembled from:
    • Key curve-family coverage  (+0.04 per family, max +0.28)
    • Total curve count bonus    (max +0.07)
    • Well vintage bonus         (max +0.10)
    • NaN penalty                (−0.05 when > 30 % NaN)
    """
    score = 0.50

    family_flags = {}
    for fam in _KEY_FAMILIES:
        present = fam in families_present
        family_flags[fam] = present
        if present:
            score += 0.04

    score += min(n_curves / 20.0, 1.0) * 0.07

    if well_year is not None:
        if well_year >= 2010:
            score += 0.10
        elif well_year >= 2000:
            score += 0.07
        elif well_year >= 1990:
            score += 0.04
        elif well_year >= 1970:
            score += 0.02

    if nan_fraction > 0.30:
        score -= 0.05

    return {
        "DCS": round(float(np.clip(score, 0.50, 1.0)), 3),
        "detail": {
            "families": family_flags,
            "n_curves": n_curves,
            "well_year": well_year,
            "nan_fraction": round(nan_fraction, 3),
        },
    }


# ===================================================================
# WSI composite
# ===================================================================

DEFAULT_WEIGHTS = {"w_cap": 0.30, "w_seal": 0.35, "w_well": 0.15, "w_pres": 0.20}


def compute_wsi(
    i_cap: float,
    i_seal: float,
    i_well: float,
    i_pres: float,
    dcs: float,
    weights: dict | None = None,
) -> dict:
    """WSI = DCS × (w₁·I_cap + w₂·I_seal + w₃·I_well + w₄·I_pres)."""
    w = weights or DEFAULT_WEIGHTS
    raw = (
        w["w_cap"]  * i_cap
        + w["w_seal"] * i_seal
        + w["w_well"] * i_well
        + w["w_pres"] * i_pres
    )
    wsi = dcs * raw
    return {
        "WSI": round(float(np.clip(wsi, 0, 1)), 4),
        "WSI_raw": round(float(np.clip(raw, 0, 1)), 4),
        "DCS": dcs,
        "components": {
            "I_cap": round(i_cap, 4),
            "I_seal": round(i_seal, 4),
            "I_well": round(i_well, 4),
            "I_pres": round(i_pres, 4),
        },
        "weights": w,
    }


def classify_wsi(wsi: float) -> tuple[str, str]:
    """Return (category, colour hex) for the WSI value."""
    if wsi >= 0.80:
        return "Excelente", "#2ecc71"
    if wsi >= 0.60:
        return "Bueno", "#27ae60"
    if wsi >= 0.40:
        return "Moderado", "#f39c12"
    if wsi >= 0.20:
        return "Pobre", "#e74c3c"
    return "No viable", "#c0392b"


# ===================================================================
# Year extraction helper
# ===================================================================

_MONTH_RE = (
    r"JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC|"
    r"ENE|ABR|AGO|DIC"
)

def _extract_year(text: str) -> int | None:
    """Try to pull a year from a filename or header string."""
    m = re.search(
        rf"(\d{{2}})({_MONTH_RE})(\d{{2,4}})", text, re.IGNORECASE
    )
    if m:
        yr = int(m.group(3))
        if yr < 100:
            yr += 1900 if yr > 50 else 2000
        return yr
    # Try 4-digit year
    m2 = re.search(r"(19|20)\d{2}", text)
    if m2:
        return int(m2.group(0))
    return None


# ===================================================================
# Full well evaluation (orchestrator) — LAS-data only
# ===================================================================

def evaluate_well_from_data(
    well_name: str,
    all_dfs: list[tuple[pd.DataFrame, dict]],
    *,
    vsh_method: str = "larionov_tertiary",
    gr_min: float | None = None,
    gr_max: float | None = None,
    rho_matrix: float = 2.65,
    rho_fluid: float = 1.0,
    swirr: float = 0.15,
    vsh_cutoff: float = 0.50,
    rw: float = 0.05,
) -> dict:
    """Evaluate a well for CCUS suitability from *only* its LAS data.

    Parameters
    ----------
    well_name : str
    all_dfs   : list of (DataFrame, meta) for every LAS file of this well
    vsh_method, gr_min, gr_max : Vsh calculation parameters
    rho_matrix, rho_fluid      : density-porosity matrix/fluid densities
    swirr                      : irreducible water saturation (Coates)
    vsh_cutoff                 : Vsh threshold for net-sand vs shale/seal
    rw                         : formation water resistivity (Ohm-m) for Archie

    Returns
    -------
    dict — WSI, sub-indices, detail breakdowns, petro summary tables,
           computed curve arrays (for plotting).
    """

    # ── 1. Scan all files, collect best-available curves ─────────
    gr_data = None        # (depth, values, unit)
    rhob_data = None
    nphi_data = None
    sonic_data = None
    res_data = None       # deep resistivity
    cali_data = None
    bit_data = None

    has_pressure = False
    has_cbl = False
    n_curves_total = 0
    well_year: int | None = None
    max_depth_m = 0.0
    families_seen: set[str] = set()
    total_samples = 0
    nan_samples = 0

    for df, meta in all_dfs:
        n_curves_total += meta.get("n_curves", 0)
        dc = meta["depth_col"]
        du = meta.get("depth_unit", "ft")

        for c in meta["curves"]:
            mn = c["mnemonic"]
            fam = c["family"]
            if mn not in df.columns:
                continue

            vals = df[mn].values
            dep = df[dc].values
            families_seen.add(fam)

            # Count NaN fraction globally
            total_samples += len(vals)
            nan_samples += int(np.sum(~np.isfinite(vals.astype(float))))

            if fam == "gamma_ray" and gr_data is None:
                gr_data = (dep.copy(), vals.copy(), du)
            elif fam == "density" and mn.upper() in (
                "RHOB", "RHOZ", "ZDEN", "DEN",
            ) and rhob_data is None:
                rhob_data = (dep.copy(), vals.copy(), du)
            elif fam == "neutron" and nphi_data is None:
                nphi_data = (dep.copy(), vals.copy(), du)
            elif fam == "sonic" and sonic_data is None:
                sonic_data = (dep.copy(), vals.copy(), du)
            elif fam == "resistivity" and res_data is None:
                res_data = (dep.copy(), vals.copy(), du)
            elif fam == "caliper" and mn.upper() not in ("BS", "BIT") and cali_data is None:
                cali_data = (dep.copy(), vals.copy(), du)
            elif fam == "bit_size" and bit_data is None:
                bit_data = (dep.copy(), vals.copy(), du)
            elif c["is_pressure"]:
                has_pressure = True
            elif fam == "cement_bond":
                has_cbl = True

        # Year from filename
        if well_year is None:
            well_year = _extract_year(meta.get("file_path", ""))

        # Max depth in metres
        try:
            d_vals = df[dc].dropna().values
            if len(d_vals) > 0:
                md = float(d_vals.max())
                md_m = md * 0.3048 if du.strip().upper() in ("F", "FT", "FEET") else md
                if md_m > max_depth_m:
                    max_depth_m = md_m
        except Exception:
            pass

    nan_frac = nan_samples / max(total_samples, 1)

    # ── 2. Petrophysics ──────────────────────────────────────────
    petro: dict = {
        "phi_e_avg": 0.0, "perm_avg_md": 0.0,
        "h_net_m": 0.0, "h_seal_max_m": 0.0,
        "ntg": 0.0, "vsh_avg": 0.5,
        "sw_avg_reservoir": None,
        "washout_pct": -1.0,   # -1 = no caliper
        "n_seal_barriers": 0,
        "seal_to_total_ratio": 0.0,
        "vsh_seal_avg": 0.0,
        "has_gr": gr_data is not None,
        "has_density": rhob_data is not None,
        "has_neutron": nphi_data is not None,
        "has_sonic": sonic_data is not None,
        "has_resistivity": res_data is not None,
        "has_caliper": cali_data is not None,
        "has_pressure": has_pressure,
        "has_cbl": has_cbl,
    }

    # Arrays for plotting (stored if available)
    computed_curves: dict = {}
    main_depth = None
    main_du = "ft"

    # 2a. Vsh
    vsh_arr = None
    if gr_data is not None:
        d, gr, du = gr_data
        vsh_arr = vshale_gr(gr, gr_min, gr_max, method=vsh_method)
        main_depth = d
        main_du = du
        computed_curves["DEPTH"] = d
        computed_curves["GR"] = gr
        computed_curves["Vsh"] = vsh_arr

    # 2b. Porosity
    phi_total = None
    if rhob_data is not None:
        _, rhob, _ = rhob_data
        phi_d = porosity_density(rhob, rho_matrix, rho_fluid)
        if nphi_data is not None:
            _, nphi, _ = nphi_data
            ml = min(len(phi_d), len(nphi))
            phi_total = porosity_neutron_density(nphi[:ml], phi_d[:ml])
        else:
            phi_total = phi_d

    phi_e_arr = None
    if phi_total is not None and vsh_arr is not None:
        ml = min(len(phi_total), len(vsh_arr))
        phi_e_arr = porosity_effective(phi_total[:ml], vsh_arr[:ml])
    elif phi_total is not None:
        phi_e_arr = phi_total.copy()

    if phi_e_arr is not None:
        computed_curves["PHIE"] = phi_e_arr

    # 2c. Permeability
    perm_arr = None
    if phi_e_arr is not None:
        perm_arr = permeability_coates(phi_e_arr, swirr)
        computed_curves["PERM"] = perm_arr

    # 2d. Water saturation (Archie — if resistivity available)
    sw_arr = None
    if res_data is not None and phi_e_arr is not None:
        _, rt, _ = res_data
        ml = min(len(phi_e_arr), len(rt))
        sw_arr = archie_sw(rt[:ml], phi_e_arr[:ml], rw=rw)
        computed_curves["SW"] = sw_arr

    # 2e. Summary statistics
    if phi_e_arr is not None:
        v = phi_e_arr[np.isfinite(phi_e_arr)]
        petro["phi_e_avg"] = float(np.nanmean(v)) if len(v) else 0.0
    if perm_arr is not None:
        v = perm_arr[(perm_arr > 0) & np.isfinite(perm_arr)]
        petro["perm_avg_md"] = float(np.nanmedian(v)) if len(v) else 0.0
    if vsh_arr is not None:
        v = vsh_arr[np.isfinite(vsh_arr)]
        petro["vsh_avg"] = float(np.nanmean(v)) if len(v) else 0.5
        petro["ntg"] = net_to_gross(vsh_arr, vsh_cutoff)

    # 2f. Seal analysis
    if main_depth is not None and vsh_arr is not None:
        ml = min(len(main_depth), len(vsh_arr))
        d_m = _depth_to_metres(main_depth[:ml].copy(), main_du)
        total_interval = float(d_m.max() - d_m.min()) if len(d_m) > 1 else 0.0
        petro["h_net_m"] = petro["ntg"] * total_interval

        seals = seal_thickness(d_m, vsh_arr[:ml], vsh_cutoff)
        petro["n_seal_barriers"] = len(seals)
        if seals:
            petro["h_seal_max_m"] = max(s["thickness"] for s in seals)
            # Average Vsh within seal intervals
            seal_vsh_vals = []
            for s in seals:
                mask = (d_m >= s["top"]) & (d_m <= s["base"])
                seal_vsh_vals.extend(vsh_arr[:ml][mask].tolist())
            if seal_vsh_vals:
                petro["vsh_seal_avg"] = float(np.nanmean(seal_vsh_vals))
        # Seal-to-total ratio = shale fraction of the column
        petro["seal_to_total_ratio"] = 1.0 - petro["ntg"]
        petro["seal_intervals"] = seals

    # 2g. Sw in reservoir zones (where Vsh < cutoff)
    if sw_arr is not None and vsh_arr is not None:
        ml = min(len(sw_arr), len(vsh_arr))
        res_mask = (vsh_arr[:ml] < vsh_cutoff) & np.isfinite(sw_arr[:ml])
        if res_mask.any():
            petro["sw_avg_reservoir"] = float(np.nanmean(sw_arr[:ml][res_mask]))

    # 2h. Washout from caliper
    if cali_data is not None:
        _, cali, _ = cali_data
        cali_valid = cali[np.isfinite(cali)]
        if bit_data is not None:
            _, bit, _ = bit_data
            bit_valid = bit[np.isfinite(bit)]
            if len(bit_valid) > 0:
                bit_val = float(np.nanmedian(bit_valid))
            else:
                bit_val = float(np.nanmedian(cali_valid)) if len(cali_valid) else 8.5
        else:
            # No bit-size curve — assume 8.5 in
            bit_val = 8.5
        if len(cali_valid) > 0:
            washout_mask = cali_valid > bit_val * 1.15
            petro["washout_pct"] = float(washout_mask.sum() / len(cali_valid) * 100)

    # ── 3. Count key families present ────────────────────────────
    n_key = sum(
        1 for f in _KEY_FAMILIES if f in families_seen
    )

    # ── 4. Scoring ───────────────────────────────────────────────

    cap_result = score_capacity(
        phi_e_avg=petro["phi_e_avg"],
        perm_avg_md=max(petro["perm_avg_md"], 0.01),
        h_net_m=petro["h_net_m"],
        max_depth_m=max_depth_m,
    )

    seal_result = score_seal(
        h_seal_max_m=petro["h_seal_max_m"],
        n_seal_barriers=petro["n_seal_barriers"],
        seal_to_total_ratio=petro["seal_to_total_ratio"],
        vsh_seal_avg=petro["vsh_seal_avg"],
    )

    well_result = score_wellbore(
        washout_pct=petro["washout_pct"],
        well_year=well_year,
        has_cbl=has_cbl,
        n_key_families=n_key,
    )

    pres_result = score_pressure_fluid(
        has_pressure=has_pressure,
        sw_avg_reservoir=petro["sw_avg_reservoir"],
    )

    dcs_result = data_confidence_score(
        n_curves=n_curves_total,
        families_present=families_seen,
        well_year=well_year,
        nan_fraction=nan_frac,
    )

    wsi_result = compute_wsi(
        i_cap=cap_result["I_cap"],
        i_seal=seal_result["I_seal"],
        i_well=well_result["I_well"],
        i_pres=pres_result["I_pres"],
        dcs=dcs_result["DCS"],
    )

    category, colour = classify_wsi(wsi_result["WSI"])

    return {
        "well_name": well_name,
        "WSI": wsi_result["WSI"],
        "category": category,
        "color": colour,

        "I_cap": cap_result["I_cap"],
        "I_seal": seal_result["I_seal"],
        "I_well": well_result["I_well"],
        "I_pres": pres_result["I_pres"],
        "DCS": dcs_result["DCS"],

        "capacity_detail": cap_result["detail"],
        "seal_detail": seal_result["detail"],
        "wellbore_detail": well_result["detail"],
        "pressure_detail": pres_result["detail"],
        "dcs_detail": dcs_result["detail"],
        "wsi_detail": wsi_result,

        "petro": petro,
        "computed_curves": computed_curves,
        "well_year": well_year,
        "max_depth_m": max_depth_m,
    }
