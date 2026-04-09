"""Pore-pressure estimation from well logs.

Models
------
1. **Eaton (sonic)**
   Pp = OBG - (OBG - Phydro) * (DTn / DT) ^ Eaton_exp

2. **Eaton (resistivity)**
   Pp = OBG - (OBG - Phydro) * (R / Rn) ^ Eaton_exp_res

3. **Bowers**
   Pp = OBG - [ (V - V_mudline) / A ] ^ (1/B)
   where V = sonic velocity = 1e6 / DT

All models require overburden (OBG).  When RHOB is available we integrate it;
otherwise we fall back to a configurable constant gradient.

Normal Compaction Trend (NCT)
-----------------------------
For Eaton, the user/algorithm must define DTn(z) or Rn(z) -- the value
the log *would* read if pore pressure were hydrostatic.

  DTn(z) = DT_mudline * exp(-c * z)

We provide helpers to auto-fit this from the data or accept manual params.

Legacy compatibility
--------------------
The old function signatures (``compute_overburden``, ``eaton_sonic`` with
dt_normal array, ``bowers_loading``) are preserved as thin wrappers.
"""

from __future__ import annotations

import numpy as np

from .reference import (
    hydrostatic_pressure,
    overburden_pressure,
    PSI_PER_FT_PER_GCC,
    M_TO_FT,
)


# ===================================================================
# Helpers
# ===================================================================

def _ensure_ft(depth, depth_unit):
    z = np.asarray(depth, dtype=float)
    if depth_unit.lower().startswith("m"):
        z = z * M_TO_FT
    return z


# ===================================================================
# NCT fitting
# ===================================================================

def fit_nct_sonic(
    depth: np.ndarray,
    dt: np.ndarray,
    depth_unit: str = "ft",
    z_top_ft: float | None = None,
    z_bot_ft: float | None = None,
    percentile: float = 85,
    n_bins: int = 25,
) -> dict:
    """Auto-fit Normal Compaction Trend for sonic transit time.

    Model:  DTn(z) = DT0 * exp(-c * z)

    The NCT represents the **shale compaction line** -- the transit time
    a normally-compacted shale would have at each depth.

    Fitting strategy:
    -  Divide the depth range into *n_bins* windows.
    -  In each window, reject outliers using the IQR fence (> Q3 + 1.5*IQR)
       to remove cycle-skipping, washouts, and extreme values.
    -  Take the *percentile*-th percentile of the cleaned data.
       High DT at a given depth corresponds to shale (sands / carbonates
       have lower DT), so the upper envelope approximates the shale trend.
    -  Fit  ln(DTn) = ln(DT0) - c * z  to the bin centres vs percentiles.

    Returns dict with keys: DT0, c, and callable nct(z_ft)->DTn.
    """
    z_ft = _ensure_ft(depth, depth_unit)
    mask = np.isfinite(dt) & np.isfinite(z_ft) & (dt > 0) & (z_ft > 0)
    if z_top_ft is not None:
        mask &= z_ft >= z_top_ft
    if z_bot_ft is not None:
        mask &= z_ft <= z_bot_ft

    if mask.sum() < 10:
        DT0, c = 200.0, 0.0001
    else:
        z_m = z_ft[mask]
        dt_m = dt[mask]

        # Binned percentile fitting with IQR outlier rejection
        bin_edges = np.linspace(z_m.min(), z_m.max(), n_bins + 1)
        bin_centers = []
        bin_dt_pct = []
        for i in range(n_bins):
            in_bin = (z_m >= bin_edges[i]) & (z_m < bin_edges[i + 1])
            if in_bin.sum() >= 5:
                vals = dt_m[in_bin]
                # IQR-based outlier rejection (Tukey fence)
                q1, q3 = np.percentile(vals, [25, 75])
                iqr = q3 - q1
                upper_fence = q3 + 1.5 * iqr
                lower_fence = max(q1 - 1.5 * iqr, 1.0)
                clean = vals[(vals >= lower_fence) & (vals <= upper_fence)]
                if len(clean) >= 3:
                    pct_val = np.percentile(clean, percentile)
                else:
                    pct_val = np.percentile(vals, percentile)
                bin_centers.append(0.5 * (bin_edges[i] + bin_edges[i + 1]))
                bin_dt_pct.append(pct_val)

        if len(bin_centers) >= 3:
            bc = np.array(bin_centers)
            bp = np.array(bin_dt_pct)
            ln_bp = np.log(bp)
            coeffs = np.polyfit(bc, ln_bp, 1)
            c = -coeffs[0]
            DT0 = np.exp(coeffs[1])
        else:
            # Fallback: direct fit to all data
            ln_dt = np.log(dt_m)
            coeffs = np.polyfit(z_m, ln_dt, 1)
            c = -coeffs[0]
            DT0 = np.exp(coeffs[1])

        c = np.clip(c, 1e-6, 0.01)
        DT0 = np.clip(DT0, 50, 500)

    def nct(z):
        return DT0 * np.exp(-c * np.asarray(z, dtype=float))

    return {"DT0": float(DT0), "c": float(c), "nct": nct}


def fit_nct_resistivity(
    depth: np.ndarray,
    res: np.ndarray,
    depth_unit: str = "ft",
    z_top_ft: float | None = None,
    z_bot_ft: float | None = None,
    percentile: float = 15,
    n_bins: int = 25,
) -> dict:
    """Auto-fit NCT for resistivity: Rn(z) = R0 * exp(+c * z).

    Uses the LOWER percentile in depth bins because normally-compacted
    shales have the LOWEST resistivity at any depth.
    """
    z_ft = _ensure_ft(depth, depth_unit)
    mask = np.isfinite(res) & np.isfinite(z_ft) & (res > 0) & (z_ft > 0)
    if z_top_ft is not None:
        mask &= z_ft >= z_top_ft
    if z_bot_ft is not None:
        mask &= z_ft <= z_bot_ft

    if mask.sum() < 10:
        R0, c = 1.0, 0.00005
    else:
        z_m = z_ft[mask]
        res_m = res[mask]

        bin_edges = np.linspace(z_m.min(), z_m.max(), n_bins + 1)
        bin_centers = []
        bin_res_pct = []
        for i in range(n_bins):
            in_bin = (z_m >= bin_edges[i]) & (z_m < bin_edges[i + 1])
            if in_bin.sum() >= 5:
                pct_val = np.percentile(res_m[in_bin], percentile)
                bin_centers.append(0.5 * (bin_edges[i] + bin_edges[i + 1]))
                bin_res_pct.append(pct_val)

        if len(bin_centers) >= 3:
            bc = np.array(bin_centers)
            bp = np.array(bin_res_pct)
            bp = np.maximum(bp, 1e-6)
            ln_bp = np.log(bp)
            coeffs = np.polyfit(bc, ln_bp, 1)
            c = coeffs[0]
            R0 = np.exp(coeffs[1])
        else:
            ln_r = np.log(res_m)
            coeffs = np.polyfit(z_m, ln_r, 1)
            c = coeffs[0]
            R0 = np.exp(coeffs[1])

        c = np.clip(c, 1e-7, 0.01)
        R0 = np.clip(R0, 0.01, 100)

    def nct(z):
        return R0 * np.exp(c * np.asarray(z, dtype=float))

    return {"R0": float(R0), "c": float(c), "nct": nct}


# ===================================================================
# NEW: self-contained Eaton / Bowers with auto-overburden
# ===================================================================

def eaton_sonic_auto(
    depth: np.ndarray,
    dt: np.ndarray,
    depth_unit: str = "ft",
    rhob: np.ndarray | None = None,
    fluid_density_gcc: float = 1.0,
    exponent: float = 3.0,
    nct_params: dict | None = None,
    obg_gradient_gcc: float = 2.31,
) -> dict:
    """Eaton pore-pressure from sonic (self-contained).

    Pp = sigma_v - (sigma_v - P_hydro) * (DTn / DT) ^ exponent

    If *rhob* is provided and has valid data, overburden is integrated
    from RHOB.  Otherwise a constant gradient is used as fallback.

    Returns dict with: Pp, sigma_v, P_hydro, DTn, depth_ft, nct_params.
    """
    z_ft = _ensure_ft(depth, depth_unit)

    if rhob is not None and np.any(np.isfinite(rhob)):
        sigma_v = overburden_pressure(z_ft, rhob, "ft")
    else:
        sigma_v = 14.7 + obg_gradient_gcc * PSI_PER_FT_PER_GCC * z_ft

    P_hydro = hydrostatic_pressure(z_ft, fluid_density_gcc, "ft")

    if nct_params is None:
        nct_params = fit_nct_sonic(z_ft, dt, "ft")
    DTn = nct_params["nct"](z_ft)

    dt_arr = np.asarray(dt, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(dt_arr > 0, DTn / dt_arr, np.nan)
    Pp = sigma_v - (sigma_v - P_hydro) * np.power(ratio, exponent)
    Pp = np.clip(Pp, 0, sigma_v)

    return {
        "Pp": Pp, "sigma_v": sigma_v, "P_hydro": P_hydro,
        "DTn": DTn, "depth_ft": z_ft, "nct_params": nct_params,
    }


def eaton_resistivity_auto(
    depth: np.ndarray,
    res: np.ndarray,
    depth_unit: str = "ft",
    rhob: np.ndarray | None = None,
    fluid_density_gcc: float = 1.0,
    exponent: float = 1.2,
    nct_params: dict | None = None,
    obg_gradient_gcc: float = 2.31,
) -> dict:
    """Eaton pore-pressure from resistivity (self-contained)."""
    z_ft = _ensure_ft(depth, depth_unit)

    if rhob is not None and np.any(np.isfinite(rhob)):
        sigma_v = overburden_pressure(z_ft, rhob, "ft")
    else:
        sigma_v = 14.7 + obg_gradient_gcc * PSI_PER_FT_PER_GCC * z_ft

    P_hydro = hydrostatic_pressure(z_ft, fluid_density_gcc, "ft")

    if nct_params is None:
        nct_params = fit_nct_resistivity(z_ft, res, "ft")
    Rn = nct_params["nct"](z_ft)

    res_arr = np.asarray(res, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(Rn > 0, res_arr / Rn, np.nan)
    Pp = sigma_v - (sigma_v - P_hydro) * np.power(ratio, exponent)
    Pp = np.clip(Pp, 0, sigma_v)

    return {
        "Pp": Pp, "sigma_v": sigma_v, "P_hydro": P_hydro,
        "Rn": Rn, "depth_ft": z_ft, "nct_params": nct_params,
    }


def bowers_auto(
    depth: np.ndarray,
    dt: np.ndarray,
    depth_unit: str = "ft",
    rhob: np.ndarray | None = None,
    fluid_density_gcc: float = 1.0,
    A: float = 10.0,
    B: float = 0.8,
    V_mudline: float = 5000.0,
    obg_gradient_gcc: float = 2.31,
) -> dict:
    """Bowers pore-pressure from sonic (self-contained)."""
    z_ft = _ensure_ft(depth, depth_unit)

    if rhob is not None and np.any(np.isfinite(rhob)):
        sigma_v = overburden_pressure(z_ft, rhob, "ft")
    else:
        sigma_v = 14.7 + obg_gradient_gcc * PSI_PER_FT_PER_GCC * z_ft

    P_hydro = hydrostatic_pressure(z_ft, fluid_density_gcc, "ft")

    dt_arr = np.asarray(dt, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        V = np.where(dt_arr > 0, 1e6 / dt_arr, np.nan)
    dV = V - V_mudline
    dV = np.where(dV > 0, dV, np.nan)
    with np.errstate(invalid="ignore"):
        sigma_eff = np.power(dV / A, 1.0 / B)
    Pp = sigma_v - sigma_eff
    Pp = np.clip(Pp, 0, sigma_v)

    return {
        "Pp": Pp, "sigma_v": sigma_v, "P_hydro": P_hydro,
        "V": V, "depth_ft": z_ft,
    }


# ===================================================================
# LEGACY wrappers (kept for backward compatibility with app.py)
# ===================================================================

def compute_overburden(
    depth_ft: np.ndarray,
    rhob_gcc: np.ndarray,
    *,
    water_depth_ft: float = 0.0,
    water_density_gcc: float = 1.03,
    surface_density_gcc: float = 2.3,
) -> np.ndarray:
    """Legacy wrapper: integrate RHOB to get overburden (psi)."""
    return overburden_pressure(
        depth_ft, rhob_gcc, depth_unit="ft",
        water_depth_ft=water_depth_ft,
        seawater_density_gcc=water_density_gcc,
    )


def eaton_sonic(
    depth_ft, dt_measured, dt_normal, obp_psi,
    *, hydrostatic_psi=None, gradient_psi_ft=0.465, exponent=3.0,
):
    """Legacy Eaton-sonic (accepts pre-computed NCT + OBP arrays)."""
    z = np.asarray(depth_ft, dtype=float)
    dt_m = np.asarray(dt_measured, dtype=float)
    dt_n = np.asarray(dt_normal, dtype=float)
    obp = np.asarray(obp_psi, dtype=float)
    if hydrostatic_psi is None:
        hydrostatic_psi = 14.7 + gradient_psi_ft * z
    ph = np.asarray(hydrostatic_psi, dtype=float)
    ratio = np.where(dt_m > 0, dt_n / dt_m, np.nan)
    return obp - (obp - ph) * (ratio ** exponent)


def eaton_resistivity(
    depth_ft, res_measured, res_normal, obp_psi,
    *, hydrostatic_psi=None, gradient_psi_ft=0.465, exponent=1.2,
):
    """Legacy Eaton-resistivity."""
    z = np.asarray(depth_ft, dtype=float)
    res_m = np.asarray(res_measured, dtype=float)
    res_n = np.asarray(res_normal, dtype=float)
    obp = np.asarray(obp_psi, dtype=float)
    if hydrostatic_psi is None:
        hydrostatic_psi = 14.7 + gradient_psi_ft * z
    ph = np.asarray(hydrostatic_psi, dtype=float)
    ratio = np.where(res_n > 0, res_m / res_n, np.nan)
    return obp - (obp - ph) * (ratio ** exponent)


def bowers_loading(
    depth_ft, velocity, obp_psi,
    *, v0=5000.0, A=10.0, B=0.8,
    hydrostatic_psi=None, gradient_psi_ft=0.465,
):
    """Legacy Bowers loading-curve."""
    z = np.asarray(depth_ft, dtype=float)
    v = np.asarray(velocity, dtype=float)
    obp = np.asarray(obp_psi, dtype=float)
    sigma = np.where(v > v0, ((v - v0) / A) ** (1.0 / B), 0.0)
    return obp - sigma
