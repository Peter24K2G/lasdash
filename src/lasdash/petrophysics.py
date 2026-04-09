"""Petrophysics engine — core calculations for CCUS screening.

All functions are pure NumPy; no Streamlit dependency.

Calculations
------------
- Vshale from Gamma Ray (linear, Larionov tertiary/older, Clavier)
- Porosity from density, neutron–density cross-plot
- Effective porosity corrected for shale
- Permeability from Coates and Timur–Coates equations
- Net-to-gross from Vsh cutoff
- CO₂ storage capacity (volumetric method)
"""

from __future__ import annotations

import numpy as np

# ===================================================================
# Volume of shale (Vsh) from Gamma Ray
# ===================================================================

def _igr(gr: np.ndarray, gr_min: float, gr_max: float) -> np.ndarray:
    """Gamma-ray index (linear), clipped to [0, 1]."""
    gr = np.asarray(gr, dtype=float)
    denom = gr_max - gr_min
    if denom <= 0:
        return np.full_like(gr, 0.5)
    igr = (gr - gr_min) / denom
    return np.clip(igr, 0.0, 1.0)


def vshale_gr(
    gr: np.ndarray,
    gr_min: float | None = None,
    gr_max: float | None = None,
    method: str = "larionov_tertiary",
) -> np.ndarray:
    """Volume of shale from Gamma Ray.

    Parameters
    ----------
    gr : array
        Gamma-ray log (GAPI).
    gr_min : float or None
        Clean-sand GR.  If None, uses the 5th percentile of valid data.
    gr_max : float or None
        Pure-shale GR.  If None, uses the 95th percentile of valid data.
    method : str
        One of: ``"linear"``, ``"larionov_tertiary"``,
        ``"larionov_older"``, ``"clavier"``.

    Returns
    -------
    vsh : array   — clipped to [0, 1]
    """
    gr = np.asarray(gr, dtype=float)
    valid = gr[np.isfinite(gr)]
    if len(valid) == 0:
        return np.full_like(gr, np.nan)

    if gr_min is None:
        gr_min = float(np.percentile(valid, 5))
    if gr_max is None:
        gr_max = float(np.percentile(valid, 95))

    igr = _igr(gr, gr_min, gr_max)

    m = method.lower().replace("-", "_").replace(" ", "_")
    if m == "linear":
        vsh = igr
    elif m in ("larionov_tertiary", "larionov_t", "tertiary"):
        vsh = 0.083 * (np.power(2.0, 3.7 * igr) - 1.0)
    elif m in ("larionov_older", "larionov_o", "older", "cretaceous"):
        vsh = 0.33 * (np.power(2.0, 2.0 * igr) - 1.0)
    elif m in ("clavier",):
        vsh = 1.7 - np.sqrt(3.38 - (igr + 0.7) ** 2)
    else:
        raise ValueError(f"Unknown Vsh method: {method!r}")

    return np.clip(vsh, 0.0, 1.0)


# ===================================================================
# Porosity
# ===================================================================

def porosity_density(
    rhob: np.ndarray,
    rho_matrix: float = 2.65,
    rho_fluid: float = 1.0,
) -> np.ndarray:
    """Total porosity from bulk-density log.

    phi_D = (rho_matrix - rhob) / (rho_matrix - rho_fluid)
    """
    rhob = np.asarray(rhob, dtype=float)
    denom = rho_matrix - rho_fluid
    if abs(denom) < 1e-6:
        return np.full_like(rhob, np.nan)
    phi = (rho_matrix - rhob) / denom
    return np.clip(phi, 0.0, 0.6)


def porosity_neutron_density(
    phi_n: np.ndarray,
    phi_d: np.ndarray,
) -> np.ndarray:
    """Neutron–density cross-plot porosity (RMS average).

    phi_ND = sqrt((phi_N² + phi_D²) / 2)
    """
    pn = np.asarray(phi_n, dtype=float)
    pd_ = np.asarray(phi_d, dtype=float)
    return np.sqrt((pn ** 2 + pd_ ** 2) / 2.0)


def porosity_effective(
    phi_total: np.ndarray,
    vsh: np.ndarray,
    phi_shale: float = 0.03,
) -> np.ndarray:
    """Effective porosity corrected for shale content.

    phi_e = phi_total - Vsh * phi_shale,  clipped to [0, phi_total]
    """
    pt = np.asarray(phi_total, dtype=float)
    vs = np.asarray(vsh, dtype=float)
    phi_e = pt - vs * phi_shale
    return np.clip(phi_e, 0.0, np.maximum(pt, 0.0))


# ===================================================================
# Permeability
# ===================================================================

def permeability_coates(
    phi_e: np.ndarray,
    swirr: np.ndarray | float = 0.15,
    C: float = 10.0,
) -> np.ndarray:
    """Coates (Schlumberger) permeability in mD.

    k = C² × (100 × phi_e)⁴ × ((1 - Swirr) / Swirr)²

    Parameters
    ----------
    phi_e : array  — effective porosity (fraction, 0–1)
    swirr : array or float — irreducible water saturation (fraction)
    C : float — empirical constant (default 10 for sandstones)
    """
    pe = np.asarray(phi_e, dtype=float)
    sw = np.asarray(swirr, dtype=float)
    sw = np.clip(sw, 0.01, 0.99)  # avoid division by zero
    with np.errstate(invalid="ignore"):
        k = (C ** 2) * ((100.0 * pe) ** 4) * ((1.0 - sw) / sw) ** 2
    k = np.where(np.isfinite(k), k, 0.0)
    return np.clip(k, 0.0, 1e6)


def permeability_timur(
    phi_e: np.ndarray,
    swirr: np.ndarray | float = 0.15,
) -> np.ndarray:
    """Timur permeability in mD.

    k = 0.136 × phi_e^4.4 / Swirr²
    (phi_e in fraction)
    """
    pe = np.asarray(phi_e, dtype=float)
    sw = np.asarray(swirr, dtype=float)
    sw = np.clip(sw, 0.01, 0.99)
    with np.errstate(invalid="ignore"):
        k = 0.136 * np.power(pe, 4.4) / (sw ** 2)
    k = np.where(np.isfinite(k), k, 0.0)
    return np.clip(k, 0.0, 1e6)


# ===================================================================
# Water saturation (Archie)
# ===================================================================

def archie_sw(
    rt: np.ndarray,
    phi: np.ndarray,
    rw: float = 0.05,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
) -> np.ndarray:
    """Archie water saturation.

    Sw = (a × Rw / (phi^m × Rt))^(1/n)
    """
    rt = np.asarray(rt, dtype=float)
    phi = np.asarray(phi, dtype=float)
    phi = np.clip(phi, 0.001, 1.0)
    rt = np.clip(rt, 0.001, 1e6)
    with np.errstate(invalid="ignore"):
        sw = np.power(a * rw / (np.power(phi, m) * rt), 1.0 / n)
    return np.clip(sw, 0.0, 1.0)


# ===================================================================
# Net-to-gross & seal evaluation
# ===================================================================

def net_to_gross(
    vsh: np.ndarray,
    cutoff_vsh: float = 0.50,
) -> float:
    """Fraction of data points where Vsh < cutoff (net reservoir ratio)."""
    vsh = np.asarray(vsh, dtype=float)
    valid = vsh[np.isfinite(vsh)]
    if len(valid) == 0:
        return 0.0
    return float((valid < cutoff_vsh).sum() / len(valid))


def seal_thickness(
    depth: np.ndarray,
    vsh: np.ndarray,
    cutoff_vsh: float = 0.50,
    min_block_m: float = 5.0,
) -> list[dict]:
    """Identify continuous shale (seal) intervals.

    Returns list of dicts with keys: top, base, thickness.
    Only returns blocks thicker than *min_block_m*.
    """
    depth = np.asarray(depth, dtype=float)
    vsh = np.asarray(vsh, dtype=float)
    is_shale = vsh >= cutoff_vsh
    blocks: list[dict] = []
    in_block = False
    top = 0.0
    for i in range(len(is_shale)):
        if is_shale[i] and not in_block:
            in_block = True
            top = depth[i]
        elif not is_shale[i] and in_block:
            in_block = False
            thickness = depth[i - 1] - top
            if thickness >= min_block_m:
                blocks.append({
                    "top": float(top),
                    "base": float(depth[i - 1]),
                    "thickness": float(thickness),
                })
    if in_block:
        thickness = depth[-1] - top
        if thickness >= min_block_m:
            blocks.append({
                "top": float(top),
                "base": float(depth[-1]),
                "thickness": float(thickness),
            })
    return blocks


# ===================================================================
# CO₂ storage capacity
# ===================================================================

def storage_capacity_co2(
    area_m2: float,
    h_net_m: float,
    phi_e_avg: float,
    rho_co2_kg_m3: float = 700.0,
    efficiency: float = 0.02,
) -> dict:
    """Estimate CO₂ storage capacity (volumetric method).

    G_CO2 = A × h_net × phi_e × rho_CO2 × E

    Parameters
    ----------
    area_m2 : float — area in m²
    h_net_m : float — net reservoir thickness in m
    phi_e_avg : float — average effective porosity (fraction)
    rho_co2_kg_m3 : float — CO₂ density at reservoir conditions (supercritical)
    efficiency : float — storage efficiency factor (typically 0.01–0.04)

    Returns
    -------
    dict with capacity in kg, tonnes, and Mt.
    """
    vol_pore = area_m2 * h_net_m * phi_e_avg  # m³
    g_kg = vol_pore * rho_co2_kg_m3 * efficiency
    return {
        "pore_volume_m3": vol_pore,
        "capacity_kg": g_kg,
        "capacity_tonnes": g_kg / 1_000,
        "capacity_Mt": g_kg / 1e9,
    }
