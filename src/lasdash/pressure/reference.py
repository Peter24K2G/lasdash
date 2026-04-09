"""Pressure reference curves: hydrostatic, overburden (from RHOB), and helpers.

Physics
-------
Hydrostatic:  P_hydro(z) = P_surface + rho_fluid * g * z
              In oilfield:  P_hydro(z) = 14.7 + 0.4335 * rho_fluid_gcc * z_ft  [psi]

Overburden:   sigma_v(z) = integral_0^z  rho_bulk(z') * g  dz'
              Computed via cumulative trapezoidal integration of RHOB.

The overburden is critical because Eaton/Bowers need it, and a real
overburden (from RHOB) is far more accurate than assuming a constant gradient.

Legacy compatibility
--------------------
The ``ReferenceGradient`` dataclass and ``add_reference_column`` helper
from the original version are kept so that existing code / the anomaly
module can still use them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# ── Constants ───────────────────────────────────────────────────────
PSI_PER_FT_PER_GCC = 0.4335   # 1 g/cc column of 1 ft = 0.4335 psi
M_TO_FT = 3.28084


# ===================================================================
# NEW: physics-based functions
# ===================================================================

def hydrostatic_pressure(
    depth: np.ndarray,
    fluid_density_gcc: float = 1.0,
    depth_unit: str = "ft",
    surface_pressure_psi: float = 14.7,
) -> np.ndarray:
    """Hydrostatic pressure assuming a connected fluid column from surface.

    Parameters
    ----------
    depth : array
        Measured depth values.
    fluid_density_gcc : float
        Pore-fluid density in g/cc.
        - 1.00  = fresh water  (8.34 ppg, 0.433 psi/ft)
        - 1.07  = typical brine (~8.9 ppg, 0.465 psi/ft)
        - 1.15  = heavy brine
        - 0.85  = oil
    depth_unit : str
        "ft" or "m".
    surface_pressure_psi : float
        Atmospheric / surface pressure offset.

    Returns
    -------
    P_hydro : array  [psi]
    """
    z_ft = np.asarray(depth, dtype=float)
    if depth_unit.lower().startswith("m"):
        z_ft = z_ft * M_TO_FT
    gradient_psi_ft = fluid_density_gcc * PSI_PER_FT_PER_GCC
    return surface_pressure_psi + gradient_psi_ft * z_ft


def overburden_pressure(
    depth: np.ndarray,
    rhob: np.ndarray,
    depth_unit: str = "ft",
    surface_pressure_psi: float = 14.7,
    water_depth_ft: float = 0.0,
    seawater_density_gcc: float = 1.025,
) -> np.ndarray:
    """Overburden (lithostatic) pressure by integrating bulk-density log.

    sigma_v(z) = P_surface + rho_water * g * water_depth (if offshore)
               + integral_{seabed}^{z}  RHOB(z') * g  dz'

    Parameters
    ----------
    depth : array  (same length as rhob)
    rhob : array   Bulk density in g/cc.
    depth_unit : str  "ft" or "m".
    surface_pressure_psi : float
    water_depth_ft : float  (offshore; 0 for onshore)
    seawater_density_gcc : float

    Returns
    -------
    sigma_v : array  [psi]
    """
    z = np.asarray(depth, dtype=float)
    rho = np.asarray(rhob, dtype=float)

    if depth_unit.lower().startswith("m"):
        z = z * M_TO_FT

    # Clean RHOB: replace NaN/zero/outliers with median
    mask_bad = np.isnan(rho) | (rho <= 0) | (rho > 4.0)
    if mask_bad.all():
        return hydrostatic_pressure(z, 2.3, "ft", surface_pressure_psi)
    rho_clean = rho.copy()
    rho_clean[mask_bad] = np.nanmedian(rho[~mask_bad])

    # Cumulative trapezoidal integration
    dz = np.diff(z)
    rho_avg = 0.5 * (rho_clean[:-1] + rho_clean[1:])
    d_sigma = rho_avg * dz * PSI_PER_FT_PER_GCC

    sigma_v = np.zeros_like(z)
    sigma_v[0] = surface_pressure_psi
    if water_depth_ft > 0:
        sigma_v[0] += seawater_density_gcc * PSI_PER_FT_PER_GCC * water_depth_ft
    sigma_v[1:] = sigma_v[0] + np.cumsum(d_sigma)
    return sigma_v


def overburden_gradient_ppg(
    sigma_v_psi: np.ndarray,
    depth: np.ndarray,
    depth_unit: str = "ft",
) -> np.ndarray:
    """Convert overburden pressure to equivalent mud weight (ppg)."""
    z_ft = np.asarray(depth, dtype=float)
    if depth_unit.lower().startswith("m"):
        z_ft = z_ft * M_TO_FT
    with np.errstate(divide="ignore", invalid="ignore"):
        grad = sigma_v_psi / (0.05195 * z_ft)
    grad[~np.isfinite(grad)] = np.nan
    return grad


def pressure_to_gradient_ppg(
    pressure_psi: np.ndarray,
    depth: np.ndarray,
    depth_unit: str = "ft",
) -> np.ndarray:
    """Convert any pressure to equivalent mud weight in ppg."""
    z_ft = np.asarray(depth, dtype=float)
    if depth_unit.lower().startswith("m"):
        z_ft = z_ft * M_TO_FT
    with np.errstate(divide="ignore", invalid="ignore"):
        grad = pressure_psi / (0.05195 * z_ft)
    grad[~np.isfinite(grad)] = np.nan
    return grad


# ===================================================================
# LEGACY: keep ReferenceGradient + helpers for backward compatibility
# ===================================================================

def ppg_to_psi_per_ft(ppg: float) -> float:
    """Mud-weight (ppg) -> pressure gradient (psi/ft)."""
    return ppg * 0.052


def psi_per_ft_to_ppg(g: float) -> float:
    return g / 0.052


@dataclass
class ReferenceGradient:
    """A configurable reference pressure-vs-depth line."""

    gradient_psi_ft: float = 0.465
    surface_pressure_psi: float = 14.7
    label: str = "Hydrostatic (salt water)"

    @classmethod
    def fresh_water(cls) -> "ReferenceGradient":
        return cls(gradient_psi_ft=0.433, label="Hydrostatic (fresh water)")

    @classmethod
    def salt_water(cls) -> "ReferenceGradient":
        return cls(gradient_psi_ft=0.465, label="Hydrostatic (salt water)")

    @classmethod
    def custom_ppg(cls, ppg: float, label: str = "") -> "ReferenceGradient":
        return cls(
            gradient_psi_ft=ppg_to_psi_per_ft(ppg),
            label=label or f"Reference ({ppg:.2f} ppg)",
        )

    def pressure_at_depth(self, depth: np.ndarray | pd.Series) -> np.ndarray:
        z = np.asarray(depth, dtype=float)
        return self.surface_pressure_psi + self.gradient_psi_ft * z

    def gradient_ppg(self) -> float:
        return psi_per_ft_to_ppg(self.gradient_psi_ft)


def add_reference_column(
    df: pd.DataFrame,
    depth_col: str,
    *,
    gradient: ReferenceGradient | None = None,
    col_name: str = "P_hydrostatic_psi",
    depth_in_meters: bool = False,
) -> pd.DataFrame:
    if gradient is None:
        gradient = ReferenceGradient.salt_water()
    depth = df[depth_col].copy()
    if depth_in_meters:
        depth = depth * 3.28084
    df[col_name] = gradient.pressure_at_depth(depth)
    return df
