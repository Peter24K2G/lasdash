"""Anomaly detection -- compare measured pressure vs a reference.

An "anomaly" here means that the measured formation pressure deviates
from the expected hydrostatic by more than a configurable band (%).

Positive anomaly -> **over-pressured** (danger zone, possible kick).
Negative anomaly -> **depleted / sub-hydrostatic** (possible over-
exploitation or depletion from production).

The result is a per-depth classification:
  * ``NORMAL``        -- within +/- band of reference
  * ``OVERPRESSURED`` -- above upper bound
  * ``DEPLETED``      -- below lower bound
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lasdash.pressure.reference import ReferenceGradient, hydrostatic_pressure


# ===================================================================
# NEW: function-based API
# ===================================================================

def classify_pressure(
    depth: np.ndarray,
    pressure_psi: np.ndarray,
    depth_unit: str = "ft",
    fluid_density_gcc: float = 1.0,
    tolerance_fraction: float = 0.10,
    reference_psi: np.ndarray | None = None,
) -> pd.DataFrame:
    """Classify each depth point as NORMAL / OVERPRESSURED / DEPLETED.

    Parameters
    ----------
    depth : array
    pressure_psi : array -- measured or estimated pore pressure
    depth_unit : str
    fluid_density_gcc : float -- for hydrostatic reference
    tolerance_fraction : float -- e.g. 0.10 = +/-10%
    reference_psi : array or None -- custom reference; hydrostatic if None

    Returns
    -------
    DataFrame with: depth, pressure_psi, reference_psi, diff_pct, classification
    """
    z = np.asarray(depth, dtype=float)
    p = np.asarray(pressure_psi, dtype=float)

    if reference_psi is None:
        ref = hydrostatic_pressure(z, fluid_density_gcc, depth_unit)
    else:
        ref = np.asarray(reference_psi, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        diff_pct = np.where(ref > 0, (p - ref) / ref, np.nan)

    classification = np.full(len(z), "NORMAL", dtype=object)
    classification[diff_pct > tolerance_fraction] = "OVERPRESSURED"
    classification[diff_pct < -tolerance_fraction] = "DEPLETED"
    classification[~np.isfinite(diff_pct)] = "UNKNOWN"

    return pd.DataFrame({
        "depth": z,
        "pressure_psi": p,
        "reference_psi": ref,
        "diff_pct": diff_pct * 100,
        "classification": classification,
    })


def summarize_anomalies(classified: pd.DataFrame) -> dict:
    """Produce a summary of the anomaly classification."""
    counts = classified["classification"].value_counts().to_dict()
    summary: dict = {"counts": counts, "intervals": {}}

    for cls in ["OVERPRESSURED", "DEPLETED"]:
        subset = classified[classified["classification"] == cls]
        if len(subset) == 0:
            summary["intervals"][cls] = []
            continue
        depths = subset["depth"].values
        intervals = []
        start = depths[0]
        prev = depths[0]
        for d in depths[1:]:
            if d - prev > 50:
                intervals.append((float(start), float(prev)))
                start = d
            prev = d
        intervals.append((float(start), float(prev)))
        summary["intervals"][cls] = intervals

    finite = classified[np.isfinite(classified["diff_pct"])]
    if len(finite) > 0:
        idx_max = finite["diff_pct"].idxmax()
        idx_min = finite["diff_pct"].idxmin()
        summary["max_overpressure"] = {
            "depth": float(finite.loc[idx_max, "depth"]),
            "diff_pct": float(finite.loc[idx_max, "diff_pct"]),
        }
        summary["max_depletion"] = {
            "depth": float(finite.loc[idx_min, "depth"]),
            "diff_pct": float(finite.loc[idx_min, "diff_pct"]),
        }
    return summary


# ===================================================================
# LEGACY: keep original API
# ===================================================================

@dataclass
class AnomalyConfig:
    """Configuration for anomaly flagging."""
    band_pct: float = 10.0
    min_pressure_psi: float = 50.0


def flag_anomalies(
    df: pd.DataFrame,
    depth_col: str,
    pressure_col: str,
    *,
    gradient: ReferenceGradient | None = None,
    config: AnomalyConfig | None = None,
    depth_in_meters: bool = False,
    ref_col: str = "P_ref_psi",
    flag_col: str = "anomaly",
) -> pd.DataFrame:
    """Add reference and anomaly-flag columns to *df* (in-place)."""
    if gradient is None:
        gradient = ReferenceGradient.salt_water()
    if config is None:
        config = AnomalyConfig()

    depth = df[depth_col].copy()
    if depth_in_meters:
        depth = depth * 3.28084
    p_ref = gradient.pressure_at_depth(depth)
    df[ref_col] = p_ref

    p_meas = df[pressure_col].values.astype(float)
    band = config.band_pct / 100.0
    upper = p_ref * (1 + band)
    lower = p_ref * (1 - band)

    flags = np.where(
        np.isnan(p_meas), "no_data",
        np.where(
            p_meas < config.min_pressure_psi, "too_low",
            np.where(p_meas > upper, "over",
                     np.where(p_meas < lower, "depleted", "normal")),
        ),
    )
    df[flag_col] = flags
    return df


def anomaly_summary(df: pd.DataFrame, flag_col: str = "anomaly") -> dict:
    """Return counts per anomaly category."""
    vc = df[flag_col].value_counts().to_dict()
    return {
        "total_points": len(df),
        "normal": vc.get("normal", 0),
        "over_pressured": vc.get("over", 0),
        "depleted": vc.get("depleted", 0),
        "no_data": vc.get("no_data", 0),
        "too_low": vc.get("too_low", 0),
    }
