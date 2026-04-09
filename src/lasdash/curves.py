"""Curve normalisation & classification using the alias dictionary."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import yaml

_ALIASES: dict | None = None
_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "curve_aliases.yml"

# ─── Pressure-indicative units (lower-cased, punctuation stripped) ───
_PRESSURE_UNITS = {
    "psi", "psia", "kpa", "bar", "mpa",
    "ppg", "psift", "kpam", "sg", "gcc",
}


def _load_aliases(path: Path | None = None) -> dict:
    global _ALIASES
    if _ALIASES is None:
        p = path or _CONFIG_PATH
        with open(p, encoding="utf-8") as f:
            _ALIASES = yaml.safe_load(f)
    return _ALIASES


def classify_curve(mnemonic: str, unit: str, description: str = "") -> str:
    """Return the canonical family name for a curve.

    Strategy:
      1. If unit clearly matches pressure → pressure.
      2. Try non-pressure families by mnemonic first (so MDT + µs/ft → sonic).
      3. If mnemonic matches pressure and unit is not from another family → pressure.
      4. Fall back to ``"unknown"``.
    """
    aliases = _load_aliases()
    mn_upper = mnemonic.strip().upper()
    unit_norm = re.sub(r"[\s.\-/]+", "", unit.lower().strip())

    # --- Step 1: pressure by unit (unambiguous) ---
    pinfo = aliases.get("pressure", {})
    pres_units_norm = {re.sub(r"[\s.\-/]+", "", u.lower()) for u in pinfo.get("units", [])}
    if unit_norm in pres_units_norm:
        return "pressure"

    # --- Step 2: all non-pressure families by mnemonic ---
    for family, info in aliases.items():
        if family == "pressure":
            continue
        if mn_upper in [m.upper() for m in info.get("mnemonics", [])]:
            return family

    # --- Step 3: pressure by mnemonic (only if unit doesn't belong elsewhere) ---
    if mn_upper in [m.upper() for m in pinfo.get("mnemonics", [])]:
        # Reject if unit is clearly from another family
        density_units = {"gcc", "gc3", "gcm3", "kgm3", "sg"}
        sonic_units = {"usf", "usft", "µsft", "uspf", "us", "usft"}
        if unit_norm not in {"pct", "percent", "%", ""} \
           and unit_norm not in density_units \
           and unit_norm not in sonic_units:
            return "pressure"

    return "unknown"


def is_pressure_curve(mnemonic: str, unit: str, description: str = "") -> bool:
    """Convenience: True if *classify_curve* returns ``'pressure'``."""
    return classify_curve(mnemonic, unit, description) == "pressure"


def is_depth_curve(mnemonic: str) -> bool:
    """True for common depth mnemonics."""
    aliases = _load_aliases()
    all_depth = set()
    for key in ("depth_md", "depth_tvd"):
        all_depth.update(m.upper() for m in aliases.get(key, {}).get("mnemonics", []))
    return mnemonic.strip().upper() in all_depth


def guess_depth_type(mnemonic: str) -> str:
    """Return ``'MD'`` or ``'TVD'`` for a depth mnemonic."""
    aliases = _load_aliases()
    tvd_mn = {m.upper() for m in aliases.get("depth_tvd", {}).get("mnemonics", [])}
    if mnemonic.strip().upper() in tvd_mn:
        return "TVD"
    return "MD"


def canonical_family_label(family: str) -> str:
    """Human-readable label for a family key."""
    return family.replace("_", " ").title()
