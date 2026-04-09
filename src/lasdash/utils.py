"""Utility helpers for LASDash."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any


def well_name_from_folder(folder: Path) -> str:
    """Extract a clean well name from the folder convention
    ``SHK-2025-00021_AULLADOR-2`` → ``AULLADOR-2``
    ``SHK_2025_00011_YARIGUI-548`` → ``YARIGUI-548``
    Falls back to full folder name if pattern doesn't match.
    """
    name = folder.name
    # Try common pattern:  SHK[-_]2025[-_]NNNNN_WELLNAME
    m = re.match(r"SHK[-_]\d{4}[-_]\d{3,5}[_](.+)", name, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return name


def file_cache_key(path: Path) -> str:
    """Deterministic short hash for a LAS file (path + mtime)."""
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def safe_float(val: Any, default: float = float("nan")) -> float:
    """Convert *val* to float, returning *default* on failure."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def normalize_unit(unit: str) -> str:
    """Lower-case, strip whitespace/dots for comparison."""
    return re.sub(r"[\s.\-/]+", "", str(unit).lower().strip())


def is_null(value: float, null_value: float = -999.25, tol: float = 0.1) -> bool:
    """Check whether *value* is a LAS NULL sentinel."""
    return abs(value - null_value) < tol
