"""Robust LAS loader – full data read into clean DataFrames."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import lasio
import numpy as np
import pandas as pd

from lasdash.curves import classify_curve, is_depth_curve, guess_depth_type, is_pressure_curve

log = logging.getLogger(__name__)


def load_las(path: Path | str, *, null_to_nan: bool = True) -> lasio.LASFile:
    """Read a LAS file with tolerant settings.

    Falls back to latin-1 encoding on first failure, and handles
    malformed ~A sections where the data count isn't evenly divisible
    by the number of declared curves (truncates trailing values).
    """
    path = Path(path)

    def _try_read(**kw) -> lasio.LASFile:
        try:
            return lasio.read(str(path), engine="normal", **kw)
        except Exception:
            return lasio.read(str(path), engine="normal", encoding="latin-1", **kw)

    try:
        return _try_read()
    except ValueError as exc:
        if "Cannot reshape" not in str(exc):
            raise
        # Malformed data section – read header only, then manually attach data
        log.warning("Truncating malformed data in %s: %s", path.name, exc)
        las = _try_read(ignore_data=True)
        n_cols = len(las.curves)
        # Re-read raw data values from the file
        raw_values = _read_raw_data_values(path)
        usable = (len(raw_values) // n_cols) * n_cols
        arr = raw_values[:usable].reshape(-1, n_cols)
        # Attach to LASFile
        las.set_data(arr)
        return las


def _read_raw_data_values(path: Path) -> np.ndarray:
    """Parse numbers from the ~A section of a LAS file.

    Skips any non-numeric tokens (e.g. curve names on the ~A header line).
    """
    in_data = False
    values: list[float] = []
    encodings = ["utf-8", "latin-1"]
    for enc in encodings:
        try:
            with open(path, encoding=enc) as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped.upper().startswith("~A"):
                        in_data = True
                        rest = stripped[2:].strip()
                        if rest:
                            for tok in rest.split():
                                try:
                                    values.append(float(tok))
                                except ValueError:
                                    pass  # curve name on header line
                        continue
                    if in_data:
                        if stripped.startswith("~"):
                            break
                        for tok in stripped.split():
                            try:
                                values.append(float(tok))
                            except ValueError:
                                pass
            break
        except UnicodeDecodeError:
            continue
    return np.array(values, dtype=float)


def las_to_df(las: lasio.LASFile, *, null_value: float | None = None) -> pd.DataFrame:
    """Convert a *lasio.LASFile* to a pandas DataFrame.

    * Index column kept as regular column (not DataFrame.index).
    * Duplicate mnemonics get ``__2``, ``__3`` suffixes.
    * NULL sentinels replaced with ``NaN``.
    """
    # Determine null
    if null_value is None:
        try:
            null_value = float(las.well["NULL"].value)
        except Exception:
            null_value = -999.25

    # Build DataFrame
    df = las.df().reset_index()

    # Replace NULL sentinel
    if null_value is not None:
        df = df.replace(null_value, np.nan)
        # Also catch close values (some files use -999.2500 vs -999.25)
        num = df.select_dtypes(include="number")
        if not num.empty:
            close_mask = np.isclose(num, null_value, atol=0.01)
            df[num.columns] = num.mask(close_mask)

    # Ensure unique column names
    cols = list(df.columns)
    seen: dict[str, int] = {}
    new_cols = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}__{seen[c]}")
        else:
            seen[c] = 1
            new_cols.append(c)
    df.columns = new_cols

    return df


def load_well_data(path: Path | str) -> tuple[pd.DataFrame, dict]:
    """High-level: load LAS → DataFrame + metadata dict.

    Returns
    -------
    df : pd.DataFrame
        All curves, depth as regular column.
    meta : dict
        Keys: ``well_name``, ``depth_col``, ``depth_unit``,
        ``tvd_col`` (or None), ``null_value``, ``curves`` (list of dicts
        with mnemonic/unit/family/is_pressure).
    """
    path = Path(path)
    las = load_las(path)
    df = las_to_df(las)

    # Detect depth column
    depth_col: str | None = None
    tvd_col: str | None = None
    curves_meta = []
    for c in las.curves:
        mn = c.mnemonic.strip()
        un = (c.unit or "").strip()
        desc = (c.descr or "").strip()
        fam = classify_curve(mn, un, desc)
        ip = is_pressure_curve(mn, un, desc)
        _is_d = is_depth_curve(mn)
        _dt = guess_depth_type(mn) if _is_d else ""
        curves_meta.append(
            {"mnemonic": mn, "unit": un, "desc": desc, "family": fam,
             "is_pressure": ip, "is_depth": _is_d, "depth_type": _dt}
        )
        if _is_d and _dt == "MD" and depth_col is None:
            depth_col = mn
        if _is_d and _dt == "TVD":
            tvd_col = mn

    if depth_col is None:
        # fall back to first column
        depth_col = df.columns[0]

    # Ensure depth column exists in df (handle duplicate renaming)
    if depth_col not in df.columns:
        # lasio sometimes renames the index to "DEPT" or similar
        for col in df.columns:
            if col.upper().startswith(depth_col.upper()):
                depth_col = col
                break

    # Sort by depth
    if depth_col in df.columns:
        df = df.sort_values(depth_col).reset_index(drop=True)

    # Well name
    try:
        well_name = str(las.well["WELL"].value).strip()
    except Exception:
        well_name = path.stem

    # depth unit
    depth_unit = ""
    for cm in curves_meta:
        if cm["mnemonic"] == depth_col:
            depth_unit = cm["unit"]
            break

    try:
        _null_val = float(las.well["NULL"].value)
    except Exception:
        _null_val = -999.25

    meta = {
        "well_name": well_name,
        "depth_col": depth_col,
        "depth_unit": depth_unit,
        "tvd_col": tvd_col,
        "null_value": _null_val,
        "n_curves": len(curves_meta),
        "curves": curves_meta,
        "file_path": str(path),
    }

    return df, meta
