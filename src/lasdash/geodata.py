"""
Geodata extraction — KB, GL, datums, and elevation from LAS headers.
====================================================================

Reads the ~W (Well Information) and ~P (Parameter) sections of LAS files
to extract every available elevation datum, logging reference, and
coordinate for use in 3-D geological modelling (e.g. OpenDTect import).

Common mnemonics found in VMM (Valle Medio del Magdalena) LAS files:

  Elevation      | EKB, EDF, GL, EGL, EREF, EPD, RT, ELEV
  Offset/datum   | APD, TVDS
  Datum name     | PDAT, LMF, DMF, DREF
  Coordinates    | LATI, LONG, LAT, LON, X_COOR, Y_COOR, XWELL, YWELL

All numeric elevations are returned in their original units (usually feet)
together with the detected unit string so the caller can convert if needed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator

import lasio
import numpy as np
import pandas as pd


# ── Mnemonic search lists ─────────────────────────────────────────

# Kelly Bushing / Rotary Table / Depth Reference elevation
_KB_KEYS = ("EKB", "KB", "RT", "EREF", "TKB", "ELEV", "DREF_ELEV")

# Ground level / ground elevation
_GL_KEYS = ("GL", "EGL", "EGLE", "GRND", "GROUND", "GELEV", "ELEV_GL")

# Permanent Datum elevation (above MSL)
_EPD_KEYS = ("EPD", "EPDS", "DATUM_ELEV")

# Above Permanent Datum (offset from PDAT to LMF)
_APD_KEYS = ("APD", "APD1")

# Derrick Floor
_EDF_KEYS = ("EDF", "EDFR")

# TVDSS correction stored in header
_TVDSS_KEYS = ("TVDS", "TVDSS", "TVDSS_CORR")

# Datum name mnemonics (text, not numeric)
_PDAT_KEYS = ("PDAT", "DATUM")
_LMF_KEYS = ("LMF", "LMF1", "LOG_MEAS_FROM")
_DMF_KEYS = ("DMF", "DMF1", "DRILL_MEAS_FROM")
_DREF_KEYS = ("DREF", "DEPTH_REF")

# Coordinate mnemonics
_LAT_KEYS = ("LATI", "LAT", "XLAT", "LATITUDE")
_LON_KEYS = ("LONG", "LON", "XLON", "LONGITUDE")
_X_KEYS = ("X_COOR", "XCOORD", "EASTING", "X", "XCOOR", "XWELL")
_Y_KEYS = ("Y_COOR", "YCOORD", "NORTHING", "Y", "YCOOR", "YWELL")

# Well-name and field
_WELL_KEYS = ("WELL", "WELLNAME", "WELL_NAME", "WN")
_FIELD_KEYS = ("FLD", "FIELD", "AREA", "PROV")

# Company / service
_COMP_KEYS = ("COMP", "COMPANY", "SRVC", "LIC")

# Date
_DATE_KEYS = ("DATE", "LOGDATE", "LOG_DATE", "LOGD", "LOG_DTTM")


# ── Data class ─────────────────────────────────────────────────────

@dataclass
class WellDatums:
    """All elevation / datum / coordinate data extracted from one LAS file."""
    file_path: str = ""
    well_name: str = ""
    field_name: str = ""
    company: str = ""
    log_date: str = ""

    # Numeric elevations (NaN = not found)
    ekb: float = float("nan")          # Kelly Bushing elevation
    ekb_unit: str = ""
    ekb_source: str = ""               # which mnemonic was found

    egl: float = float("nan")          # Ground Level elevation
    egl_unit: str = ""
    egl_source: str = ""

    edf: float = float("nan")          # Derrick Floor elevation
    edf_unit: str = ""
    edf_source: str = ""

    epd: float = float("nan")          # Permanent Datum elevation
    epd_unit: str = ""

    apd: float = float("nan")          # Above Permanent Datum
    apd_unit: str = ""

    tvdss_corr: float = float("nan")   # TVDSS correction
    tvdss_unit: str = ""

    # Computed KB if not directly available
    kb_computed: float = float("nan")   # EPD + APD
    kb_method: str = ""                 # how KB was inferred

    # Best KB and GL (resolved from all sources)
    kb_best: float = float("nan")
    kb_best_unit: str = ""
    kb_best_method: str = ""
    gl_best: float = float("nan")
    gl_best_unit: str = ""
    gl_best_method: str = ""

    # Datum reference names
    pdat: str = ""                      # Permanent datum name (e.g. "GL", "MSL")
    lmf: str = ""                       # Log Measured From (e.g. "DF", "RT")
    dmf: str = ""                       # Drilling Measured From
    dref: str = ""                      # Depth reference name

    # Coordinates
    latitude: float = float("nan")
    longitude: float = float("nan")
    x_coord: float = float("nan")
    y_coord: float = float("nan")

    # Depth range
    strt: float = float("nan")
    stop: float = float("nan")
    depth_unit: str = ""

    # Raw parameters dump (all ~P and ~W keys found)
    raw_params: dict = field(default_factory=dict)


# ── Helper functions ───────────────────────────────────────────────

def _get_numeric(las: lasio.LASFile, keys: tuple[str, ...],
                 vmin: float = -5000, vmax: float = 50000,
                 ) -> tuple[float, str, str]:
    """Try multiple mnemonics; return (value, unit, source_key) or (NaN, '', '')."""
    for section in (las.params, las.well):
        for key in keys:
            try:
                item = section[key]
                v = float(item.value)
                if vmin <= v <= vmax and v != 0:
                    unit = (item.unit or "").strip()
                    return v, unit, key
            except (KeyError, AttributeError, ValueError, TypeError):
                continue
    return float("nan"), "", ""


def _get_text(las: lasio.LASFile, keys: tuple[str, ...]) -> str:
    """Try multiple mnemonics; return first non-empty string."""
    for section in (las.params, las.well):
        for key in keys:
            try:
                raw = str(section[key].value).strip()
                if raw and raw.lower() not in ("", "none", "nan", "0", "0.0"):
                    return raw[:80]
            except (KeyError, AttributeError):
                continue
    return ""


def _dms_to_decimal(raw: str) -> float | None:
    """Parse DMS string to decimal degrees."""
    raw = raw.strip()
    # Try direct float first
    try:
        v = float(raw)
        if -180 <= v <= 180:
            return v
    except ValueError:
        pass
    # DMS pattern: 7 06 23.4 N  or  7°06'23.4"N
    m = re.search(
        r"(-?\d+)[°\s]+(\d+)['\s]+([0-9.]+)[\"?\s]*([NSEWnsew])?", raw
    )
    if m:
        deg = float(m.group(1))
        mn = float(m.group(2))
        sec = float(m.group(3))
        val = abs(deg) + mn / 60 + sec / 3600
        if deg < 0:
            val = -val
        direction = (m.group(4) or "").upper()
        if direction in ("S", "W"):
            val = -abs(val)
        return val
    return None


def _get_coord(las: lasio.LASFile, keys: tuple[str, ...],
               is_angular: bool = True) -> float:
    """Extract a coordinate value."""
    for section in (las.params, las.well):
        for key in keys:
            try:
                raw = str(section[key].value).strip()
                if not raw or raw.lower() in ("none", "nan", ""):
                    continue
                if is_angular:
                    v = _dms_to_decimal(raw)
                    if v is not None:
                        return v
                else:
                    v = float(raw)
                    if v != 0:
                        return v
            except (KeyError, AttributeError, ValueError, TypeError):
                continue
    return float("nan")


def _dump_raw_params(las: lasio.LASFile) -> dict:
    """Dump all ~W and ~P items as a flat dict for inspection."""
    out = {}
    for item in las.well:
        out[f"W.{item.mnemonic}"] = {
            "value": str(item.value),
            "unit": str(item.unit or ""),
            "descr": str(item.descr or ""),
        }
    for item in las.params:
        out[f"P.{item.mnemonic}"] = {
            "value": str(item.value),
            "unit": str(item.unit or ""),
            "descr": str(item.descr or ""),
        }
    return out


# ── Main extraction ────────────────────────────────────────────────

def extract_datums(path: Path | str) -> WellDatums:
    """Extract all elevation/datum/coordinate data from a single LAS file.

    Parameters
    ----------
    path : Path or str
        Path to the LAS file.

    Returns
    -------
    WellDatums
        Dataclass with all extracted values.
    """
    path = Path(path)

    # Read header only (skip data for speed)
    try:
        las = lasio.read(str(path), engine="normal", ignore_data=True)
    except Exception:
        try:
            las = lasio.read(str(path), engine="normal",
                             encoding="latin-1", ignore_data=True)
        except Exception:
            return WellDatums(file_path=str(path), well_name=path.stem)

    wd = WellDatums(file_path=str(path))

    # ── Well name, field, company, date ───────────────────────────
    wd.well_name = _get_text(las, _WELL_KEYS) or path.stem
    wd.field_name = _get_text(las, _FIELD_KEYS)
    wd.company = _get_text(las, _COMP_KEYS)
    wd.log_date = _get_text(las, _DATE_KEYS)

    # ── Numeric elevations ────────────────────────────────────────
    wd.ekb, wd.ekb_unit, wd.ekb_source = _get_numeric(las, _KB_KEYS)
    wd.egl, wd.egl_unit, wd.egl_source = _get_numeric(las, _GL_KEYS)
    wd.edf, wd.edf_unit, wd.edf_source = _get_numeric(las, _EDF_KEYS)
    wd.epd, wd.epd_unit, _ = _get_numeric(las, _EPD_KEYS)
    wd.apd, wd.apd_unit, _ = _get_numeric(las, _APD_KEYS)
    wd.tvdss_corr, wd.tvdss_unit, _ = _get_numeric(las, _TVDSS_KEYS)

    # ── Compute KB from components if not directly available ──────
    if math.isnan(wd.ekb):
        if not math.isnan(wd.epd) and not math.isnan(wd.apd):
            wd.kb_computed = wd.epd + wd.apd
            wd.kb_method = "EPD+APD"
        elif not math.isnan(wd.edf):
            wd.kb_computed = wd.edf
            wd.kb_method = "EDF"
        elif not math.isnan(wd.tvdss_corr):
            wd.kb_computed = wd.tvdss_corr
            wd.kb_method = "TVDS"

    # ── Best KB ───────────────────────────────────────────────────
    if not math.isnan(wd.ekb):
        wd.kb_best = wd.ekb
        wd.kb_best_unit = wd.ekb_unit
        wd.kb_best_method = f"direct ({wd.ekb_source})"
    elif not math.isnan(wd.kb_computed):
        wd.kb_best = wd.kb_computed
        wd.kb_best_unit = wd.epd_unit or wd.edf_unit or wd.tvdss_unit
        wd.kb_best_method = wd.kb_method
    elif not math.isnan(wd.edf):
        wd.kb_best = wd.edf
        wd.kb_best_unit = wd.edf_unit
        wd.kb_best_method = "EDF (approx)"

    # ── Best GL ───────────────────────────────────────────────────
    if not math.isnan(wd.egl):
        wd.gl_best = wd.egl
        wd.gl_best_unit = wd.egl_unit
        wd.gl_best_method = f"direct ({wd.egl_source})"
    elif not math.isnan(wd.epd):
        # If PDAT is "GL" or "G.L.", EPD is ground level
        pdat_text = _get_text(las, _PDAT_KEYS).upper().replace(".", "")
        if pdat_text in ("GL", "GROUND LEVEL", "GROUND", "MSL"):
            wd.gl_best = wd.epd
            wd.gl_best_unit = wd.epd_unit
            wd.gl_best_method = "EPD (PDAT=GL)"

    # ── Datum names ───────────────────────────────────────────────
    wd.pdat = _get_text(las, _PDAT_KEYS)
    wd.lmf = _get_text(las, _LMF_KEYS)
    wd.dmf = _get_text(las, _DMF_KEYS)
    wd.dref = _get_text(las, _DREF_KEYS)

    # ── Coordinates ───────────────────────────────────────────────
    wd.latitude = _get_coord(las, _LAT_KEYS, is_angular=True)
    wd.longitude = _get_coord(las, _LON_KEYS, is_angular=True)
    wd.x_coord = _get_coord(las, _X_KEYS, is_angular=False)
    wd.y_coord = _get_coord(las, _Y_KEYS, is_angular=False)

    # ── Depth range ───────────────────────────────────────────────
    try:
        wd.strt = float(las.well["STRT"].value)
    except Exception:
        pass
    try:
        wd.stop = float(las.well["STOP"].value)
    except Exception:
        pass
    try:
        wd.depth_unit = str(las.well["STRT"].unit).strip()
    except Exception:
        pass

    # ── Raw param dump ────────────────────────────────────────────
    wd.raw_params = _dump_raw_params(las)

    return wd


# ── Batch extraction ───────────────────────────────────────────────

def extract_all_datums(root: Path, *, progress_cb=None) -> pd.DataFrame:
    """Scan all LAS files under *root* and extract datum information.

    Returns a DataFrame with one row per file.
    """
    from lasdash.catalog import iter_las_files

    files = list(iter_las_files(root))
    records = []
    for i, fp in enumerate(files):
        if progress_cb:
            progress_cb(i, len(files), fp.name)
        wd = extract_datums(fp)
        rec = asdict(wd)
        # Remove the bulky raw_params from the DataFrame columns
        rec.pop("raw_params", None)
        records.append(rec)

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records)


# ── Best-per-well aggregation ──────────────────────────────────────

def best_per_well(df: pd.DataFrame) -> pd.DataFrame:
    """Given the full file-level DataFrame, pick the best datum per well.

    Logic: prefer files where kb_best is not NaN, then gl_best not NaN,
    then the one with the most parameters filled.
    """
    if df.empty:
        return df

    def _score(row):
        s = 0
        if not math.isnan(row.get("kb_best", float("nan"))):
            s += 100
        if not math.isnan(row.get("gl_best", float("nan"))):
            s += 50
        if not math.isnan(row.get("latitude", float("nan"))):
            s += 20
        if not math.isnan(row.get("edf", float("nan"))):
            s += 10
        if not math.isnan(row.get("epd", float("nan"))):
            s += 10
        return s

    df = df.copy()
    df["_score"] = df.apply(_score, axis=1)
    idx = df.groupby("well_name")["_score"].idxmax()
    result = df.loc[idx].drop(columns=["_score"]).reset_index(drop=True)
    return result.sort_values("well_name")


# ── OpenDTect export formats ──────────────────────────────────────

def export_opendtect_wells(df: pd.DataFrame, output_path: Path) -> Path:
    """Export well header data in OpenDTect Well Import format.

    Format (tab-separated):
    X(East)  Y(North)  Well_Name  KB_Elev  GL_Elev  TD

    Coordinates: if lat/lon available, write them; otherwise X/Y projected.
    """
    output_path = Path(output_path)
    lines = ["# OpenDTect Well Import — Generated by LASDash"]
    lines.append("# X\tY\tWell_Name\tKB(ft)\tGL(ft)\tTD(ft)")

    for _, row in df.iterrows():
        x = row.get("longitude", float("nan"))
        y = row.get("latitude", float("nan"))
        if math.isnan(x) or math.isnan(y):
            x = row.get("x_coord", float("nan"))
            y = row.get("y_coord", float("nan"))
        if math.isnan(x) or math.isnan(y):
            continue  # skip wells without coordinates

        name = str(row.get("well_name", "UNKNOWN")).replace("\t", "_")
        kb = row.get("kb_best", float("nan"))
        gl = row.get("gl_best", float("nan"))
        td = row.get("stop", float("nan"))

        kb_str = f"{kb:.1f}" if not math.isnan(kb) else "0.0"
        gl_str = f"{gl:.1f}" if not math.isnan(gl) else "0.0"
        td_str = f"{td:.1f}" if not math.isnan(td) else "0.0"

        lines.append(f"{x:.6f}\t{y:.6f}\t{name}\t{kb_str}\t{gl_str}\t{td_str}")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def export_xyz_datums(df: pd.DataFrame, output_path: Path) -> Path:
    """Export simple XYZ + KB + GL file for 3D model surface generation.

    One line per well: X, Y, Z_KB, Z_GL, Well_Name
    """
    output_path = Path(output_path)
    lines = ["# X,Y,Z_KB,Z_GL,Well_Name"]

    for _, row in df.iterrows():
        x = row.get("longitude", float("nan"))
        y = row.get("latitude", float("nan"))
        if math.isnan(x) or math.isnan(y):
            x = row.get("x_coord", float("nan"))
            y = row.get("y_coord", float("nan"))
        if math.isnan(x) or math.isnan(y):
            continue

        name = str(row.get("well_name", ""))
        kb = row.get("kb_best", float("nan"))
        gl = row.get("gl_best", float("nan"))
        kb_str = f"{kb:.2f}" if not math.isnan(kb) else ""
        gl_str = f"{gl:.2f}" if not math.isnan(gl) else ""

        lines.append(f"{x:.6f},{y:.6f},{kb_str},{gl_str},{name}")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
