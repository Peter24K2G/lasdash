"""Catalog builder – scans LAS headers (fast, no data load) and produces a
Parquet/CSV index of every file with its well, curves, units, and
classification.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import lasio
import pandas as pd

from lasdash.curves import classify_curve, is_depth_curve, guess_depth_type, is_pressure_curve
from lasdash.utils import well_name_from_folder, safe_float

log = logging.getLogger(__name__)

# ── Data classes ────────────────────────────────────────────────────


@dataclass
class CurveInfo:
    mnemonic: str
    unit: str
    description: str
    family: str  # canonical classification
    is_pressure: bool
    is_depth: bool
    depth_type: str  # MD / TVD / ""


@dataclass
class FileRecord:
    file_path: str
    folder: str
    well_name: str
    las_version: str
    wrap: str
    null_value: float
    depth_mnemonic: str
    depth_unit: str
    strt: float
    stop: float
    step: float
    n_curves: int
    curve_mnemonics: str     # semicolon-separated
    curve_units: str         # semicolon-separated
    curve_families: str      # semicolon-separated
    has_pressure: bool
    pressure_curves: str     # semicolon-separated
    has_tvd: bool
    latitude: float = float("nan")
    longitude: float = float("nan")
    kb_elevation: float = float("nan")
    well_date: str = ""
    field_name: str = ""
    error: str = ""


# ── Coordinate parsing helpers ──────────────────────────────────────

# Regex for DMS: 7°05'30.5"N or 7 05 30.5 N or 7:05:30.5N etc.
_DMS_RE = re.compile(
    r"(-?\d{1,3})\s*[°:\s]\s*(\d{1,2})\s*[':]\s*([\d.]+)\s*[\"″]?\s*([NSEWnsew])?",
)


def _dms_to_decimal(raw: str) -> float | None:
    """Convert a DMS (degrees-minutes-seconds) string to decimal degrees."""
    if not raw or not isinstance(raw, str):
        return None
    m = _DMS_RE.search(raw)
    if not m:
        # Try plain decimal
        try:
            val = float(raw)
            if -180 <= val <= 180:
                return val
        except (ValueError, TypeError):
            pass
        return None
    deg, mn, sec = float(m.group(1)), float(m.group(2)), float(m.group(3))
    dd = abs(deg) + mn / 60.0 + sec / 3600.0
    hemi = (m.group(4) or "").upper()
    if hemi in ("S", "W") or deg < 0:
        dd = -dd
    if -180 <= dd <= 180:
        return dd
    return None


# Colombian projected coordinates (Gauss–Krüger Bogotá origin)
# Approximate inverse: lat ≈ (N - 1'000'000) / 111320, lon ≈ (E - 1'000'000) / 111320 * cos(lat) + (-74.08)
# This is a rough transformation — adequate for screening-level mapping.

def _colombian_projected_to_wgs84(x: float | None, y: float | None) -> tuple[float | None, float | None]:
    """Very approximate conversion from Colombian projected metres to WGS-84."""
    if x is None or y is None:
        return None, None
    try:
        x, y = float(x), float(y)
    except (ValueError, TypeError):
        return None, None
    # Typical Colombian coords: X ∈ [800_000, 1_200_000], Y ∈ [800_000, 1_500_000]
    if not (500_000 < x < 2_000_000 and 500_000 < y < 2_500_000):
        return None, None
    lat_approx = (y - 1_000_000) / 111_320.0  # metres per degree latitude
    lon_approx = (x - 1_000_000) / (111_320.0 * np.cos(np.radians(lat_approx))) + (-74.08)
    if -5 < lat_approx < 13 and -80 < lon_approx < -66:
        return round(lat_approx, 6), round(lon_approx, 6)
    return None, None


def _extract_coords(las: lasio.LASFile) -> tuple[float, float]:
    """Try to extract latitude/longitude from LAS well header.

    Strategy:
    1. LATI/LONG or LAT/LON fields (DMS or decimal)
    2. X_COOR / Y_COOR (Colombian projected → approx WGS-84)
    3. LOC field parsing (sometimes contains coords)
    4. Fall back to NaN
    """
    lat, lon = float("nan"), float("nan")

    # Strategy 1: LATI/LONG
    for lat_key in ("LATI", "LAT", "XLAT", "LATITUDE"):
        try:
            raw = str(las.well[lat_key].value).strip()
            v = _dms_to_decimal(raw)
            if v is not None and -90 <= v <= 90:
                lat = v
                break
        except (KeyError, AttributeError):
            continue

    for lon_key in ("LONG", "LON", "XLON", "LONGITUDE"):
        try:
            raw = str(las.well[lon_key].value).strip()
            v = _dms_to_decimal(raw)
            if v is not None and -180 <= v <= 180:
                lon = v
                break
        except (KeyError, AttributeError):
            continue

    if not np.isnan(lat) and not np.isnan(lon):
        return lat, lon

    # Strategy 2: Projected coordinates
    x_val, y_val = None, None
    for x_key in ("X_COOR", "XCOORD", "EASTING", "X", "XCOOR"):
        try:
            x_val = float(las.well[x_key].value)
            break
        except (KeyError, AttributeError, ValueError, TypeError):
            continue
    for y_key in ("Y_COOR", "YCOORD", "NORTHING", "Y", "YCOOR"):
        try:
            y_val = float(las.well[y_key].value)
            break
        except (KeyError, AttributeError, ValueError, TypeError):
            continue

    if x_val is not None and y_val is not None:
        lat_proj, lon_proj = _colombian_projected_to_wgs84(x_val, y_val)
        if lat_proj is not None:
            return lat_proj, lon_proj

    # Strategy 3: LOC field
    try:
        loc = str(las.well["LOC"].value).strip()
        # Try to find two numbers that look like lat/lon
        nums = re.findall(r"[-+]?\d+\.?\d*", loc)
        if len(nums) >= 2:
            a, b = float(nums[0]), float(nums[1])
            if -90 <= a <= 90 and -180 <= b <= 180:
                return a, b
    except (KeyError, AttributeError):
        pass

    return lat, lon


def _extract_well_date(las: lasio.LASFile) -> str:
    """Extract logging/service date from LAS header."""
    for key in ("DATE", "SRVC", "RUN_DATE"):
        try:
            raw = str(las.well[key].value).strip()
            if raw and raw.lower() not in ("", "none", "nan"):
                return raw[:30]
        except (KeyError, AttributeError):
            continue
    return ""


def _extract_kb_elevation(las: lasio.LASFile) -> float:
    """Extract KB (Kelly Bushing) elevation in metres or feet."""
    for key in ("EKB", "EREF", "KB", "EGL", "ELEV"):
        try:
            v = float(las.well[key].value)
            if 0 < v < 10_000:
                return v
        except (KeyError, AttributeError, ValueError, TypeError):
            continue
    return float("nan")


def _extract_field_name(las: lasio.LASFile) -> str:
    """Extract field/basin name from LAS header."""
    for key in ("FLD", "FIELD", "AREA", "PROV"):
        try:
            raw = str(las.well[key].value).strip()
            if raw and raw.lower() not in ("", "none", "nan"):
                return raw[:60]
        except (KeyError, AttributeError):
            continue
    return ""


# ── Scanning ────────────────────────────────────────────────────────


def _parse_header(path: Path) -> lasio.LASFile:
    """Read only the header portion of a LAS file (skip data)."""
    try:
        las = lasio.read(str(path), ignore_data=True)
    except Exception:
        # Retry with more tolerant options
        las = lasio.read(
            str(path),
            ignore_data=True,
            engine="normal",
            encoding="latin-1",
        )
    return las


def scan_file(path: Path) -> FileRecord:
    """Extract metadata from a single LAS file (header only)."""
    folder = path.parent
    well = well_name_from_folder(folder)

    try:
        las = _parse_header(path)
    except Exception as exc:
        return FileRecord(
            file_path=str(path),
            folder=folder.name,
            well_name=well,
            las_version="",
            wrap="",
            null_value=float("nan"),
            depth_mnemonic="",
            depth_unit="",
            strt=float("nan"),
            stop=float("nan"),
            step=float("nan"),
            n_curves=0,
            curve_mnemonics="",
            curve_units="",
            curve_families="",
            has_pressure=False,
            pressure_curves="",
            has_tvd=False,
            error=str(exc)[:300],
        )

    # Version / wrap / null
    version = str(getattr(las, "version", [{"mnemonic": "VERS"}]).__class__)
    try:
        version = str(las.version["VERS"].value)
    except Exception:
        version = ""
    try:
        wrap = str(las.version["WRAP"].value).strip().upper()
    except Exception:
        wrap = ""
    try:
        null_value = float(las.well["NULL"].value)
    except Exception:
        null_value = -999.25

    # Depth info
    try:
        strt = float(las.well["STRT"].value)
    except Exception:
        strt = float("nan")
    try:
        stop = float(las.well["STOP"].value)
    except Exception:
        stop = float("nan")
    try:
        step = float(las.well["STEP"].value)
    except Exception:
        step = float("nan")

    # Curves
    curves: list[CurveInfo] = []
    for c in las.curves:
        mn = c.mnemonic.strip()
        un = (c.unit or "").strip()
        desc = (c.descr or "").strip()
        fam = classify_curve(mn, un, desc)
        ip = is_pressure_curve(mn, un, desc)
        _is_d = is_depth_curve(mn)
        _dt = guess_depth_type(mn) if _is_d else ""
        curves.append(CurveInfo(mn, un, desc, fam, ip, _is_d, _dt))

    depth_curve = next((c for c in curves if c.is_depth and c.depth_type == "MD"), None)
    if depth_curve is None:
        depth_curve = next((c for c in curves if c.is_depth), None)
    if depth_curve is None and curves:
        depth_curve = curves[0]  # first curve is usually depth

    has_tvd = any(c.depth_type == "TVD" for c in curves)
    has_pressure = any(c.is_pressure for c in curves)
    pres_list = [c.mnemonic for c in curves if c.is_pressure]

    # ── Coordinates & extra metadata ────────────────────────────
    lat, lon = _extract_coords(las)
    well_date = _extract_well_date(las)
    kb_elev = _extract_kb_elevation(las)
    fld = _extract_field_name(las)

    return FileRecord(
        file_path=str(path),
        folder=folder.name,
        well_name=well,
        las_version=version,
        wrap=wrap,
        null_value=null_value,
        depth_mnemonic=depth_curve.mnemonic if depth_curve else "",
        depth_unit=depth_curve.unit if depth_curve else "",
        strt=strt,
        stop=stop,
        step=step,
        n_curves=len(curves),
        curve_mnemonics=";".join(c.mnemonic for c in curves),
        curve_units=";".join(c.unit for c in curves),
        curve_families=";".join(c.family for c in curves),
        has_pressure=has_pressure,
        pressure_curves=";".join(pres_list),
        has_tvd=has_tvd,
        latitude=lat,
        longitude=lon,
        kb_elevation=kb_elev,
        well_date=well_date,
        field_name=fld,
    )


# ── Bulk scanning ──────────────────────────────────────────────────


def iter_las_files(root: Path) -> Iterator[Path]:
    """Yield all .las/.LAS files under *root*, recursively."""
    for ext in ("*.las", "*.LAS"):
        yield from root.rglob(ext)


def build_catalog(root: Path, *, progress_cb=None) -> pd.DataFrame:
    """Scan all LAS files under *root* and return a DataFrame catalog.

    Parameters
    ----------
    root : Path
        Top-level directory to search.
    progress_cb : callable, optional
        ``progress_cb(i, total, path)`` called for each file.

    Returns
    -------
    pd.DataFrame
        One row per LAS file.
    """
    files = sorted(set(iter_las_files(root)))
    total = len(files)
    log.info("Found %d LAS files under %s", total, root)
    t0 = time.time()

    records: list[dict] = []
    for i, fp in enumerate(files):
        if progress_cb:
            progress_cb(i, total, fp)
        rec = scan_file(fp)
        records.append(rec.__dict__)

    elapsed = time.time() - t0
    log.info("Scanned %d files in %.1f s (%.1f files/s)", total, elapsed, total / max(elapsed, 0.01))

    df = pd.DataFrame(records)
    return df


def save_catalog(df: pd.DataFrame, out: Path) -> None:
    """Save catalog DataFrame as Parquet (or CSV fallback)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_csv(out, index=False)
    log.info("Catalog saved to %s (%d rows)", out, len(df))
