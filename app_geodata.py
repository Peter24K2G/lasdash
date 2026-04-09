"""
LASDash GeoData — Streamlit Dashboard
======================================
Extracts KB (Kelly Bushing), Ground Level, and datum information
from LAS headers for export to OpenDTect / 3-D geological models.

Run:  ``python -m streamlit run app_geodata.py``
"""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

# -- Ensure the package is importable when running from lasdash/ dir --
_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from lasdash.catalog import build_catalog, iter_las_files, save_catalog
from lasdash.loader import load_well_data
from lasdash.curves import classify_curve, is_pressure_curve, canonical_family_label
from lasdash.geodata import (
    extract_datums, extract_all_datums, best_per_well,
    export_opendtect_wells, export_xyz_datums, WellDatums,
)

# ====================================================================
# Page config
# ====================================================================

st.set_page_config(
    page_title="LASDash GeoData — KB / GL / Datums",
    page_icon="\U0001f30d",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ====================================================================
# Helpers
# ====================================================================


def _depth_unit_label(raw: str) -> str:
    r = raw.strip().upper()
    if r in ("F", "FT", "FEET", "FT.", "FOOT"):
        return "ft"
    if r in ("M", "MT", "METERS", "METRES", "M."):
        return "m"
    return raw.strip() or "?"


# ====================================================================
# Sidebar: data source
# ====================================================================

st.sidebar.title("\U0001f30d LASDash GeoData")
st.sidebar.markdown("Extraccion KB / GL / Datums para modelos 3-D")
st.sidebar.markdown("---")

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "VMM"

data_root = st.sidebar.text_input(
    "Ruta raiz con archivos LAS",
    value=str(DEFAULT_ROOT),
    help="Carpeta que contiene las sub-carpetas de pozos",
)
data_root = Path(data_root)

CATALOG_PATH = Path(__file__).resolve().parent / "data" / "catalog.parquet"


@st.cache_data(show_spinner="Indexando archivos LAS...")
def get_catalog(root: str) -> pd.DataFrame:
    root_p = Path(root)
    if CATALOG_PATH.exists():
        df = pd.read_parquet(CATALOG_PATH)
        if len(df) > 0 and root_p.name in str(df.iloc[0]["file_path"]):
            return df
    df = build_catalog(root_p)
    save_catalog(df, CATALOG_PATH)
    return df


catalog = get_catalog(str(data_root))

if catalog.empty:
    st.error("No se encontraron archivos LAS en la ruta indicada.")
    st.stop()


# ====================================================================
# Sidebar: well & file selection
# ====================================================================

wells = sorted(catalog["well_name"].dropna().unique())
if not wells:
    st.sidebar.warning("Ningun pozo encontrado.")
    st.stop()

selected_well = st.sidebar.selectbox("\U0001f50d Pozo", wells, index=0)

well_files = catalog[catalog["well_name"] == selected_well].copy()
well_files["display"] = well_files["file_path"].apply(lambda p: Path(p).name)

selected_file_display = st.sidebar.selectbox(
    "\U0001f4c4 Archivo LAS",
    well_files["display"].tolist(),
    index=0,
)
selected_row = well_files[well_files["display"] == selected_file_display].iloc[0]
selected_path = selected_row["file_path"]

_du = _depth_unit_label(selected_row["depth_unit"])
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Curvas:** {selected_row['n_curves']}  \n"
    f"**Rango:** {selected_row['strt']:.1f} - {selected_row['stop']:.1f} {_du}  \n"
    f"**Presion:** {'SI' if selected_row['has_pressure'] else 'NO'}  \n"
    f"**TVD:** {'SI' if selected_row['has_tvd'] else 'NO'}"
)


# ====================================================================
# Cached loaders
# ====================================================================

@st.cache_data(show_spinner="Cargando LAS...")
def load_data(path: str):
    df, meta = load_well_data(Path(path))
    return df, meta


@st.cache_data(show_spinner="Cargando archivo adicional...")
def load_data_cached(path: str):
    return load_well_data(Path(path))


@st.cache_data(show_spinner="Extrayendo datums del archivo...")
def extract_datums_cached(path: str):
    return extract_datums(Path(path))


df, meta = load_data(selected_path)
depth_col = meta["depth_col"]
depth_unit = _depth_unit_label(meta["depth_unit"])
curves_meta = meta["curves"]


# ====================================================================
# Family descriptions (shared with app.py)
# ====================================================================

FAMILY_DESCRIPTIONS = {
    "gamma_ray": "**Gamma Ray (GR)** -- Radioactividad natural de la formacion.",
    "caliper": "**Caliper (CALI)** -- Diametro del hueco perforado.",
    "spontaneous_potential": "**Potencial Espontaneo (SP)** -- Voltaje entre fluidos y lodo.",
    "resistivity": "**Resistividad** -- Capacidad de resistir flujo electrico.",
    "sonic": "**Sonico (DT)** -- Tiempo de transito acustico.",
    "density": "**Densidad (RHOB)** -- Densidad total formacion.",
    "neutron": "**Neutron (NPHI)** -- Indice de hidrogeno / porosidad.",
    "photoelectric": "**Factor Fotoelectrico (PE)** -- Composicion mineral.",
    "pressure": "**Presion** -- Mediciones directas RFT/MDT/RDT.",
    "bit_size": "**Tamano de Broca (BIT/BS)** -- Diametro nominal.",
    "tension": "**Tension de Cable (TENS)** -- Fuerza en el cable.",
    "depth_md": "**Profundidad Medida (MD)**.",
    "depth_tvd": "**Profundidad Vertical Verdadera (TVD)**.",
    "porosity": "**Porosidad** -- Fraccion de vacios.",
    "water_saturation": "**Saturacion de Agua (Sw)** -- Fraccion de agua en poros.",
    "temperature": "**Temperatura** -- BHT en fondo de pozo.",
    "unknown": "**Variable no clasificada**.",
}


# ====================================================================
# TABS
# ====================================================================

(tab_datums, tab_report, tab_rawparams,
 tab_logs, tab_overview, tab_catalog) = st.tabs([
    "\U0001f4cd Datos Geodesicos",
    "\U0001f4ca Reporte Geodesico (Todos)",
    "\U0001f50e Parametros Crudos LAS",
    "\U0001f4c8 Registros",
    "\U0001f4cb Resumen",
    "\U0001f5c2\ufe0f Catalogo",
])


# =====================================================================
# TAB 1: DATOS GEODESICOS — Per-well KB/GL extraction
# =====================================================================

with tab_datums:
    st.header("\U0001f4cd Datos Geodesicos del Pozo")
    st.markdown(
        """
        Extrae **Mesa Rotaria (KB)**, **Nivel del Terreno (GL)**, y todas
        las elevaciones y datums disponibles en los encabezados LAS (~W y ~P)
        del pozo seleccionado.

        ### Mnemotecnias buscadas

        | Dato | Mnemotecnias | Descripcion |
        |------|-------------|-------------|
        | **Kelly Bushing** | EKB, KB, RT, EREF, EDF, TKB, ELEV | Elevacion de la mesa rotaria sobre el nivel del mar |
        | **Ground Level** | GL, EGL, EGLE, GRND, GROUND, GELEV | Elevacion del terreno sobre el nivel del mar |
        | **Datum Permanente** | EPD | Elevacion del datum permanente (usualmente GL o MSL) |
        | **Above Perm. Datum** | APD | Offset desde PDAT hasta punto de medicion (LMF) |
        | **Derrick Floor** | EDF | Elevacion del piso de la torre |
        | **TVDSS Correction** | TVDS, TVDSS | Correccion para profundidad vertical verdadera subsea |
        | **Datum names** | PDAT, LMF, DMF, DREF | Nombres de los datums de referencia |
        | **Coordenadas** | LATI/LONG, X_COOR/Y_COOR, XWELL/YWELL | Ubicacion del pozo |

        **KB = EPD + APD** cuando KB directo no esta disponible.
        """
    )

    st.markdown("---")

    # Extract datums for each file of this well
    st.subheader(f"Pozo: {selected_well}")

    all_datums = []
    for _, row in well_files.iterrows():
        wd = extract_datums_cached(row["file_path"])
        all_datums.append(wd)

    if not all_datums:
        st.error("No se pudo extraer datums de ningún archivo.")
    else:
        # Show per-file results
        for wd in all_datums:
            fname = Path(wd.file_path).name
            with st.expander(f"\U0001f4c4 {fname}", expanded=(len(all_datums) == 1)):
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("#### Elevaciones")
                    elev_data = {
                        "Parametro": [],
                        "Valor": [],
                        "Unidad": [],
                        "Fuente": [],
                    }

                    def _add_elev(name, val, unit, source=""):
                        elev_data["Parametro"].append(name)
                        if math.isnan(val):
                            elev_data["Valor"].append("N/D")
                        else:
                            elev_data["Valor"].append(f"{val:.2f}")
                        elev_data["Unidad"].append(unit)
                        elev_data["Fuente"].append(source)

                    _add_elev("KB (Kelly Bushing)", wd.ekb, wd.ekb_unit, wd.ekb_source)
                    _add_elev("GL (Ground Level)", wd.egl, wd.egl_unit, wd.egl_source)
                    _add_elev("EDF (Derrick Floor)", wd.edf, wd.edf_unit, wd.edf_source)
                    _add_elev("EPD (Perm. Datum)", wd.epd, wd.epd_unit)
                    _add_elev("APD (Above Perm. Datum)", wd.apd, wd.apd_unit)
                    _add_elev("TVDSS Correction", wd.tvdss_corr, wd.tvdss_unit)
                    _add_elev("KB computado", wd.kb_computed, "", wd.kb_method)

                    st.dataframe(
                        pd.DataFrame(elev_data), hide_index=True, use_container_width=True
                    )

                    # Best values highlight
                    st.markdown("#### Mejor Estimacion")
                    best_data = []
                    if not math.isnan(wd.kb_best):
                        best_data.append({
                            "Dato": "KB (Mesa Rotaria)",
                            "Valor": f"{wd.kb_best:.2f}",
                            "Unidad": wd.kb_best_unit,
                            "Metodo": wd.kb_best_method,
                        })
                    else:
                        best_data.append({
                            "Dato": "KB (Mesa Rotaria)",
                            "Valor": "NO DISPONIBLE",
                            "Unidad": "",
                            "Metodo": "",
                        })
                    if not math.isnan(wd.gl_best):
                        best_data.append({
                            "Dato": "GL (Nivel Terreno)",
                            "Valor": f"{wd.gl_best:.2f}",
                            "Unidad": wd.gl_best_unit,
                            "Metodo": wd.gl_best_method,
                        })
                    else:
                        best_data.append({
                            "Dato": "GL (Nivel Terreno)",
                            "Valor": "NO DISPONIBLE",
                            "Unidad": "",
                            "Metodo": "",
                        })
                    st.dataframe(
                        pd.DataFrame(best_data), hide_index=True, use_container_width=True
                    )

                with col2:
                    st.markdown("#### Datums de Referencia")
                    ref_data = {
                        "Parametro": ["PDAT (Datum Permanente)", "LMF (Log Medido Desde)",
                                      "DMF (Perforacion Desde)", "DREF (Ref. Profundidad)"],
                        "Valor": [wd.pdat or "N/D", wd.lmf or "N/D",
                                  wd.dmf or "N/D", wd.dref or "N/D"],
                    }
                    st.dataframe(
                        pd.DataFrame(ref_data), hide_index=True, use_container_width=True
                    )

                    st.markdown("#### Coordenadas")
                    coord_data = {
                        "Parametro": ["Latitud", "Longitud", "X (Este)", "Y (Norte)"],
                        "Valor": [
                            f"{wd.latitude:.6f}" if not math.isnan(wd.latitude) else "N/D",
                            f"{wd.longitude:.6f}" if not math.isnan(wd.longitude) else "N/D",
                            f"{wd.x_coord:.2f}" if not math.isnan(wd.x_coord) else "N/D",
                            f"{wd.y_coord:.2f}" if not math.isnan(wd.y_coord) else "N/D",
                        ],
                    }
                    st.dataframe(
                        pd.DataFrame(coord_data), hide_index=True, use_container_width=True
                    )

                    st.markdown("#### Info General")
                    info_data = {
                        "Campo": ["Pozo", "Campo/Area", "Compania", "Fecha",
                                  "Prof. inicio", "Prof. fin", "Unidad prof."],
                        "Valor": [
                            wd.well_name, wd.field_name or "N/D",
                            wd.company or "N/D", wd.log_date or "N/D",
                            f"{wd.strt:.1f}" if not math.isnan(wd.strt) else "N/D",
                            f"{wd.stop:.1f}" if not math.isnan(wd.stop) else "N/D",
                            wd.depth_unit or "N/D",
                        ],
                    }
                    st.dataframe(
                        pd.DataFrame(info_data), hide_index=True, use_container_width=True
                    )

        # Visual summary: elevation diagram
        st.markdown("---")
        st.subheader("Diagrama de Elevaciones")

        # Use first file with data
        best_wd = all_datums[0]
        for wd in all_datums:
            if not math.isnan(wd.kb_best):
                best_wd = wd
                break

        fig_elev = go.Figure()

        y_labels = []
        y_vals = []
        colors = []

        if not math.isnan(best_wd.kb_best):
            y_labels.append(f"KB ({best_wd.kb_best_method})")
            y_vals.append(best_wd.kb_best)
            colors.append("#e74c3c")

        if not math.isnan(best_wd.gl_best):
            y_labels.append(f"GL ({best_wd.gl_best_method})")
            y_vals.append(best_wd.gl_best)
            colors.append("#27ae60")

        if not math.isnan(best_wd.edf):
            y_labels.append(f"EDF ({best_wd.edf_source})")
            y_vals.append(best_wd.edf)
            colors.append("#3498db")

        if not math.isnan(best_wd.epd):
            y_labels.append("EPD")
            y_vals.append(best_wd.epd)
            colors.append("#f39c12")

        # Add MSL = 0
        y_labels.append("MSL (Nivel del Mar)")
        y_vals.append(0)
        colors.append("#2c3e50")

        if y_vals:
            fig_elev.add_trace(go.Bar(
                x=y_labels, y=y_vals,
                marker_color=colors,
                text=[f"{v:.1f} ft" if v != 0 else "0" for v in y_vals],
                textposition="outside",
            ))
            fig_elev.update_layout(
                height=400,
                title=f"Elevaciones — {selected_well}",
                yaxis_title="Elevacion (ft sobre MSL)",
                xaxis_title="",
                showlegend=False,
            )
            st.plotly_chart(fig_elev, use_container_width=True)
        else:
            st.info("No se encontraron elevaciones numéricas para graficar.")


# =====================================================================
# TAB 2: REPORTE GEODESICO (ALL WELLS)
# =====================================================================

with tab_report:
    st.header("\U0001f4ca Reporte Geodesico — Todos los Pozos")
    st.markdown(
        """
        Extrae KB, GL, coordenadas y datums de **todos los pozos** del catalogo.
        Exporta en formatos compatibles con **OpenDTect** y otros programas
        de modelamiento geologico 3-D.
        """
    )

    if st.button("\U0001f50e Extraer datums de todos los pozos", type="primary", key="geo_run"):
        unique_files = catalog["file_path"].unique()
        progress_bar = st.progress(0, text="Extrayendo datums...")
        all_records = []

        for i, fp in enumerate(unique_files):
            progress_bar.progress(
                (i + 1) / len(unique_files),
                text=f"Procesando {Path(fp).name} ({i+1}/{len(unique_files)})",
            )
            try:
                wd = extract_datums_cached(fp)
                rec = {
                    "Pozo": wd.well_name,
                    "Archivo": Path(wd.file_path).name,
                    "KB_best": wd.kb_best,
                    "KB_unit": wd.kb_best_unit,
                    "KB_method": wd.kb_best_method,
                    "GL_best": wd.gl_best,
                    "GL_unit": wd.gl_best_unit,
                    "GL_method": wd.gl_best_method,
                    "EKB": wd.ekb,
                    "EGL": wd.egl,
                    "EDF": wd.edf,
                    "EPD": wd.epd,
                    "APD": wd.apd,
                    "TVDSS": wd.tvdss_corr,
                    "KB_computed": wd.kb_computed,
                    "PDAT": wd.pdat,
                    "LMF": wd.lmf,
                    "DMF": wd.dmf,
                    "Latitud": wd.latitude,
                    "Longitud": wd.longitude,
                    "X_coord": wd.x_coord,
                    "Y_coord": wd.y_coord,
                    "Campo": wd.field_name,
                    "Compania": wd.company,
                    "Fecha": wd.log_date,
                    "Prof_inicio": wd.strt,
                    "Prof_fin": wd.stop,
                    "Depth_unit": wd.depth_unit,
                }
                all_records.append(rec)
            except Exception:
                all_records.append({"Pozo": Path(fp).stem, "Archivo": Path(fp).name})

        progress_bar.empty()

        if all_records:
            report_df = pd.DataFrame(all_records)
            st.session_state["geo_report_full"] = report_df

            # Best per well
            bp_df = best_per_well(report_df.rename(columns={
                "Pozo": "well_name", "KB_best": "kb_best", "GL_best": "gl_best",
                "Latitud": "latitude", "Longitud": "longitude",
                "X_coord": "x_coord", "Y_coord": "y_coord",
                "EDF": "edf", "EPD": "epd",
                "Prof_fin": "stop",
            }))
            st.session_state["geo_report_best"] = bp_df

    # ── Display report ────────────────────────────────────────────
    if "geo_report_full" in st.session_state:
        report_df = st.session_state["geo_report_full"]
        bp_df = st.session_state.get("geo_report_best", pd.DataFrame())

        # Metrics
        n_total = report_df["Pozo"].nunique()
        n_with_kb = report_df[report_df["KB_best"].notna() & (report_df["KB_best"] != 0)]["Pozo"].nunique()
        n_with_gl = report_df[report_df["GL_best"].notna() & (report_df["GL_best"] != 0)]["Pozo"].nunique()
        n_with_coords = report_df[
            report_df["Latitud"].notna() & (report_df["Latitud"] != 0)
        ]["Pozo"].nunique()

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Total pozos", n_total)
        mc2.metric("Con KB", n_with_kb)
        mc3.metric("Con GL", n_with_gl)
        mc4.metric("Con coordenadas", n_with_coords)

        # Data availability chart
        st.subheader("Disponibilidad de Datos")
        avail_data = {
            "Dato": ["KB (Kelly Bushing)", "GL (Ground Level)", "EDF (Derrick Floor)",
                      "EPD (Perm. Datum)", "APD", "TVDSS", "Coordenadas", "Campo/Area"],
            "Pozos": [
                n_with_kb,
                n_with_gl,
                report_df[report_df["EDF"].notna() & (report_df["EDF"] != 0)]["Pozo"].nunique(),
                report_df[report_df["EPD"].notna() & (report_df["EPD"] != 0)]["Pozo"].nunique(),
                report_df[report_df["APD"].notna() & (report_df["APD"] != 0)]["Pozo"].nunique(),
                report_df[report_df["TVDSS"].notna() & (report_df["TVDSS"] != 0)]["Pozo"].nunique(),
                n_with_coords,
                report_df[report_df["Campo"].notna() & (report_df["Campo"] != "")]["Pozo"].nunique(),
            ],
        }
        avail_df = pd.DataFrame(avail_data)
        avail_df["Porcentaje"] = (avail_df["Pozos"] / max(n_total, 1) * 100).round(1)

        fig_avail = go.Figure(go.Bar(
            x=avail_df["Dato"], y=avail_df["Pozos"],
            text=[f"{p:.0f}%" for p in avail_df["Porcentaje"]],
            textposition="outside",
            marker_color=["#e74c3c", "#27ae60", "#3498db", "#f39c12",
                          "#9b59b6", "#1abc9c", "#2c3e50", "#e67e22"],
        ))
        fig_avail.update_layout(
            height=350,
            yaxis_title="Numero de pozos",
            xaxis_title="",
            title="Disponibilidad de parametros geodesicos",
        )
        st.plotly_chart(fig_avail, use_container_width=True)

        # Full table
        st.subheader("Tabla Completa (por archivo)")

        # Color KB/GL availability
        def _highlight_available(val):
            if isinstance(val, float) and not math.isnan(val) and val != 0:
                return "background-color: #d5f5e3"
            return ""

        display_cols = ["Pozo", "Archivo", "KB_best", "KB_method",
                        "GL_best", "GL_method", "EKB", "EGL", "EDF",
                        "EPD", "APD", "PDAT", "LMF",
                        "Latitud", "Longitud", "Campo", "Fecha"]
        display_cols = [c for c in display_cols if c in report_df.columns]

        styled = report_df[display_cols].style.map(
            _highlight_available,
            subset=[c for c in ["KB_best", "GL_best", "EKB", "EGL", "EDF", "EPD"]
                    if c in display_cols]
        )
        st.dataframe(styled, use_container_width=True, hide_index=True, height=500)

        # Map
        map_df = report_df[
            report_df["Latitud"].notna() & (report_df["Latitud"] != 0)
        ].copy()
        if not map_df.empty:
            st.subheader("Mapa de Pozos con Coordenadas")
            # Deduplicate by well
            map_wells = map_df.drop_duplicates(subset=["Pozo"]).copy()

            fig_map = go.Figure()

            # Wells with KB
            with_kb = map_wells[map_wells["KB_best"].notna() & (map_wells["KB_best"] != 0)]
            without_kb = map_wells[~(map_wells["KB_best"].notna() & (map_wells["KB_best"] != 0))]

            if not with_kb.empty:
                fig_map.add_trace(go.Scattermapbox(
                    lat=with_kb["Latitud"], lon=with_kb["Longitud"],
                    mode="markers+text",
                    marker=dict(size=10, color="#e74c3c"),
                    text=with_kb["Pozo"],
                    textposition="top right",
                    textfont=dict(size=8),
                    name=f"Con KB ({len(with_kb)})",
                    hovertext=[
                        f"{r['Pozo']}<br>KB={r['KB_best']:.1f} {r['KB_unit']}<br>"
                        f"GL={r['GL_best']:.1f}" if not math.isnan(r.get("GL_best", float("nan"))) else
                        f"{r['Pozo']}<br>KB={r['KB_best']:.1f} {r['KB_unit']}"
                        for _, r in with_kb.iterrows()
                    ],
                ))

            if not without_kb.empty:
                fig_map.add_trace(go.Scattermapbox(
                    lat=without_kb["Latitud"], lon=without_kb["Longitud"],
                    mode="markers+text",
                    marker=dict(size=8, color="#95a5a6"),
                    text=without_kb["Pozo"],
                    textposition="top right",
                    textfont=dict(size=8),
                    name=f"Sin KB ({len(without_kb)})",
                ))

            center_lat = map_wells["Latitud"].mean()
            center_lon = map_wells["Longitud"].mean()

            fig_map.update_layout(
                mapbox=dict(
                    style="open-street-map",
                    center=dict(lat=center_lat, lon=center_lon),
                    zoom=8,
                ),
                height=600,
                title="Ubicacion de pozos — VMM",
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig_map, use_container_width=True)

        # ── Export buttons ────────────────────────────────────────
        st.markdown("---")
        st.subheader("Exportar Datos")
        st.markdown(
            """
            **Formatos disponibles:**
            - **CSV completo**: Todos los parametros extraidos
            - **OpenDTect Wells**: Formato tab-separated para importar pozos en OpenDTect
            - **XYZ Datums**: X, Y, KB, GL para superficies en modelos 3-D
            - **Excel**: Reporte completo con formato
            """
        )

        exp_col1, exp_col2, exp_col3, exp_col4 = st.columns(4)

        with exp_col1:
            csv_data = report_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "\U0001f4e5 CSV Completo",
                csv_data,
                file_name="geodata_vmm_completo.csv",
                mime="text/csv",
            )

        with exp_col2:
            # OpenDTect format
            odt_lines = ["# OpenDTect Well Import — Generated by LASDash GeoData"]
            odt_lines.append("# X\tY\tWell_Name\tKB(ft)\tGL(ft)\tTD(ft)")
            seen_wells = set()
            for _, row in report_df.iterrows():
                wn = row.get("Pozo", "")
                if wn in seen_wells:
                    continue
                x = row.get("Longitud", float("nan"))
                y = row.get("Latitud", float("nan"))
                if isinstance(x, float) and math.isnan(x):
                    x = row.get("X_coord", float("nan"))
                    y = row.get("Y_coord", float("nan"))
                if isinstance(x, float) and math.isnan(x):
                    continue
                seen_wells.add(wn)
                kb = row.get("KB_best", float("nan"))
                gl = row.get("GL_best", float("nan"))
                td = row.get("Prof_fin", float("nan"))
                kb_s = f"{kb:.1f}" if isinstance(kb, (int, float)) and not math.isnan(kb) else "0.0"
                gl_s = f"{gl:.1f}" if isinstance(gl, (int, float)) and not math.isnan(gl) else "0.0"
                td_s = f"{td:.1f}" if isinstance(td, (int, float)) and not math.isnan(td) else "0.0"
                name = str(wn).replace("\t", "_")
                odt_lines.append(f"{x:.6f}\t{y:.6f}\t{name}\t{kb_s}\t{gl_s}\t{td_s}")

            odt_text = "\n".join(odt_lines).encode("utf-8")
            st.download_button(
                "\U0001f4e5 OpenDTect Wells",
                odt_text,
                file_name="wells_opendtect.dat",
                mime="text/plain",
            )

        with exp_col3:
            # XYZ format
            xyz_lines = ["# X,Y,Z_KB,Z_GL,Well_Name"]
            seen_wells2 = set()
            for _, row in report_df.iterrows():
                wn = row.get("Pozo", "")
                if wn in seen_wells2:
                    continue
                x = row.get("Longitud", float("nan"))
                y = row.get("Latitud", float("nan"))
                if isinstance(x, float) and math.isnan(x):
                    x = row.get("X_coord", float("nan"))
                    y = row.get("Y_coord", float("nan"))
                if isinstance(x, float) and math.isnan(x):
                    continue
                seen_wells2.add(wn)
                kb = row.get("KB_best", float("nan"))
                gl = row.get("GL_best", float("nan"))
                kb_s = f"{kb:.2f}" if isinstance(kb, (int, float)) and not math.isnan(kb) else ""
                gl_s = f"{gl:.2f}" if isinstance(gl, (int, float)) and not math.isnan(gl) else ""
                xyz_lines.append(f"{x:.6f},{y:.6f},{kb_s},{gl_s},{wn}")

            xyz_text = "\n".join(xyz_lines).encode("utf-8")
            st.download_button(
                "\U0001f4e5 XYZ Datums",
                xyz_text,
                file_name="datums_xyz.csv",
                mime="text/csv",
            )

        with exp_col4:
            try:
                buffer = io.BytesIO()
                with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                    report_df.to_excel(writer, index=False, sheet_name="GeoData")
                st.download_button(
                    "\U0001f4e5 Excel",
                    buffer.getvalue(),
                    file_name="geodata_vmm.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            except ImportError:
                st.info("Instale `openpyxl` para exportar Excel: `pip install openpyxl`")

        # ── KB Statistics ─────────────────────────────────────────
        st.markdown("---")
        st.subheader("Estadisticas de Elevaciones")

        kb_vals = report_df["KB_best"].dropna()
        kb_vals = kb_vals[kb_vals > 0]
        gl_vals = report_df["GL_best"].dropna()
        gl_vals = gl_vals[gl_vals > 0]

        if not kb_vals.empty:
            st.markdown(f"**KB (Kelly Bushing)**: {len(kb_vals)} valores")
            fig_hist_kb = go.Figure()
            fig_hist_kb.add_trace(go.Histogram(
                x=kb_vals, nbinsx=30,
                marker_color="#e74c3c", name="KB",
                opacity=0.7,
            ))
            if not gl_vals.empty:
                fig_hist_kb.add_trace(go.Histogram(
                    x=gl_vals, nbinsx=30,
                    marker_color="#27ae60", name="GL",
                    opacity=0.7,
                ))
            fig_hist_kb.update_layout(
                barmode="overlay",
                height=350,
                xaxis_title="Elevacion (ft)",
                yaxis_title="Frecuencia",
                title="Distribucion de KB y GL",
            )
            st.plotly_chart(fig_hist_kb, use_container_width=True)

            stats_col1, stats_col2 = st.columns(2)
            with stats_col1:
                st.markdown("**KB**")
                st.write(f"- Min: {kb_vals.min():.1f} ft")
                st.write(f"- Max: {kb_vals.max():.1f} ft")
                st.write(f"- Media: {kb_vals.mean():.1f} ft")
                st.write(f"- Mediana: {kb_vals.median():.1f} ft")
            if not gl_vals.empty:
                with stats_col2:
                    st.markdown("**GL**")
                    st.write(f"- Min: {gl_vals.min():.1f} ft")
                    st.write(f"- Max: {gl_vals.max():.1f} ft")
                    st.write(f"- Media: {gl_vals.mean():.1f} ft")
                    st.write(f"- Mediana: {gl_vals.median():.1f} ft")


# =====================================================================
# TAB 3: RAW PARAMETERS — Full header inspection
# =====================================================================

with tab_rawparams:
    st.header("\U0001f50e Parametros Crudos del Encabezado LAS")
    st.markdown(
        """
        Muestra **todos** los parametros encontrados en las secciones ~W y ~P
        del archivo LAS seleccionado. Util para identificar mnemotecnias
        no estandar o datos adicionales.
        """
    )

    wd_raw = extract_datums_cached(selected_path)

    if wd_raw.raw_params:
        raw_list = []
        for key, info in sorted(wd_raw.raw_params.items()):
            section = key.split(".")[0]
            mnemonic = key.split(".", 1)[1] if "." in key else key
            raw_list.append({
                "Seccion": "~W" if section == "W" else "~P",
                "Mnemotecnia": mnemonic,
                "Valor": info.get("value", ""),
                "Unidad": info.get("unit", ""),
                "Descripcion": info.get("descr", ""),
            })
        raw_df = pd.DataFrame(raw_list)

        # Filter
        filter_text = st.text_input(
            "Filtrar mnemotecnias", "",
            help="Escribe para filtrar (e.g., KB, GL, ELEV, COORD)",
        )
        if filter_text:
            mask = (
                raw_df["Mnemotecnia"].str.contains(filter_text, case=False, na=False) |
                raw_df["Descripcion"].str.contains(filter_text, case=False, na=False) |
                raw_df["Valor"].str.contains(filter_text, case=False, na=False)
            )
            raw_df = raw_df[mask]

        st.metric("Parametros encontrados", len(raw_df))

        # Highlight elevation-related rows
        elev_keys = {"EKB", "KB", "RT", "EREF", "EDF", "TKB", "ELEV",
                      "GL", "EGL", "EPD", "APD", "TVDS", "TVDSS",
                      "PDAT", "LMF", "DMF", "DREF"}

        def _highlight_elev(row):
            mn = row["Mnemotecnia"].upper()
            if mn in elev_keys:
                return ["background-color: #fdebd0"] * len(row)
            return [""] * len(row)

        st.dataframe(
            raw_df.style.apply(_highlight_elev, axis=1),
            use_container_width=True, hide_index=True, height=500,
        )

        # Compare all files of this well
        if len(well_files) > 1:
            st.markdown("---")
            st.subheader("Comparacion entre archivos del pozo")

            compare_data = []
            for _, row in well_files.iterrows():
                wd_c = extract_datums_cached(row["file_path"])
                compare_data.append({
                    "Archivo": Path(row["file_path"]).name,
                    "KB_best": wd_c.kb_best if not math.isnan(wd_c.kb_best) else None,
                    "GL_best": wd_c.gl_best if not math.isnan(wd_c.gl_best) else None,
                    "EKB": wd_c.ekb if not math.isnan(wd_c.ekb) else None,
                    "EGL": wd_c.egl if not math.isnan(wd_c.egl) else None,
                    "EDF": wd_c.edf if not math.isnan(wd_c.edf) else None,
                    "EPD": wd_c.epd if not math.isnan(wd_c.epd) else None,
                    "APD": wd_c.apd if not math.isnan(wd_c.apd) else None,
                    "PDAT": wd_c.pdat,
                    "LMF": wd_c.lmf,
                    "Lat": wd_c.latitude if not math.isnan(wd_c.latitude) else None,
                    "Lon": wd_c.longitude if not math.isnan(wd_c.longitude) else None,
                })
            st.dataframe(
                pd.DataFrame(compare_data),
                use_container_width=True, hide_index=True,
            )
    else:
        st.warning("No se encontraron parametros en el encabezado.")


# =====================================================================
# TAB 4: LOG PLOTS
# =====================================================================

with tab_logs:
    st.header("Registros de Pozo")
    st.markdown(
        "Los **registros de pozo (well logs)** son mediciones continuas "
        "tomadas por herramientas que se bajan dentro del hueco."
    )

    families_in_file = sorted(set(c["family"] for c in curves_meta))
    with st.expander("Que significa cada tipo de curva?", expanded=False):
        for fam in families_in_file:
            desc_text = FAMILY_DESCRIPTIONS.get(fam, f"**{fam}** -- Sin descripcion.")
            mnemonics_of_fam = [c["mnemonic"] for c in curves_meta if c["family"] == fam]
            mns = ", ".join(f"`{m}`" for m in mnemonics_of_fam)
            st.markdown(f"{desc_text}  \n*En este archivo:* {mns}")
            st.markdown("")

    available = [c for c in df.columns if c != depth_col]
    defaults = []
    for pref in ["GR", "CALI", "ILD", "LLD", "DT", "RHOB", "NPHI"]:
        for col in available:
            if col.upper().startswith(pref):
                defaults.append(col)
                break
    if not defaults:
        defaults = available[:4]

    chosen = st.multiselect("Curvas a graficar", available, default=defaults[:6])

    if chosen:
        n = len(chosen)
        fig = make_subplots(
            rows=1, cols=n, shared_yaxes=True,
            subplot_titles=chosen,
            horizontal_spacing=0.02,
        )
        colors = [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        ]
        for i, col in enumerate(chosen):
            unit_str = ""
            for cm in curves_meta:
                if cm["mnemonic"] == col:
                    unit_str = cm["unit"]
                    break
            fig.add_trace(
                go.Scatter(
                    x=df[col], y=df[depth_col],
                    mode="lines", name=col,
                    line=dict(color=colors[i % len(colors)], width=1),
                ),
                row=1, col=i + 1,
            )
            fig.update_xaxes(
                title_text=f"{col} [{unit_str}]" if unit_str else col,
                row=1, col=i + 1,
            )

        fig.update_yaxes(
            autorange="reversed",
            title_text=f"Profundidad ({depth_unit})",
            row=1, col=1,
        )
        fig.update_layout(height=800, showlegend=False, margin=dict(t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Selecciona al menos una curva para visualizar.")


# =====================================================================
# TAB 5: OVERVIEW
# =====================================================================

with tab_overview:
    st.header(f"Pozo: {meta['well_name']}")
    st.caption(f"Archivo: {Path(selected_path).name}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Curvas", meta.get("n_curves", len(curves_meta)))
    col2.metric(f"Prof. inicio ({depth_unit})", f"{df[depth_col].min():.1f}")
    col3.metric(f"Prof. final ({depth_unit})", f"{df[depth_col].max():.1f}")
    press_curves = [c for c in curves_meta if c["is_pressure"]]
    col4.metric("Curvas presion", len(press_curves))

    st.subheader("Curvas disponibles")
    cur_df = pd.DataFrame(curves_meta)
    st.dataframe(
        cur_df[["mnemonic", "unit", "family", "is_pressure", "desc"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Estadisticas rapidas")
    st.dataframe(df.describe().T.round(3), use_container_width=True)


# =====================================================================
# TAB 6: CATALOG
# =====================================================================

with tab_catalog:
    st.header("Catalogo completo de archivos LAS")

    fc1, fc2 = st.columns(2)
    with fc1:
        filter_pres = st.checkbox("Solo con presion", value=False, key="cat_pres")
    with fc2:
        filter_well = st.text_input("Filtrar pozo", "", key="cat_filt")

    view = catalog.copy()
    if filter_pres:
        view = view[view["has_pressure"] == True]
    if filter_well:
        view = view[view["well_name"].str.contains(filter_well, case=False, na=False)]

    st.metric("Archivos encontrados", len(view))
    st.dataframe(
        view[["well_name", "folder", "n_curves", "strt", "stop", "depth_unit",
              "has_pressure", "pressure_curves", "has_tvd",
              "latitude", "longitude", "kb_elevation", "field_name",
              "well_date",
              ]].sort_values("well_name"),
        use_container_width=True, hide_index=True, height=500,
    )
