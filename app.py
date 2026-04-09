"""
LASDash - Streamlit Dashboard
=============================
Interactive well-log & pressure-analysis viewer.

Run:  ``python -m streamlit run app.py``
"""

from __future__ import annotations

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
from lasdash.pressure.reference import (
    ReferenceGradient, add_reference_column,
    hydrostatic_pressure, overburden_pressure,
    overburden_gradient_ppg, pressure_to_gradient_ppg,
)
from lasdash.pressure.anomaly import (
    flag_anomalies, anomaly_summary, AnomalyConfig,
    classify_pressure, summarize_anomalies,
)
from lasdash.pressure.pore_pressure import (
    compute_overburden,
    eaton_sonic, eaton_resistivity, bowers_loading,
    eaton_sonic_auto, eaton_resistivity_auto, bowers_auto,
    fit_nct_sonic, fit_nct_resistivity,
)
from lasdash.petrophysics import (
    vshale_gr, porosity_density, porosity_neutron_density,
    porosity_effective, permeability_coates, net_to_gross, seal_thickness,
)
from lasdash.ccus_scoring import (
    evaluate_well_from_data, classify_wsi, compute_wsi,
    score_capacity, score_seal, score_wellbore,
    score_pressure_fluid, data_confidence_score,
)

# ====================================================================
# Page config
# ====================================================================

st.set_page_config(
    page_title="LASDash - Well-Log & Pressure Dashboard",
    page_icon="\U0001f6e2\ufe0f",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ====================================================================
# Helper: normalise depth-unit strings from LAS headers
# ====================================================================

def _depth_unit_label(raw: str) -> str:
    """Return a clean depth unit label from raw LAS header values."""
    r = raw.strip().upper()
    if r in ("F", "FT", "FEET", "FT.", "FOOT"):
        return "ft"
    if r in ("M", "MT", "METERS", "METRES", "M."):
        return "m"
    return raw.strip() or "?"


def _depth_is_meters(raw: str) -> bool:
    return _depth_unit_label(raw) == "m"


# ====================================================================
# Helper: pressure unit from curve metadata
# ====================================================================

def _pressure_unit_label(curves_meta: list[dict], mnemonic: str) -> str:
    for c in curves_meta:
        if c["mnemonic"] == mnemonic:
            u = c["unit"].strip().upper()
            if u in ("PSIA", "PSI", "PSI.A"):
                return "psia"
            if u in ("KPA",):
                return "kPa"
            if u in ("BAR",):
                return "bar"
            if u in ("PPG",):
                return "ppg"
            return c["unit"] or "psi"
    return "psi"


# ====================================================================
# Sidebar: data source
# ====================================================================

st.sidebar.title("\U0001f6e2\ufe0f LASDash")
st.sidebar.markdown("---")

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "VMM"

data_root = st.sidebar.text_input(
    "Ruta raiz con archivos LAS",
    value=str(DEFAULT_ROOT),
    help="Carpeta que contiene las sub-carpetas de pozos",
)
data_root = Path(data_root)

CATALOG_PATH = Path(__file__).resolve().parent / "data" / "catalog.parquet"


# -- Build / load catalog ---------------------------------------------

@st.cache_data(show_spinner="Indexando archivos LAS...")
def get_catalog(root: str) -> pd.DataFrame:
    """Build or reload the catalog (cached by root path string)."""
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

only_pressure = st.sidebar.checkbox(
    "Solo pozos con presion", value=False,
    help="Filtra la lista para mostrar unicamente pozos que tienen curvas de presion",
)
_pool = catalog.copy()
if only_pressure:
    _wells_with_pres = catalog.loc[catalog["has_pressure"] == True, "well_name"].unique()
    _pool = _pool[_pool["well_name"].isin(_wells_with_pres)]

wells = sorted(_pool["well_name"].dropna().unique())
if not wells:
    st.sidebar.warning("Ningun pozo cumple el filtro.")
    st.stop()

_pres_wells = set(catalog.loc[catalog["has_pressure"] == True, "well_name"].dropna())


def _well_label(w: str) -> str:
    return f"\u26a1 {w}" if w in _pres_wells else w


selected_label = st.sidebar.selectbox(
    "\U0001f50d Pozo", [_well_label(w) for w in wells], index=0,
)
selected_well = selected_label.lstrip("\u26a1 ").strip() if selected_label.startswith("\u26a1") else selected_label

well_files = catalog[catalog["well_name"] == selected_well].copy()
well_files["display"] = well_files["file_path"].apply(lambda p: Path(p).name)

# Mark pressure files in the dropdown
def _file_label(row):
    pres_tag = " [PRESION]" if row["has_pressure"] else ""
    return f"{Path(row['file_path']).name}{pres_tag}"

well_files["display"] = well_files.apply(_file_label, axis=1)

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
# Load data helpers (cached)
# ====================================================================

@st.cache_data(show_spinner="Cargando LAS...")
def load_data(path: str):
    df, meta = load_well_data(Path(path))
    return df, meta


df, meta = load_data(selected_path)
depth_col = meta["depth_col"]
depth_unit = _depth_unit_label(meta["depth_unit"])
curves_meta = meta["curves"]


@st.cache_data(show_spinner="Cargando archivo adicional...")
def load_data_cached(path: str):
    return load_well_data(Path(path))


# ====================================================================
# Helper: human-readable curve family descriptions
# ====================================================================

FAMILY_DESCRIPTIONS = {
    "gamma_ray": (
        "**Gamma Ray (GR)** -- Mide la radioactividad natural de la formacion. "
        "Valores altos indican arcillas/lutitas; valores bajos indican arenas "
        "limpias o carbonatos. Unidad tipica: GAPI."
    ),
    "caliper": (
        "**Caliper (CALI)** -- Mide el diametro del hueco perforado. Permite "
        "identificar derrumbes (washouts) o zonas con mud-cake. Unidad: pulgadas o mm."
    ),
    "spontaneous_potential": (
        "**Potencial Espontaneo (SP)** -- Voltaje generado entre fluidos de "
        "formacion y lodo de perforacion. Ayuda a distinguir capas permeables "
        "de impermeables. Unidad: mV."
    ),
    "resistivity": (
        "**Resistividad (ILD, LLD, MSFL, etc.)** -- Mide la capacidad de la "
        "formacion para resistir el flujo de corriente electrica. Valores altos "
        "pueden indicar hidrocarburos o rocas compactas; bajos, agua salada o "
        "arcillas. Unidad: ohmm."
    ),
    "sonic": (
        "**Sonico (DT)** -- Mide el tiempo de transito de una onda acustica a "
        "traves de la roca. Se usa para calcular porosidad, correlacionar "
        "formaciones y estimar presion de poro (Eaton). Unidad: us/ft."
    ),
    "density": (
        "**Densidad (RHOB)** -- Mide la densidad total de la formacion "
        "(matriz + fluidos). Se usa para calcular porosidad, litologia, y "
        "presion de sobrecarga (overburden). Unidad: g/cm3."
    ),
    "neutron": (
        "**Neutron (NPHI)** -- Mide el indice de hidrogeno de la formacion, "
        "que se relaciona con la porosidad. En combinacion con densidad, "
        "permite detectar gas (crossover NPHI-RHOB). Unidad: V/V o PU."
    ),
    "photoelectric": (
        "**Factor Fotoelectrico (PE)** -- Sensible a la composicion mineral "
        "de la roca. Ayuda a identificar litologia: areniscas ~1.8, calizas "
        "~5.1, dolomitas ~3.1. Unidad: b/e."
    ),
    "pressure": (
        "**Presion** -- Mediciones directas de presion de formacion (RFT, MDT, "
        "RDT) o gradientes de presion. Son el dato mas confiable de presion "
        "de poro. Unidad: psi o psia."
    ),
    "bit_size": (
        "**Tamano de Broca (BIT/BS)** -- Diametro nominal de la broca usada. "
        "Se compara con el caliper para detectar washouts."
    ),
    "tension": (
        "**Tension de Cable (TENS)** -- Fuerza en el cable durante el registro. "
        "Cambios bruscos pueden indicar problemas de adquisicion."
    ),
    "depth_md": (
        "**Profundidad Medida (MD)** -- La profundidad a lo largo de la "
        "trayectoria del pozo (medida desde superficie)."
    ),
    "depth_tvd": (
        "**Profundidad Vertical Verdadera (TVD)** -- La profundidad vertical "
        "corregida por la desviacion del pozo."
    ),
    "porosity": (
        "**Porosidad** -- Fraccion del volumen de roca ocupada por espacios "
        "vacios (poros). Puede ser total o efectiva."
    ),
    "water_saturation": (
        "**Saturacion de Agua (Sw)** -- Fraccion de los poros ocupada por agua. "
        "Si Sw < 1, el resto esta ocupado por hidrocarburos."
    ),
    "temperature": (
        "**Temperatura** -- Temperatura medida en fondo de pozo (BHT). "
        "Importante para correccion de otros logs."
    ),
    "unknown": (
        "**Variable no clasificada** -- Mnemonic no reconocido automaticamente. "
        "Revisar la unidad y descripcion para interpretar."
    ),
}


# ====================================================================
# TABS
# ====================================================================

tab_pressure, tab_pore, tab_interp, tab_ccus, tab_report, tab_logs, tab_overview, tab_catalog = st.tabs(
    ["\u26a1 Presion", "\U0001f30a Presion Poro (Eaton/Bowers)",
     "\U0001f50d Interpretacion",
     "\U0001f3ed CCUS Screening", "\U0001f4ca Reporte CCUS",
     "\U0001f4c8 Registros", "\U0001f4cb Resumen",
     "\U0001f5c2\ufe0f Catalogo"]
)


# =====================================================================
# TAB 1: MEASURED PRESSURE
# =====================================================================

with tab_pressure:
    st.header("Presion Medida vs Referencias")
    st.markdown(
        """
        Este modulo compara las **presiones medidas directamente** en el pozo
        (herramientas RFT, MDT, RDT, WSTT, etc.) contra lineas de referencia
        calculadas a partir de los datos:

        - **Hidrostatica**: Presion que existiria si los poros estuvieran
          conectados a la superficie.  Depende de la densidad del fluido
          de formacion que tu configures.
        - **Litoestatica (Overburden)**: Peso total de la columna de roca,
          calculado **integrando el registro de densidad RHOB** cuando existe.
          Es el limite superior fisico de la presion de poro.
        - **Zona verde**: presion normal (dentro de la tolerancia).
        - **Rojo (sobre)**: sobre-presion -- zonas selladas, generacion de HC.
        - **Azul (bajo)**: sub-presion / deplecion -- posible **sobre-explotacion**.
        """
    )

    # -- Find ALL pressure files for this well --
    well_pres_files = well_files[well_files["has_pressure"] == True]

    if well_pres_files.empty:
        st.warning(
            f"El pozo **{selected_well}** no tiene archivos con curvas de "
            f"presion medida.  \n"
            f"Puedes ir a la pestana **Presion Poro** para estimar presion "
            f"a partir de registros sonicos o de resistividad (Eaton/Bowers)."
        )
    else:
        st.success(
            f"Archivos con presion para **{selected_well}**: "
            f"**{len(well_pres_files)}** archivo(s)"
        )

        pres_file_names = well_pres_files["file_path"].apply(lambda p: Path(p).name).tolist()
        pres_file_paths = well_pres_files["file_path"].tolist()
        pres_file_pcurves = well_pres_files["pressure_curves"].tolist()

        selected_pres_files = st.multiselect(
            "Archivos de presion a incluir en el grafico",
            options=pres_file_names,
            default=pres_file_names,
        )

        if not selected_pres_files:
            st.info("Selecciona al menos un archivo de presion.")
        else:
            # -- Reference config: fluid density instead of fixed ppg --
            st.markdown("### Configuracion de referencia")
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                fluid_density_gcc = st.slider(
                    "Densidad fluido de formacion (g/cc)",
                    0.80, 1.25, 1.00, 0.01,
                    help=(
                        "1.00 = agua dulce (8.34 ppg, 0.433 psi/ft)\n"
                        "1.07 = salmuera tipica (8.9 ppg, 0.465 psi/ft)\n"
                        "0.85 = petroleo liviano"
                    ),
                )
            with pcol2:
                band_pct = st.slider("Banda de anomalia (+/-%)", 1, 50, 10)

            grad_psi_ft = fluid_density_gcc * 0.4335
            grad_ppg = fluid_density_gcc * 8.345
            gradient = ReferenceGradient(
                gradient_psi_ft=grad_psi_ft,
                label=f"Hidrostatica ({fluid_density_gcc:.2f} g/cc = {grad_ppg:.1f} ppg)",
            )
            anom_cfg = AnomalyConfig(band_pct=band_pct)

            # -- Scan for RHOB to compute overburden --
            rhob_data = None
            rhob_depth = None
            rhob_depth_unit_str = "ft"
            for _, row_rho in well_files.iterrows():
                try:
                    rdf, rmeta = load_data_cached(row_rho["file_path"])
                    rho_cols = [c["mnemonic"] for c in rmeta["curves"]
                                if c["family"] == "density"]
                    if not rho_cols:
                        continue
                    rc = rho_cols[0]
                    if rc in rdf.columns and rdf[rc].notna().sum() > 50:
                        rhob_data = rdf[rc].values
                        rhob_depth = rdf[rmeta["depth_col"]].values
                        rhob_depth_unit_str = _depth_unit_label(rmeta["depth_unit"])
                        break
                except Exception:
                    continue

            if rhob_data is not None:
                st.info(
                    f"Overburden calculado integrando **RHOB** real del pozo."
                )
            else:
                st.caption(
                    "No se encontro RHOB en este pozo.  "
                    "Overburden no disponible para este grafico."
                )

            # -- Load each selected file, extract depth + pressure --
            all_pressure_dfs = []
            file_details = []

            for fname in selected_pres_files:
                idx = pres_file_names.index(fname)
                fpath = pres_file_paths[idx]
                pcurves_str = pres_file_pcurves[idx]
                try:
                    f_df, f_meta = load_data_cached(fpath)
                    f_depth_col = f_meta["depth_col"]
                    f_depth_unit = _depth_unit_label(f_meta["depth_unit"])
                    f_is_m = _depth_is_meters(f_meta["depth_unit"])

                    f_pres_cols = [
                        c["mnemonic"] for c in f_meta["curves"]
                        if c["is_pressure"]
                    ]
                    f_pres_in_df = [
                        c for c in f_df.columns
                        if c in f_pres_cols or any(c.startswith(p) for p in f_pres_cols)
                    ]

                    for pc in f_pres_in_df:
                        sub = f_df[[f_depth_col, pc]].dropna(subset=[pc]).copy()
                        if sub.empty:
                            continue
                        p_unit = _pressure_unit_label(f_meta["curves"], pc)
                        sub = sub.rename(columns={f_depth_col: "DEPTH", pc: "PRESSURE"})
                        sub["depth_unit"] = f_depth_unit
                        sub["pres_unit"] = p_unit
                        sub["curve"] = pc
                        sub["file"] = fname
                        sub["depth_is_m"] = f_is_m
                        all_pressure_dfs.append(sub)
                        n_valid = len(sub)
                        file_details.append(
                            f"  - **{fname}** / `{pc}` [{p_unit}]: "
                            f"{n_valid} datos, prof. {sub['DEPTH'].min():.1f}"
                            f"--{sub['DEPTH'].max():.1f} {f_depth_unit}"
                        )
                except Exception as e:
                    st.error(f"Error cargando {fname}: {e}")

            if not all_pressure_dfs:
                st.warning("No se encontraron datos de presion validos.")
            else:
                st.markdown("**Datos cargados:**\n" + "\n".join(file_details))
                combined = pd.concat(all_pressure_dfs, ignore_index=True)

                main_du = combined["depth_unit"].mode().iloc[0]
                main_is_m = combined["depth_is_m"].mode().iloc[0]

                if main_is_m:
                    combined["DEPTH_FT"] = combined["DEPTH"] * 3.28084
                else:
                    combined["DEPTH_FT"] = combined["DEPTH"]

                # Convert pressures to psi
                p_vals = combined["PRESSURE"].values.astype(float).copy()
                for i_row in range(len(combined)):
                    pu = str(combined.iloc[i_row]["pres_unit"]).lower().strip()
                    if "kpa" in pu:
                        p_vals[i_row] *= 0.14504
                    elif "bar" in pu:
                        p_vals[i_row] *= 14.5038
                    elif "mpa" in pu:
                        p_vals[i_row] *= 145.038
                    elif "ppg" in pu or "lb/gal" in pu:
                        p_vals[i_row] = 0.05195 * p_vals[i_row] * combined.iloc[i_row]["DEPTH_FT"]
                combined["PRESSURE_PSI"] = p_vals

                # Hydrostatic reference
                combined["P_ref_psi"] = hydrostatic_pressure(
                    combined["DEPTH_FT"].values,
                    fluid_density_gcc=fluid_density_gcc,
                    depth_unit="ft",
                )

                band = anom_cfg.band_pct / 100.0
                upper = combined["P_ref_psi"] * (1 + band)
                lower = combined["P_ref_psi"] * (1 - band)

                flags = np.where(
                    np.isnan(p_vals), "sin_dato",
                    np.where(p_vals < anom_cfg.min_pressure_psi, "muy_bajo",
                    np.where(p_vals > upper, "sobre-presion",
                    np.where(p_vals < lower, "depletado", "normal")))
                )
                combined["anomaly"] = flags

                # Metrics
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total puntos", len(combined))
                c2.metric("Normal", int((flags == "normal").sum()))
                c3.metric("Sobre-presion", int((flags == "sobre-presion").sum()))
                c4.metric("Depletado", int((flags == "depletado").sum()))

                # --- Plot ---
                fig = go.Figure()

                d_range = np.linspace(combined["DEPTH"].min(), combined["DEPTH"].max(), 200)
                d_range_ft = d_range * 3.28084 if main_is_m else d_range
                p_ref_line = hydrostatic_pressure(
                    d_range_ft, fluid_density_gcc, "ft",
                )

                fig.add_trace(go.Scatter(
                    x=p_ref_line, y=d_range,
                    mode="lines", name=gradient.label,
                    line=dict(dash="dash", color="green", width=2),
                ))
                fig.add_trace(go.Scatter(
                    x=p_ref_line * (1 + band), y=d_range,
                    mode="lines", name=f"+{band_pct}%",
                    line=dict(dash="dot", color="rgba(255,0,0,0.3)", width=1),
                    showlegend=False,
                ))
                fig.add_trace(go.Scatter(
                    x=p_ref_line * (1 - band), y=d_range,
                    mode="lines", name=f"-{band_pct}%",
                    line=dict(dash="dot", color="rgba(0,0,255,0.3)", width=1),
                    fill="tonexty", fillcolor="rgba(200,200,200,0.12)",
                    showlegend=False,
                ))

                # Overburden from RHOB
                if rhob_data is not None:
                    sigma_v = overburden_pressure(
                        rhob_depth, rhob_data,
                        depth_unit=rhob_depth_unit_str,
                    )
                    # Interpolate to d_range
                    from scipy.interpolate import interp1d
                    try:
                        rd = rhob_depth
                        if rhob_depth_unit_str != main_du:
                            if rhob_depth_unit_str == "m":
                                rd = rhob_depth * 3.28084
                            else:
                                rd = rhob_depth / 3.28084
                        f_interp = interp1d(rd, sigma_v, bounds_error=False,
                                            fill_value="extrapolate")
                        sigma_ref = f_interp(d_range)
                        fig.add_trace(go.Scatter(
                            x=sigma_ref, y=d_range,
                            mode="lines",
                            name="Litoestatica (RHOB integrado)",
                            line=dict(color="black", width=2, dash="dashdot"),
                        ))
                    except Exception:
                        pass

                # Measured points by anomaly
                color_map = {
                    "normal": "#2ca02c", "sobre-presion": "#d62728",
                    "depletado": "#1f77b4", "sin_dato": "#cccccc",
                    "muy_bajo": "#888888",
                }
                label_map = {
                    "normal": "Normal", "sobre-presion": "Sobre-presion",
                    "depletado": "Depletado", "sin_dato": "Sin dato",
                    "muy_bajo": "Muy bajo",
                }
                for flag_val, group in combined.groupby("anomaly"):
                    hover = [
                        f"Curva: {r['curve']}<br>Archivo: {r['file']}<br>"
                        f"Prof: {r['DEPTH']:.1f} {r['depth_unit']}<br>"
                        f"Presion: {r['PRESSURE_PSI']:.2f} psi"
                        for _, r in group.iterrows()
                    ]
                    fig.add_trace(go.Scatter(
                        x=group["PRESSURE_PSI"], y=group["DEPTH"],
                        mode="markers",
                        name=label_map.get(flag_val, flag_val),
                        marker=dict(
                            color=color_map.get(flag_val, "#333"),
                            size=6,
                            line=dict(width=0.5, color="white"),
                        ),
                        text=hover, hoverinfo="text",
                    ))

                fig.update_yaxes(
                    autorange="reversed",
                    title=dict(text=f"Profundidad ({main_du})"),
                )
                fig.update_xaxes(title=dict(text="Presion [psi]"))
                fig.update_layout(
                    height=750,
                    title=f"Presion medida -- {selected_well} vs {gradient.label}",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    hovermode="closest",
                )
                st.plotly_chart(fig, use_container_width=True)

                with st.expander("Tabla de datos de presion"):
                    st.dataframe(
                        combined[["file", "curve", "DEPTH", "depth_unit",
                                  "PRESSURE_PSI", "pres_unit", "P_ref_psi",
                                  "anomaly"]].round(3),
                        use_container_width=True, hide_index=True,
                    )


# =====================================================================
# TAB 2: PORE PRESSURE (Eaton / Bowers)
# =====================================================================

with tab_pore:
    st.header("Estimacion de Presion de Poro (Eaton / Bowers)")
    st.markdown(
        """
        Estima la **presion de poro** a partir de registros de pozo
        usando modelos empiricos:

        | Modelo | Input | Exponente clasico | Referencia |
        |--------|-------|-------------------|------------|
        | **Eaton (sonico)** | DT (us/ft) | 3.0 | Eaton, 1975 |
        | **Eaton (resistividad)** | Rt (ohmm) | 1.2 | Eaton, 1975 |
        | **Bowers** | Velocidad (ft/s) | A, B | Bowers, 1995 |

        **Overburden (sigma_v)**: Se calcula **integrando RHOB** si existe;
        de lo contrario se usa un gradiente constante configurable.

        **NCT (Normal Compaction Trend)**: Se ajusta **automaticamente**
        a partir de los datos del pozo (regresion exponencial).

        - Si Pp >> hidrostatica: **sobre-presion**.
        - Si Pp << hidrostatica: **sub-presion / deplecion**.
        """
    )

    # -- Scan ALL files of this well for sonic, resistivity, density --
    candidate_files = []

    for _, row in well_files.iterrows():
        fpath = row["file_path"]
        fname = Path(fpath).name
        try:
            f_df, f_meta = load_data_cached(fpath)
            sonic = [c["mnemonic"] for c in f_meta["curves"]
                     if c["family"] == "sonic" or c["mnemonic"].upper() in
                     ("DT", "DTC", "DTCO", "DTLN")]
            resis = [c["mnemonic"] for c in f_meta["curves"]
                     if c["family"] == "resistivity"]
            dens = [c["mnemonic"] for c in f_meta["curves"]
                    if c["family"] == "density"]
            press = [c["mnemonic"] for c in f_meta["curves"]
                     if c["is_pressure"]]
            if sonic or resis:
                candidate_files.append({
                    "path": fpath, "name": fname,
                    "sonic": sonic, "resistivity": resis,
                    "density": dens, "pressure": press,
                    "depth_col": f_meta["depth_col"],
                    "depth_unit": f_meta["depth_unit"],
                })
        except Exception:
            pass

    if not candidate_files:
        st.warning(
            f"El pozo **{selected_well}** no tiene archivos con curvas "
            f"de **sonico** (DT) ni **resistividad** necesarias para "
            f"estimar presion de poro."
        )
    else:
        cand_labels = []
        for cf in candidate_files:
            parts = []
            if cf["sonic"]:
                parts.append(f"Sonico: {','.join(cf['sonic'])}")
            if cf["resistivity"]:
                parts.append(f"Res: {','.join(cf['resistivity'])}")
            if cf["density"]:
                parts.append(f"Densidad: {','.join(cf['density'])}")
            cand_labels.append(f"{cf['name']}  ({'; '.join(parts)})")

        selected_pp_idx = st.selectbox(
            "Archivo para Eaton/Bowers",
            range(len(cand_labels)),
            format_func=lambda i: cand_labels[i],
            index=0,
        )
        cf = candidate_files[selected_pp_idx]
        pp_df, pp_meta = load_data_cached(cf["path"])
        pp_depth_col = cf["depth_col"]
        pp_depth_unit = _depth_unit_label(cf["depth_unit"])
        pp_depth_m = _depth_is_meters(cf["depth_unit"])

        sonic_cols = cf["sonic"]
        res_cols = cf["resistivity"]
        rho_cols = cf["density"]
        has_sonic = len(sonic_cols) > 0
        has_res = len(res_cols) > 0
        has_rho = len(rho_cols) > 0

        st.info(
            f"**Archivo:** {cf['name']}  \n"
            f"Profundidad: {pp_df[pp_depth_col].min():.1f} - "
            f"{pp_df[pp_depth_col].max():.1f} {pp_depth_unit}  |  "
            f"Sonico: {sonic_cols or 'N/A'}  |  "
            f"Resistividad: {res_cols or 'N/A'}  |  "
            f"Densidad: {rho_cols or 'N/A'}"
        )

        col_cfg, col_plot = st.columns([1, 3])

        with col_cfg:
            st.subheader("Parametros")

            available_methods = []
            if has_sonic:
                available_methods.append("Eaton (sonico)")
                available_methods.append("Bowers")
            if has_res:
                available_methods.append("Eaton (resistividad)")

            method = st.radio("Metodo", available_methods, index=0)

            pp_fluid_gcc = st.slider(
                "Densidad fluido (g/cc)", 0.80, 1.25, 1.00, 0.01,
                key="pp_fluid",
                help="Para la linea hidrostatica de referencia",
            )

            obg_fallback = st.slider(
                "Gradiente OBG fallback (g/cc)",
                1.8, 2.8, 2.31, 0.01,
                help="Usado solo si no hay RHOB. 2.31 g/cc tipico.",
            )

            if "sonico" in method.lower():
                sonic_col = st.selectbox("Curva sonica", sonic_cols)
                eaton_exp = st.slider("Exponente Eaton", 1.0, 5.0, 3.0, 0.1)
            elif "resistividad" in method.lower():
                res_col = st.selectbox("Curva resistividad", res_cols)
                eaton_exp = st.slider("Exponente Eaton (res)", 0.5, 3.0, 1.2, 0.1)
            else:  # Bowers
                sonic_col = st.selectbox("Curva sonica (DT)", sonic_cols)
                v0 = st.number_input("V0 mudline (ft/s)", 3000.0, 8000.0, 5000.0, 100.0)
                A_bow = st.number_input("A (Bowers)", 1.0, 50.0, 10.0, 0.5)
                B_bow = st.number_input("B (Bowers)", 0.3, 1.5, 0.8, 0.05)

            rho_col = (
                st.selectbox("Curva densidad (RHOB)", rho_cols)
                if has_rho else None
            )

        with col_plot:
            st.subheader("Resultados")

            work = pp_df.dropna(subset=[pp_depth_col]).copy()
            depth_arr = work[pp_depth_col].values

            # Get RHOB for overburden
            rhob_for_calc = None
            if rho_col and rho_col in work.columns:
                rho_vals = work[rho_col].values
                if np.sum(np.isfinite(rho_vals)) > 20:
                    rhob_for_calc = rho_vals

            # Also search other well files for RHOB if not in this file
            if rhob_for_calc is None:
                for _, rrow in well_files.iterrows():
                    if rrow["file_path"] == cf["path"]:
                        continue
                    try:
                        rdf2, rmeta2 = load_data_cached(rrow["file_path"])
                        rc2 = [c["mnemonic"] for c in rmeta2["curves"]
                               if c["family"] == "density"]
                        if rc2 and rc2[0] in rdf2.columns:
                            rvals = rdf2[rc2[0]].values
                            if np.sum(np.isfinite(rvals)) > 20:
                                # Interpolate to work depths
                                from scipy.interpolate import interp1d
                                rd_arr = rdf2[rmeta2["depth_col"]].values
                                f_r = interp1d(rd_arr, rvals,
                                               bounds_error=False,
                                               fill_value=np.nan)
                                rhob_for_calc = f_r(depth_arr)
                                st.caption(
                                    f"RHOB tomado de: {Path(rrow['file_path']).name}"
                                )
                                break
                    except Exception:
                        continue

            if rhob_for_calc is not None:
                st.success("Overburden calculado integrando **RHOB** real.")
            else:
                st.warning(
                    f"Sin RHOB -- overburden con gradiente constante "
                    f"{obg_fallback:.2f} g/cc"
                )

            # Compute pore pressure with the new auto functions
            if "sonico" in method.lower():
                dt_vals = work[sonic_col].values
                result = eaton_sonic_auto(
                    depth_arr, dt_vals,
                    depth_unit=pp_depth_unit,
                    rhob=rhob_for_calc,
                    fluid_density_gcc=pp_fluid_gcc,
                    exponent=eaton_exp,
                    obg_gradient_gcc=obg_fallback,
                )
            elif "resistividad" in method.lower():
                res_vals = work[res_col].values
                result = eaton_resistivity_auto(
                    depth_arr, res_vals,
                    depth_unit=pp_depth_unit,
                    rhob=rhob_for_calc,
                    fluid_density_gcc=pp_fluid_gcc,
                    exponent=eaton_exp,
                    obg_gradient_gcc=obg_fallback,
                )
            else:  # Bowers
                dt_vals = work[sonic_col].values
                result = bowers_auto(
                    depth_arr, dt_vals,
                    depth_unit=pp_depth_unit,
                    rhob=rhob_for_calc,
                    fluid_density_gcc=pp_fluid_gcc,
                    A=A_bow, B=B_bow, V_mudline=v0,
                    obg_gradient_gcc=obg_fallback,
                )

            pp_arr = result["Pp"]
            sigma_v = result["sigma_v"]
            p_hydro = result["P_hydro"]
            d_ft = result["depth_ft"]

            work["PP_estimated_psi"] = pp_arr
            work["OBP_psi"] = sigma_v
            work["Hydrostatic_psi"] = p_hydro

            # Plot
            fig = go.Figure()
            mask_valid = np.isfinite(pp_arr)

            fig.add_trace(go.Scatter(
                x=p_hydro[mask_valid], y=depth_arr[mask_valid],
                mode="lines",
                name=f"Hidrostatica ({pp_fluid_gcc:.2f} g/cc)",
                line=dict(dash="dash", color="green", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=sigma_v[mask_valid], y=depth_arr[mask_valid],
                mode="lines", name="Sobrecarga (sigma_v)",
                line=dict(dash="dashdot", color="black", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=pp_arr[mask_valid], y=depth_arr[mask_valid],
                mode="lines", name="Pp estimada",
                line=dict(color="red", width=2),
            ))

            # Overlay measured pressure from other files
            for _, row2 in well_files[well_files["has_pressure"] == True].iterrows():
                fpath2 = row2["file_path"]
                try:
                    mdf2, mmeta2 = load_data_cached(fpath2)
                    md_col2 = mmeta2["depth_col"]
                    for c2 in mmeta2["curves"]:
                        if c2["is_pressure"] and c2["mnemonic"] in mdf2.columns:
                            if mdf2[c2["mnemonic"]].notna().sum() > 0:
                                fig.add_trace(go.Scatter(
                                    x=mdf2[c2["mnemonic"]],
                                    y=mdf2[md_col2],
                                    mode="markers",
                                    name=f"Medida: {c2['mnemonic']} ({Path(fpath2).stem})",
                                    marker=dict(size=6, symbol="diamond",
                                                color="blue",
                                                line=dict(width=1, color="white")),
                                ))
                except Exception:
                    pass

            fig.update_yaxes(
                autorange="reversed",
                title=dict(text=f"Profundidad ({pp_depth_unit})"),
            )
            fig.update_xaxes(title=dict(text="Presion [psi]"))
            fig.update_layout(
                height=750,
                title=f"Presion de Poro -- {selected_well} -- {method}",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                hovermode="closest",
            )
            st.plotly_chart(fig, use_container_width=True)

            # -- Diagnostic: Pp vs Hydrostatic --
            pp_fin = pp_arr[mask_valid]
            ph_fin = p_hydro[mask_valid]
            n_below = (pp_fin < ph_fin).sum()
            n_total = mask_valid.sum()
            pct_below = 100 * n_below / max(n_total, 1)

            if pct_below > 80:
                st.warning(
                    f"**{pct_below:.0f}% de la Pp estimada esta por debajo "
                    f"de la hidrostatica.**  Esto puede indicar:\n\n"
                    f"1. **Deplecion real** del yacimiento por produccion "
                    f"prolongada (sobreexplotacion).\n"
                    f"2. **Ajuste NCT inadecuado**: el trend de compactacion "
                    f"normal puede no representar bien las lutitas de este "
                    f"pozo.  Pruebe ajustar el percentil NCT o los limites "
                    f"de profundidad.\n"
                    f"3. **Litologia mixta**: si el registros sonico incluye "
                    f"mucha arena, el DT observado puede ser menor que el de "
                    f"lutita, dando ratio DTn/DT > 1.\n\n"
                    f"Verifique comparando con **mediciones directas** de "
                    f"presion (RFT/MDT) en la pestana *Interpretacion*."
                )
            elif pct_below > 40:
                st.info(
                    f"{pct_below:.0f}% de los puntos muestran Pp < hidrostatica. "
                    f"Esto puede reflejar deplecion parcial o zonas de arena "
                    f"donde el modelo sonico no aplica."
                )

            # NCT info
            if "nct_params" in result:
                ncp = result["nct_params"]
                with st.expander("Parametros NCT ajustados"):
                    if "DT0" in ncp:
                        st.write(f"DT0 (mudline) = **{ncp['DT0']:.1f}** us/ft")
                        st.write(f"c (decay) = **{ncp['c']:.6f}** /ft")
                        st.caption(
                            "El NCT se ajusto al percentil 85 de DT en ventanas "
                            "de profundidad (envolvente de lutita). Si la curva NCT "
                            "no se ve razonable, pruebe con otro archivo o metodo."
                        )
                    elif "R0" in ncp:
                        st.write(f"R0 (superficial) = **{ncp['R0']:.3f}** ohmm")
                        st.write(f"c (growth) = **{ncp['c']:.6f}** /ft")

            # EMW plot
            st.subheader("Gradiente Equivalente (EMW en ppg)")
            st.markdown(
                "El peso de lodo equivalente (EMW) permite comparar "
                "todas las presiones en una escala independiente de la "
                "profundidad.  Valores tipicos:\n"
                "- **8.3-8.9 ppg**: presion normal\n"
                "- **> 9 ppg**: sobre-presion\n"
                "- **< 8 ppg**: posible deplecion"
            )

            fig_emw = go.Figure()
            # Ensure valid depths (avoid division by zero)
            emw_mask = mask_valid & (d_ft > 10)
            emw_pp = pressure_to_gradient_ppg(pp_arr[emw_mask], d_ft[emw_mask], "ft")
            emw_hydro = pressure_to_gradient_ppg(p_hydro[emw_mask], d_ft[emw_mask], "ft")
            emw_obg = pressure_to_gradient_ppg(sigma_v[emw_mask], d_ft[emw_mask], "ft")

            # Clip EMW to reasonable range for plotting
            emw_pp_clip = np.clip(emw_pp, 0, 25)
            emw_obg_clip = np.clip(emw_obg, 0, 25)

            fig_emw.add_trace(go.Scatter(
                x=emw_hydro, y=depth_arr[emw_mask],
                mode="lines", name=f"Hidrostatica ({pp_fluid_gcc:.2f} g/cc)",
                line=dict(color="green", width=2, dash="dash"),
            ))
            fig_emw.add_trace(go.Scatter(
                x=emw_obg_clip, y=depth_arr[emw_mask],
                mode="lines", name="Overburden (OBG)",
                line=dict(color="black", width=2, dash="dashdot"),
            ))
            fig_emw.add_trace(go.Scatter(
                x=emw_pp_clip, y=depth_arr[emw_mask],
                mode="lines", name="Pp estimada",
                line=dict(color="red", width=2),
            ))

            # Add measured pressure data as ppg to EMW plot
            for _, row2 in well_files[well_files["has_pressure"] == True].iterrows():
                fpath2 = row2["file_path"]
                try:
                    mdf2, mmeta2 = load_data_cached(fpath2)
                    md_col2 = mmeta2["depth_col"]
                    md_unit2 = _depth_unit_label(mmeta2["depth_unit"])
                    for c2 in mmeta2["curves"]:
                        if c2["is_pressure"] and c2["mnemonic"] in mdf2.columns:
                            meas_p = mdf2[c2["mnemonic"]].values
                            meas_d = mdf2[md_col2].values
                            meas_valid = np.isfinite(meas_p) & (meas_p > 0)
                            if meas_valid.sum() > 0:
                                meas_d_ft = meas_d[meas_valid].copy()
                                if _depth_is_meters(mmeta2["depth_unit"]):
                                    meas_d_ft = meas_d_ft * 3.28084
                                emw_meas = pressure_to_gradient_ppg(
                                    meas_p[meas_valid], meas_d_ft, "ft"
                                )
                                fig_emw.add_trace(go.Scatter(
                                    x=emw_meas,
                                    y=meas_d[meas_valid],
                                    mode="markers",
                                    name=f"Medida: {c2['mnemonic']}",
                                    marker=dict(
                                        size=8, symbol="diamond",
                                        color="blue",
                                        line=dict(width=1, color="white"),
                                    ),
                                ))
                except Exception:
                    pass

            # Compute reasonable x-range from data
            all_emw = np.concatenate([emw_pp_clip, emw_hydro, emw_obg_clip])
            all_emw = all_emw[np.isfinite(all_emw)]
            if len(all_emw) > 0:
                xmin_emw = max(0, np.nanmin(all_emw) - 1)
                xmax_emw = min(25, np.nanmax(all_emw) + 1)
            else:
                xmin_emw, xmax_emw = 5, 20

            fig_emw.update_layout(
                height=600,
                title="Gradiente Equivalente de Lodo (EMW)",
                xaxis_title="EMW [ppg]",
                yaxis_title=f"Profundidad ({pp_depth_unit})",
                yaxis=dict(autorange="reversed"),
                xaxis=dict(range=[xmin_emw, xmax_emw]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                hovermode="closest",
            )
            st.plotly_chart(fig_emw, use_container_width=True)

            with st.expander("Tabla de resultados"):
                show_cols = [pp_depth_col, "PP_estimated_psi",
                             "OBP_psi", "Hydrostatic_psi"]
                st.dataframe(
                    work[show_cols].dropna(subset=["PP_estimated_psi"]).round(2),
                    use_container_width=True, hide_index=True,
                )


# =====================================================================
# TAB 3: INTERPRETATION — Direct vs Indirect Measurements
# =====================================================================

with tab_interp:
    st.header("Interpretacion: Mediciones Directas vs Indirectas")
    st.markdown(
        """
        ## Por que comparar ambas?

        En la evaluacion de presion de un yacimiento existen **dos familias
        de datos** que se complementan:

        | | Medicion Directa | Estimacion Indirecta |
        |--|--|--|
        | **Herramientas** | RFT, MDT, RDT, DST | Eaton (sonico/resistividad), Bowers |
        | **Que mide** | Presion real del fluido de formacion en un punto | Presion de poro inferida de propiedades mecanicas de la roca |
        | **Cobertura** | Pocos puntos (se activa la herramienta en zonas selectas) | Continua a lo largo de todo el pozo |
        | **Precision** | Alta ({chr(177)}10-50 psi) si la prueba se estabiliza | Depende de la calidad del NCT y del modelo |
        | **Costo** | Alto (requiere estacion en el pozo) | Bajo (se usa el registro existente) |

        ### Que se gana con la comparacion?

        1. **Calibracion del modelo indirecto:** al superponer las mediciones
           directas (diamantes azules) sobre la curva de Pp estimada (linea roja),
           se puede verificar si el modelo Eaton/Bowers esta dando resultados
           razonables.  Si los puntos y la curva coinciden, el modelo esta
           bien calibrado.

        2. **Deteccion de deplecion:** si las mediciones directas actuales
           caen por **debajo** de la hidrostatica, es evidencia fuerte de que
           el yacimiento ha perdido presion (deplecion por produccion).
           Esto no puede verse solo con la estimacion indirecta porque el
           metodo de Eaton asume que la roca refleja la presion actual, pero
           la compactacion es irreversible.

        3. **Evolucion temporal:** comparando mediciones directas de
           diferentes fechas (pozos vecinos, re-entries) se puede trazar
           la historia de presion del yacimiento y cuantificar la tasa
           de deplecion.

        4. **Cobertura espacial:** las estimaciones indirectas (Eaton/Bowers)
           existen en casi todos los pozos (porque casi siempre se corre sonico
           o resistividad), mientras que las mediciones directas son escasas.
           Calibrando el modelo en los pozos que tienen ambos datos, se puede
           **extrapolar** la Pp a pozos que solo tienen registros.

        ---

        ## Que significa que Pp estimada < Hidrostatica?

        Cuando la presion de poro estimada por **Eaton** sale consistentemente
        por debajo de la linea hidrostatica, existen tres posibles razones:

        ### 1. Deplecion real del yacimiento
        Si el yacimiento ha sido producido durante anos, la presion del
        fluido en el poro **realmente** ha bajado.  Esto es especialmente
        comun en campos maduros del VMM (Valle Medio del Magdalena) que
        llevan decadas en produccion.

        > Indicador clave: las **mediciones directas** (RFT/MDT) en pozos
        > recientes tambien muestran presion por debajo de la hidrostatica.

        ### 2. Ajuste inadecuado del NCT
        El **Normal Compaction Trend** (NCT) es la linea de referencia que
        define como deberia comportarse el registro sonico si la presion
        fuera hidrostatica.  Si el NCT esta:
        - Demasiado **alto** (sobreestima DTn) => ratio DTn/DT > 1 => Pp < Phydro
        - Demasiado **bajo** => ratio < 1 => Pp > Phydro (sobre-presion aparente)

        El ajuste automatico usa el **percentil 85** de DT en ventanas de
        profundidad para capturar la envolvente de lutita.
        Si el registro tiene pocas lutitas (e.g., seccion muy arenosa),
        el NCT podria no ser representativo.

        ### 3. Efecto litologico
        El metodo de Eaton fue disenado para **lutitas** (shales).  En
        intervalos de arena, caliza o dolomita, el DT es naturalmente
        mas bajo que el de la lutita adyacente, lo que produce:
        - DTn (lutita) > DT (arena) => ratio > 1 => Pp aparentemente baja

        **Recomendacion:** si existe un registro de **Gamma Ray (GR)**, usarlo
        para discriminar litologia y aplicar Eaton solo a las zonas de lutita
        (GR > 75 API tipicamente).

        ---

        ## Flujo de trabajo recomendado

        ```
        1. Revisar la pestana 'Presion' -- mediciones directas vs hidrostatica
        2. En 'Presion Poro' -- ejecutar Eaton/Bowers y comparar
        3. Si Pp < Phydro en >80% de los puntos:
           a. Verificar si hay mediciones directas que lo confirmen
           b. Si SI => hay deplecion real => cuantificar con EMW
           c. Si NO => revisar NCT, probar otro archivo o metodo
        4. Usar el grafico EMW (ppg) para dimensionar la ventana de lodo:
           - Peso de lodo > EMW_pp  (evitar influjo)
           - Peso de lodo < EMW_obg (evitar fractura)
        ```
        """
    )

    # Show quick summary for the current well
    n_pres_files = well_files["has_pressure"].sum()
    n_sonic_files = 0
    for _, rr in well_files.iterrows():
        try:
            _, rm = load_data_cached(rr["file_path"])
            if any(c["family"] == "sonic" or c["mnemonic"].upper() in ("DT", "DTC", "DTCO")
                   for c in rm["curves"]):
                n_sonic_files += 1
        except Exception:
            pass

    c1, c2, c3 = st.columns(3)
    c1.metric("Archivos con presion directa", n_pres_files)
    c2.metric("Archivos con sonico", n_sonic_files)
    c3.metric("Total archivos del pozo", len(well_files))

    if n_pres_files > 0 and n_sonic_files > 0:
        st.success(
            f"El pozo **{selected_well}** tiene **ambos tipos** de datos. "
            f"Puede comparar mediciones directas vs estimaciones indirectas "
            f"en las pestanas anteriores."
        )
    elif n_pres_files > 0:
        st.info(
            f"El pozo **{selected_well}** tiene mediciones directas de presion "
            f"pero no tiene registros sonicos para estimar Pp con Eaton."
        )
    elif n_sonic_files > 0:
        st.warning(
            f"El pozo **{selected_well}** tiene registros sonicos para Eaton "
            f"pero **no tiene mediciones directas** de presion. "
            f"Las estimaciones indirectas no pueden calibrarse para este pozo."
        )
    else:
        st.error(
            f"El pozo **{selected_well}** no tiene ni presion directa ni "
            f"registros sonicos."
        )


# =====================================================================
# TAB 4: CCUS SCREENING
# =====================================================================

with tab_ccus:
    st.header("\U0001f3ed Evaluacion CCUS — Well Suitability Index")
    st.markdown(
        """
        Este modulo calcula el **WSI (Well Suitability Index)** para evaluar
        la aptitud del pozo seleccionado para almacenamiento geologico de CO₂,
        usando **exclusivamente la informacion disponible en los archivos LAS**.

        **WSI = DCS x (0.30 I_cap + 0.35 I_seal + 0.15 I_well + 0.20 I_pres)**

        | Sub-indice | Descripcion | Fuente LAS |
        |---|---|---|
        | **I_cap** | Capacidad e inyectabilidad | φe, k (Coates), h neto, ventana de profundidad |
        | **I_seal** | Calidad del sello | Espesor max de arcilla (Vsh), # barreras, fraccion sello, Vsh promedio |
        | **I_well** | Condicion del pozo | Washout (CALI vs BIT), antiguedad, CBL, cobertura de familias |
        | **I_pres** | Presion y fluidos | Datos de presion directa, Sw (Archie), estado de agotamiento |
        | **DCS** | Confianza en los datos | Cobertura de familias clave, # curvas, antiguedad, % NaN |
        """
    )

    st.markdown("---")

    # ── User-configurable parameters (petrophysics only) ──────────
    st.subheader("Parametros Petrofisicos")
    ccus_col1, ccus_col2, ccus_col3 = st.columns(3)

    with ccus_col1:
        vsh_method = st.selectbox(
            "Metodo Vsh", ["larionov_tertiary", "larionov_older", "linear", "clavier"],
            index=0, key="ccus_vsh_method",
            help="Larionov Terciario es el default para VMM (Terciario del Magdalena Medio)",
        )
        rho_matrix = st.number_input("ρ_matrix (g/cc)", 2.50, 2.80, 2.65, 0.01, key="ccus_rho_mat")

    with ccus_col2:
        rho_fluid = st.number_input("ρ_fluid (g/cc)", 0.90, 1.10, 1.00, 0.01, key="ccus_rho_fl")
        vsh_cutoff = st.slider("Corte Vsh (neto/bruto)", 0.1, 0.8, 0.50, 0.05, key="ccus_vsh_cut")

    with ccus_col3:
        swirr = st.number_input("Sw irreducible", 0.05, 0.50, 0.15, 0.05, key="ccus_swirr")
        rw_val = st.number_input("Rw (Ohm-m)", 0.01, 1.00, 0.05, 0.01, key="ccus_rw",
                                   help="Resistividad del agua de formacion (para calculo Archie)")

    st.markdown("---")

    # ── Run evaluation ────────────────────────────────────────────
    if st.button("\U0001f680 Evaluar pozo para CCUS", type="primary", key="ccus_run"):
        with st.spinner("Calculando petrofisica y WSI..."):
            # Load all files for this well
            _all_dfs = []
            for _, row in well_files.iterrows():
                try:
                    _df, _meta = load_data_cached(row["file_path"])
                    _all_dfs.append((_df, _meta))
                except Exception:
                    pass

            if not _all_dfs:
                st.error("No se pudo cargar ningun archivo del pozo.")
            else:
                result = evaluate_well_from_data(
                    well_name=selected_well,
                    all_dfs=_all_dfs,
                    vsh_method=vsh_method,
                    rho_matrix=rho_matrix,
                    rho_fluid=rho_fluid,
                    swirr=swirr,
                    vsh_cutoff=vsh_cutoff,
                    rw=rw_val,
                )
                # Store result in session state for reuse
                st.session_state["ccus_result"] = result

    # ── Display results ───────────────────────────────────────────
    if "ccus_result" in st.session_state:
        res = st.session_state["ccus_result"]

        # Header with WSI gauge
        cat, color = classify_wsi(res["WSI"])
        wsi_col1, wsi_col2 = st.columns([1, 2])

        with wsi_col1:
            st.markdown(f"### WSI = **{res['WSI']:.3f}**")
            st.markdown(
                f"<div style='padding:10px; border-radius:8px; background-color:{color}; "
                f"color:white; text-align:center; font-size:1.5em;'>"
                f"{cat}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(f"**DCS** (Confianza datos): {res['DCS']:.2f}")
            if res.get("well_year"):
                st.caption(f"Año pozo: {res['well_year']}")
            st.caption(f"Prof. max: {res['max_depth_m']:.0f} m")

        with wsi_col2:
            # Gauge chart for sub-indices
            fig_gauge = go.Figure()
            indices = [
                ("I_cap", res["I_cap"], "Capacidad"),
                ("I_seal", res["I_seal"], "Sello"),
                ("I_well", res["I_well"], "Pozo"),
                ("I_pres", res["I_pres"], "Presion"),
            ]
            for i, (key, val, label) in enumerate(indices):
                fig_gauge.add_trace(go.Indicator(
                    mode="gauge+number",
                    value=val,
                    title={"text": label, "font": {"size": 14}},
                    gauge={
                        "axis": {"range": [0, 1]},
                        "bar": {"color": "darkblue"},
                        "steps": [
                            {"range": [0, 0.2], "color": "#e74c3c"},
                            {"range": [0.2, 0.4], "color": "#f39c12"},
                            {"range": [0.4, 0.6], "color": "#f1c40f"},
                            {"range": [0.6, 0.8], "color": "#27ae60"},
                            {"range": [0.8, 1.0], "color": "#2ecc71"},
                        ],
                    },
                    domain={"row": 0, "column": i},
                    number={"font": {"size": 18}},
                ))
            fig_gauge.update_layout(
                grid={"rows": 1, "columns": 4, "pattern": "independent"},
                height=220, margin=dict(t=40, b=10, l=30, r=30),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        # Detail tables
        st.markdown("---")
        det_col1, det_col2 = st.columns(2)

        with det_col1:
            st.subheader("Resumen Petrofisico")
            petro = res["petro"]
            petro_table = {
                "Parametro": [
                    "φ_e promedio", "k promedio (mD)", "Vsh promedio",
                    "NTG", "h neto (m)", "h sello max (m)",
                    "# barreras sello", "Fraccion sello",
                    "Sw reservorio",
                    "Washout (%)",
                    "Tiene GR", "Tiene Densidad", "Tiene Neutron",
                    "Tiene Sonico", "Tiene Resistividad",
                    "Tiene Presion", "Tiene CBL",
                ],
                "Valor": [
                    f"{petro['phi_e_avg']:.3f}",
                    f"{petro['perm_avg_md']:.1f}",
                    f"{petro['vsh_avg']:.3f}",
                    f"{petro['ntg']:.3f}",
                    f"{petro['h_net_m']:.1f}",
                    f"{petro['h_seal_max_m']:.1f}",
                    str(petro["n_seal_barriers"]),
                    f"{petro['seal_to_total_ratio']:.3f}",
                    f"{petro['sw_avg_reservoir']:.3f}" if petro["sw_avg_reservoir"] is not None else "N/D",
                    f"{petro['washout_pct']:.1f}" if petro["washout_pct"] >= 0 else "Sin CALI",
                    "SI" if petro["has_gr"] else "NO",
                    "SI" if petro["has_density"] else "NO",
                    "SI" if petro["has_neutron"] else "NO",
                    "SI" if petro["has_sonic"] else "NO",
                    "SI" if petro["has_resistivity"] else "NO",
                    "SI" if petro["has_pressure"] else "NO",
                    "SI" if petro["has_cbl"] else "NO",
                ],
            }
            st.dataframe(pd.DataFrame(petro_table), hide_index=True, use_container_width=True)

        with det_col2:
            st.subheader("Desglose de Sub-indices")

            with st.expander("**Capacidad (I_cap)**", expanded=True):
                st.json(res["capacity_detail"])

            with st.expander("**Sello (I_seal)**", expanded=True):
                st.json(res["seal_detail"])

            with st.expander("**Pozo (I_well)**", expanded=False):
                st.json(res["wellbore_detail"])

            with st.expander("**Presion / Fluidos (I_pres)**", expanded=False):
                st.json(res["pressure_detail"])

            with st.expander("**DCS — Confianza datos**", expanded=False):
                st.json(res["dcs_detail"])

        # Petrophysics tracks from computed_curves
        cc = res.get("computed_curves", {})
        if "DEPTH" in cc and "GR" in cc:
            st.markdown("---")
            st.subheader("Registros Petrofisicos Calculados")

            depth_cc = cc["DEPTH"]
            gr_cc = cc["GR"]
            vsh_cc = cc.get("Vsh")
            phi_cc = cc.get("PHIE")
            k_cc = cc.get("PERM")
            sw_cc = cc.get("SW")

            n_tracks = 1
            subtitles = ["GR / Vsh"]
            if phi_cc is not None:
                n_tracks += 1
                subtitles.append("Porosidad (φe)")
            if k_cc is not None:
                n_tracks += 1
                subtitles.append("Permeabilidad (mD)")
            if sw_cc is not None:
                n_tracks += 1
                subtitles.append("Sw (Archie)")

            fig_petro = make_subplots(
                rows=1, cols=n_tracks,
                subplot_titles=subtitles,
                shared_yaxes=True,
                horizontal_spacing=0.03,
            )
            # Track 1: GR + Vsh
            fig_petro.add_trace(
                go.Scatter(x=gr_cc, y=depth_cc, name="GR",
                           line=dict(color="green", width=1)),
                row=1, col=1,
            )
            if vsh_cc is not None:
                ml_ = min(len(depth_cc), len(vsh_cc))
                fig_petro.add_trace(
                    go.Scatter(x=vsh_cc[:ml_], y=depth_cc[:ml_],
                               name="Vsh", line=dict(color="brown", width=1, dash="dash")),
                    row=1, col=1,
                )
                fig_petro.add_trace(
                    go.Scatter(x=[vsh_cutoff, vsh_cutoff],
                               y=[float(depth_cc.min()), float(depth_cc.max())],
                               name=f"Corte Vsh={vsh_cutoff}",
                               line=dict(color="red", width=1, dash="dot")),
                    row=1, col=1,
                )

            col_idx = 2
            if phi_cc is not None:
                ml_ = min(len(depth_cc), len(phi_cc))
                fig_petro.add_trace(
                    go.Scatter(x=phi_cc[:ml_], y=depth_cc[:ml_],
                               name="φe", line=dict(color="blue", width=1)),
                    row=1, col=col_idx,
                )
                col_idx += 1

            if k_cc is not None:
                ml_ = min(len(depth_cc), len(k_cc))
                fig_petro.add_trace(
                    go.Scatter(x=np.log10(np.clip(k_cc[:ml_], 0.001, None)),
                               y=depth_cc[:ml_],
                               name="log10(k)", line=dict(color="purple", width=1)),
                    row=1, col=col_idx,
                )
                col_idx += 1

            if sw_cc is not None:
                ml_ = min(len(depth_cc), len(sw_cc))
                fig_petro.add_trace(
                    go.Scatter(x=sw_cc[:ml_], y=depth_cc[:ml_],
                               name="Sw", line=dict(color="cyan", width=1)),
                    row=1, col=col_idx,
                )

            fig_petro.update_yaxes(autorange="reversed")
            fig_petro.update_layout(
                height=700,
                title_text=f"Petrofisica — {selected_well}",
                showlegend=True,
                margin=dict(t=60, b=40),
            )
            st.plotly_chart(fig_petro, use_container_width=True)


# =====================================================================
# TAB 5: REPORTE CCUS (ALL WELLS)
# =====================================================================

with tab_report:
    st.header("\U0001f4ca Reporte CCUS — Todos los Pozos")
    st.markdown(
        """
        Evalua **todos los pozos** del catalogo para CCUS y genera una tabla
        compilada con WSI, sub-indices y exportacion CSV/Excel.
        """
    )

    # Parameters for batch eval
    rpt_col1, rpt_col2 = st.columns(2)
    with rpt_col1:
        rpt_vsh = st.selectbox("Metodo Vsh (reporte)",
                                ["larionov_tertiary", "larionov_older", "linear", "clavier"],
                                index=0, key="rpt_vsh")
    with rpt_col2:
        rpt_cutoff = st.slider("Corte Vsh (reporte)", 0.1, 0.8, 0.50, 0.05, key="rpt_cutoff")

    if st.button("\U0001f50e Evaluar todos los pozos", type="primary", key="rpt_run"):
        unique_wells = sorted(catalog["well_name"].dropna().unique())
        progress_bar = st.progress(0, text="Evaluando pozos...")
        results_list = []

        for idx, wn in enumerate(unique_wells):
            progress_bar.progress((idx + 1) / len(unique_wells),
                                   text=f"Evaluando {wn} ({idx+1}/{len(unique_wells)})")
            wf = catalog[catalog["well_name"] == wn]
            all_dfs_batch = []
            for _, row in wf.iterrows():
                try:
                    _df, _meta = load_data_cached(row["file_path"])
                    all_dfs_batch.append((_df, _meta))
                except Exception:
                    pass

            if not all_dfs_batch:
                continue

            try:
                res = evaluate_well_from_data(
                    well_name=wn,
                    all_dfs=all_dfs_batch,
                    vsh_method=rpt_vsh,
                    vsh_cutoff=rpt_cutoff,
                )
                # Get coordinates from catalog
                lat_val = wf["latitude"].dropna().iloc[0] if "latitude" in wf.columns and wf["latitude"].notna().any() else np.nan
                lon_val = wf["longitude"].dropna().iloc[0] if "longitude" in wf.columns and wf["longitude"].notna().any() else np.nan

                results_list.append({
                    "Pozo": wn,
                    "WSI": round(res["WSI"], 3),
                    "Categoria": res["category"],
                    "I_cap": round(res["I_cap"], 3),
                    "I_seal": round(res["I_seal"], 3),
                    "I_well": round(res["I_well"], 3),
                    "I_pres": round(res["I_pres"], 3),
                    "DCS": round(res["DCS"], 2),
                    "phi_e_avg": round(res["petro"]["phi_e_avg"], 4),
                    "k_avg_mD": round(res["petro"]["perm_avg_md"], 1),
                    "h_net_m": round(res["petro"]["h_net_m"], 1),
                    "h_seal_m": round(res["petro"]["h_seal_max_m"], 1),
                    "Latitud": lat_val,
                    "Longitud": lon_val,
                })
            except Exception as exc:
                results_list.append({
                    "Pozo": wn, "WSI": 0.0, "Categoria": "Error",
                    "I_cap": 0, "I_seal": 0, "I_well": 0, "I_pres": 0,
                    "DCS": 0, "phi_e_avg": 0, "k_avg_mD": 0,
                    "h_net_m": 0, "h_seal_m": 0,
                    "Latitud": np.nan, "Longitud": np.nan,
                })

        progress_bar.empty()

        if results_list:
            report_df = pd.DataFrame(results_list).sort_values("WSI", ascending=False)
            st.session_state["ccus_report"] = report_df

    # ── Display report ────────────────────────────────────────────
    if "ccus_report" in st.session_state:
        report_df = st.session_state["ccus_report"]
        n_total = len(report_df)
        n_good = len(report_df[report_df["WSI"] >= 0.6])
        n_mod = len(report_df[(report_df["WSI"] >= 0.4) & (report_df["WSI"] < 0.6)])

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Total pozos", n_total)
        mc2.metric("Excelente/Bueno (≥0.6)", n_good)
        mc3.metric("Moderado (0.4–0.6)", n_mod)
        mc4.metric("Pobre/No viable (<0.4)", n_total - n_good - n_mod)

        # Color-coded dataframe
        def _color_cat(val):
            colors = {
                "Excelente": "background-color: #2ecc71; color: white",
                "Bueno": "background-color: #27ae60; color: white",
                "Moderado": "background-color: #f39c12; color: white",
                "Pobre": "background-color: #e74c3c; color: white",
                "No viable": "background-color: #c0392b; color: white",
                "Error": "background-color: #95a5a6; color: white",
            }
            return colors.get(val, "")

        styled = report_df.style.map(_color_cat, subset=["Categoria"])
        st.dataframe(styled, use_container_width=True, hide_index=True, height=500)

        # Category distribution bar chart
        st.subheader("Distribucion por Categoria")
        cat_counts = report_df["Categoria"].value_counts()
        cat_order = ["Excelente", "Bueno", "Moderado", "Pobre", "No viable", "Error"]
        cat_colors = ["#2ecc71", "#27ae60", "#f39c12", "#e74c3c", "#c0392b", "#95a5a6"]
        ordered_counts = [cat_counts.get(c, 0) for c in cat_order]

        fig_bar = go.Figure(go.Bar(
            x=cat_order, y=ordered_counts,
            marker_color=cat_colors,
            text=ordered_counts, textposition="auto",
        ))
        fig_bar.update_layout(
            xaxis_title="Categoria WSI",
            yaxis_title="Numero de pozos",
            height=350,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # ── Export buttons ────────────────────────────────────────
        st.markdown("---")
        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            csv_data = report_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "\U0001f4e5 Descargar CSV",
                csv_data,
                file_name="reporte_ccus_vmm.csv",
                mime="text/csv",
            )
        with exp_col2:
            try:
                import io
                buffer = io.BytesIO()
                with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                    report_df.to_excel(writer, index=False, sheet_name="CCUS_WSI")
                st.download_button(
                    "\U0001f4e5 Descargar Excel",
                    buffer.getvalue(),
                    file_name="reporte_ccus_vmm.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            except ImportError:
                st.info("Instale `openpyxl` para exportar Excel: `pip install openpyxl`")


# =====================================================================
# TAB 6: LOG PLOTS (was TAB 4)
# =====================================================================

with tab_logs:
    st.header("Registros de Pozo")
    st.markdown(
        """
        Los **registros de pozo (well logs)** son mediciones continuas tomadas
        por herramientas que se bajan dentro del hueco. Cada curva mide una
        propiedad fisica diferente de la roca y los fluidos.
        """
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
        st.markdown("**Curvas seleccionadas:**")
        for col_name in chosen:
            fam = "unknown"
            unit = ""
            for cm in curves_meta:
                if cm["mnemonic"] == col_name:
                    fam = cm["family"]
                    unit = cm["unit"]
                    break
            st.caption(f"  {col_name} [{unit}] -- {canonical_family_label(fam)}")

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
            # Get unit for x-axis label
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
# TAB 7: OVERVIEW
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
# TAB 8: CATALOG
# =====================================================================

with tab_catalog:
    st.header("Catalogo completo de archivos LAS")
    st.markdown(
        """
        **Columnas clave:**
        - **well_name**: Nombre del pozo.
        - **n_curves**: Numero de curvas en el archivo.
        - **strt / stop**: Rango de profundidad.
        - **has_pressure**: Contiene mediciones directas de presion.
        - **pressure_curves**: Curvas de presion detectadas.
        - **has_tvd**: Incluye profundidad vertical verdadera.
        """
    )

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
              "latitude", "longitude", "field_name", "well_date",
              "error"]].sort_values("well_name"),
        use_container_width=True, hide_index=True, height=500,
    )

    pres_files = catalog[catalog["has_pressure"] == True]
    st.subheader(f"Archivos con datos de presion: {len(pres_files)}")
    if not pres_files.empty:
        st.markdown(
            "Archivos con mediciones directas de presion "
            "(RFT, MDT, RDT). Son los mas utiles para analisis de sobreexplotacion."
        )
        st.dataframe(
            pres_files[["well_name", "file_path", "pressure_curves"]].sort_values("well_name"),
            use_container_width=True, hide_index=True,
        )
