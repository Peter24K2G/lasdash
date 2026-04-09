from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import lasio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
ROOT_SRC = Path(__file__).resolve().parents[3] / "src"
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))
from lasdash.catalog import build_catalog


def read_las_header(path: Path):
    try:
        return lasio.read(str(path), engine="normal", ignore_data=True)
    except Exception:
        return lasio.read(str(path), engine="normal", encoding="latin-1", ignore_data=True)


def main():
    root = Path(__file__).resolve().parents[3]
    out_root = root / "docs" / "G-DAT-CRUD_Informacion_geofisica_usada"
    fig_dir = out_root / "figures"
    tbl_dir = out_root / "tables"

    catalog_path = root / "data" / "catalog.parquet"
    try:
        catalog = pd.read_parquet(catalog_path)
    except Exception:
        # Fallback if parquet metadata is corrupted: rebuild directly from LAS files.
        vmm_root = root.parent / "VMM"
        catalog = build_catalog(vmm_root)

    catalog = catalog.copy()
    catalog["well_name"] = catalog["well_name"].fillna("UNKNOWN").astype(str)
    catalog["n_curves"] = pd.to_numeric(catalog["n_curves"], errors="coerce")
    catalog["strt"] = pd.to_numeric(catalog["strt"], errors="coerce")
    catalog["stop"] = pd.to_numeric(catalog["stop"], errors="coerce")
    catalog["has_pressure"] = catalog["has_pressure"].fillna(False).astype(bool)

    catalog.to_csv(tbl_dir / "las_file_inventory.csv", index=False, encoding="utf-8")

    def has_family(series: pd.Series, family: str) -> bool:
        return series.fillna("").str.contains(family, case=False).any()

    rows = []
    for well, g in catalog.groupby("well_name"):
        fam = g["curve_families"].fillna("")
        rows.append({
            "well_name": well,
            "n_files": len(g),
            "has_pressure": bool(g["has_pressure"].any()),
            "has_gr": has_family(fam, "gamma_ray"),
            "has_resistivity": has_family(fam, "resistivity"),
            "has_sonic": has_family(fam, "sonic"),
            "has_density": has_family(fam, "density"),
            "has_neutron": has_family(fam, "neutron"),
            "has_caliper": has_family(fam, "caliper"),
            "max_stop": pd.to_numeric(g["stop"], errors="coerce").max(),
        })
    well_df = pd.DataFrame(rows)
    well_df.to_csv(tbl_dir / "well_geophysical_coverage.csv", index=False, encoding="utf-8")

    fam_counter = Counter()
    for s in catalog["curve_families"].fillna(""):
        for f in [x.strip() for x in s.split(";") if x.strip()]:
            fam_counter[f] += 1
    fam_df = pd.DataFrame(
        [{"family": k, "file_occurrences": v} for k, v in fam_counter.items()]
    ).sort_values("file_occurrences", ascending=False)
    fam_df.to_csv(tbl_dir / "curve_family_frequency.csv", index=False, encoding="utf-8")

    representative = catalog.sort_values("n_curves", ascending=False).groupby("well_name").head(1)
    datum_keys = {
        "EKB", "KB", "RT", "EREF", "EDF", "TKB", "ELEV",
        "GL", "EGL", "EGLE", "GRND", "GROUND", "GELEV",
        "EPD", "APD", "TVDS", "TVDSS", "PDAT", "LMF", "DMF", "DREF"
    }
    datum_counter = Counter()

    for fp in representative["file_path"].tolist():
        path = Path(fp)
        if not path.exists():
            continue
        try:
            las = read_las_header(path)
        except Exception:
            continue

        for item in las.well:
            mn = item.mnemonic.strip().upper()
            if mn in datum_keys:
                datum_counter[mn] += 1
        for item in las.params:
            mn = item.mnemonic.strip().upper()
            if mn in datum_keys:
                datum_counter[mn] += 1

    datum_df = pd.DataFrame(
        [{"mnemonic": k, "occurrences": v} for k, v in datum_counter.items()]
    ).sort_values("occurrences", ascending=False)
    datum_df.to_csv(tbl_dir / "datum_mnemonic_frequency.csv", index=False, encoding="utf-8")

    summary = {
        "n_las_files": int(len(catalog)),
        "n_wells": int(catalog["well_name"].nunique()),
        "files_with_pressure": int(catalog["has_pressure"].sum()),
        "wells_with_pressure": int(well_df["has_pressure"].sum()),
        "wells_with_gr": int(well_df["has_gr"].sum()),
        "wells_with_resistivity": int(well_df["has_resistivity"].sum()),
        "wells_with_sonic": int(well_df["has_sonic"].sum()),
        "wells_with_density": int(well_df["has_density"].sum()),
        "wells_with_neutron": int(well_df["has_neutron"].sum()),
        "wells_with_caliper": int(well_df["has_caliper"].sum()),
        "representative_headers_scanned": int(len(representative)),
    }
    (tbl_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.style.use("seaborn-v0_8-whitegrid")

    # FIG 01: Familias de curvas con nomenclatura técnica y colores por categoría
    fam_top = fam_df[fam_df["family"].str.lower() != "unknown"].head(12)
    
    # Mapa de colores por tipo de medición geofísica
    fam_colors = {
        "depth_md": "#2E4053", "depth_tvd": "#34495E",
        "gamma_ray": "#27AE60", "sp": "#16A085",
        "resistivity": "#E74C3C", "induction": "#C0392B",
        "density": "#3498DB", "neutron": "#2980B9", "photoelectric": "#5DADE2",
        "sonic": "#F39C12", "acoustic": "#E67E22",
        "caliper": "#95A5A6", "borehole": "#7F8C8D",
        "porosity": "#9B59B6", "permeability": "#8E44AD",
    }
    colors = [fam_colors.get(f, "#34495E") for f in fam_top["family"]]
    
    fig, ax = plt.subplots(figsize=(12, 6.5))
    bars = ax.bar(fam_top["family"], fam_top["file_occurrences"], color=colors, 
                  edgecolor="black", linewidth=0.7, alpha=0.85)
    
    # Anotaciones con valores y porcentajes
    total_occ = fam_top["file_occurrences"].sum()
    for bar, val in zip(bars, fam_top["file_occurrences"]):
        height = bar.get_height()
        pct = (val / len(catalog)) * 100
        ax.text(bar.get_x() + bar.get_width()/2, height + 15, 
                f'{val}\n({pct:.1f}%)', ha='center', va='bottom', 
                fontsize=8.5, fontweight='bold')
    
    ax.set_ylabel("Frecuencia absoluta (archivos LAS)", fontsize=11, fontweight='bold')
    ax.set_xlabel("Familia de curvas geofísicas", fontsize=11, fontweight='bold')
    ax.set_title(f"Distribución de familias geofísicas en inventario LAS\n(n={len(catalog)} archivos, {catalog['well_name'].nunique()} pozos)", 
                 fontsize=12, fontweight='bold', pad=15)
    ax.tick_params(axis='x', rotation=38, labelsize=9.5)
    ax.tick_params(axis='y', labelsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_01_familias_curvas.png", dpi=300, bbox_inches='tight')
    plt.close()

    # FIG 02: Cobertura geofísica por pozo con análisis cuantitativo
    cov_cols = ["has_gr", "has_resistivity", "has_sonic", "has_density", "has_neutron", "has_caliper", "has_pressure"]
    cov_labels = ["Rayos Gamma\n(GR)", "Resistividad\n(ILD/LLD)", "Sónico\n(DT/SONIC)", 
                  "Densidad\n(RHOB)", "Neutrón\n(NPHI)", "Calibre\n(CALI)", "Presión\n(PRES)"]
    cov_vals = [int(well_df[c].sum()) for c in cov_cols]
    n_wells = len(well_df)
    
    # Colores por categoría de medición
    cov_colors = ["#27AE60", "#E74C3C", "#F39C12", "#3498DB", "#2980B9", "#95A5A6", "#9B59B6"]
    
    fig, ax = plt.subplots(figsize=(12, 6.5))
    bars = ax.bar(cov_labels, cov_vals, color=cov_colors, edgecolor='black', 
                  linewidth=0.8, alpha=0.85)
    
    # Anotaciones con valores absolutos y porcentajes
    for bar, val in zip(bars, cov_vals):
        height = bar.get_height()
        pct = (val / n_wells) * 100
        ax.text(bar.get_x() + bar.get_width()/2, height + 1.5, 
                f'{val}\n({pct:.1f}%)', ha='center', va='bottom', 
                fontsize=9.5, fontweight='bold')
    
    # Línea de referencia al 50%
    ax.axhline(y=n_wells*0.5, color='red', linestyle='--', linewidth=1.5, 
               alpha=0.6, label=f'50% cobertura ({n_wells//2} pozos)')
    
    ax.set_ylabel("Número de pozos con registro disponible", fontsize=11, fontweight='bold')
    ax.set_xlabel("Tipo de medición geofísica", fontsize=11, fontweight='bold')
    ax.set_title(f"Cobertura de mediciones geofísicas por pozo\n(Base de datos: {n_wells} pozos)", 
                 fontsize=12, fontweight='bold', pad=15)
    ax.set_ylim(0, max(cov_vals) * 1.15)
    ax.tick_params(axis='x', labelsize=9)
    ax.tick_params(axis='y', labelsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=9)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_02_cobertura_por_pozo.png", dpi=300, bbox_inches='tight')
    plt.close()

    # FIG 03: Distribución de profundidad con estadísticas descriptivas
    stop_vals = pd.to_numeric(catalog["stop"], errors="coerce").dropna()
    
    # Estadísticas descriptivas
    mean_stop = stop_vals.mean()
    median_stop = stop_vals.median()
    std_stop = stop_vals.std()
    p25 = stop_vals.quantile(0.25)
    p75 = stop_vals.quantile(0.75)
    
    fig, ax = plt.subplots(figsize=(12, 6.5))
    
    # Histograma con transparencia
    n, bins, patches = ax.hist(stop_vals, bins=45, color="#E67E22", edgecolor="black", 
                                linewidth=0.6, alpha=0.75, label='Distribución observada')
    
    # Gradiente de color por profundidad
    for i, patch in enumerate(patches):
        patch.set_facecolor(plt.cm.YlOrRd(i / len(patches)))
    
    # Líneas de referencia estadísticas
    ax.axvline(median_stop, color='#C0392B', linestyle='--', linewidth=2.5, 
               label=f'Mediana = {median_stop:.0f} m')
    ax.axvline(mean_stop, color='#8E44AD', linestyle='-.', linewidth=2.5, 
               label=f'Media = {mean_stop:.0f} m (σ={std_stop:.0f})')
    ax.axvspan(p25, p75, alpha=0.15, color='gray', 
               label=f'Rango IQR = [{p25:.0f}, {p75:.0f}] m')
    
    # Anotaciones estadísticas
    textstr = f'n = {len(stop_vals)} registros\nMín = {stop_vals.min():.0f} m\nMáx = {stop_vals.max():.0f} m'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.98, 0.97, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    ax.set_xlabel("Profundidad STOP (m MD)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Frecuencia (número de archivos LAS)", fontsize=11, fontweight='bold')
    ax.set_title("Distribución de profundidad final en registros de pozos\nAnálisis estadístico del inventario LAS", 
                 fontsize=12, fontweight='bold', pad=15)
    ax.tick_params(axis='both', labelsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=9.5, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_03_distribucion_profundidad_stop.png", dpi=300, bbox_inches='tight')
    plt.close()

    # FIG 04: Mnemonias datum con categorización técnica
    top_datum = datum_df.head(14)
    
    # Categorización de datums por tipo geodésico
    kb_datums = ["KB", "EKB", "TKB", "RT", "EREF", "EDF"]
    gl_datums = ["GL", "EGL", "EGLE", "GRND", "GROUND", "GELEV", "ELEV"]
    subsea_datums = ["EPD", "APD", "TVDS", "TVDSS", "PDAT", "LMF", "DMF", "DREF"]
    
    def get_datum_color(mnem):
        if mnem in kb_datums:
            return "#E74C3C"  # Rojo para KB
        elif mnem in gl_datums:
            return "#27AE60"  # Verde para GL
        elif mnem in subsea_datums:
            return "#3498DB"  # Azul para subsea
        return "#95A5A6"
    
    colors_datum = [get_datum_color(m) for m in top_datum["mnemonic"]]
    
    fig, ax = plt.subplots(figsize=(12, 6.5))
    bars = ax.bar(top_datum["mnemonic"], top_datum["occurrences"], color=colors_datum,
                  edgecolor='black', linewidth=0.7, alpha=0.85)
    
    # Anotaciones
    n_wells_repr = len(representative)
    for bar, val in zip(bars, top_datum["occurrences"]):
        height = bar.get_height()
        pct = (val / n_wells_repr) * 100
        ax.text(bar.get_x() + bar.get_width()/2, height + 1.2, 
                f'{val}\n({pct:.1f}%)', ha='center', va='bottom', 
                fontsize=8.5, fontweight='bold')
    
    # Leyenda técnica
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#E74C3C', edgecolor='black', label='Kelly Bushing (KB/RT)'),
        Patch(facecolor='#27AE60', edgecolor='black', label='Ground Level (GL)'),
        Patch(facecolor='#3498DB', edgecolor='black', label='Subsea / Permanent Datum')
    ]
    
    ax.set_ylabel("Frecuencia en headers (pozos únicos)", fontsize=11, fontweight='bold')
    ax.set_xlabel("Mnemónico de datum/elevación", fontsize=11, fontweight='bold')
    ax.set_title(f"Frecuencia de datums verticales en inventario de pozos\n(n={n_wells_repr} pozos representativos analizados)", 
                 fontsize=12, fontweight='bold', pad=15)
    ax.tick_params(axis='x', rotation=32, labelsize=10)
    ax.tick_params(axis='y', labelsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9.5, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_04_mnemonicas_datum.png", dpi=300, bbox_inches='tight')
    plt.close()

    # FIG 05: Disponibilidad de presión con diseño profesional
    n_with_pressure = int(well_df["has_pressure"].sum())
    n_without_pressure = int(len(well_df) - n_with_pressure)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    
    # Subplot 1: Pie chart mejorado
    colors_pie = ["#9B59B6", "#BDC3C7"]
    explode = (0.08, 0)
    wedges, texts, autotexts = ax1.pie(
        [n_with_pressure, n_without_pressure],
        labels=['Con registro\nde presión', 'Sin registro\nde presión'],
        autopct=lambda pct: f'{pct:.1f}%\n({int(pct/100*len(well_df))} pozos)',
        colors=colors_pie,
        explode=explode,
        startangle=135,
        textprops={'fontsize': 10, 'fontweight': 'bold'},
        wedgeprops={'edgecolor': 'black', 'linewidth': 1.5, 'alpha': 0.85}
    )
    ax1.set_title(f"Disponibilidad de curvas de presión\n(Total: {len(well_df)} pozos)", 
                  fontsize=11, fontweight='bold', pad=15)
    
    # Subplot 2: Barras con contexto técnico
    categories = ['Presión\ndisponible', 'Presión\nausente']
    values = [n_with_pressure, n_without_pressure]
    bars = ax2.bar(categories, values, color=colors_pie, edgecolor='black', 
                   linewidth=1.2, alpha=0.85, width=0.6)
    
    for bar, val in zip(bars, values):
        height = bar.get_height()
        pct = (val / len(well_df)) * 100
        ax2.text(bar.get_x() + bar.get_width()/2, height + 2, 
                f'{val} pozos\n({pct:.1f}%)', ha='center', va='bottom', 
                fontsize=10, fontweight='bold')
    
    ax2.set_ylabel("Número de pozos", fontsize=11, fontweight='bold')
    ax2.set_title("Distribución cuantitativa", fontsize=11, fontweight='bold', pad=15)
    ax2.set_ylim(0, max(values) * 1.18)
    ax2.tick_params(axis='both', labelsize=10)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)
    
    # Nota técnica
    note = (f'Nota: Los registros de presión (RFT, MDT, DST) son críticos para\n'
            f'caracterización de yacimientos y análisis PVT. Cobertura actual: {(n_with_pressure/len(well_df)*100):.1f}%')
    fig.text(0.5, 0.02, note, ha='center', fontsize=9, style='italic',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))
    
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(fig_dir / "fig_05_disponibilidad_presion.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("Assets generated at:", out_root)
    print(summary)


if __name__ == "__main__":
    main()
