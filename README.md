# LASDash – Well-Log LAS Dashboard

Herramienta CLI + Streamlit para indexar, validar y visualizar archivos LAS de registros de pozo, con énfasis en **análisis de presión** y detección de anomalías.

## Instalación rápida

```bash
cd lasdash
pip install -e ".[dev]"
```

## Uso CLI

```bash
# 1. Indexar todos los LAS de una carpeta raíz
lasdash index --root "../VMM" --out data/catalog.parquet

# 2. Reporte de cobertura de curvas
lasdash report-curves --catalog data/catalog.parquet --out reports/curve_coverage.csv
```

## Dashboard Streamlit

```bash
streamlit run app.py
```

## Estructura

```
lasdash/
├── app.py                  # Streamlit entry-point
├── pyproject.toml
├── config/
│   └── curve_aliases.yml   # Diccionario de sinónimos de curvas
├── data/                   # Catálogo generado (gitignored)
├── reports/                # CSVs de QA
└── src/lasdash/
    ├── __init__.py
    ├── cli.py              # Typer CLI
    ├── catalog.py          # Indexador de headers LAS
    ├── loader.py           # Carga robusta de LAS → DataFrame
    ├── curves.py           # Normalización de curvas/unidades
    ├── utils.py            # Helpers
    └── pressure/
        ├── __init__.py
        ├── reference.py    # Línea hidrostática / gradiente configurable
        ├── anomaly.py      # Detección de anomalías vs referencia
        └── pore_pressure.py # Eaton / Bowers (opcional)
```
