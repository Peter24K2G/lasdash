"""LASDash CLI – powered by Typer.

Commands
--------
* ``lasdash index``          – Scan LAS headers → Parquet catalog
* ``lasdash report-curves``  – Curve-coverage CSV from catalog
"""

from __future__ import annotations

import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn

app = typer.Typer(help="LASDash – LAS well-log toolkit & dashboard CLI")
console = Console()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


@app.command()
def index(
    root: Path = typer.Option(..., help="Root folder containing LAS files (e.g. VMM/)"),
    out: Path = typer.Option(Path("data/catalog.parquet"), help="Output Parquet or CSV path"),
):
    """Scan all LAS file headers under ROOT and build a catalog."""
    from lasdash.catalog import build_catalog, save_catalog  # noqa: E402

    console.print(f"[bold]Scanning LAS files under [cyan]{root}[/cyan] …[/bold]")
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as prog:
        task = prog.add_task("Indexing…", total=None)

        def _cb(i: int, total: int, path: Path):
            if prog.tasks[task].total is None:
                prog.update(task, total=total)
            prog.update(task, completed=i + 1, description=f"[dim]{path.name}[/dim]")

        df = build_catalog(root, progress_cb=_cb)

    save_catalog(df, out)
    n_err = (df["error"].str.len() > 0).sum() if "error" in df.columns else 0
    console.print(
        f"\n[green]✓[/green] Cataloged [bold]{len(df)}[/bold] files → [cyan]{out}[/cyan]"
        f"  ({n_err} with parse errors)"
    )
    if n_err:
        console.print("[yellow]Run [bold]report-curves[/bold] to inspect errors.[/yellow]")


@app.command("report-curves")
def report_curves(
    catalog: Path = typer.Option(Path("data/catalog.parquet"), help="Catalog Parquet"),
    out: Path = typer.Option(Path("reports/curve_coverage.csv"), help="Output CSV"),
):
    """Generate a curve-coverage report from the catalog."""
    import pandas as pd

    console.print(f"[bold]Loading catalog from [cyan]{catalog}[/cyan] …[/bold]")
    if catalog.suffix.lower() == ".parquet":
        df = pd.read_parquet(catalog)
    else:
        df = pd.read_csv(catalog)

    # Explode curves
    rows = []
    for _, r in df.iterrows():
        mns = str(r["curve_mnemonics"]).split(";") if pd.notna(r["curve_mnemonics"]) else []
        uns = str(r["curve_units"]).split(";") if pd.notna(r["curve_units"]) else []
        fams = str(r["curve_families"]).split(";") if pd.notna(r["curve_families"]) else []
        for mn, un, fam in zip(mns, uns, fams):
            rows.append({"mnemonic": mn.strip(), "unit": un.strip(), "family": fam.strip()})

    cov = pd.DataFrame(rows)
    summary = (
        cov.groupby(["family", "mnemonic", "unit"])
        .size()
        .reset_index(name="count")
        .sort_values(["family", "count"], ascending=[True, False])
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    console.print(f"[green]✓[/green] Curve coverage → [cyan]{out}[/cyan] ({len(summary)} unique combos)")

    # Quick pressure summary
    pres = summary[summary["family"] == "pressure"]
    if not pres.empty:
        console.print("\n[bold]Pressure curves found:[/bold]")
        console.print(pres.to_string(index=False))
    else:
        console.print("[yellow]No pressure curves detected.[/yellow]")


if __name__ == "__main__":
    app()
