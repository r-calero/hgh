"""Top-level Typer CLI for the hghm package.

Entry point registered in pyproject.toml:
  hghm = "hghm.cli:app"

Commands
--------
  hghm heatmap          -- build a hierarchical heatmap from a workbook + taxonomy
  hghm analytics ...    -- temporal / persistence / delta analysis
  hghm wos merge        -- merge WoS split files
  hghm wos label        -- label merged file with taxonomy topics
  hghm wos indicators   -- compute yearly bibliometric indicators
  hghm wos build-wb     -- convert indicators output to EvolutionWorkbook Excel
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from hghm.analytics.cli import app as analytics_app
from hghm.io.wos.cli import app as wos_app

app = typer.Typer(help="hghm — Hierarchical Grid Heatmap toolkit.")
app.add_typer(analytics_app, name="analytics")
app.add_typer(wos_app, name="wos")


@app.command("heneh", help="Build a Hierarchical Ego-Network Evolution Heatmap from a workbook and taxonomy.")
def heatmap(
    excel: Path = typer.Option(..., help="Path to the evolution workbook (.xlsx)"),
    taxonomy: Path = typer.Option(..., help="Path to the taxonomy CSV"),
    output: Optional[Path] = typer.Option(None, help="Output HTML path (omit to display in browser)"),
    measure: str = typer.Option(..., help="production | impact | both"),
    normalization: str = typer.Option("coverage", help="Normalization mode"),
    title: Optional[str] = typer.Option(None, help="Figure title"),
    period_start: Optional[str] = typer.Option(None, help="First period to include"),
    period_end: Optional[str] = typer.Option(None, help="Last period to include"),
    leaf_level: str = typer.Option("micro", help="Leaf level in workbook data"),
    trace_level: str = typer.Option("macro", help="Top-level grouping column"),
    row_level: str = typer.Option("meso", help="Row-level grouping column"),
    auto_open: bool = typer.Option(False, help="Open HTML in browser after saving"),
) -> None:
    """Build a Hierarchical Ego-Network Evolution Heatmap from a workbook and taxonomy."""
    from hghm.main import build_grid_heatmap

    results = build_grid_heatmap(
        excel_path=excel,
        classification_csv=taxonomy,
        out_html=output,
        measure=measure,
        normalization=normalization,
        title=title,
        trace_level=trace_level,
        row_level=row_level,
        leaf_level_in_data=leaf_level,
        period_start=period_start,
        period_end=period_end,
        auto_open=auto_open,
        show=output is None,
    )

    for kind, value in results.items():
        if isinstance(value, Path):
            typer.echo(f"  saved [{kind}]: {value}")
