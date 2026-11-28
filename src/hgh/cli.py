"""Top-level Typer CLI for the hgh package.

Entry point registered in pyproject.toml:
  hgh = "hgh.cli:app"

Commands
--------
  hgh heneh            -- build a single HGH from a workbook + taxonomy
  hgh heneh-compare    -- compare N HGHs side-by-side
  hgh analytics ...    -- temporal / persistence / delta analysis
  hgh wos merge        -- merge WoS split files
  hgh wos label        -- label merged file with taxonomy topics
  hgh wos indicators   -- compute yearly bibliometric indicators
  hgh wos build-wb     -- convert indicators output to EvolutionWorkbook Excel
  hgh incites build            -- single-entity HGH straight from an InCites export
  hgh incites export-workbook  -- convert an InCites export into an EvolutionWorkbook (xlsx/csv)
  hgh incites compare          -- compare two InCites Research Area exports with a delta panel
  hgh incites evolution-trend  -- collapse one indicator across topics into a single BRICS-vs-G7 trend line
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console

from hgh.analytics.cli import app as analytics_app
from hgh.periods import trim_periods
from hgh.io.wos.cli import app as wos_app
from hgh.io.incites.cli import app as incites_app

_console = Console()

app = typer.Typer(help="hgh  -  Hierarchical Grid Heatmap toolkit.")
app.add_typer(analytics_app, name="analytics")
app.add_typer(wos_app, name="wos")
app.add_typer(incites_app, name="incites")


@app.command("heneh")
def heatmap(
    excel: Path = typer.Option(..., help="Path to the evolution workbook (.xlsx)"),
    taxonomy: Path = typer.Option(..., help="Path to the taxonomy CSV"),
    output: Optional[Path] = typer.Option(None, help="Output HTML path (omit to display in browser)"),
    measure: str = typer.Option(..., help="production | impact | both"),
    normalization: str = typer.Option("coverage", help="Normalization mode: coverage, max_row, max_observed_row, period_max, period_share, impacted_max_row, hill, raw, relative_log"),
    title: Optional[str] = typer.Option(None, help="Figure title"),
    period_start: Optional[str] = typer.Option(None, help="First period to include"),
    period_end: Optional[str] = typer.Option(None, help="Last period to include"),
    leaf_level: str = typer.Option("micro", help="Leaf level in workbook data"),
    trace_level: str = typer.Option("macro", help="Top-level grouping column"),
    row_level: str = typer.Option("meso", help="Row-level grouping column"),
    auto_open: bool = typer.Option(False, help="Open HTML in browser after saving"),
    filter_zero_rows: bool = typer.Option(True, "--filter-zero-rows/--no-filter-zero-rows", help="Exclude rows that are all zero"),
    pdf: bool = typer.Option(False, help="Also export a PDF alongside the HTML (same file stem). Requires -o/--output and `pip install hgh[export]`."),
    png: bool = typer.Option(False, help="Also export a PNG."),
    svg: bool = typer.Option(False, help="Also export an SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter', 'double-column'. Default: the figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Build a Hierarchical Ego-Network Evolution Heatmap from a workbook and taxonomy."""
    import pandas as pd
    from hgh.io.workbook import EvolutionWorkbook
    from hgh.io.hierarchy import HierarchyIndex
    from hgh.io.export import build_static_export_cfg, export_figure
    from hgh.viz.figure import plot_hierarchical_heatmap

    measure_clean = measure.strip().lower()
    if measure_clean not in {"production", "impact", "both"}:
        typer.echo("Error: --measure must be production, impact, or both.")
        raise typer.Exit(1)
    if (pdf or png or svg) and output is None:
        typer.echo("Error: --pdf/--png/--svg require -o/--output (static export needs a file stem to name from).")
        raise typer.Exit(1)
    kinds = ["production", "impact"] if measure_clean == "both" else [measure_clean]
    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)

    with _console.status("Loading workbook and taxonomy..."):
        hierarchy = HierarchyIndex.from_csv(str(taxonomy))
        classification_df = pd.read_csv(str(taxonomy))
        wb = EvolutionWorkbook(str(excel))

    for kind in kinds:
        with _console.status(f"Computing {kind} matrix..."):
            mat = wb.evolution_matrix(
                hierarchy=hierarchy,
                leaf_level_in_data=leaf_level,
                target_level=row_level,
                kind=kind,
                normalization_mode=normalization,
            )
            mat = trim_periods(mat, period_start, period_end)

        fig_title = title or f"{kind.title()} Evolution ({normalization})"
        out = None
        if output is not None:
            out = output if measure_clean != "both" else output.with_name(
                f"{output.stem}_{kind}{output.suffix}"
            )

        with _console.status(f"Rendering {kind} heatmap..."):
            fig = plot_hierarchical_heatmap(
                evolution_matrix=mat,
                classification_df=classification_df,
                title=fig_title,
                macro_level=trace_level,
                meso_level=row_level,
                filter_zero_rows=filter_zero_rows,
                output_html=None,
                return_figure=True,
            )
        export_figure(fig, export_cfg, html_path=out, auto_open=auto_open, show=out is None)
        if out is not None:
            typer.echo(f"  saved [{kind}]: {out}")


@app.command("heneh-compare")
def heatmap_compare(
    source: List[str] = typer.Option(..., "--source", "-s",
                                     help="Workbook .xlsx path (repeat for each corpus)"),
    label: List[str] = typer.Option(..., "--label", "-l",
                                    help="Display name for each corpus (same order as --source)"),
    taxonomy: Path = typer.Option(..., help="Path to the taxonomy CSV"),
    output: Optional[Path] = typer.Option(None, "-o", "--output",
                                          help="Output HTML path (omit to display in browser)"),
    measure: str = typer.Option("impact", help="production | impact"),
    normalization: str = typer.Option("coverage", help="Normalization mode: coverage, max_row, max_observed_row, period_max, period_share, impacted_max_row, hill, raw, relative_log"),
    title: Optional[str] = typer.Option(None, help="Figure title"),
    period_start: Optional[str] = typer.Option(None, help="First period to include"),
    period_end: Optional[str] = typer.Option(None, help="Last period to include"),
    leaf_level: str = typer.Option("micro", help="Leaf level in workbook data"),
    trace_level: str = typer.Option("macro", help="Top-level grouping column"),
    row_level: str = typer.Option("meso", help="Row-level grouping column"),
    align_periods: bool = typer.Option(False, "--align-periods/--no-align-periods",
                                       help="Trim all matrices to common periods"),
    filter_zero_rows: bool = typer.Option(True, "--filter-zero-rows/--no-filter-zero-rows",
                                          help="Exclude rows that are all zero"),
    auto_open: bool = typer.Option(False, help="Open HTML in browser after saving"),
    pdf: bool = typer.Option(False, help="Also export a PDF alongside the HTML (same file stem). Requires -o/--output and `pip install hgh[export]`."),
    png: bool = typer.Option(False, help="Also export a PNG."),
    svg: bool = typer.Option(False, help="Also export an SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter', 'double-column'. Default: the figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Compare N Hierarchical Ego-Network Evolution Heatmaps side-by-side."""
    import pandas as pd
    from hgh.io.workbook import EvolutionWorkbook
    from hgh.io.hierarchy import HierarchyIndex
    from hgh.io.export import build_static_export_cfg, export_figure
    from hgh.viz.figure import plot_hierarchical_heatmap_comparison

    if len(source) != len(label):
        typer.echo(f"Error: {len(source)} --source(s) but {len(label)} --label(s). They must match.")
        raise typer.Exit(1)
    if len(source) < 2:
        typer.echo("Error: provide at least 2 --source workbooks to compare.")
        raise typer.Exit(1)
    if (pdf or png or svg) and output is None:
        typer.echo("Error: --pdf/--png/--svg require -o/--output (static export needs a file stem to name from).")
        raise typer.Exit(1)

    measure_clean = measure.strip().lower()
    if measure_clean not in {"production", "impact"}:
        typer.echo("Error: --measure must be production or impact (not both) for comparison.")
        raise typer.Exit(1)

    with _console.status("Loading taxonomy..."):
        hierarchy = HierarchyIndex.from_csv(str(taxonomy))
        classification_df = pd.read_csv(str(taxonomy))

    matrices = []
    for wb_path, lbl in zip(source, label):
        with _console.status(f"Computing matrix [{lbl}]..."):
            wb = EvolutionWorkbook(wb_path)
            mat = wb.evolution_matrix(
                hierarchy=hierarchy,
                leaf_level_in_data=leaf_level,
                target_level=row_level,
                kind=measure_clean,
                normalization_mode=normalization,
            )
            mat = trim_periods(mat, period_start, period_end)
            matrices.append(mat)
        typer.echo(f"  [{lbl}] {mat.shape[0]} topics x {mat.shape[1]} periods")

    fig_title = title or f"{measure_clean.title()} Evolution  -  Comparison ({normalization})"

    with _console.status("Rendering comparison heatmap..."):
        fig = plot_hierarchical_heatmap_comparison(
            evolution_matrices=matrices,
            ct_labels=list(label),
            classification_df=classification_df,
            title=fig_title,
            macro_level=trace_level,
            meso_level=row_level,
            filter_zero_rows=filter_zero_rows,
            align_periods=align_periods,
            output_html=None,
            return_figure=True,
        )

    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)
    export_figure(fig, export_cfg, html_path=output, auto_open=auto_open, show=output is None)
    if output is not None:
        typer.echo(f"  saved: {output}")
