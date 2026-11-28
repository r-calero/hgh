"""Typer CLI commands for InCites Research Area exports."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from hgh.periods import trim_periods

app = typer.Typer(help="InCites Research Area export processing.")


@app.command("build")
def build(
    source: Path = typer.Option(..., help="InCites Research Area export CSV"),
    entity_label: str = typer.Option(..., help="Name of the entity this export was filtered to (e.g. BRICS)"),
    indicator: str = typer.Option(..., help="InCites column to visualize, e.g. 'Category Normalized Citation Impact'"),
    taxonomy: Path = typer.Option(..., help="Taxonomy CSV with macro,meso,micro columns"),
    ontology_level: str = typer.Option("meso", help="Level the export rows are aggregated at: macro | meso | micro"),
    normalization: str = typer.Option(
        "raw",
        help="Normalization mode (use 'raw' for already-normalized indicators like CNCI). "
             "'world_baseline' divides each year by the export's baseline row for the same "
             "indicator (see --baseline-name), so 1.0 = world level in every year. "
             "'period_share' divides each year by its total over all topics (share of the "
             "entity's output; for counts such as 'Web of Science Documents').",
    ),
    baseline_name: str = typer.Option(
        "Global Baseline",
        help="world_baseline only: reference row to divide by ('Global Baseline' or 'Baseline for All Items').",
    ),
    value_mode: str = typer.Option(
        "absolute",
        help=(
            "'absolute' (default): per-macro sequential colorscale, intensity = magnitude. "
            "'relative_log': shared red-blue scale centered on --relative-baseline (world "
            "average), for indicators already normalized against the world (e.g. CNCI). "
            "Macro identity is kept via a colored accent bar + label instead of cell color."
        ),
    ),
    relative_baseline: float = typer.Option(1.0, help="relative_log only: value that represents 'equal to the world' (1.0 for CNCI)"),
    relative_log_base: float = typer.Option(2.0, help="relative_log only: log base for the color mapping (2.0 = doublings/halvings read as equal steps)"),
    relative_percentile: float = typer.Option(5.0, help="relative_log only: color range is capped at the [p, 100-p] percentile of the actual log-ratios, not an arbitrary constant"),
    relative_baseline_label: str = typer.Option("world", help="relative_log only: name for the baseline shown on the colorbar (e.g. 'world', 'G7')"),
    title: Optional[str] = typer.Option(None, help="Figure title"),
    period_start: Optional[str] = typer.Option(None, help="First year to include"),
    period_end: Optional[str] = typer.Option(None, help="Last year to include"),
    zmin: Optional[float] = typer.Option(None, help="absolute mode only: colorscale floor (default: the minimum value actually in the data)"),
    zmax: Optional[float] = typer.Option(None, help="absolute mode only: colorscale ceiling (default: the maximum value actually in the data)"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output HTML path (omit to display in browser)"),
    auto_open: bool = typer.Option(False, help="Open HTML in browser after saving"),
    filter_zero_rows: bool = typer.Option(True, "--filter-zero-rows/--no-filter-zero-rows", help="Exclude rows that are all zero"),
    export_matrix: Optional[Path] = typer.Option(
        None, "--export-matrix", help="Also save the normalized evolution matrix (meso x year) as CSV, e.g. for `hgh analytics delta`"
    ),
    color_row_labels_by_macro: bool = typer.Option(
        False, "--color-row-labels-by-macro/--no-color-row-labels-by-macro",
        help="Tint each meso topic's row (tick) label with its macro area's color instead of the "
             "default black. Purely cosmetic -- does not affect cell colors or values.",
    ),
    pdf: bool = typer.Option(False, help="Also export a PDF alongside the HTML (same file stem). Requires -o/--output and `pip install hgh[export]`."),
    png: bool = typer.Option(False, help="Also export a PNG."),
    svg: bool = typer.Option(False, help="Also export an SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter', 'double-column'. Default: the figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Build a single-entity HGH straight from an InCites Research Area export."""
    import pandas as pd
    from hgh.io.export import build_static_export_cfg, export_figure
    from hgh.io.hierarchy import HierarchyIndex
    from hgh.io.incites.pipeline import load_incites_workbook
    from hgh.io.incites.reader import BASELINE_NAMES, load_incites_baseline
    from hgh.viz.figure import plot_hierarchical_heatmap

    world_baseline = normalization == "world_baseline"
    if normalization == "baseline":
        typer.echo("Error: use --normalization world_baseline (the reference values are read from the export).")
        raise typer.Exit(1)
    if world_baseline and baseline_name not in BASELINE_NAMES:
        typer.echo(f"Error: --baseline-name must be one of {sorted(BASELINE_NAMES)}.")
        raise typer.Exit(1)
    if ontology_level not in {"macro", "meso", "micro"}:
        typer.echo("Error: --ontology-level must be macro, meso, or micro.")
        raise typer.Exit(1)
    if value_mode not in {"absolute", "relative_log"}:
        typer.echo("Error: --value-mode must be absolute or relative_log.")
        raise typer.Exit(1)
    if (pdf or png or svg) and output is None:
        typer.echo("Error: --pdf/--png/--svg require -o/--output (static export needs a file stem to name from).")
        raise typer.Exit(1)

    hierarchy = HierarchyIndex.from_csv(str(taxonomy))
    classification_df = pd.read_csv(str(taxonomy))
    wb = load_incites_workbook(
        source, entity_label=entity_label, indicator=indicator,
        ontology_level=ontology_level, taxonomy=taxonomy,
    )

    baseline = (load_incites_baseline(source, indicator, baseline_name=baseline_name)
                if world_baseline else None)
    mat = wb.evolution_matrix(
        hierarchy=hierarchy,
        leaf_level_in_data=ontology_level,
        target_level=ontology_level,
        kind="production",
        normalization_mode="baseline" if world_baseline else normalization,
        baseline=baseline,
    )
    if world_baseline:
        typer.echo(f"  divided by '{baseline_name}' {indicator} per year (1.0 = world level)")
    mat = trim_periods(mat, period_start, period_end)

    if export_matrix is not None:
        export_matrix.parent.mkdir(parents=True, exist_ok=True)
        mat.to_csv(export_matrix)
        typer.echo(f"  saved matrix: {export_matrix}  shape={mat.shape}")

    fig_title = title or f"{entity_label} - {indicator} ({ontology_level})"
    figure_kwargs: dict = {}

    if value_mode == "absolute":
        data_zmin = float(mat.values.min()) if zmin is None else zmin
        data_zmax = float(mat.values.max()) if zmax is None else zmax
        typer.echo(f"  color range: {data_zmin:.4f} - {data_zmax:.4f} (actual data range)")
        figure_kwargs = {"zmin": data_zmin, "zmax": data_zmax}
    else:
        typer.echo(
            f"  color range: auto (percentile {relative_percentile:g}-{100 - relative_percentile:g} "
            f"of log{relative_log_base:g}(value / {relative_baseline:g}), symmetric around the "
            f"'{relative_baseline_label}' baseline)"
        )
    if color_row_labels_by_macro:
        figure_kwargs["color_row_labels_by_macro"] = True

    fig = plot_hierarchical_heatmap(
        evolution_matrix=mat,
        classification_df=classification_df,
        title=fig_title,
        macro_level="macro",
        meso_level=ontology_level,
        filter_zero_rows=filter_zero_rows,
        figure_kwargs=figure_kwargs,
        output_html=None,
        return_figure=True,
        value_mode=value_mode,
        relative_baseline=relative_baseline,
        relative_log_base=relative_log_base,
        relative_percentile=relative_percentile,
        relative_baseline_label=relative_baseline_label,
    )

    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)
    export_figure(fig, export_cfg, html_path=output, auto_open=auto_open, show=output is None)
    if output is not None:
        typer.echo(f"  saved: {output}")


@app.command("export-workbook")
def export_workbook(
    source: Path = typer.Option(..., help="InCites Research Area export CSV"),
    entity_label: str = typer.Option(..., help="Name of the entity this export was filtered to (e.g. BRICS)"),
    indicator: str = typer.Option(..., help="InCites column to carry into the workbook, e.g. 'Web of Science Documents'"),
    ontology_level: str = typer.Option("meso", help="Level the export rows are aggregated at: macro | meso | micro"),
    taxonomy: Optional[Path] = typer.Option(None, help="Taxonomy CSV to canonicalize topic labels against (recommended)"),
    output: Path = typer.Option(..., "-o", "--output", help="Output path (.xlsx or .csv)"),
    format: Optional[str] = typer.Option(None, help="Force 'xlsx' or 'csv' (default: inferred from --output suffix)"),
) -> None:
    """Convert an InCites export into an EvolutionWorkbook (Excel) or long-format CSV."""
    from hgh.io.incites.pipeline import load_incites_workbook

    fmt = (format or output.suffix.lstrip(".")).lower()
    if fmt not in {"xlsx", "csv"}:
        typer.echo("Error: --format (or --output suffix) must be xlsx or csv.")
        raise typer.Exit(1)

    wb = load_incites_workbook(
        source, entity_label=entity_label, indicator=indicator,
        ontology_level=ontology_level, taxonomy=taxonomy,
    )

    if fmt == "xlsx":
        wb.to_excel(output)
    else:
        wb.to_long_csv(output, focal_unit=entity_label)

    typer.echo(f"  saved: {output}")


@app.command("compare")
def compare(
    left: Path = typer.Option(..., help="InCites export CSV for the left entity"),
    right: Path = typer.Option(..., help="InCites export CSV for the right entity"),
    left_label: str = typer.Option(..., help="Name of the left entity (e.g. BRICS)"),
    right_label: str = typer.Option(..., help="Name of the right entity (e.g. G7)"),
    indicator: str = typer.Option(..., help="InCites column to visualize, e.g. 'Category Normalized Citation Impact'"),
    taxonomy: Path = typer.Option(..., help="Taxonomy CSV with macro,meso,micro columns"),
    ontology_level: str = typer.Option("meso", help="Level the export rows are aggregated at: macro | meso | micro"),
    normalization: str = typer.Option("raw", help="Normalization mode (use 'raw' for already-normalized indicators like CNCI)"),
    value_mode: str = typer.Option(
        "absolute",
        help=(
            "'absolute' (default): per-macro colorscale on each panel, as before. "
            "'relative_log': both panels and the delta share one red-blue scale over "
            "log(value/baseline), so the delta reads as 'left is Nx better/worse than right'."
        ),
    ),
    relative_baseline: float = typer.Option(1.0, help="relative_log only: value that represents 'equal to the world' (1.0 for CNCI)"),
    relative_log_base: float = typer.Option(2.0, help="relative_log only: log base for the color mapping"),
    relative_percentile: float = typer.Option(5.0, help="relative_log only: color range capped at the [p, 100-p] percentile of the actual log-ratios"),
    panel_zmin: Optional[float] = typer.Option(None, help="Manual colorscale floor for the left/right panels (must be given together with --panel-zmax). Default: auto-computed from the data."),
    panel_zmax: Optional[float] = typer.Option(None, help="Manual colorscale ceiling for the left/right panels (must be given together with --panel-zmin)."),
    delta_zmin: Optional[float] = typer.Option(None, help="Manual colorscale floor for the delta panel (must be given together with --delta-zmax). Default: auto-computed from the data."),
    delta_zmax: Optional[float] = typer.Option(None, help="Manual colorscale ceiling for the delta panel (must be given together with --delta-zmin)."),
    delta_symmetric_abs_max: bool = typer.Option(
        False, "--delta-symmetric-abs-max/--no-delta-symmetric-abs-max",
        help="raw/absolute mode only, ignored if --delta-zmin/--delta-zmax are given. Sets the delta "
             "colorscale to (-M, M) where M is the actual delta matrix's (left - right) largest absolute "
             "value, instead of the default bound (the largest raw indicator value seen in either entity). "
             "Still not outlier-resistant -- a single extreme small-sample topic will still stretch M.",
    ),
    panel_colorscale: Optional[str] = typer.Option(
        None,
        help="Force a single named Plotly colorscale (e.g. 'RdBu_r') onto both panels, replacing the "
             "default per-macro sequential palette. Has no effect in relative_log mode (already forces "
             "RdBu_r). Combine with --normalization raw --panel-zmin --panel-zmax for a linear, capped, "
             "shared diverging scale as an alternative to --value-mode relative_log.",
    ),
    color_row_labels_by_macro: bool = typer.Option(
        False, "--color-row-labels-by-macro/--no-color-row-labels-by-macro",
        help="Tint each meso topic's row (tick) label with its macro area's identity color instead "
             "of the default black -- the macro name annotation already gets this treatment "
             "automatically; this brings the row labels into parity with it. Most useful exactly "
             "when --panel-colorscale or a tight --panel-zmin/--panel-zmax has made the per-macro "
             "cell colors no longer distinguishable on their own.",
    ),
    macro_accent_strip: bool = typer.Option(
        False, "--macro-accent-strip/--no-macro-accent-strip",
        help="Add a narrow macro-identity accent strip left of the row labels (one solid color per "
             "macro block, same source as --color-row-labels-by-macro) -- the same visual as "
             "'hgh analytics delta --macro-accent-strip'.",
    ),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output HTML path (omit to display in browser)"),
    period_start: Optional[str] = typer.Option(None, help="First year to include"),
    period_end: Optional[str] = typer.Option(None, help="Last year to include"),
    auto_open: bool = typer.Option(False, help="Open HTML in browser after saving"),
    pdf: bool = typer.Option(False, help="Also export a PDF alongside the HTML (same file stem). Requires -o/--output and `pip install hgh[export]`."),
    png: bool = typer.Option(False, help="Also export a PNG."),
    svg: bool = typer.Option(False, help="Also export an SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter', 'double-column'. Default: the figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Build a two-entity HGH comparison (with delta panel) from two InCites exports."""
    from hgh.io.export import build_static_export_cfg
    from hgh.io.incites.pipeline import build_hgh_incites_comparison

    if ontology_level not in {"macro", "meso", "micro"}:
        typer.echo("Error: --ontology-level must be macro, meso, or micro.")
        raise typer.Exit(1)
    if value_mode not in {"absolute", "relative_log"}:
        typer.echo("Error: --value-mode must be absolute or relative_log.")
        raise typer.Exit(1)
    if (panel_zmin is None) != (panel_zmax is None):
        typer.echo("Error: --panel-zmin and --panel-zmax must be given together.")
        raise typer.Exit(1)
    if (delta_zmin is None) != (delta_zmax is None):
        typer.echo("Error: --delta-zmin and --delta-zmax must be given together.")
        raise typer.Exit(1)
    if (pdf or png or svg) and output is None:
        typer.echo("Error: --pdf/--png/--svg require -o/--output (static export needs a file stem to name from).")
        raise typer.Exit(1)

    panel_range = (panel_zmin, panel_zmax) if panel_zmin is not None else None
    delta_range = (delta_zmin, delta_zmax) if delta_zmin is not None else None
    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)

    build_hgh_incites_comparison(
        left_path=left,
        right_path=right,
        left_label=left_label,
        right_label=right_label,
        indicator=indicator,
        taxonomy=taxonomy,
        ontology_level=ontology_level,
        normalization=normalization,
        value_mode=value_mode,
        relative_baseline=relative_baseline,
        relative_log_base=relative_log_base,
        relative_percentile=relative_percentile,
        panel_range=panel_range,
        delta_range=delta_range,
        delta_symmetric_abs_max=delta_symmetric_abs_max,
        panel_colorscale_override=panel_colorscale,
        color_row_labels_by_macro=color_row_labels_by_macro,
        macro_accent_strip=macro_accent_strip,
        period_start=period_start,
        period_end=period_end,
        out_html=output,
        export=export_cfg,
        auto_open=auto_open,
        show=output is None,
    )

    if output is not None:
        typer.echo(f"  saved: {output}")


@app.command("evolution-trend")
def evolution_trend_cmd(
    left: Path = typer.Option(..., help="InCites export CSV for the left entity"),
    right: Path = typer.Option(..., help="InCites export CSV for the right entity"),
    left_label: str = typer.Option(..., help="Name of the left entity (e.g. BRICS)"),
    right_label: str = typer.Option(..., help="Name of the right entity (e.g. G7)"),
    indicator: str = typer.Option(..., help="InCites column to aggregate, e.g. 'Web of Science Documents'"),
    taxonomy: Path = typer.Option(..., help="Taxonomy CSV with macro,meso,micro columns"),
    ontology_level: str = typer.Option("meso", help="Level the export rows are aggregated at: macro | meso | micro"),
    agg: str = typer.Option(
        ...,
        help=(
            "'sum': add the indicator across topics -- use for count-like indicators "
            "(e.g. 'Web of Science Documents'), where the ratio column is meaningful. "
            "'mean': average the indicator across topics -- use for indicators that are "
            "already a percentage or ratio (e.g. CNCI, '% Documents in Top 10%'), where "
            "the delta column is meaningful."
        ),
    ),
    period_start: Optional[str] = typer.Option(None, help="First year to include"),
    period_end: Optional[str] = typer.Option(None, help="Last year to include"),
    output: Path = typer.Option(..., "-o", "--output", help="Output CSV path (period, both entities, ratio, delta)"),
    plot: Optional[Path] = typer.Option(None, help="Also save an HTML line chart to this path"),
    plot_mode: str = typer.Option("ratio", help="Which column to plot: 'ratio' or 'delta' (see --agg)"),
    pdf: bool = typer.Option(False, help="With --plot, also export a PDF alongside the HTML (same file stem)."),
    png: bool = typer.Option(False, help="With --plot, also export a PNG."),
    svg: bool = typer.Option(False, help="With --plot, also export an SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter'. Default: the figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Collapse one indicator's topic x year matrix to a single aggregate series
    per entity (sum or mean across topics) and compare the two entities year by
    year -- e.g. total production or mean CNCI, BRICS vs G7, as one trend line."""
    from hgh.io.incites.pipeline import evolution_trend
    from hgh.io.export import build_static_export_cfg, export_figure

    if ontology_level not in {"macro", "meso", "micro"}:
        typer.echo("Error: --ontology-level must be macro, meso, or micro.")
        raise typer.Exit(1)
    if agg not in {"sum", "mean"}:
        typer.echo("Error: --agg must be sum or mean.")
        raise typer.Exit(1)
    if plot_mode not in {"ratio", "delta"}:
        typer.echo("Error: --plot-mode must be ratio or delta.")
        raise typer.Exit(1)
    if (pdf or png or svg) and plot is None:
        typer.echo("Error: --pdf/--png/--svg require --plot (static export needs a file stem to name from).")
        raise typer.Exit(1)

    df = evolution_trend(
        left_path=left, right_path=right,
        left_label=left_label, right_label=right_label,
        indicator=indicator, taxonomy=taxonomy,
        ontology_level=ontology_level, agg=agg,
        period_start=period_start, period_end=period_end,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    typer.echo(f"  saved: {output}  ({len(df)} periods)")

    if plot is not None:
        from hgh.analytics.delta import plot_evolution_trend
        plot.parent.mkdir(parents=True, exist_ok=True)
        fig = plot_evolution_trend(df, left_label, right_label, mode=plot_mode, output_path=plot)
        typer.echo(f"  saved: {plot}")
        export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)
        if export_cfg:
            export_figure(fig, export_cfg, html_path=plot, auto_open=False, show=False)
