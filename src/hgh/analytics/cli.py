"""Typer CLI commands for hgh analytics submodules."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer

app = typer.Typer(help="Analytics commands: temporal, persistence, and delta analysis.")


@app.command("temporal")
def temporal(
    matrix: Path = typer.Option(..., help="Path to CT matrix CSV"),
    label: str = typer.Option("CT", help="CT label"),
    output: Path = typer.Option(Path("temporal_results"), help="Output directory"),
    threshold: float = typer.Option(0.05, help="Active threshold"),
    pivot_threshold: float = typer.Option(20.0, help="Pivot threshold %"),
    wave_min: int = typer.Option(3, help="Min entries for wave"),
    trend_threshold: float = typer.Option(
        0.005, help="Slope beyond which a row is labelled increasing/decreasing. "
                    "Matrix units per period in absolute mode; % of the row mean per period in relative mode."),
    trend_mode: str = typer.Option("absolute", help="absolute | relative (see --trend-threshold)"),
    pdf: bool = typer.Option(False, help="Also export every figure this command produces as PDF (same file stem as its HTML)."),
    png: bool = typer.Option(False, help="Also export every figure as PNG."),
    svg: bool = typer.Option(False, help="Also export every figure as SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter'. Applies to all figures from this run. Default: each figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Temporal dynamics analysis for a CT evolution matrix."""
    import pandas as pd
    from hgh.analytics.temporal import (
        TemporalDynamicsAnalyzer,
        plot_pivot_years,
        plot_trend_distribution,
    )
    from hgh.io.export import build_static_export_cfg, export_figure

    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)

    def _export(fig, html_path: Path) -> None:
        if export_cfg:
            export_figure(fig, export_cfg, html_path=html_path, auto_open=False, show=False)

    output.mkdir(parents=True, exist_ok=True)

    typer.echo("=" * 70)
    typer.echo("TEMPORAL DYNAMICS ANALYSIS")
    typer.echo("=" * 70)

    mat = pd.read_csv(matrix, index_col=0)
    typer.echo(f"  Loaded: {mat.shape[0]} rows x {mat.shape[1]} periods")

    analyzer = TemporalDynamicsAnalyzer(
        mat,
        ct_label=label,
        active_threshold=threshold,
        pivot_threshold_pct=pivot_threshold,
        wave_min_entries=wave_min,
        trend_threshold=trend_threshold,
        trend_mode=trend_mode,
    )

    metrics = analyzer.aggregate_metrics()
    typer.echo(f"  Expansion pivots: {metrics['pivot_years_expansion']}")
    typer.echo(f"  Contraction pivots: {metrics['pivot_years_contraction']}")
    typer.echo(f"  Adoption waves: {metrics['adoption_waves']}")
    typer.echo(f"  Initial -> Final active: {metrics['initial_active_count']} -> {metrics['final_active_count']}")

    pivots = analyzer.detect_pivot_years()
    pivots.to_csv(output / "pivot_years.csv", index=False)
    typer.echo(f"  saved: {output / 'pivot_years.csv'}")

    waves = analyzer.detect_adoption_waves()
    waves.to_csv(output / "adoption_waves.csv", index=False)
    typer.echo(f"  saved: {output / 'adoption_waves.csv'}")

    trends = analyzer.compute_trends()
    trends.to_csv(output / "trends.csv", index=False)
    typer.echo(f"  saved: {output / 'trends.csv'}")

    timeline = analyzer.activity_timeline()
    timeline.to_csv(output / "activity_timeline.csv", index=False)
    typer.echo(f"  saved: {output / 'activity_timeline.csv'}")

    growth = analyzer.growth_rates()
    growth.to_csv(output / "growth_rates.csv", index=False)
    typer.echo(f"  saved: {output / 'growth_rates.csv'}")

    pd.DataFrame([metrics]).to_csv(output / "aggregate_metrics.csv", index=False)
    typer.echo(f"  saved: {output / 'aggregate_metrics.csv'}")

    fig = plot_pivot_years(pivots, label, output / "pivot_years.html")
    typer.echo(f"  saved: {output / 'pivot_years.html'}")
    _export(fig, output / "pivot_years.html")

    fig = plot_trend_distribution(trends, label, output / "trend_distribution.html")
    typer.echo(f"  saved: {output / 'trend_distribution.html'}")
    _export(fig, output / "trend_distribution.html")

    typer.echo("=" * 70)
    typer.echo("DONE")
    typer.echo("=" * 70)


@app.command("persist")
def persist(
    matrix: Path = typer.Option(..., help="Path to CT matrix CSV"),
    label: str = typer.Option("CT", help="CT label"),
    output: Path = typer.Option(Path("persistence_results"), help="Output directory"),
    threshold: float = typer.Option(0.05, help="Active threshold"),
    core_threshold: float = typer.Option(0.5, help="Core persistence threshold"),
    band_min_length: int = typer.Option(5, help="Minimum band length"),
    pdf: bool = typer.Option(False, help="Also export every figure this command produces as PDF (same file stem as its HTML)."),
    png: bool = typer.Option(False, help="Also export every figure as PNG."),
    svg: bool = typer.Option(False, help="Also export every figure as SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter'. Applies to all figures from this run. Default: each figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Persistence analysis for a CT evolution matrix."""
    import pandas as pd
    from hgh.analytics.persistence import (
        PersistenceAnalyzer,
        plot_classification_pie,
        plot_persistence_bands,
    )
    from hgh.io.export import build_static_export_cfg, export_figure

    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)

    def _export(fig, html_path: Path) -> None:
        if export_cfg:
            export_figure(fig, export_cfg, html_path=html_path, auto_open=False, show=False)

    output.mkdir(parents=True, exist_ok=True)

    typer.echo("=" * 70)
    typer.echo("PERSISTENCE ANALYSIS")
    typer.echo("=" * 70)

    mat = pd.read_csv(matrix, index_col=0)
    typer.echo(f"  Loaded: {mat.shape[0]} rows x {mat.shape[1]} periods")

    analyzer = PersistenceAnalyzer(
        mat,
        ct_label=label,
        active_threshold=threshold,
        core_persistence_threshold=core_threshold,
        band_min_length=band_min_length,
    )

    metrics = analyzer.aggregate_metrics()
    typer.echo(f"  Active mesos: {metrics['active_mesos']} / {metrics['total_mesos']}")
    typer.echo(f"  Core: {metrics['core_mesos']}  Emerging: {metrics['emerging_mesos']}  Sporadic: {metrics['sporadic_mesos']}")

    profiles = analyzer.compute_profiles()
    profiles.to_csv(output / "persistence_profiles.csv", index=False)
    typer.echo(f"  saved: {output / 'persistence_profiles.csv'}")

    bands = analyzer.detect_bands()
    bands.to_csv(output / "detected_bands.csv", index=False)
    typer.echo(f"  saved: {output / 'detected_bands.csv'}")

    summary = analyzer.classification_summary()
    summary.to_csv(output / "classification_summary.csv", index=False)
    typer.echo(f"  saved: {output / 'classification_summary.csv'}")

    pd.DataFrame([metrics]).to_csv(output / "aggregate_metrics.csv", index=False)
    typer.echo(f"  saved: {output / 'aggregate_metrics.csv'}")

    fig = plot_persistence_bands(bands, label, output / "persistence_bands.html")
    typer.echo(f"  saved: {output / 'persistence_bands.html'}")
    _export(fig, output / "persistence_bands.html")

    fig = plot_classification_pie(summary, label, output / "classification_pie.html")
    typer.echo(f"  saved: {output / 'classification_pie.html'}")
    _export(fig, output / "classification_pie.html")

    typer.echo("=" * 70)
    typer.echo("DONE")
    typer.echo("=" * 70)


@app.command("delta")
def delta(
    ct1: Path = typer.Option(..., help="Path to CT1 matrix CSV"),
    ct2: Path = typer.Option(..., help="Path to CT2 matrix CSV"),
    ct1_label: str = typer.Option("CT1", help="Label for CT1"),
    ct2_label: str = typer.Option("CT2", help="Label for CT2"),
    taxonomy: Optional[Path] = typer.Option(None, help="Path to taxonomy CSV (for macro analysis)"),
    macro_col: str = typer.Option("macro", help="Macro column name in taxonomy"),
    meso_col: str = typer.Option("meso", help="Meso column name in taxonomy"),
    output: Path = typer.Option(Path("delta_results"), help="Output directory"),
    threshold: float = typer.Option(0.01, help="Tie threshold"),
    by_macro_trend: bool = typer.Option(
        False, "--by-macro-trend/--no-by-macro-trend",
        help="Also save dominance_by_macro_period.csv and delta_trend_by_macro.html "
             "(mean delta per macro area over time, overlaid on the overall trend). "
             "Requires --taxonomy. Off by default; existing outputs are unchanged either way.",
    ),
    tab10_colors: bool = typer.Option(
        False, "--tab10-colors/--no-tab10-colors",
        help="Only relevant with --by-macro-trend. Default (off) colors each macro "
             "line from the same colorscale family the HGH heatmaps use for it, "
             "tuned to stay distinguishable across all 10. Pass --tab10-colors for "
             "the flatly-categorical tab10 palette instead -- separates the 10 lines "
             "more strongly, at the cost of matching nothing else in the toolkit.",
    ),
    color_row_labels_by_macro: bool = typer.Option(
        False, "--color-row-labels-by-macro/--no-color-row-labels-by-macro",
        help="Build delta_heatmap.html and dominance_map.html as one stacked block per "
             "macro area (same as 'hgh incites build/compare') instead of one heatmap "
             "sharing a single y-axis for all rows, so each macro's row labels can be "
             "tinted with its true identity color. Requires --taxonomy. Off by default; "
             "existing outputs are unchanged either way.",
    ),
    gap_trends: bool = typer.Option(
        False, "--gap-trends/--no-gap-trends",
        help="Also save gap_trends.csv: per meso, the linear trend of the CT1 - CT2 gap and whether "
             "it is converging, overtaking or diverging, plus periods led by each CT. Off by default.",
    ),
    gap_trend_threshold: float = typer.Option(
        0.005, help="With --gap-trends: gap slope (matrix units per period) beyond which gap_direction "
                    "is increasing/decreasing."),
    gap_window: int = typer.Option(
        5, help="With --gap-trends: number of first/last periods averaged into gap_first_window / gap_last_window."),
    pdf: bool = typer.Option(False, help="Also export every figure this command produces as PDF (same file stem as its HTML)."),
    png: bool = typer.Option(False, help="Also export every figure as PNG."),
    svg: bool = typer.Option(False, help="Also export every figure as SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter'. Applies to all figures from this run. Default: each figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Delta analysis between two CT evolution matrices."""
    import pandas as pd
    from hgh.analytics.delta import DeltaAnalyzer, plot_delta_heatmap, plot_dominance_map, plot_delta_trend
    from hgh.io.export import build_static_export_cfg, export_figure

    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)

    def _export(fig, html_path: Path) -> None:
        if export_cfg:
            export_figure(fig, export_cfg, html_path=html_path, auto_open=False, show=False)

    output.mkdir(parents=True, exist_ok=True)

    typer.echo("=" * 70)
    typer.echo("DELTA ANALYSIS")
    typer.echo("=" * 70)

    mat1 = pd.read_csv(ct1, index_col=0)
    mat2 = pd.read_csv(ct2, index_col=0)
    typer.echo(f"  CT1: {mat1.shape}  CT2: {mat2.shape}")

    analyzer = DeltaAnalyzer(mat1, mat2, ct1_label, ct2_label, threshold)
    stats = analyzer.summary_stats()
    typer.echo(f"  {ct1_label} leads: {stats[f'{ct1_label}_leads_pct']:.1f}%  {ct2_label} leads: {stats[f'{ct2_label}_leads_pct']:.1f}%")
    typer.echo(f"  Mean delta: {stats['mean_delta']:+.4f}")

    analyzer.delta.to_csv(output / "delta_matrix.csv")
    typer.echo(f"  saved: {output / 'delta_matrix.csv'}")

    analyzer.dominance.to_csv(output / "dominance_matrix.csv")
    typer.echo(f"  saved: {output / 'dominance_matrix.csv'}")

    by_period = analyzer.dominance_by_period()
    by_period.to_csv(output / "dominance_by_period.csv", index=False)
    analyzer.dominance_by_meso().to_csv(output / "dominance_by_meso.csv", index=False)
    analyzer.top_differences(100).to_csv(output / "top_differences.csv", index=False)
    analyzer.to_long_format().to_csv(output / "comparison_long.csv", index=False)

    if gap_trends:
        gt = analyzer.gap_trends(trend_threshold=gap_trend_threshold, window=gap_window)
        gt.to_csv(output / "gap_trends.csv", index=False)
        counts = gt["convergence"].value_counts()
        typer.echo(f"  gap trends: converging {counts.get('converging', 0)}, "
                   f"overtaking {counts.get('overtaking', 0)}, diverging {counts.get('diverging', 0)}")
        typer.echo(f"  saved: {output / 'gap_trends.csv'}")

    by_macro_period_df = None
    if taxonomy is not None:
        tax_df = pd.read_csv(taxonomy)
        analyzer.dominance_by_macro(tax_df, macro_col, meso_col).to_csv(
            output / "dominance_by_macro.csv", index=False
        )
        typer.echo(f"  saved: {output / 'dominance_by_macro.csv'}")

        if by_macro_trend:
            by_macro_period_df = analyzer.dominance_by_macro_period(tax_df, macro_col, meso_col)
            by_macro_period_df.to_csv(output / "dominance_by_macro_period.csv", index=False)
            typer.echo(f"  saved: {output / 'dominance_by_macro_period.csv'}")
    elif by_macro_trend:
        typer.echo("  --by-macro-trend requires --taxonomy; skipping the by-macro trend outputs.")

    if color_row_labels_by_macro and taxonomy is None:
        typer.echo("  --color-row-labels-by-macro requires --taxonomy; skipping it.")
    row_label_taxonomy = tax_df if (color_row_labels_by_macro and taxonomy is not None) else None

    fig = plot_delta_heatmap(
        analyzer.delta, ct1_label, ct2_label, output / "delta_heatmap.html",
        taxonomy=row_label_taxonomy, macro_col=macro_col, meso_col=meso_col,
    )
    typer.echo(f"  saved: {output / 'delta_heatmap.html'}")
    _export(fig, output / "delta_heatmap.html")

    fig = plot_dominance_map(
        analyzer.dominance, ct1_label, ct2_label, output / "dominance_map.html",
        taxonomy=row_label_taxonomy, macro_col=macro_col, meso_col=meso_col,
    )
    typer.echo(f"  saved: {output / 'dominance_map.html'}")
    _export(fig, output / "dominance_map.html")

    fig = plot_delta_trend(by_period, ct1_label, ct2_label, output / "delta_trend.html")
    typer.echo(f"  saved: {output / 'delta_trend.html'}")
    _export(fig, output / "delta_trend.html")

    if by_macro_period_df is not None:
        fig = plot_delta_trend(
            by_period, ct1_label, ct2_label, output / "delta_trend_by_macro.html",
            by_macro=by_macro_period_df, use_tab10=tab10_colors,
        )
        typer.echo(f"  saved: {output / 'delta_trend_by_macro.html'}")
        _export(fig, output / "delta_trend_by_macro.html")

    typer.echo("=" * 70)
    typer.echo("DONE")
    typer.echo("=" * 70)


@app.command("compare")
def compare(
    source: List[str] = typer.Option(..., "--source", "-s",
                                     help="Workbook .xlsx path (repeat for each corpus)"),
    label: List[str] = typer.Option(..., "--label", "-l",
                                    help="Display name for each corpus (same order as --source)"),
    taxonomy: Path = typer.Option(..., "--taxonomy", help="Taxonomy CSV"),
    measure: str = typer.Option("impact", "--measure", help="production | impact"),
    output: Path = typer.Option(Path("compare_results"), "-o", "--output",
                                help="Output directory"),
    normalization: str = typer.Option("coverage", help="Normalization mode: coverage, max_row, max_observed_row, period_max, period_share, impacted_max_row, hill, raw, relative_log"),
    leaf_level: str = typer.Option("micro", help="Leaf level in workbook data"),
    row_level: str = typer.Option("meso", help="Row-level grouping column"),
    threshold: float = typer.Option(0.05, help="Active threshold"),
    core_threshold: float = typer.Option(0.5, help="Core persistence threshold"),
    trend_threshold: float = typer.Option(
        0.005, help="Slope beyond which a topic is labelled increasing/decreasing. "
                    "Matrix units per period in absolute mode; % of the row mean per period in relative mode."),
    trend_mode: str = typer.Option("absolute", help="absolute | relative (see --trend-threshold)"),
    pdf: bool = typer.Option(False, help="Also export every figure this command produces as PDF (same file stem as its HTML)."),
    png: bool = typer.Option(False, help="Also export every figure as PNG."),
    svg: bool = typer.Option(False, help="Also export every figure as SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter'. Applies to all figures from this run. Default: each figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Compare persistence and temporal dynamics across N corpora from their workbooks."""
    import pandas as pd
    import plotly.graph_objects as go
    import plotly.colors as pc
    from rich.console import Console
    from hgh.io.workbook import EvolutionWorkbook
    from hgh.io.hierarchy import HierarchyIndex
    from hgh.io.export import build_static_export_cfg, export_figure
    from hgh.analytics.persistence import PersistenceAnalyzer
    from hgh.analytics.temporal import TemporalDynamicsAnalyzer

    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)

    if len(source) != len(label):
        typer.echo(f"Error: {len(source)} --source(s) but {len(label)} --label(s). They must match.")
        raise typer.Exit(1)
    if len(source) < 2:
        typer.echo("Error: provide at least 2 --source workbooks to compare.")
        raise typer.Exit(1)

    console = Console()
    output.mkdir(parents=True, exist_ok=True)
    palette = pc.qualitative.Plotly

    with console.status("Loading taxonomy..."):
        hierarchy = HierarchyIndex.from_csv(str(taxonomy))

    persist_frames: list[pd.DataFrame] = []
    metrics_rows: list[dict] = []
    trends_frames: list[pd.DataFrame] = []

    for wb_path, lbl in zip(source, label):
        with console.status(f"Processing [{lbl}]..."):
            wb = EvolutionWorkbook(wb_path)
            mat = wb.evolution_matrix(
                hierarchy=hierarchy,
                leaf_level_in_data=leaf_level,
                target_level=row_level,
                kind=measure,
                normalization_mode=normalization,
            )

            p_analyzer = PersistenceAnalyzer(
                mat,
                ct_label=lbl,
                active_threshold=threshold,
                core_persistence_threshold=core_threshold,
            )
            summary = p_analyzer.classification_summary().copy()
            summary["corpus"] = lbl
            persist_frames.append(summary)

            p_metrics = p_analyzer.aggregate_metrics()

            t_analyzer = TemporalDynamicsAnalyzer(
                mat,
                ct_label=lbl,
                active_threshold=threshold,
                trend_threshold=trend_threshold,
                trend_mode=trend_mode,
            )
            t_metrics = t_analyzer.aggregate_metrics()

            metrics_rows.append({"corpus": lbl, **p_metrics, **t_metrics})

            trends = t_analyzer.compute_trends().copy()
            trends["corpus"] = lbl
            trends_frames.append(trends)

        typer.echo(f"  [{lbl}] processed: {mat.shape[0]} topics x {mat.shape[1]} periods")

    # -- Consolidated CSVs -----------------------------------------------------
    all_persist = pd.concat(persist_frames, ignore_index=True)
    all_persist.to_csv(output / "comparison_persist.csv", index=False)
    typer.echo(f"  saved: {output / 'comparison_persist.csv'}")

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(output / "comparison_metrics.csv", index=False)
    typer.echo(f"  saved: {output / 'comparison_metrics.csv'}")

    all_trends = pd.concat(trends_frames, ignore_index=True)
    all_trends.to_csv(output / "comparison_trends.csv", index=False)
    typer.echo(f"  saved: {output / 'comparison_trends.csv'}")

    # Pivot: classification x corpus (percentage)
    pivot = all_persist.pivot_table(
        index="classification", columns="corpus",
        values="percentage", fill_value=0,
    ).reindex(columns=label, fill_value=0)
    pivot.to_csv(output / "comparison_persist_pivot.csv")
    typer.echo(f"  saved: {output / 'comparison_persist_pivot.csv'}")

    # -- Chart 1: Persistence classification  -  grouped bar ---------------------
    CLASS_ORDER = ["core", "emerging", "declining", "sporadic", "inactive"]
    fig1 = go.Figure()
    for i, lbl in enumerate(label):
        color = palette[i % len(palette)]
        col_data = pivot.get(lbl, pd.Series(dtype=float))
        fig1.add_trace(go.Bar(
            name=lbl,
            x=CLASS_ORDER,
            y=[float(col_data.get(c, 0)) for c in CLASS_ORDER],
            marker_color=color,
            hovertemplate=f"{lbl}  -  %{{x}}: %{{y:.1f}}%<extra></extra>",
        ))
    fig1.update_layout(
        title="Persistence Classification  -  Comparison",
        barmode="group",
        xaxis_title="Classification",
        yaxis_title="% of meso topics",
        legend=dict(orientation="h", y=1.08, x=0),
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=420,
    )
    fig1.update_yaxes(gridcolor="rgba(0,0,0,0.06)")
    export_figure(fig1, export_cfg, html_path=output / "comparison_persist.html", auto_open=False, show=False)
    typer.echo(f"  saved: {output / 'comparison_persist.html'}")

    # -- Chart 2: Trend direction distribution  -  stacked bar -------------------
    TREND_ORDER = ["increasing", "stable", "decreasing"]
    TREND_COLORS = {
        "increasing": "#2ca02c",
        "stable":     "#1f77b4",
        "decreasing": "#d62728",
    }
    trend_counts = (
        all_trends.groupby(["corpus", "trend_direction"])
        .size()
        .reset_index(name="count")
    )
    totals = trend_counts.groupby("corpus")["count"].transform("sum")
    trend_counts["pct"] = trend_counts["count"] / totals * 100

    fig2 = go.Figure()
    for trend in TREND_ORDER:
        sub = (
            trend_counts[trend_counts["trend_direction"] == trend]
            .set_index("corpus")
            .reindex(label)
            .reset_index()
        )
        fig2.add_trace(go.Bar(
            name=trend,
            x=sub["corpus"],
            y=sub["pct"].fillna(0),
            marker_color=TREND_COLORS[trend],
            hovertemplate=f"{trend}  -  %{{x}}: %{{y:.1f}}%<extra></extra>",
        ))
    fig2.update_layout(
        title="Trend Direction Distribution  -  Comparison",
        barmode="stack",
        xaxis_title="Corpus",
        yaxis_title="% of meso topics",
        legend=dict(orientation="h", y=1.08, x=0),
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=420,
    )
    fig2.update_yaxes(gridcolor="rgba(0,0,0,0.06)", range=[0, 105])
    export_figure(fig2, export_cfg, html_path=output / "comparison_trends.html", auto_open=False, show=False)
    typer.echo(f"  saved: {output / 'comparison_trends.html'}")

    typer.echo(f"\nOutput -> {output}")


@app.command("combined-trend")
def combined_trend(
    inputs: List[str] = typer.Option(
        [], "--input",
        help="Directory mode: one per indicator, as LABEL=DIR where DIR is an `hgh analytics "
             "delta --output` directory (e.g. --input CNCI=outputs/world_groups/delta/cnci). "
             "Repeat for each indicator. Mutually exclusive with the --entity-* / --indicator-* "
             "live-mode options below.",
    ),
    show_macro: bool = typer.Option(
        False, "--show-macro/--no-show-macro",
        help="Directory mode only. Also draw each panel's per-macro-area lines. Requires every "
             "selected indicator's directory to have dominance_by_macro_period.csv (rerun `hgh "
             "analytics delta --by-macro-trend` for any that don't).",
    ),
    tab10_colors: bool = typer.Option(
        False, "--tab10-colors/--no-tab10-colors",
        help="With --show-macro (directory mode) or in live mode (where it colors pairs instead "
             "of macros): default (off) matches the toolkit's tuned identity colors; on uses the "
             "flatly-categorical tab10 palette.",
    ),
    entity_path: List[Path] = typer.Option(
        [], "--entity-path",
        help="Live mode: InCites export CSV (repeat per entity, at least 2). Computed directly "
             "from these exports, no `hgh analytics delta --output` step needed first. Mutually "
             "exclusive with --input.",
    ),
    entity_label: List[str] = typer.Option(
        [], "--entity-label", help="Live mode: entity name, same order as --entity-path.",
    ),
    indicator_name: List[str] = typer.Option(
        [], "--indicator-name", help="Live mode: display name for an indicator panel (repeat).",
    ),
    indicator_column: List[str] = typer.Option(
        [], "--indicator-column",
        help="Live mode: InCites column for that indicator, same order as --indicator-name.",
    ),
    taxonomy: Optional[Path] = typer.Option(
        None, "--taxonomy", help="Live mode: taxonomy CSV with macro,meso,micro columns (required).",
    ),
    reference_entity: Optional[str] = typer.Option(
        None, help="Live mode: anchor every comparison to this entity (N-1 pairs). "
                   "Omit for all C(N,2) pairs.",
    ),
    ontology_level: str = typer.Option(
        "meso", help="Live mode: level the exports are aggregated at: macro | meso | micro.",
    ),
    output: Path = typer.Option(..., "-o", "--output", help="Output HTML path for the mean-delta small multiples"),
    output_share: Optional[Path] = typer.Option(
        None, "--output-share",
        help="Output HTML path for the share-of-topics-led small multiples. Directory mode only "
             "-- live mode compares more than two entities at once, where a single shared/G7-style "
             "share breakdown isn't defined per pair the same way; omit it in live mode.",
    ),
    pdf: bool = typer.Option(False, help="Also export every figure this command produces as PDF (same file stem as its HTML)."),
    png: bool = typer.Option(False, help="Also export every figure as PNG."),
    svg: bool = typer.Option(False, help="Also export every figure as SVG."),
    paper: Optional[str] = typer.Option(None, help="Paper size preset for static export, e.g. 'a4-landscape', 'letter'. Applies to all figures from this run. Default: each figure's own pixel size."),
    dpi: int = typer.Option(150, help="DPI used together with --paper to compute pixel dimensions."),
) -> None:
    """Combine either several already-run `hgh analytics delta` results (directory mode) or N
    InCites exports compared live (live mode) into small-multiples pages -- one indicator per
    panel, each with its own scale -- so multiple indicators' convergence can be compared side
    by side on one image instead of opening each separately. Directory mode overlays one fixed
    pair's macro-area breakdown per panel (--show-macro); live mode instead overlays one line
    per entity pair per panel, for comparing N entities (e.g. BRICS, G7, Complement) at once."""
    from hgh.io.export import build_static_export_cfg, export_figure

    live_mode = bool(entity_path or entity_label or indicator_name or indicator_column)
    dir_mode = bool(inputs)

    if live_mode and dir_mode:
        typer.echo("Error: --input (directory mode) and --entity-path/--indicator-name (live mode) are mutually exclusive.")
        raise typer.Exit(1)
    if not live_mode and not dir_mode:
        typer.echo("Error: provide either --input (directory mode) or --entity-path + --indicator-name (live mode).")
        raise typer.Exit(1)

    export_cfg = build_static_export_cfg(pdf=pdf, png=png, svg=svg, paper=paper, dpi=dpi)
    output.parent.mkdir(parents=True, exist_ok=True)

    if dir_mode:
        from hgh.analytics.delta import combine_dominance_data, plot_combined_mean_delta_grid, plot_combined_share_grid

        if output_share is None:
            typer.echo("Error: --output-share is required in directory mode.")
            raise typer.Exit(1)

        parsed: dict = {}
        for item in inputs:
            if "=" not in item:
                typer.echo(f"Error: --input '{item}' must be in LABEL=DIR form.")
                raise typer.Exit(1)
            label, d = item.split("=", 1)
            parsed[label] = d

        data = combine_dominance_data(parsed)

        fig = plot_combined_mean_delta_grid(data, show_macro=show_macro, use_tab10=tab10_colors, output_path=output)
        typer.echo(f"  saved: {output}")
        if export_cfg:
            export_figure(fig, export_cfg, html_path=output, auto_open=False, show=False)

        output_share.parent.mkdir(parents=True, exist_ok=True)
        fig = plot_combined_share_grid(data, output_path=output_share)
        typer.echo(f"  saved: {output_share}")
        if export_cfg:
            export_figure(fig, export_cfg, html_path=output_share, auto_open=False, show=False)
        return

    # live mode
    from hgh.analytics.delta import plot_combined_mean_delta_grid_by_pair
    from hgh.io.incites.pipeline import collect_live_delta_data

    if len(entity_path) != len(entity_label):
        typer.echo(f"Error: {len(entity_path)} --entity-path(s) but {len(entity_label)} --entity-label(s). They must match.")
        raise typer.Exit(1)
    if len(entity_path) < 2:
        typer.echo("Error: provide at least 2 entities to compare.")
        raise typer.Exit(1)
    if len(indicator_name) != len(indicator_column):
        typer.echo(f"Error: {len(indicator_name)} --indicator-name(s) but {len(indicator_column)} --indicator-column(s). They must match.")
        raise typer.Exit(1)
    if len(indicator_name) == 0:
        typer.echo("Error: provide at least 1 --indicator-name/--indicator-column pair.")
        raise typer.Exit(1)
    if taxonomy is None:
        typer.echo("Error: --taxonomy is required in live mode.")
        raise typer.Exit(1)
    if ontology_level not in {"macro", "meso", "micro"}:
        typer.echo("Error: --ontology-level must be macro, meso, or micro.")
        raise typer.Exit(1)
    if show_macro:
        typer.echo("Error: --show-macro is directory-mode only (mixing per-macro and per-pair lines in one panel isn't readable).")
        raise typer.Exit(1)
    if output_share is not None:
        typer.echo("Error: --output-share is directory-mode only; live mode has no per-pair share breakdown.")
        raise typer.Exit(1)

    entities = {lbl: str(path) for path, lbl in zip(entity_path, entity_label)}
    indicators = dict(zip(indicator_name, indicator_column))

    data = collect_live_delta_data(
        entities, indicators, str(taxonomy),
        reference_entity=reference_entity, ontology_level=ontology_level,
    )

    fig = plot_combined_mean_delta_grid_by_pair(data, use_tab10=tab10_colors, output_path=output)
    typer.echo(f"  saved: {output}")
    if export_cfg:
        export_figure(fig, export_cfg, html_path=output, auto_open=False, show=False)
