"""
High-level pipeline and analysis interfaces for the hgh package.

Importable as a library:
  from hgh.main import build_hgh, build_hgh_multiple, build_hgh_comparison

CLI entry point: hgh.cli (Typer-based).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import pandas as pd
import plotly.graph_objects as go

from hgh.io.workbook import EvolutionWorkbook, Kind
from hgh.io.hierarchy import HierarchyIndex
from hgh.io.csv_workbook import CSVEvolutionWorkbook, MultipleCSVEvolutionWorkbook
from hgh.io.export import export_figure, export_matrices, write_html
from hgh.periods import trim_periods
from hgh.viz.figure import plot_hierarchical_heatmap, plot_hierarchical_heatmap_comparison


def _load_workbook(source: Union[str, Path, EvolutionWorkbook]) -> EvolutionWorkbook:
    """Resolve a path or workbook instance to an EvolutionWorkbook."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        return CSVEvolutionWorkbook(p) if p.suffix.lower() == ".csv" else EvolutionWorkbook(p)
    return source


def build_hgh(
    *,
    source: Union[str, Path, EvolutionWorkbook],
    taxonomy: Union[str, Path],
    kind: Kind = "impact",
    kinds: Optional[Sequence[Kind]] = None,
    normalization: str = "coverage",
    title: Optional[str] = None,
    trace_level: str = "macro",
    row_level: str = "meso",
    leaf_level_in_data: str = "micro",
    value_field: str = "count",
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
    hill_q: float = 1.0,
    hill_base: str = "possible",
    macro_filter: Optional[Sequence[str]] = None,
    figure_overrides: Optional[dict] = None,
    colorscales: Optional[Sequence[str]] = None,
    filter_zero_rows: bool = True,
    out_html: Optional[Union[str, Path]] = None,
    export: Optional[dict] = None,
    auto_open: bool = False,
    show: bool = True,
    value_mode: str = "absolute",
    relative_baseline: float = 1.0,
    relative_log_base: float = 2.0,
    relative_percentile: float = 5.0,
    relative_colorscale: str = "RdBu_r",
    relative_baseline_label: str = "world",
) -> Dict[str, go.Figure]:
    """
    Single-workbook pipeline: load workbook and taxonomy, compute evolution matrix, visualize.

    Parameters
    ----------
    source:
        Evolution workbook (.xlsx) path or EvolutionWorkbook instance.
    taxonomy:
        Taxonomy CSV with hierarchy columns (e.g., macro, meso, micro).
    kind:
        Event type to visualize: "production" or "impact".  Ignored when kinds is set.
    kinds:
        Multiple event types (e.g. ["production", "impact"]).
        Produces one figure per kind; kind suffix is appended to out_html stem.
        Overrides kind.
    normalization:
        Normalization mode.  Common values: "coverage", "max_row", "period_max",
        "period_share", "hill".
    trace_level:
        Taxonomy column used as the top-level grouping (stacked trace labels).
    row_level:
        Taxonomy column used as the row-level grouping (Y-axis labels).
    leaf_level_in_data:
        Taxonomy level that matches the topic column in the workbook sheets.
    value_field:
        "count" or "percent".
    period_start, period_end:
        Inclusive string bounds to slice the matrix columns after computation.
    hill_q, hill_base:
        Hill number parameters (used only when normalization="hill").
    macro_filter:
        Subset of trace_level values to display (None = all, ontology order).
    figure_overrides:
        Dict merged into DEFAULT_FIGURE_CONFIG to customize visual appearance.
    colorscales:
        Plotly colorscale names, one per macro group (cycles if fewer than macros).
    out_html:
        Output HTML path.  When kinds has multiple entries, the kind name is
        appended to the file stem.
    export:
        Export config dict.  Supports html, pdf, png, svg, paper, dpi, matrices_dir.
    auto_open:
        Open the saved HTML in a browser immediately.
    show:
        Call fig.show() when no output path is configured.
    value_mode, relative_baseline, relative_log_base, relative_percentile, relative_colorscale:
        See plot_hierarchical_heatmap. "absolute" (default) is unchanged;
        "relative_log" is for already world-normalized indicators (e.g. CNCI)
        and colors cells on a shared diverging scale instead of per-macro.

    Returns
    -------
    Dict mapping kind string to go.Figure.
    """
    wb = _load_workbook(source)
    hierarchy = HierarchyIndex.from_csv(str(taxonomy))
    classification_df = pd.read_csv(str(taxonomy))

    active_kinds = kinds if kinds is not None else [kind]
    matrices = []
    kind_labels = []
    results: Dict[str, go.Figure] = {}

    for k in active_kinds:
        mat = wb.evolution_matrix(
            hierarchy=hierarchy,
            leaf_level_in_data=leaf_level_in_data,
            target_level=row_level,
            kind=k,
            value_field=value_field,
            normalization_mode=normalization,
            hill_q=hill_q,
            hill_base=hill_base,
        )
        mat = trim_periods(mat, period_start, period_end)
        matrices.append(mat)
        kind_labels.append(k)

        fig = plot_hierarchical_heatmap(
            evolution_matrix=mat,
            classification_df=classification_df,
            title=title or f"{k.title()} Evolution ({normalization})",
            macro_level=trace_level,
            meso_level=row_level,
            macro_filter=list(macro_filter) if macro_filter else None,
            colorscales=list(colorscales) if colorscales else None,
            figure_kwargs=figure_overrides or {},
            filter_zero_rows=filter_zero_rows,
            output_html=None,
            return_figure=True,
            value_mode=value_mode,
            relative_baseline=relative_baseline,
            relative_log_base=relative_log_base,
            relative_percentile=relative_percentile,
            relative_colorscale=relative_colorscale,
            relative_baseline_label=relative_baseline_label,
        )

        html_p = None
        if out_html is not None:
            html_p = Path(out_html)
            if len(active_kinds) > 1:
                html_p = html_p.with_name(f"{html_p.stem}_{k}{html_p.suffix}")

        exp = dict(export or {})
        if html_p is not None and "html" not in exp:
            exp["html"] = html_p

        export_figure(fig, exp,
                       html_path=Path(str(exp["html"])) if "html" in exp else None,
                       auto_open=auto_open, show=show)

        results[k] = fig

    export_matrices(matrices, kind_labels, export)
    return results


def run_temporal_analysis(
    matrix: pd.DataFrame,
    *,
    ct_label: str = "CT",
    active_threshold: float = 0.05,
    pivot_threshold_pct: float = 20.0,
    wave_min_entries: int = 3,
    trend_threshold: float = 0.005,
    trend_mode: str = "absolute",
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Run temporal dynamics analysis on an evolution matrix.

    When output_dir is None (default), DataFrames are returned and figures are
    shown in the browser via fig.show().  When output_dir is set, CSVs and HTML
    plots are written to disk alongside the returned DataFrames.

    Parameters
    ----------
    matrix:
        Evolution matrix with meso topics as index and periods as columns.
    ct_label:
        Label for the corpus/technology being analyzed.
    active_threshold, pivot_threshold_pct, wave_min_entries, trend_threshold, trend_mode:
        Parameters forwarded to TemporalDynamicsAnalyzer.
    output_dir:
        Directory for pivot_years.csv, adoption_waves.csv, trends.csv,
        activity_timeline.csv, growth_rates.csv, aggregate_metrics.csv,
        pivot_years.html, trend_distribution.html.

    Returns
    -------
    dict with keys: pivot_years, adoption_waves, trends, activity_timeline,
    growth_rates, aggregate_metrics (all pd.DataFrame).
    """
    from hgh.analytics.temporal import (
        TemporalDynamicsAnalyzer,
        plot_pivot_years,
        plot_trend_distribution,
    )

    analyzer = TemporalDynamicsAnalyzer(
        matrix,
        ct_label=ct_label,
        active_threshold=active_threshold,
        pivot_threshold_pct=pivot_threshold_pct,
        wave_min_entries=wave_min_entries,
        trend_threshold=trend_threshold,
        trend_mode=trend_mode,
    )

    data: Dict[str, pd.DataFrame] = {
        "pivot_years": analyzer.detect_pivot_years(),
        "adoption_waves": analyzer.detect_adoption_waves(),
        "trends": analyzer.compute_trends(),
        "activity_timeline": analyzer.activity_timeline(),
        "growth_rates": analyzer.growth_rates(),
        "aggregate_metrics": pd.DataFrame([analyzer.aggregate_metrics()]),
    }

    if output_dir is None:
        plot_pivot_years(data["pivot_years"], ct_label, None).show()
        plot_trend_distribution(data["trends"], ct_label, None).show()
    else:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in data.items():
            df.to_csv(out / f"{name}.csv", index=False)
        plot_pivot_years(data["pivot_years"], ct_label, out / "pivot_years.html")
        plot_trend_distribution(data["trends"], ct_label, out / "trend_distribution.html")

    return data


def run_persistence_analysis(
    matrix: pd.DataFrame,
    *,
    ct_label: str = "CT",
    active_threshold: float = 0.05,
    core_persistence_threshold: float = 0.5,
    band_min_length: int = 5,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Run persistence analysis on an evolution matrix.

    When output_dir is None (default), DataFrames are returned and figures are
    shown in the browser.  When output_dir is set, outputs are written to disk
    alongside the returned DataFrames.

    Parameters
    ----------
    matrix:
        Evolution matrix with meso topics as index and periods as columns.
    ct_label:
        Label for the corpus/technology.
    active_threshold, core_persistence_threshold, band_min_length:
        Parameters forwarded to PersistenceAnalyzer.
    output_dir:
        Directory for persistence_profiles.csv, detected_bands.csv,
        classification_summary.csv, aggregate_metrics.csv,
        persistence_bands.html, classification_pie.html.

    Returns
    -------
    dict with keys: persistence_profiles, detected_bands, classification_summary,
    aggregate_metrics (all pd.DataFrame).
    """
    from hgh.analytics.persistence import (
        PersistenceAnalyzer,
        plot_persistence_bands,
        plot_classification_pie,
    )

    analyzer = PersistenceAnalyzer(
        matrix,
        ct_label=ct_label,
        active_threshold=active_threshold,
        core_persistence_threshold=core_persistence_threshold,
        band_min_length=band_min_length,
    )

    data: Dict[str, pd.DataFrame] = {
        "persistence_profiles": analyzer.compute_profiles(),
        "detected_bands": analyzer.detect_bands(),
        "classification_summary": analyzer.classification_summary(),
        "aggregate_metrics": pd.DataFrame([analyzer.aggregate_metrics()]),
    }

    if output_dir is None:
        plot_persistence_bands(data["detected_bands"], ct_label, None).show()
        plot_classification_pie(data["classification_summary"], ct_label, None).show()
    else:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in data.items():
            df.to_csv(out / f"{name}.csv", index=False)
        plot_persistence_bands(data["detected_bands"], ct_label, out / "persistence_bands.html")
        plot_classification_pie(
            data["classification_summary"], ct_label, out / "classification_pie.html"
        )

    return data


def run_delta_analysis(
    ct1: pd.DataFrame,
    ct2: pd.DataFrame,
    *,
    ct1_label: str = "CT1",
    ct2_label: str = "CT2",
    threshold: float = 0.01,
    taxonomy: Optional[pd.DataFrame] = None,
    macro_col: str = "macro",
    meso_col: str = "meso",
    gap_trends: bool = False,
    gap_trend_threshold: float = 0.005,
    gap_window: int = 5,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Run delta analysis between two evolution matrices.

    When output_dir is None (default), DataFrames are returned and figures are
    shown in the browser.  When output_dir is set, outputs are written to disk
    alongside the returned DataFrames.

    Parameters
    ----------
    ct1, ct2:
        Evolution matrices for the two corpora/technologies.
    ct1_label, ct2_label:
        Labels for the two corpora.
    threshold:
        Absolute delta threshold below which a cell is classified as a tie.
    taxonomy:
        Optional taxonomy DataFrame for macro-level aggregation.
    macro_col, meso_col:
        Column names in taxonomy for macro and meso levels.
    gap_trends, gap_trend_threshold, gap_window:
        When gap_trends is True, also compute DeltaAnalyzer.gap_trends()
        (returned and written as gap_trends).
    output_dir:
        Directory for delta_matrix.csv, dominance_matrix.csv,
        dominance_by_period.csv, dominance_by_meso.csv, top_differences.csv,
        comparison_long.csv, delta_heatmap.html, dominance_map.html.
        When taxonomy is provided, also writes dominance_by_macro.csv.

    Returns
    -------
    dict with keys: delta, dominance, dominance_by_period, dominance_by_meso,
    top_differences, comparison_long (all pd.DataFrame).
    When taxonomy is provided, also includes dominance_by_macro.
    """
    from hgh.analytics.delta import DeltaAnalyzer, plot_delta_heatmap, plot_dominance_map

    analyzer = DeltaAnalyzer(ct1, ct2, ct1_label, ct2_label, threshold)

    data: Dict[str, pd.DataFrame] = {
        "delta": analyzer.delta,
        "dominance": analyzer.dominance,
        "dominance_by_period": analyzer.dominance_by_period(),
        "dominance_by_meso": analyzer.dominance_by_meso(),
        "top_differences": analyzer.top_differences(100),
        "comparison_long": analyzer.to_long_format(),
    }

    if taxonomy is not None:
        data["dominance_by_macro"] = analyzer.dominance_by_macro(
            taxonomy, macro_col, meso_col
        )

    if gap_trends:
        data["gap_trends"] = analyzer.gap_trends(trend_threshold=gap_trend_threshold, window=gap_window)

    if output_dir is None:
        plot_delta_heatmap(data["delta"], ct1_label, ct2_label, None).show()
        plot_dominance_map(data["dominance"], ct1_label, ct2_label, None).show()
    else:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        analyzer.delta.to_csv(out / "delta_matrix.csv")
        analyzer.dominance.to_csv(out / "dominance_matrix.csv")
        for name, df in data.items():
            if name not in ("delta", "dominance"):
                df.to_csv(out / f"{name}.csv", index=False)
        plot_delta_heatmap(data["delta"], ct1_label, ct2_label, out / "delta_heatmap.html")
        plot_dominance_map(data["dominance"], ct1_label, ct2_label, out / "dominance_map.html")

    return data


def run_compare_analysis(
    sources: Sequence[Union[str, Path]],
    labels: Sequence[str],
    *,
    taxonomy: Union[str, Path],
    measure: str = "impact",
    normalization: str = "coverage",
    leaf_level: str = "micro",
    row_level: str = "meso",
    active_threshold: float = 0.05,
    core_persistence_threshold: float = 0.5,
    trend_threshold: float = 0.005,
    trend_mode: str = "absolute",
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, "pd.DataFrame"]:
    """
    Compare persistence and temporal dynamics across N corpora.

    Parameters
    ----------
    sources:
        Sequence of workbook (.xlsx) paths, one per corpus.
    labels:
        Display name for each source (same order).
    taxonomy:
        Taxonomy CSV with hierarchy columns.
    measure:
        "production" or "impact".
    normalization:
        Normalization mode for evolution_matrix().
    leaf_level, row_level:
        Taxonomy level names passed to evolution_matrix().
    active_threshold:
        Coverage threshold below which a topic is considered inactive.
    core_persistence_threshold:
        Minimum persistence ratio to classify a topic as core.
    trend_threshold, trend_mode:
        Forwarded to TemporalDynamicsAnalyzer; control the increasing /
        decreasing / stable labels of compute_trends().
    output_dir:
        When given, writes all CSVs and HTML charts to this directory.

    Returns
    -------
    dict with keys:
      - persist_all       : combined classification_summary rows (+ corpus column)
      - persist_pivot     : pivot table  -  classification x corpus (percentage)
      - metrics           : aggregate metrics per corpus
      - trends_all        : combined compute_trends rows (+ corpus column)
    """
    from hgh.analytics.persistence import PersistenceAnalyzer
    from hgh.analytics.temporal import TemporalDynamicsAnalyzer
    import plotly.graph_objects as go
    import plotly.colors as pc

    if len(sources) != len(labels):
        raise ValueError("sources and labels must have the same length.")
    if len(sources) < 2:
        raise ValueError("Provide at least 2 sources to compare.")

    palette = pc.qualitative.Plotly
    hierarchy = HierarchyIndex.from_csv(str(taxonomy))

    persist_frames: list[pd.DataFrame] = []
    metrics_rows: list[dict] = []
    trends_frames: list[pd.DataFrame] = []

    for wb_path, lbl in zip(sources, labels):
        wb = EvolutionWorkbook(str(wb_path))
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
            active_threshold=active_threshold,
            core_persistence_threshold=core_persistence_threshold,
        )
        summary = p_analyzer.classification_summary().copy()
        summary["corpus"] = lbl
        persist_frames.append(summary)

        t_analyzer = TemporalDynamicsAnalyzer(
            mat, ct_label=lbl, active_threshold=active_threshold,
            trend_threshold=trend_threshold, trend_mode=trend_mode,
        )
        metrics_rows.append({"corpus": lbl, **p_analyzer.aggregate_metrics(), **t_analyzer.aggregate_metrics()})

        trends = t_analyzer.compute_trends().copy()
        trends["corpus"] = lbl
        trends_frames.append(trends)

    all_persist = pd.concat(persist_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metrics_rows)
    all_trends = pd.concat(trends_frames, ignore_index=True)
    pivot = all_persist.pivot_table(
        index="classification", columns="corpus",
        values="percentage", fill_value=0,
    ).reindex(columns=list(labels), fill_value=0)

    result: Dict[str, pd.DataFrame] = {
        "persist_all":   all_persist,
        "persist_pivot": pivot,
        "metrics":       metrics_df,
        "trends_all":    all_trends,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        all_persist.to_csv(out / "comparison_persist.csv", index=False)
        metrics_df.to_csv(out / "comparison_metrics.csv", index=False)
        all_trends.to_csv(out / "comparison_trends.csv", index=False)
        pivot.to_csv(out / "comparison_persist_pivot.csv")

        CLASS_ORDER = ["core", "emerging", "declining", "sporadic", "inactive"]
        fig1 = go.Figure()
        for i, lbl in enumerate(labels):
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
            plot_bgcolor="white", paper_bgcolor="white", height=420,
        )
        fig1.update_yaxes(gridcolor="rgba(0,0,0,0.06)")
        write_html(fig1, out / "comparison_persist.html")

        TREND_ORDER = ["increasing", "stable", "decreasing"]
        TREND_COLORS = {"increasing": "#2ca02c", "stable": "#1f77b4", "decreasing": "#d62728"}
        trend_counts = (
            all_trends.groupby(["corpus", "trend_direction"]).size().reset_index(name="count")
        )
        totals = trend_counts.groupby("corpus")["count"].transform("sum")
        trend_counts["pct"] = trend_counts["count"] / totals * 100
        fig2 = go.Figure()
        for trend in TREND_ORDER:
            sub = (
                trend_counts[trend_counts["trend_direction"] == trend]
                .set_index("corpus").reindex(list(labels)).reset_index()
            )
            fig2.add_trace(go.Bar(
                name=trend, x=sub["corpus"], y=sub["pct"].fillna(0),
                marker_color=TREND_COLORS[trend],
                hovertemplate=f"{trend}  -  %{{x}}: %{{y:.1f}}%<extra></extra>",
            ))
        fig2.update_layout(
            title="Trend Direction Distribution  -  Comparison",
            barmode="stack",
            xaxis_title="Corpus", yaxis_title="% of meso topics",
            legend=dict(orientation="h", y=1.08, x=0),
            plot_bgcolor="white", paper_bgcolor="white", height=420,
        )
        fig2.update_yaxes(gridcolor="rgba(0,0,0,0.06)", range=[0, 105])
        write_html(fig2, out / "comparison_trends.html")

    return result


def build_hgh_comparison(
    *,
    source: Union[str, Path, EvolutionWorkbook, None] = None,
    left_source: Union[str, Path, EvolutionWorkbook, None] = None,
    right_source: Union[str, Path, EvolutionWorkbook, None] = None,
    taxonomy: Union[str, Path],
    measure: Kind = "impact",
    left_measure: Kind = "production",
    right_measure: Kind = "impact",
    left_label: Optional[str] = None,
    right_label: Optional[str] = None,
    show_delta: bool = False,
    delta_label: Optional[str] = None,
    delta_gap_px: int = 100,
    delta_range: tuple = (-1.0, 1.0),
    panel_range: Optional[tuple] = None,
    panel_colorscale: Optional[str] = None,
    delta_colorscale: str = "RdYlGn",
    relative_baseline: float = 1.0,
    relative_log_base: float = 2.0,
    normalization: str = "coverage",
    title: Optional[str] = None,
    trace_level: str = "macro",
    row_level: str = "meso",
    leaf_level_in_data: str = "micro",
    value_field: str = "count",
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
    hill_q: float = 1.0,
    hill_base: str = "possible",
    macro_filter: Optional[Sequence[str]] = None,
    figure_overrides: Optional[dict] = None,
    colorscales: Optional[Sequence[str]] = None,
    filter_zero_rows: bool = True,
    align_periods: bool = True,
    out_html: Optional[Union[str, Path]] = None,
    export: Optional[dict] = None,
    auto_open: bool = False,
    show: bool = True,
) -> Optional[go.Figure]:
    """
    Side-by-side HGH comparison with optional delta panel.

    Same-source mode: pass source + left_measure / right_measure to compare
    two event types from one workbook.
    Dual-source mode: pass left_source + right_source + measure to compare
    the same event type across two workbooks.

    Parameters
    ----------
    source:
        Single workbook for same-source mode (path or instance).
    left_source, right_source:
        Two workbooks for dual-source mode.
    taxonomy:
        Taxonomy CSV with hierarchy columns.
    measure:
        Event type for dual-source mode ("production" or "impact").
    left_measure, right_measure:
        Event types for same-source mode (defaults: production / impact).
    left_label, right_label:
        Panel header labels.  Auto-generated when omitted.
    show_delta:
        Append a delta panel (left - right) with a diverging colorscale.
    delta_label:
        Header for the delta panel.  Defaults to "Delta (<left> - <right>)".
    delta_gap_px:
        Gap in pixels before the delta panel.
    delta_range:
        (zmin, zmax) for the delta panel's diverging colorscale. Defaults to
        (-1.0, 1.0), which fits normalization modes bounded to [0, 1]. Widen
        this for measures on a different scale (e.g. a raw CNCI delta).
    panel_range:
        (zmin, zmax) applied to the left/right panels (per-macro colorscale
        kept). None (default) keeps the existing [0, 1] hardcoded range,
        unchanged. Set this when normalization="raw" and the measure isn't
        bounded to [0, 1] (e.g. CNCI).
    panel_colorscale:
        Colorscale forced on the left/right panels, overriding the per-macro
        palette. None (default) keeps the per-macro colorscale, unchanged.
        Set to e.g. "RdBu_r" together with normalization="relative_log" so all
        panels share one diverging scale (red = high, blue = low).
    delta_colorscale:
        Colorscale for the delta panel. Defaults to "RdYlGn" (unchanged).
    relative_baseline, relative_log_base:
        Only used when normalization="relative_log" -- see
        EvolutionWorkbook.evolution_matrix.
    align_periods:
        Trim both matrices to their shared periods (default True).
    (remaining parameters identical to build_hgh)
    """
    dual = left_source is not None or right_source is not None
    if dual:
        if source is not None:
            raise ValueError("Pass either source or (left_source, right_source), not both.")
        if left_source is None or right_source is None:
            raise ValueError("Both left_source and right_source must be provided together.")

    hierarchy = HierarchyIndex.from_csv(str(taxonomy))
    classification_df = pd.read_csv(str(taxonomy))

    def _matrix(wb: EvolutionWorkbook, kind: Kind) -> pd.DataFrame:
        mat = wb.evolution_matrix(
            hierarchy=hierarchy,
            leaf_level_in_data=leaf_level_in_data,
            target_level=row_level,
            kind=kind,
            value_field=value_field,
            normalization_mode=normalization,
            hill_q=hill_q,
            hill_base=hill_base,
            relative_baseline=relative_baseline,
            relative_log_base=relative_log_base,
        )
        return trim_periods(mat, period_start, period_end)

    matrices = []
    labels = []

    if dual:
        wb_l = _load_workbook(left_source)
        wb_r = _load_workbook(right_source)
        ll = left_label or f"{getattr(wb_l, '_focal_unit', None) or 'Left'}  -  {measure.title()}"
        rl = right_label or f"{getattr(wb_r, '_focal_unit', None) or 'Right'}  -  {measure.title()}"
        matrices = [_matrix(wb_l, measure), _matrix(wb_r, measure)]
        labels = [ll, rl]
    else:
        wb = _load_workbook(source)
        for m, lbl in (
            (left_measure, left_label or left_measure.title()),
            (right_measure, right_label or right_measure.title()),
        ):
            matrices.append(_matrix(wb, m))
            labels.append(lbl)

    if show_delta:
        from hgh.analytics.delta import DeltaAnalyzer
        delta_mat = DeltaAnalyzer(matrices[0], matrices[1], labels[0], labels[1], 0.0).delta
        d_lbl = delta_label or f"Delta ({labels[0]} - {labels[1]})"
        matrices.append(delta_mat)
        labels.append(d_lbl)

    fig_title = title or f"HGH Comparison  -  {labels[0]} vs {labels[1]} ({normalization})"

    delta_idx = len(matrices) - 1 if show_delta else None

    n_panel_cols = len(matrices) - (1 if show_delta else 0)
    panel_cfg: Optional[Dict] = None
    if panel_range is not None or panel_colorscale is not None:
        panel_cfg = {}
        if panel_range is not None:
            panel_cfg["zmin"], panel_cfg["zmax"] = panel_range
        if panel_colorscale is not None:
            panel_cfg["colorscale"] = panel_colorscale
    d_col_cfg: Optional[List[Optional[Dict]]] = [panel_cfg] * n_panel_cols
    if show_delta:
        d_col_cfg.append({"colorscale": delta_colorscale, "zmin": delta_range[0], "zmax": delta_range[1]})
    elif panel_cfg is None:
        d_col_cfg = None

    fig = plot_hierarchical_heatmap_comparison(
        evolution_matrices=matrices,
        ct_labels=labels,
        classification_df=classification_df,
        title=fig_title,
        macro_level=trace_level,
        meso_level=row_level,
        macro_filter=list(macro_filter) if macro_filter else None,
        colorscales=list(colorscales) if colorscales else None,
        delta_col=delta_idx,
        delta_gap_px=delta_gap_px,
        column_cfg=d_col_cfg,
        figure_kwargs=figure_overrides or {},
        filter_zero_rows=filter_zero_rows,
        align_periods=align_periods,
        output_html=None,
        auto_open=False,
        return_figure=True,
    )

    export_matrices(matrices, labels, export)

    if fig is not None:
        html_p = Path(out_html) if out_html is not None else None
        exp = dict(export or {})
        if html_p is not None and "html" not in exp:
            exp["html"] = html_p
        export_figure(fig, exp,
                       html_path=Path(str(exp["html"])) if "html" in exp else None,
                       auto_open=auto_open, show=show)

    return fig


def build_hgh_multiple(
    *,
    source: Union[str, Path, MultipleCSVEvolutionWorkbook],
    taxonomy: Union[str, Path],
    focal_units: Optional[Sequence[str]] = None,
    focal_unit_col: str = "focal_unit",
    kind: Kind = "impact",
    kinds: Optional[Sequence[Kind]] = None,
    normalization: str = "coverage",
    title: Optional[str] = None,
    trace_level: str = "macro",
    row_level: str = "meso",
    leaf_level_in_data: str = "micro",
    value_field: str = "count",
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
    hill_q: float = 1.0,
    hill_base: str = "possible",
    macro_filter: Optional[Sequence[str]] = None,
    figure_overrides: Optional[dict] = None,
    colorscales: Optional[Sequence[str]] = None,
    filter_zero_rows: bool = True,
    align_periods: bool = True,
    out_html: Optional[Union[str, Path]] = None,
    export: Optional[dict] = None,
    auto_open: bool = False,
    show: bool = True,
) -> Optional[go.Figure]:
    """
    Side-by-side HGH for N focal units from a single multi-unit CSV.

    The CSV is read only once regardless of how many focal units are selected.
    Panels are automatically aligned to the intersection of their temporal
    ranges when align_periods=True (default).

    For two-unit comparisons with a delta panel use build_hgh_comparison
    with left_source / right_source instead.

    Parameters
    ----------
    source:
        Path to a multi-unit long-format CSV, or an already instantiated
        MultipleCSVEvolutionWorkbook.
    taxonomy:
        Taxonomy CSV with hierarchy columns.
    focal_units:
        List of focal unit names to include.  None (default) = all units
        found in the CSV.
    focal_unit_col:
        Column name that identifies the focal unit (used when source is a path).
    kind:
        Event type to visualize: "production" or "impact".  Ignored when
        ``kinds`` is set.
    kinds:
        Multiple event types per unit (e.g. ["production", "impact"]).
        Panels are ordered as unit-major, kind-minor.  Overrides kind.
    align_periods:
        Trim all matrices to the intersection of their column sets (default True).
    (remaining parameters identical to build_hgh)
    """
    hierarchy = HierarchyIndex.from_csv(str(taxonomy))
    classification_df = pd.read_csv(str(taxonomy))

    active_kinds = kinds if kinds is not None else [kind]

    # Resolve source to [(EvolutionWorkbook, label), ...].
    # Direct mode: source is [(wb, label), ...]
    # CSV mode:    source is a path or MultipleCSVEvolutionWorkbook
    if isinstance(source, (list, tuple)) and source and isinstance(source[0], tuple):
        wb_pairs = list(source)
    else:
        if isinstance(source, (str, Path)):
            mewb = MultipleCSVEvolutionWorkbook(source, focal_unit_col=focal_unit_col)
        else:
            mewb = source
        units = list(focal_units) if focal_units is not None else mewb.focal_units()
        wb_pairs = [(mewb.get(u), u) for u in units]

    matrices: List[pd.DataFrame] = []
    labels: List[str] = []

    for wb, unit_label in wb_pairs:
        for k in active_kinds:
            mat = wb.evolution_matrix(
                hierarchy=hierarchy,
                leaf_level_in_data=leaf_level_in_data,
                target_level=row_level,
                kind=k,
                value_field=value_field,
                normalization_mode=normalization,
                hill_q=hill_q,
                hill_base=hill_base,
            )
            matrices.append(trim_periods(mat, period_start, period_end))
            label = unit_label if kinds is None else f"{unit_label}  -  {k.title()}"
            labels.append(label)

    unit_labels = [lbl for _, lbl in wb_pairs]
    kind_label = (
        " / ".join(k.title() for k in active_kinds)
        if kinds is not None
        else kind.title()
    )
    fig_title = title or (
        f"HGH Multi-unit  -  {kind_label} ({normalization})  -  "
        + ", ".join(unit_labels)
    )

    fig = plot_hierarchical_heatmap_comparison(
        evolution_matrices=matrices,
        ct_labels=labels,
        classification_df=classification_df,
        title=fig_title,
        macro_level=trace_level,
        meso_level=row_level,
        macro_filter=list(macro_filter) if macro_filter else None,
        colorscales=list(colorscales) if colorscales else None,
        figure_kwargs=figure_overrides or {},
        filter_zero_rows=filter_zero_rows,
        align_periods=align_periods,
        output_html=None,
        auto_open=False,
        return_figure=True,
    )

    export_matrices(matrices, labels, export)

    if fig is not None:
        html_p = Path(out_html) if out_html is not None else None
        exp = dict(export or {})
        if html_p is not None and "html" not in exp:
            exp["html"] = html_p
        export_figure(fig, exp,
                       html_path=Path(str(exp["html"])) if "html" in exp else None,
                       auto_open=auto_open, show=show)

    return fig
