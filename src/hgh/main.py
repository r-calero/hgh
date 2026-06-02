"""
High-level pipeline and analysis interfaces for the hgh package.

Importable as a library:
  from hgh.main import build_grid_heatmap, run_temporal_analysis

CLI entry point: hgh.cli (Typer-based).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import plotly.graph_objects as go

from hgh.io.workbook import EvolutionWorkbook, Kind
from hgh.io.hierarchy import HierarchyIndex
from hgh.io.csv_workbook import CSVEvolutionWorkbook, MultipleCSVEvolutionWorkbook
from hgh.viz.figure import plot_hierarchical_heatmap, plot_hierarchical_heatmap_comparison

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _trim_periods(
    mat: pd.DataFrame,
    period_start: Optional[str],
    period_end: Optional[str],
) -> pd.DataFrame:
    """Slice matrix columns to [period_start, period_end] (inclusive, string comparison)."""
    if period_start is None and period_end is None:
        return mat
    cols = mat.columns.tolist()
    if period_start is not None:
        cols = [c for c in cols if str(c) >= str(period_start)]
    if period_end is not None:
        cols = [c for c in cols if str(c) <= str(period_end)]
    return mat[cols]


def _load_workbook(source: Union[str, Path, EvolutionWorkbook]) -> EvolutionWorkbook:
    """Resolve a path or workbook instance to an EvolutionWorkbook."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        return CSVEvolutionWorkbook(p) if p.suffix.lower() == ".csv" else EvolutionWorkbook(p)
    return source


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

# Physical paper sizes in inches: (width, height).
# height=None means auto-compute from the figure's aspect ratio.
_PAPER_SIZES_IN: Dict[str, Tuple[float, Optional[float]]] = {
    "single-column":    (3.50,  None),
    "double-column":    (7.00,  None),
    "a4":               (8.27,  11.69),
    "a4-landscape":     (11.69, 8.27),
    "a3":               (11.69, 16.54),
    "a3-landscape":     (16.54, 11.69),
    "letter":           (8.50,  11.00),
    "letter-landscape": (11.00, 8.50),
}

_STATIC_FORMATS = {"pdf", "svg", "png", "tiff", "eps", "webp"}


def _export_matrices(
    matrices: List[pd.DataFrame],
    labels: List[str],
    export: Optional[dict],
) -> None:
    """Write each matrix to CSV inside export['matrices_dir'] when set."""
    d = (export or {}).get("matrices_dir")
    if d is None:
        return
    out_dir = Path(d)
    out_dir.mkdir(parents=True, exist_ok=True)
    for mat, lbl in zip(matrices, labels):
        slug = lbl.lower().replace(" ", "_").replace("/", "_").replace("-", "_")
        slug = "_".join(p for p in slug.split("_") if p)
        mat.to_csv(out_dir / f"{slug}.csv")


def _export_figure(
    fig: go.Figure,
    export: Optional[dict],
    *,
    html_path: Optional[Path],
    auto_open: bool,
    show: bool,
) -> None:
    """
    Handle all output for a single figure.

    Parameters
    ----------
    fig:
        The Plotly figure to export.
    export:
        Export config dict (see build_* docstrings).  May be None.
    html_path:
        Already-resolved HTML output path (None = no HTML).
    auto_open:
        Open the HTML in a browser after writing.
    show:
        Call fig.show() when no output path is configured.
    """
    cfg = export or {}

    # Compute pixel dimensions for static formats.
    # Precedence: explicit width/height > paper+dpi > auto from fig.layout.
    dpi    = cfg.get("dpi", 150)
    paper  = cfg.get("paper")
    fw     = fig.layout.width  or 1200
    fh     = fig.layout.height or 800

    if paper is not None:
        key = str(paper).lower()
        if key not in _PAPER_SIZES_IN:
            raise ValueError(
                f"Unknown paper preset '{paper}'. "
                f"Valid presets: {list(_PAPER_SIZES_IN)}"
            )
        w_in, h_in = _PAPER_SIZES_IN[key]
        w_px = round(w_in * dpi)
        h_px = round(h_in * dpi) if h_in is not None else round(w_px * fh / fw)
    else:
        w_px = cfg.get("width")  or fw
        h_px = cfg.get("height") or fh

    # Resolve a format entry: True -> same stem as html_path; Path/str -> that path.
    def _resolve(val: object, ext: str) -> Optional[Path]:
        if val is True:
            if html_path is None:
                raise ValueError(
                    f"export['{ext}']=True requires export['html'] (or out_html) to be set."
                )
            return html_path.with_suffix(f".{ext}")
        if val:
            return Path(str(val))
        return None

    # HTML
    if html_path is not None:
        fig.write_html(str(html_path), auto_open=auto_open)

    # Static formats
    static_jobs = {
        fmt: _resolve(cfg[fmt], fmt)
        for fmt in _STATIC_FORMATS
        if fmt in cfg and cfg[fmt]
    }
    if static_jobs:
        try:
            import kaleido  # noqa: F401
        except ImportError:
            raise ImportError(
                "kaleido is required for static export (PDF/SVG/PNG/TIFF/EPS).\n"
                "Install it with:  pip install kaleido"
            )
        for fmt, out_path in static_jobs.items():
            if out_path is not None:
                fig.write_image(str(out_path), width=w_px, height=h_px, scale=1)

    # Interactive display (only when nothing was written to disk)
    if html_path is None and not static_jobs and show:
        fig.show()


def build_grid_heatmap(
    *,
    excel_path: Union[str, Path],
    classification_csv: Union[str, Path],
    out_html: Optional[Union[str, Path]] = None,
    export: Optional[dict] = None,
    measure: str,
    normalization: str,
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
    auto_open: bool = False,
    show: bool = True,
) -> Dict[str, Union[go.Figure, Path]]:
    """
    Full pipeline: load workbook and taxonomy, compute evolution matrix, visualize.

    Parameters
    ----------
    excel_path:
        Evolution workbook (.xlsx).  Sheets named YYYY (production) or YYYY_c (impact).
    classification_csv:
        Taxonomy CSV with hierarchy columns (e.g., macro, meso, micro).
    out_html:
        Output HTML path.  When None (default), figures are shown via fig.show().
        When measure='both', the measure name is appended to the file stem.
    measure:
        "production", "impact", or "both".
    normalization:
        Normalization mode passed to EvolutionWorkbook.evolution_matrix().
        Common values: "coverage", "max_row", "period_max", "hill".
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
        Hill number parameters (used only when normalization='hill').
    macro_filter:
        Subset of trace_level values to display (None = all, ontology order).
    figure_overrides:
        Dict merged into DEFAULT_FIGURE_CONFIG to customize visual appearance.
    colorscales:
        Plotly colorscale names, one per macro group (cycles if fewer than macros).
    auto_open:
        Open the saved HTML in a browser immediately (only when out_html is set).
    show:
        Call fig.show() when out_html is None.

    Returns
    -------
    Dict mapping kind string to go.Figure (when out_html is None)
    or to Path (when out_html is provided).
    Keys are "production", "impact", or both depending on measure.
    """
    measure = str(measure).strip().lower()
    if measure not in {"production", "impact", "both"}:
        raise ValueError("measure must be 'production', 'impact', or 'both'")

    kinds: List[str] = ["production", "impact"] if measure == "both" else [measure]

    hierarchy = HierarchyIndex.from_csv(str(Path(classification_csv)))
    classification_df = pd.read_csv(str(Path(classification_csv)))
    wb = EvolutionWorkbook(str(Path(excel_path)))

    results: Dict[str, Union[go.Figure, Path]] = {}

    for kind in kinds:
        mat = wb.evolution_matrix(
            hierarchy=hierarchy,
            leaf_level_in_data=leaf_level_in_data,
            target_level=row_level,
            kind=kind,
            value_field=value_field,
            normalization_mode=normalization,
            hill_q=hill_q,
            hill_base=hill_base,
        )

        mat = _trim_periods(mat, period_start, period_end)
        fig_title = title or f"{kind.title()} Evolution ({normalization})"

        fig = plot_hierarchical_heatmap(
            evolution_matrix=mat,
            classification_df=classification_df,
            title=fig_title,
            macro_level=trace_level,
            meso_level=row_level,
            macro_filter=list(macro_filter) if macro_filter else None,
            colorscales=list(colorscales) if colorscales else None,
            figure_kwargs=figure_overrides or {},
            filter_zero_rows=filter_zero_rows,
            output_html=None,
            return_figure=True,
        )

        # Resolve HTML path (append kind suffix when measure='both')
        html_p: Optional[Path] = None
        if out_html is not None:
            html_p = Path(out_html)
            if measure == "both":
                html_p = html_p.with_name(f"{html_p.stem}_{kind}{html_p.suffix}")

        # Merge export dict: explicit 'html' key wins over out_html
        exp = dict(export or {})
        if html_p is not None and "html" not in exp:
            exp["html"] = html_p

        _export_figure(fig, exp, html_path=exp.get("html") and Path(str(exp["html"])),
                       auto_open=auto_open, show=show)

        results[kind] = html_p if html_p is not None else fig

    return results


def run_temporal_analysis(
    matrix: pd.DataFrame,
    *,
    ct_label: str = "CT",
    active_threshold: float = 0.05,
    pivot_threshold_pct: float = 20.0,
    wave_min_entries: int = 3,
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
    active_threshold, pivot_threshold_pct, wave_min_entries:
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

        t_analyzer = TemporalDynamicsAnalyzer(mat, ct_label=lbl, active_threshold=active_threshold)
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
        fig1.write_html(str(out / "comparison_persist.html"))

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
        fig2.write_html(str(out / "comparison_trends.html"))

    return result


def build_comparison_heatmap(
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
    Side-by-side HGHM comparison with optional delta panel.

    Two modes:

    **Same-source mode** (original): pass ``source`` + ``left_measure`` /
    ``right_measure``.  Compares two event types (e.g. production vs impact)
    from the same workbook.

    **Dual-source mode** (cross-institution): pass ``left_source`` +
    ``right_source`` + ``measure``.  Compares the same event type across two
    different workbooks (e.g. C3 impact vs Michigan impact).

    Parameters
    ----------
    source:
        Single workbook (path or instance) used in same-source mode.
    left_source, right_source:
        Two separate workbooks for dual-source mode.  Both must be provided
        together; ``source`` must be None when these are used.
    taxonomy:
        Taxonomy CSV with hierarchy columns.
    measure:
        Event type to extract in dual-source mode ("production" or "impact").
    left_measure, right_measure:
        Event types for same-source mode (defaults: production / impact).
    left_label, right_label:
        Panel header labels.  Auto-generated when omitted.
    show_delta:
        Append a Delta = left - right panel.  Uses a diverging RdBu colorscale
        (range -1..1).  The HGHM colorbar moves into the wider gap before the
        delta column; the delta colorbar appears at the right.
    delta_label:
        Header for the delta panel.  Defaults to "Delta (<left> - <right>)".
    delta_gap_px:
        Gap in pixels between the HGHM panels and the delta panel.
    align_periods:
        Trim both matrices to their shared periods (default True).
    (remaining parameters identical to build_grid_heatmap)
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
        )
        return _trim_periods(mat, period_start, period_end)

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

    fig_title = title or f"HGHM Comparison  -  {labels[0]} vs {labels[1]} ({normalization})"

    delta_idx   = len(matrices) - 1 if show_delta else None
    d_col_cfg   = [None] * (len(matrices) - 1) + [{"colorscale": "RdYlGn", "zmin": -1.0, "zmax": 1.0}] if show_delta else None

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

    _export_matrices(matrices, labels, export)

    if fig is not None:
        html_p = Path(out_html) if out_html is not None else None
        exp = dict(export or {})
        if html_p is not None and "html" not in exp:
            exp["html"] = html_p
        _export_figure(fig, exp,
                       html_path=Path(str(exp["html"])) if "html" in exp else None,
                       auto_open=auto_open, show=show)

    return fig


def build_multi_hgh(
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
    Side-by-side HGHM for N focal units from a single multi-unit CSV.

    The CSV is read only once regardless of how many focal units are selected.
    Panels are automatically aligned to the intersection of their temporal
    ranges when align_periods=True (default).

    For two-unit comparisons with a delta panel use build_comparison_heatmap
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
    (remaining parameters identical to build_grid_heatmap)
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
            matrices.append(_trim_periods(mat, period_start, period_end))
            label = unit_label if kinds is None else f"{unit_label}  -  {k.title()}"
            labels.append(label)

    unit_labels = [lbl for _, lbl in wb_pairs]
    kind_label = (
        " / ".join(k.title() for k in active_kinds)
        if kinds is not None
        else kind.title()
    )
    fig_title = title or (
        f"HGHM Multi-unit  -  {kind_label} ({normalization})  -  "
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

    _export_matrices(matrices, labels, export)

    if fig is not None:
        html_p = Path(out_html) if out_html is not None else None
        exp = dict(export or {})
        if html_p is not None and "html" not in exp:
            exp["html"] = html_p
        _export_figure(fig, exp,
                       html_path=Path(str(exp["html"])) if "html" in exp else None,
                       auto_open=auto_open, show=show)

    return fig
