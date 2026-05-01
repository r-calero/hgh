"""
High-level pipeline and analysis interfaces for the hghm package.

Registered entry point:
  hghm-run = "hghm.main:main"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import pandas as pd
import plotly.graph_objects as go

from hghm.io.workbook import EvolutionWorkbook
from hghm.io.hierarchy import HierarchyIndex
from hghm.viz.figure import plot_hierarchical_heatmap, plot_hierarchical_heatmap_comparison


def build_grid_heatmap(
    *,
    excel_path: Union[str, Path],
    classification_csv: Union[str, Path],
    out_html: Optional[Union[str, Path]] = None,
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

        if period_start is not None or period_end is not None:
            cols = mat.columns.tolist()
            if period_start is not None:
                cols = [c for c in cols if str(c) >= str(period_start)]
            if period_end is not None:
                cols = [c for c in cols if str(c) <= str(period_end)]
            mat = mat[cols]

        fig_title = title or f"{kind.title()} Evolution ({normalization})"

        if out_html is None:
            fig = plot_hierarchical_heatmap(
                evolution_matrix=mat,
                classification_df=classification_df,
                title=fig_title,
                macro_level=trace_level,
                meso_level=row_level,
                macro_filter=list(macro_filter) if macro_filter else None,
                colorscales=list(colorscales) if colorscales else None,
                figure_kwargs=figure_overrides or {},
                output_html=None,
                return_figure=True,
            )
            if show:
                fig.show()
            results[kind] = fig
        else:
            out = Path(out_html)
            if measure == "both":
                out = out.with_name(f"{out.stem}_{kind}{out.suffix}")
            plot_hierarchical_heatmap(
                evolution_matrix=mat,
                classification_df=classification_df,
                title=fig_title,
                macro_level=trace_level,
                meso_level=row_level,
                macro_filter=list(macro_filter) if macro_filter else None,
                colorscales=list(colorscales) if colorscales else None,
                figure_kwargs=figure_overrides or {},
                output_html=out,
                auto_open=auto_open,
                return_figure=False,
            )
            results[kind] = out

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
    from hghm.analytics.temporal import (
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
    from hghm.analytics.persistence import (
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
    from hghm.analytics.delta import DeltaAnalyzer, plot_delta_heatmap, plot_dominance_map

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


def main() -> None:
    """Command-line entry point for the full heatmap pipeline."""
    parser = argparse.ArgumentParser(
        description="Build a hierarchical grid heatmap from a workbook and taxonomy."
    )
    parser.add_argument(
        "--excel", required=True, help="Path to the evolution workbook (.xlsx)"
    )
    parser.add_argument("--taxonomy", required=True, help="Path to the taxonomy CSV")
    parser.add_argument(
        "--output", default=None,
        help="Output HTML path (omit to display in browser)",
    )
    parser.add_argument(
        "--measure", required=True, choices=["production", "impact", "both"]
    )
    parser.add_argument(
        "--normalization", default="auto",
        help="Normalization mode (default: auto)",
    )
    parser.add_argument("--title", default=None, help="Figure title")
    parser.add_argument("--period-start", default=None, help="First period to include")
    parser.add_argument("--period-end", default=None, help="Last period to include")
    parser.add_argument(
        "--leaf-level", default="micro",
        help="Leaf level in workbook data (default: micro)",
    )
    args = parser.parse_args()

    result = build_grid_heatmap(
        excel_path=args.excel,
        classification_csv=args.taxonomy,
        out_html=args.output,
        measure=args.measure,
        normalization=args.normalization,
        title=args.title,
        period_start=args.period_start,
        period_end=args.period_end,
        leaf_level_in_data=args.leaf_level,
    )

    for kind, value in result.items():
        if isinstance(value, Path):
            print(f"  saved: {value}")
