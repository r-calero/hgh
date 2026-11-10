"""Two-entity HGH comparison built directly from two InCites Research Area exports."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import plotly.graph_objects as go

import pandas as pd

from hgh.io.csv_workbook import CSVEvolutionWorkbook
from hgh.io.hierarchy import HierarchyIndex
from hgh.io.incites.reader import OntologyLevel, load_incites_topics
from hgh.main import build_hgh_comparison
from hgh.periods import filter_period_rows


def _comparison_figure_overrides(color_row_labels_by_macro: bool, macro_accent_strip: bool) -> Optional[dict]:
    overrides: dict = {}
    if color_row_labels_by_macro:
        overrides["color_row_labels_by_macro"] = True
    if macro_accent_strip:
        overrides["macro_accent_strip"] = True
    return overrides or None


def load_incites_workbook(
    path: Union[str, Path],
    *,
    entity_label: str,
    indicator: str,
    ontology_level: OntologyLevel = "meso",
    event_type: str = "production",
    taxonomy: Union[str, Path, None] = None,
) -> CSVEvolutionWorkbook:
    """Read one InCites export straight into a CSVEvolutionWorkbook."""
    df = load_incites_topics(
        path,
        entity_label=entity_label,
        indicator=indicator,
        ontology_level=ontology_level,
        event_type=event_type,
        taxonomy=taxonomy,
    )
    return CSVEvolutionWorkbook.from_dataframe(df)


def build_hgh_incites_comparison(
    *,
    left_path: Union[str, Path],
    right_path: Union[str, Path],
    left_label: str,
    right_label: str,
    indicator: str,
    taxonomy: Union[str, Path],
    ontology_level: OntologyLevel = "meso",
    normalization: str = "raw",
    value_mode: str = "absolute",
    relative_baseline: float = 1.0,
    relative_log_base: float = 2.0,
    relative_percentile: float = 5.0,
    delta_range: Optional[tuple] = None,
    panel_range: Optional[tuple] = None,
    delta_symmetric_abs_max: bool = False,
    panel_colorscale_override: Optional[str] = None,
    color_row_labels_by_macro: bool = False,
    macro_accent_strip: bool = False,
    trace_level: str = "macro",
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
    out_html: Optional[Union[str, Path]] = None,
    export: Optional[dict] = None,
    auto_open: bool = False,
    show: bool = True,
) -> Optional[go.Figure]:
    """
    Compare two entities (e.g. BRICS vs G7) on one InCites indicator, with a
    delta panel, reusing the existing comparison figure and its per-macro
    coloring untouched.

    `indicator` should be a column already normalized against the world
    (e.g. "Category Normalized Citation Impact", "% Documents in Top 10%")
    so that the two entities sit on the same scale and the delta is
    meaningful without a shared baseline row. For raw production counts
    (e.g. "Web of Science Documents"), use normalization="coverage" instead.

    value_mode:
        "absolute" (default): unchanged behavior -- panels keep the per-macro
        colorscale, `normalization` controls how the raw indicator is scaled.

        "relative_log": both panels and the delta share one diverging RdBu
        scale over log(value / relative_baseline) / log(relative_log_base)
        (forces normalization="relative_log" internally). Because both
        entities are put on the same log scale, subtracting them (the
        existing delta panel) yields log(left / right) -- "how many times
        better/worse left is than right" -- with all the symmetry properties
        discussed for the single-entity view. The color range is capped at
        the actual [relative_percentile, 100-relative_percentile] percentile
        of the log-ratios found in the data, never an arbitrary constant.

    `delta_range` and `panel_range` bound the colorscales; when left unset
    (default) they are computed from the actual values loaded from both
    files, never from an arbitrary constant.

    delta_symmetric_abs_max:
        raw/absolute mode only (relative_log already does an analogous,
        percentile-capped version of this). When True and delta_range is not
        given explicitly, builds both entities' evolution matrices, takes the
        actual cell-wise delta (left - right), and sets delta_range to
        (-M, M) where M is that delta matrix's own largest absolute value --
        as opposed to the default fallback, which bounds the delta scale by
        the largest raw indicator value seen in either entity's data (not
        the delta itself). Note this is still not outlier-resistant: a
        single small-sample topic with an extreme value (e.g. CNCI spiking
        to 20+ for a low-volume topic) will still stretch M and wash out the
        rest of the scale -- for that, cap the range manually via
        delta_range/panel_range instead (see relative_percentile for the
        percentile-capped approach used in relative_log mode).

    color_row_labels_by_macro:
        Tint each meso row's tick label with its macro area's true identity
        color (the same one the macro name annotation already uses, even
        under panel_colorscale_override) instead of the default black --
        most useful exactly when panel_colorscale_override or a tight
        delta_range/panel_range has made the per-macro cell colors no longer
        distinguishable on their own.

    macro_accent_strip:
        Adds a narrow macro-identity accent strip left of the row labels
        (one solid color per macro block, same source as color_row_labels_by_macro
        and the macro name annotation) -- the same visual as
        `hgh analytics delta --macro-accent-strip`, for the same reason:
        makes macro identity legible even when panel_colorscale_override
        or a diverging delta scale has made the cell colors themselves
        uninformative about which macro a row belongs to.

    panel_colorscale_override:
        Force a single named Plotly colorscale (e.g. "RdBu_r") onto both
        entities' panels, replacing the default per-macro sequential
        palette (Blues/Reds/Greens/... one per macro area) -- useful in
        raw/absolute mode to get a linear, shared diverging scale (e.g.
        combined with panel_range=(0, 2) for a "world average = 1.0 sits at
        the midpoint, capped at 2x" reading) instead of relative_log's
        log-transformed version of the same idea. Has no effect in
        relative_log mode, which already forces "RdBu_r".
    """
    left_df = load_incites_topics(
        left_path, entity_label=left_label, indicator=indicator,
        ontology_level=ontology_level, taxonomy=taxonomy,
    )
    right_df = load_incites_topics(
        right_path, entity_label=right_label, indicator=indicator,
        ontology_level=ontology_level, taxonomy=taxonomy,
    )

    left_wb = CSVEvolutionWorkbook.from_dataframe(left_df)
    right_wb = CSVEvolutionWorkbook.from_dataframe(right_df)

    relative_mode = value_mode == "relative_log"
    panel_colorscale = None

    if relative_mode:
        normalization = "relative_log"
        panel_colorscale = "RdBu_r"

        hierarchy = HierarchyIndex.from_csv(str(taxonomy))
        left_mat = left_wb.evolution_matrix(
            hierarchy=hierarchy, leaf_level_in_data=ontology_level, target_level=ontology_level,
            kind="production", normalization_mode="relative_log",
            relative_baseline=relative_baseline, relative_log_base=relative_log_base,
        )
        right_mat = right_wb.evolution_matrix(
            hierarchy=hierarchy, leaf_level_in_data=ontology_level, target_level=ontology_level,
            kind="production", normalization_mode="relative_log",
            relative_baseline=relative_baseline, relative_log_base=relative_log_base,
        )
        finite = np.concatenate([
            left_mat.values[np.isfinite(left_mat.values)],
            right_mat.values[np.isfinite(right_mat.values)],
        ])
        p = float(relative_percentile)
        lo, hi = np.percentile(finite, [p, 100.0 - p])
        panel_cap = max(abs(lo), abs(hi), 1e-6)
        if panel_range is None:
            panel_range = (-panel_cap, panel_cap)

        delta = (left_mat - right_mat).values
        delta = delta[np.isfinite(delta)]
        delta_cap = max(np.abs(np.percentile(delta, [p, 100.0 - p])).max(), 1e-6) if delta.size else panel_cap
        if delta_range is None:
            delta_range = (-delta_cap, delta_cap)
    else:
        bound = max(left_df["count"].abs().max(), right_df["count"].abs().max(), 1.0)
        if delta_range is None:
            if delta_symmetric_abs_max:
                hierarchy = HierarchyIndex.from_csv(str(taxonomy))
                left_mat = left_wb.evolution_matrix(
                    hierarchy=hierarchy, leaf_level_in_data=ontology_level, target_level=ontology_level,
                    kind="production", normalization_mode="raw",
                )
                right_mat = right_wb.evolution_matrix(
                    hierarchy=hierarchy, leaf_level_in_data=ontology_level, target_level=ontology_level,
                    kind="production", normalization_mode="raw",
                )
                delta_vals = (left_mat - right_mat).values
                delta_vals = delta_vals[np.isfinite(delta_vals)]
                abs_max = float(np.abs(delta_vals).max()) if delta_vals.size else bound
                delta_range = (-abs_max, abs_max)
            else:
                delta_range = (-float(bound), float(bound))
        if panel_range is None and normalization == "raw":
            panel_range = (0.0, float(bound))

    if panel_colorscale_override is not None:
        panel_colorscale = panel_colorscale_override

    return build_hgh_comparison(
        left_source=left_wb,
        right_source=right_wb,
        taxonomy=taxonomy,
        measure="production",
        left_label=left_label,
        right_label=right_label,
        show_delta=True,
        delta_range=delta_range,
        panel_range=panel_range,
        panel_colorscale=panel_colorscale,
        relative_baseline=relative_baseline,
        relative_log_base=relative_log_base,
        normalization=normalization,
        trace_level=trace_level,
        row_level=ontology_level,
        leaf_level_in_data=ontology_level,
        value_field="count",
        figure_overrides=_comparison_figure_overrides(color_row_labels_by_macro, macro_accent_strip),
        period_start=period_start,
        period_end=period_end,
        out_html=out_html,
        export=export,
        auto_open=auto_open,
        show=show,
    )


def evolution_trend(
    *,
    left_path: Union[str, Path],
    right_path: Union[str, Path],
    left_label: str,
    right_label: str,
    indicator: str,
    taxonomy: Union[str, Path],
    ontology_level: OntologyLevel = "meso",
    agg: str = "mean",
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Collapse one indicator's topic x year matrix to a single aggregate
    series per entity, for two InCites exports, and compare them year by
    year.

    Both entities are read through the same taxonomy-reindexed path as
    `build_hgh_incites_comparison` (`evolution_matrix(normalization_mode=
    "raw")`) rather than averaging the raw per-topic rows directly, so a
    topic present in the taxonomy but absent from one export's data still
    contributes a zero instead of silently shifting the aggregate.

    agg:
        "sum" -- add across topics. Use for count-like indicators (e.g.
        "Web of Science Documents") where the total across topics is
        meaningful.
        "mean" -- average across topics. Use for indicators that are
        already a percentage or ratio (e.g. "Category Normalized Citation
        Impact", "% Documents in Top 10%"), where summing would not mean
        anything.

    Returns a tidy DataFrame with columns: period, <left_label>,
    <right_label>, ratio (left / right -- meaningful for agg="sum"), delta
    (left - right -- meaningful for agg="mean").
    """
    if agg not in ("sum", "mean"):
        raise ValueError("agg must be 'sum' or 'mean'")

    hierarchy = HierarchyIndex.from_csv(str(taxonomy))

    def _series(path: Union[str, Path], label: str) -> pd.Series:
        wb = load_incites_workbook(
            path, entity_label=label, indicator=indicator,
            ontology_level=ontology_level, taxonomy=taxonomy,
        )
        mat = wb.evolution_matrix(
            hierarchy=hierarchy,
            leaf_level_in_data=ontology_level,
            target_level=ontology_level,
            kind="production",
            normalization_mode="raw",
        )
        return mat.sum(axis=0) if agg == "sum" else mat.mean(axis=0)

    left_series = _series(left_path, left_label)
    right_series = _series(right_path, right_label)
    left_series, right_series = left_series.align(right_series, join="inner")

    df = pd.DataFrame({
        "period": left_series.index,
        left_label: left_series.values,
        right_label: right_series.values,
    })
    df = filter_period_rows(df, period_start, period_end)
    df = df.sort_values("period").reset_index(drop=True)

    df["ratio"] = df[left_label] / df[right_label]
    df["delta"] = df[left_label] - df[right_label]
    return df


# ---- live multi-entity delta (no precomputed matrix CSVs required) ----

def compute_live_delta(
    left_path: Union[str, Path],
    right_path: Union[str, Path],
    left_label: str,
    right_label: str,
    indicator: str,
    taxonomy: Union[str, Path],
    *,
    ontology_level: OntologyLevel = "meso",
    threshold: float = 0.01,
):
    """
    Build a DeltaAnalyzer for one indicator directly from two InCites
    exports, without an intermediate matrix CSV round-trip.

    Reads both entities through the same taxonomy-reindexed path as
    evolution_trend() (evolution_matrix(normalization_mode="raw")), then
    hands the two matrices straight to DeltaAnalyzer -- equivalent to
    running `hgh analytics delta --ct1 ... --ct2 ...` after having
    separately exported each matrix to CSV, minus that export/reload step.
    """
    from hgh.analytics.delta import DeltaAnalyzer

    hierarchy = HierarchyIndex.from_csv(str(taxonomy))

    def _matrix(path: Union[str, Path], label: str) -> pd.DataFrame:
        wb = load_incites_workbook(
            path, entity_label=label, indicator=indicator,
            ontology_level=ontology_level, taxonomy=taxonomy,
        )
        return wb.evolution_matrix(
            hierarchy=hierarchy,
            leaf_level_in_data=ontology_level,
            target_level=ontology_level,
            kind="production",
            normalization_mode="raw",
        )

    left_mat = _matrix(left_path, left_label)
    right_mat = _matrix(right_path, right_label)
    return DeltaAnalyzer(left_mat, right_mat, left_label, right_label, threshold)


def resolve_entity_pairs(
    entities: Dict[str, str],
    reference_entity: Optional[str] = None,
) -> List[Tuple[str, str]]:
    """
    Resolve N entity labels into (left, right) comparison pairs.

    reference_entity=None: every combination of the given entities, C(N, 2)
    pairs, oriented by the order `entities` was given.
    reference_entity="X": only pairs (X, other) for every other entity, X
    always on the left -- N-1 pairs, not C(N, 2). Pairs not involving X
    (e.g. a "G7 vs Complement" pair when X="BRICS") are excluded, not
    reordered.
    """
    if len(entities) < 2:
        raise ValueError("resolve_entity_pairs needs at least 2 entities")
    if reference_entity is not None and reference_entity not in entities:
        raise ValueError(
            f"reference_entity={reference_entity!r} is not one of the given "
            f"entities: {list(entities)}"
        )

    labels = list(entities.keys())
    if reference_entity is not None:
        return [(reference_entity, other) for other in labels if other != reference_entity]

    import itertools
    return list(itertools.combinations(labels, 2))


def collect_live_delta_data(
    entities: Dict[str, str],
    indicators: Dict[str, str],
    taxonomy: Union[str, Path],
    *,
    reference_entity: Optional[str] = None,
    ontology_level: OntologyLevel = "meso",
    threshold: float = 0.01,
) -> Dict[str, Dict[str, dict]]:
    """
    Live equivalent of combine_dominance_data(), computed directly from
    InCites exports instead of from `hgh analytics delta --output DIR`
    results on disk.

    entities: {label: incites_csv_path}.
    indicators: {display_name: incites_column}.

    Returns {indicator_label: {pair_label: {"by_period": df, "ct1_label":
    str, "ct2_label": str}}} -- indicator stays the outer/panel key, same
    convention as combine_dominance_data, with pair as the new inner
    dimension (where that function's single implicit pair sits). Consumed
    by hgh.analytics.delta.plot_combined_mean_delta_grid_by_pair.
    """
    pairs = resolve_entity_pairs(entities, reference_entity)

    data: Dict[str, Dict[str, dict]] = {}
    for indicator_label, indicator_col in indicators.items():
        pair_entries: Dict[str, dict] = {}
        for left, right in pairs:
            analyzer = compute_live_delta(
                entities[left], entities[right], left, right, indicator_col,
                taxonomy, ontology_level=ontology_level, threshold=threshold,
            )
            pair_entries[f"{left} - {right}"] = {
                "by_period": analyzer.dominance_by_period(),
                "ct1_label": left,
                "ct2_label": right,
            }
        data[indicator_label] = pair_entries

    return data
