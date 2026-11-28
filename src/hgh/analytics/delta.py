from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from hgh.io.export import write_html
from hgh.palette import TAB10_PALETTE, color_for_position, ordered_unique


# ---- constants ----

DIVERGING_COLORSCALE = [
    [0.0, "#d73027"],
    [0.25, "#fc8d59"],
    [0.45, "#fee08b"],
    [0.5, "#ffffbf"],
    [0.55, "#d9ef8b"],
    [0.75, "#91cf60"],
    [1.0, "#1a9850"],
]


# ---- private helpers ----

def _rgba(color: str, alpha: float) -> str:
    """Add an alpha channel to a "#rrggbb" or "rgb(r, g, b)" color string
    (hgh.palette.color_for_position returns the latter)."""
    color = color.strip()
    if color.startswith("#"):
        hex_color = color.lstrip("#")
        r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    else:
        r, g, b = (int(float(v)) for v in color.strip("rgb()").split(","))
    return f"rgba({r},{g},{b},{alpha})"


def _macro_positions(by_macro: pd.DataFrame) -> Dict[str, int]:
    """Map each macro name in ``by_macro`` to its 0-based ontology position.

    Reads the ``macro_order`` column DeltaAnalyzer.dominance_by_macro()/
    dominance_by_macro_period() write (taken from the taxonomy's own row
    order -- agnostic to what the categories are named or how many there
    are). Falls back to alphabetical order if that column is missing (e.g.
    a CSV saved before this column existed) -- degrades gracefully rather
    than erroring, though colors/order then won't match the HGH heatmaps
    until the source is regenerated with a current hgh.
    """
    if "macro_order" in by_macro.columns:
        order = by_macro.drop_duplicates("macro").set_index("macro")["macro_order"]
        return {str(k): int(v) for k, v in order.items()}
    macros = sorted(by_macro["macro"].unique())
    return {m: i for i, m in enumerate(macros)}


def _grid_shape(n: int) -> Tuple[int, int]:
    """Prefer 2 rows for readability; widen columns as needed."""
    if n <= 1:
        return 1, max(n, 1)
    rows = 2 if n > 2 else 1
    cols = -(-n // rows)  # ceil division
    return rows, cols


def _rows_by_macro_ordered(
    row_index: Sequence, taxonomy: pd.DataFrame, macro_col: str = "macro", meso_col: str = "meso",
) -> List[Tuple[str, List[str]]]:
    """Group ``row_index`` (meso topic names) into ``(macro, [meso, ...])``
    pairs, in taxonomy ontology order, preserving each meso's relative
    order within its macro -- the row grouping plot_delta_heatmap/
    plot_dominance_map need to build one StackedHeatmapFigure block per
    macro. Works even if row_index isn't already macro-contiguous."""
    meso_to_macro = dict(zip(
        taxonomy[meso_col].astype(str).str.strip(),
        taxonomy[macro_col].astype(str).str.strip(),
    ))
    macro_order_list = ordered_unique(taxonomy[macro_col].astype(str).str.strip())
    groups: Dict[str, List[str]] = {m: [] for m in macro_order_list}
    for r in row_index:
        m = meso_to_macro.get(str(r))
        if m is None:
            continue
        groups.setdefault(m, []).append(str(r))
    return [(m, groups[m]) for m in macro_order_list if groups.get(m)]


def _stacked_flat_heatmap(
    matrix: pd.DataFrame,
    taxonomy: Optional[pd.DataFrame],
    macro_col: str,
    meso_col: str,
    *,
    title: str,
    colorscale,
    zmin: float,
    zmax: float,
    colorbar_title: str,
    colorbar_tickvals: Sequence[float],
    colorbar_ticktext: Sequence[str],
    hovertemplate: str,
) -> go.Figure:
    """
    Build plot_delta_heatmap/plot_dominance_map's figure via
    StackedHeatmapFigure -- the same builder the HGH build/compare figures
    use -- instead of a hand-rolled go.Heatmap, so this toolkit has exactly
    one place that knows how to lay out a hierarchical grid heatmap.

    taxonomy given: one StackedHeatmapFigure block per macro area, so each
    macro's row labels can be tinted with its true identity color the same
    way HGH build/compare already do (StackedHeatmapFigure supports this
    natively via row_label_color; a single shared y-axis can't, since
    Plotly only colors a whole axis's tick font at once, not per tick).

    taxonomy=None: a single unnamed block covering every row -- the
    fallback for when there's no macro grouping to color by. Still routed
    through StackedHeatmapFigure (rather than a bespoke go.Heatmap) so its
    square-cell/tick-font sizing applies here too, for free.

    All blocks share the same colorscale/zmin/zmax (delta and dominance
    each use one scale across all macros, unlike the HGH heatmaps' one
    colorscale per macro), so with more than one block, StackedHeatmapFigure's
    default per-block colorbar would just repeat the same legend under
    every macro. Built with hide_colorbar=True to suppress all of them,
    then one shared colorbar reinstated on the last trace, spanning the
    whole figure. A single block already gets exactly one colorbar for
    free, so this step is skipped in that case.

    Macro names use the class's own "auto" label_orientation (vertical
    when a block is too short to fit the name horizontally, same as HGH
    build/compare) and label_color=<the block's identity color>, so they
    read the same way there. Rotated (vertical) annotations don't
    rasterize correctly in Kaleido's static PNG/webp/tiff export (a Kaleido
    bug, confirmed with a minimal repro against plain StackedHeatmapFigure
    output, unrelated to anything specific to this function) -- but do
    export fine to PDF/SVG (vector formats). hgh.io.export.export_figure
    works around this itself for raster formats, so it isn't this
    function's concern.

    Each macro block also gets accent_color=<its own row_label_color> --
    the same thin identity-colored bar StackedHeatmapFigure already draws
    between the row labels and the cells for the HGH heatmaps, via
    ticklabelstandoff clearing room for it next to the axis.
    """
    from hgh.viz.figure import StackedHeatmapFigure

    x_labels = [str(c) for c in matrix.columns]

    if taxonomy is not None:
        groups = _rows_by_macro_ordered(matrix.index, taxonomy, macro_col, meso_col)
        macro_order_list = ordered_unique(taxonomy[macro_col].astype(str).str.strip())
        position_of = {m: i for i, m in enumerate(macro_order_list)}
        colors = {m: color_for_position(position_of.get(m, 0)) for m, _ in groups}
    else:
        groups = [("", [str(r) for r in matrix.index])]
        colors = {"": None}

    # Plotly's y-axis automargin (on by default, and StackedHeatmapFigure
    # never turns it off) silently widens the left margin at render time
    # when the configured one is too small for the row label text -- but
    # _compute_width() already sized the figure assuming the *configured*
    # margin, so that widening eats into the cell area instead of the
    # figure growing to fit, squashing cells narrower than they are tall.
    # Pinning margin.l generously enough up front (longest label's width
    # plus room for the accent bar/standoff) keeps automargin a no-op.
    y_tickfont_size = 10
    longest_label = max((len(str(r)) for r in matrix.index), default=0)
    margin_l = max(150, int(longest_label * y_tickfont_size * 0.65) + 60)

    builder = StackedHeatmapFigure(
        title=title, x_labels=x_labels,
        hide_colorbar=len(groups) > 1,
        hide_macro_labels=taxonomy is None,
        vertical_spacing=0.0,
        zmin=zmin, zmax=zmax,
        colorbar_title=colorbar_title,
        colorbar_tickvals=list(colorbar_tickvals),
        colorbar_ticktext=list(colorbar_ticktext),
        y_tickfont_size=y_tickfont_size,
        cell_height_px=16,
        margin=dict(l=margin_l, r=240, t=150, b=40),
    )
    for macro, rows in groups:
        sub = matrix.loc[rows]
        color = colors[macro]
        builder.add_heatmap(
            name=macro, row_labels=rows, z=sub.values,
            colorscale=colorscale,
            row_label_color=color, accent_color=color, label_color=color,
        )
    fig = builder.build()

    if len(groups) > 1 and fig.data:
        fig.data[-1].update(
            showscale=True,
            colorbar=dict(
                title=dict(text=colorbar_title),
                tickvals=list(colorbar_tickvals), ticktext=list(colorbar_ticktext),
                thickness=16, x=1.02, outlinewidth=0,
                y=0.5, yanchor="middle", len=0.9,
            ),
        )
    for trace in fig.data:
        trace.update(hovertemplate=hovertemplate)
    return fig


# ---- DeltaAnalyzer ----

class DeltaAnalyzer:
    """Analyzes cell-by-cell differences between two CT evolution matrices."""

    def __init__(
        self,
        ct1: pd.DataFrame,
        ct2: pd.DataFrame,
        ct1_label: str = "CT1",
        ct2_label: str = "CT2",
        tie_threshold: float = 0.01,
    ):
        common_index = ct1.index.intersection(ct2.index)
        common_cols = ct1.columns.intersection(ct2.columns)

        self.ct1 = ct1.reindex(index=common_index, columns=common_cols).fillna(0.0)
        self.ct2 = ct2.reindex(index=common_index, columns=common_cols).fillna(0.0)
        self.ct1_label = ct1_label
        self.ct2_label = ct2_label
        self.tie_threshold = tie_threshold

        self.delta = self.ct1 - self.ct2
        self.dominance = pd.DataFrame(0, index=self.delta.index, columns=self.delta.columns)
        self.dominance[self.delta > tie_threshold] = 1
        self.dominance[self.delta < -tie_threshold] = -1

    def summary_stats(self) -> dict:
        """Get summary statistics of the delta matrix."""
        ct1_leads = int((self.dominance == 1).sum().sum())
        ct2_leads = int((self.dominance == -1).sum().sum())
        ties = int((self.dominance == 0).sum().sum())
        total = ct1_leads + ct2_leads + ties
        l1, l2 = self.ct1_label, self.ct2_label

        return {
            "total_cells": total,
            f"{l1}_leads": ct1_leads,
            f"{l2}_leads": ct2_leads,
            "ties": ties,
            f"{l1}_leads_pct": 100 * ct1_leads / max(total, 1),
            f"{l2}_leads_pct": 100 * ct2_leads / max(total, 1),
            "mean_delta": float(self.delta.values.mean()),
            "std_delta": float(self.delta.values.std()),
            f"max_{l1}_advantage": float(self.delta.values.max()),
            f"max_{l2}_advantage": float(-self.delta.values.min()),
        }

    def dominance_by_period(self) -> pd.DataFrame:
        """Aggregate dominance by period."""
        l1, l2 = self.ct1_label, self.ct2_label
        records = []
        for col in self.delta.columns:
            dom_col = self.dominance[col]
            records.append({
                "period": col,
                f"{l1}_leads": int((dom_col == 1).sum()),
                f"{l2}_leads": int((dom_col == -1).sum()),
                "ties": int((dom_col == 0).sum()),
                "mean_delta": float(self.delta[col].mean()),
            })
        return pd.DataFrame(records)

    def dominance_by_meso(self) -> pd.DataFrame:
        """Aggregate dominance by meso topic."""
        l1, l2 = self.ct1_label, self.ct2_label
        records = []
        for meso in self.delta.index:
            dom_row = self.dominance.loc[meso]
            records.append({
                "meso": meso,
                f"{l1}_leads": int((dom_row == 1).sum()),
                f"{l2}_leads": int((dom_row == -1).sum()),
                "ties": int((dom_row == 0).sum()),
                "mean_delta": float(self.delta.loc[meso].mean()),
                f"{l1}_mean": float(self.ct1.loc[meso].mean()),
                f"{l2}_mean": float(self.ct2.loc[meso].mean()),
            })
        return pd.DataFrame(records).sort_values("mean_delta", ascending=False)

    def dominance_by_macro(
        self,
        taxonomy: pd.DataFrame,
        macro_col: str = "macro",
        meso_col: str = "meso",
    ) -> pd.DataFrame:
        """Aggregate dominance by macro area."""
        l1, l2 = self.ct1_label, self.ct2_label
        meso_to_macro = dict(zip(
            taxonomy[meso_col].astype(str).str.strip(),
            taxonomy[macro_col].astype(str).str.strip(),
        ))
        macro_order = {m: i for i, m in enumerate(ordered_unique(taxonomy[macro_col].astype(str).str.strip()))}

        macro_stats: Dict[str, dict] = {}
        for meso in self.delta.index:
            macro = meso_to_macro.get(str(meso))
            if not macro:
                continue
            if macro not in macro_stats:
                macro_stats[macro] = {"leads1": 0, "leads2": 0, "ties": 0,
                                       "delta_sum": 0, "cell_count": 0}
            dom_row = self.dominance.loc[meso]
            macro_stats[macro]["leads1"] += int((dom_row == 1).sum())
            macro_stats[macro]["leads2"] += int((dom_row == -1).sum())
            macro_stats[macro]["ties"] += int((dom_row == 0).sum())
            macro_stats[macro]["delta_sum"] += float(self.delta.loc[meso].sum())
            macro_stats[macro]["cell_count"] += len(self.delta.columns)

        records = []
        for macro, s in macro_stats.items():
            n = max(s["cell_count"], 1)
            records.append({
                "macro": macro,
                "macro_order": macro_order.get(macro, -1),
                f"{l1}_leads": s["leads1"],
                f"{l2}_leads": s["leads2"],
                "ties": s["ties"],
                "mean_delta": s["delta_sum"] / n,
                "dominance_ratio": s["leads1"] / max(s["leads2"], 1),
            })

        return pd.DataFrame(records).sort_values("mean_delta", ascending=False)

    def dominance_by_macro_period(
        self,
        taxonomy: pd.DataFrame,
        macro_col: str = "macro",
        meso_col: str = "meso",
    ) -> pd.DataFrame:
        """
        Aggregate dominance by macro area AND period, so the gap's evolution
        can be traced separately per discipline instead of collapsing all
        years into one snapshot (dominance_by_macro) or all disciplines into
        one curve (dominance_by_period).
        """
        l1, l2 = self.ct1_label, self.ct2_label
        meso_to_macro = dict(zip(
            taxonomy[meso_col].astype(str).str.strip(),
            taxonomy[macro_col].astype(str).str.strip(),
        ))
        macro_of = {meso: meso_to_macro.get(str(meso)) for meso in self.delta.index}
        macro_order = {m: i for i, m in enumerate(ordered_unique(taxonomy[macro_col].astype(str).str.strip()))}

        records = []
        for period in self.delta.columns:
            dom_col = self.dominance[period]
            delta_col = self.delta[period]
            by_macro: Dict[str, dict] = {}
            for meso in self.delta.index:
                macro = macro_of.get(meso)
                if not macro:
                    continue
                s = by_macro.setdefault(macro, {"leads1": 0, "leads2": 0, "ties": 0, "delta_sum": 0.0, "n": 0})
                dom_val = dom_col.loc[meso]
                s["leads1"] += int(dom_val == 1)
                s["leads2"] += int(dom_val == -1)
                s["ties"] += int(dom_val == 0)
                s["delta_sum"] += float(delta_col.loc[meso])
                s["n"] += 1
            for macro, s in by_macro.items():
                n = max(s["n"], 1)
                records.append({
                    "period": period,
                    "macro": macro,
                    "macro_order": macro_order.get(macro, -1),
                    f"{l1}_leads": s["leads1"],
                    f"{l2}_leads": s["leads2"],
                    "ties": s["ties"],
                    "mean_delta": s["delta_sum"] / n,
                })

        return pd.DataFrame(records)

    def top_differences(self, n: int = 50, direction: str = "absolute") -> pd.DataFrame:
        """Get top N cells with the largest differences."""
        l1, l2 = self.ct1_label, self.ct2_label
        records = []
        for meso in self.delta.index:
            for period in self.delta.columns:
                d = float(self.delta.loc[meso, period])
                records.append({
                    "meso": meso,
                    "period": period,
                    f"{l1}_value": float(self.ct1.loc[meso, period]),
                    f"{l2}_value": float(self.ct2.loc[meso, period]),
                    "delta": d,
                    "abs_delta": abs(d),
                })

        df = pd.DataFrame(records)
        if direction == "ct1":
            df = df.sort_values("delta", ascending=False)
        elif direction == "ct2":
            df = df.sort_values("delta", ascending=True)
        else:
            df = df.sort_values("abs_delta", ascending=False)

        return df.head(n).reset_index(drop=True)

    def gap_trends(self, trend_threshold: float = 0.005, window: int = 5) -> pd.DataFrame:
        """Linear trend of the CT1 - CT2 gap per meso, and whether it closes.

        Fits delta[meso, t] ~ intercept + slope * t (t = 0..n-1, OLS, via
        TemporalDynamicsAnalyzer.compute_trends) and compares the fitted gap
        at the first and last period:

        - "overtaking": the fitted gap changes sign (one CT passes the other);
        - "converging": the fitted gap narrows without changing sign;
        - "diverging": otherwise (the fitted gap widens or stays).

        gap_direction labels the gap's own slope with trend_threshold
        (increasing = moving in CT1's favour). gap_first_window /
        gap_last_window are the mean gap over the first / last `window`
        periods, and the *_leads columns count periods where each CT leads
        by more than tie_threshold (overall and within the last window).
        """
        from hgh.analytics.temporal import TemporalDynamicsAnalyzer

        n_periods = self.delta.shape[1]
        if not 1 <= window <= n_periods:
            raise ValueError(f"window must be between 1 and {n_periods}, got {window}")

        l1, l2 = self.ct1_label, self.ct2_label
        fit = TemporalDynamicsAnalyzer(self.delta, trend_threshold=trend_threshold).compute_trends()
        fit = fit.set_index("meso").loc[self.delta.index]

        start = fit["intercept"]
        end = fit["intercept"] + fit["slope"] * (n_periods - 1)
        status = np.where(np.sign(start) != np.sign(end), "overtaking",
                          np.where(np.abs(end) < np.abs(start), "converging", "diverging"))

        first_cols = list(self.delta.columns[:window])
        last_cols = list(self.delta.columns[-window:])
        last_dom = self.dominance[last_cols]

        return pd.DataFrame({
            "meso": self.delta.index,
            "gap_slope": fit["slope"].values,
            "gap_intercept": start.values,
            "gap_start_fit": start.values,
            "gap_end_fit": end.values,
            "gap_r_squared": fit["r_squared"].values,
            "gap_p_value": fit["p_value"].values,
            "gap_direction": fit["trend_direction"].values,
            "convergence": status,
            "gap_first_window": self.delta[first_cols].mean(axis=1).values,
            "gap_last_window": self.delta[last_cols].mean(axis=1).values,
            f"{l1}_leads": (self.dominance == 1).sum(axis=1).values,
            f"{l2}_leads": (self.dominance == -1).sum(axis=1).values,
            "ties": (self.dominance == 0).sum(axis=1).values,
            f"{l1}_leads_last_window": (last_dom == 1).sum(axis=1).values,
            f"{l2}_leads_last_window": (last_dom == -1).sum(axis=1).values,
        }).reset_index(drop=True)

    def to_long_format(self) -> pd.DataFrame:
        """Convert all matrices to long format for further analysis."""
        l1, l2 = self.ct1_label, self.ct2_label
        records = []
        for meso in self.delta.index:
            for period in self.delta.columns:
                records.append({
                    "meso": meso,
                    "period": period,
                    l1: float(self.ct1.loc[meso, period]),
                    l2: float(self.ct2.loc[meso, period]),
                    "delta": float(self.delta.loc[meso, period]),
                    "dominance": int(self.dominance.loc[meso, period]),
                })
        return pd.DataFrame(records)


# ---- visualization: HGH-style heatmaps ----

def plot_delta_heatmap(
    delta_matrix: pd.DataFrame,
    ct1_label: str,
    ct2_label: str,
    output_path: Optional[Path],
    title: str = None,
    taxonomy: Optional[pd.DataFrame] = None,
    macro_col: str = "macro",
    meso_col: str = "meso",
) -> go.Figure:
    """
    Create an interactive delta heatmap, via StackedHeatmapFigure (the same
    builder the HGH build/compare figures use).

    taxonomy:
        Optional. When given, builds the figure as one stacked block per
        macro area instead of a single unnamed block covering every row,
        so each macro's row labels can be tinted with its true identity
        color and set off from the cells with a thin identity-colored bar
        -- Plotly can't tint individual ticks on a shared axis, only the
        whole axis at once, which is why earlier versions of this figure
        used a separate accent-strip shape instead. All macro blocks share
        the same delta colorscale (unlike the HGH heatmaps' one colorscale
        per macro), so the per-block colorbars StackedHeatmapFigure would
        otherwise draw are suppressed in favor of one shared colorbar,
        same as this figure always showed.
    """
    if title is None:
        title = f"Delta Heatmap: {ct1_label} - {ct2_label}"

    fig = _stacked_flat_heatmap(
        delta_matrix, taxonomy, macro_col, meso_col,
        title=title, colorscale=DIVERGING_COLORSCALE, zmin=-1, zmax=1,
        colorbar_title=f"({ct1_label} - {ct2_label})",
        colorbar_tickvals=[-1, -0.5, 0, 0.5, 1],
        colorbar_ticktext=[f"{ct2_label} +1", "-0.5", "0", "+0.5", f"{ct1_label} +1"],
        hovertemplate="<b>%{y}</b><br><b>%{x}</b><br>Delta: %{z:.3f}<extra></extra>",
    )
    write_html(fig, output_path)
    return fig


def plot_dominance_map(
    dominance_matrix: pd.DataFrame,
    ct1_label: str,
    ct2_label: str,
    output_path: Optional[Path],
    taxonomy: Optional[pd.DataFrame] = None,
    macro_col: str = "macro",
    meso_col: str = "meso",
) -> go.Figure:
    """
    Create a categorical dominance map, via StackedHeatmapFigure (the same
    builder the HGH build/compare figures use).

    taxonomy: see plot_delta_heatmap -- same optional per-macro stacked
    build (one block per macro, real per-block row label colors and accent
    bars, one shared colorbar) instead of a single unnamed block covering
    every row.
    """
    title = f"Dominance Map: {ct1_label} vs {ct2_label}"
    z_normalized = (dominance_matrix.values + 1) / 2
    normalized_matrix = pd.DataFrame(z_normalized, index=dominance_matrix.index, columns=dominance_matrix.columns)

    fig = _stacked_flat_heatmap(
        normalized_matrix, taxonomy, macro_col, meso_col,
        title=title, colorscale=[[0.0, "#e41a1c"], [0.5, "#f0f0f0"], [1.0, "#4daf4a"]], zmin=0, zmax=1,
        colorbar_title="Dominance",
        colorbar_tickvals=[0, 0.5, 1], colorbar_ticktext=[ct2_label, "Tie", ct1_label],
        hovertemplate="<b>%{y}</b><br><b>%{x}</b><extra></extra>",
    )
    write_html(fig, output_path)
    return fig


# ---- visualization: trend lines ----

def plot_delta_trend(
    dominance_by_period: pd.DataFrame,
    ct1_label: str,
    ct2_label: str,
    output_path: Optional[Path],
    by_macro: Optional[pd.DataFrame] = None,
    use_tab10: bool = False,
) -> go.Figure:
    """
    Plot how the gap between two entities evolves year over year.

    Takes the output of DeltaAnalyzer.dominance_by_period() (columns:
    period, {ct1_label}_leads, {ct2_label}_leads, ties, mean_delta) and
    draws the mean delta as a line against a zero reference (tie), plus
    the share of cells each entity leads per period as a stacked area
    underneath.

    by_macro:
        Optional output of DeltaAnalyzer.dominance_by_macro_period()
        (columns: period, macro, mean_delta, ...). When given, overlays one
        thin line per macro area on the top panel, behind the (unchanged,
        now slightly thicker) overall mean delta line -- so the aggregate
        trend can be checked against whether it's representative of every
        discipline or driven by a handful of them. Left as None (default),
        the figure is unchanged from before this parameter existed.

    use_tab10:
        Only relevant when by_macro is given. Default False draws each
        macro line in hgh.palette's identity color for that macro's
        ontology position -- the same color the HGH heatmaps use for it
        (see hgh.palette.color_for_position). True instead uses the
        flatly-categorical "tab10" palette, which separates many lines more
        strongly at the cost of matching nothing else in the toolkit --
        switch to it if a particular by_macro overlay is hard to read with
        the toolkit-matched colors.
    """
    from plotly.subplots import make_subplots

    df = dominance_by_period.copy()
    leads1_col, leads2_col = f"{ct1_label}_leads", f"{ct2_label}_leads"
    total = (df[leads1_col] + df[leads2_col] + df["ties"]).clip(lower=1)
    ct1_share = 100.0 * df[leads1_col] / total
    ct2_share = 100.0 * df[leads2_col] / total

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        row_heights=[0.55, 0.45],
        subplot_titles=("Mean delta over time", "Share of topics led per period (%)"),
    )

    if by_macro is not None:
        positions = _macro_positions(by_macro)
        # Color assignment follows ascending ontology position regardless of draw
        # order, so it stays stable even though traces are added in reverse (see below).
        macros_ascending = sorted(by_macro["macro"].unique(), key=lambda m: positions.get(m, 0))
        if use_tab10:
            color_of = {m: TAB10_PALETTE[positions.get(m, 0) % len(TAB10_PALETTE)] for m in macros_ascending}
        else:
            color_of = {m: color_for_position(positions.get(m, 0)) for m in macros_ascending}

        # Plotly renders this legend bottom-up relative to trace insertion order,
        # so traces are added highest-position-first to read in ontology order top-to-bottom.
        macros = sorted(by_macro["macro"].unique(), key=lambda m: positions.get(m, 0), reverse=True)
        for macro in macros:
            sub = by_macro[by_macro["macro"] == macro].sort_values("period")
            color = color_of[macro]
            fig.add_trace(go.Scatter(
                x=sub["period"], y=sub["mean_delta"], mode="lines", name=macro,
                line=dict(color=_rgba(color, 0.55), width=1.3),
                legendgroup="macro",
            ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df["period"], y=df["mean_delta"], mode="lines+markers",
        name="Mean delta (overall)" if by_macro is not None else "Mean delta",
        line=dict(color="#0b3d66" if by_macro is not None else "#2166ac", width=3 if by_macro is not None else 2),
    ), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="#999999", row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df["period"], y=ct1_share, mode="lines", name=f"{ct1_label} leads",
        stackgroup="share", line=dict(color="#2166ac", width=0.5),
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df["period"], y=ct2_share, mode="lines", name=f"{ct2_label} leads",
        stackgroup="share", line=dict(color="#b2182b", width=0.5),
    ), row=2, col=1)

    fig.update_layout(
        title=dict(text=f"Gap trend: {ct1_label} vs {ct2_label}", x=0.5),
        height=700, width=1000,
        margin=dict(l=70, r=40, t=100, b=50),
    )
    fig.update_yaxes(title_text=f"Mean delta ({ct1_label} - {ct2_label})", row=1, col=1)
    fig.update_yaxes(title_text="% of topics", range=[0, 100], row=2, col=1)
    fig.update_xaxes(title_text="Period", row=2, col=1)

    write_html(fig, output_path)
    return fig


def plot_evolution_trend(
    df: pd.DataFrame,
    left_label: str,
    right_label: str,
    mode: str = "ratio",
    output_path: Optional[Path] = None,
    reference_value: Optional[float] = None,
    period_col: str = "period",
) -> go.Figure:
    """
    Plot a single aggregate indicator series for two entities over time.

    Takes the output of `evolution_trend()` (columns: period, <left_label>,
    <right_label>, ratio, delta) and draws either the ratio (left / right,
    for count-like indicators summed across topics) or the delta (left -
    right, for percentage/ratio-like indicators averaged across topics)
    against a horizontal reference line.

    mode:
        "ratio" -- plots df["ratio"], reference_value defaults to 1.0
        (parity: left equals right).
        "delta" -- plots df["delta"], reference_value defaults to 0.0
        (no gap between left and right).
    """
    if mode not in ("ratio", "delta"):
        raise ValueError("mode must be 'ratio' or 'delta'")
    if reference_value is None:
        reference_value = 1.0 if mode == "ratio" else 0.0

    y_col = "ratio" if mode == "ratio" else "delta"
    y_title = f"{left_label} / {right_label}" if mode == "ratio" else f"{left_label} - {right_label}"

    fig = go.Figure()
    fig.add_hline(y=reference_value, line_dash="dash", line_color="#999999")
    fig.add_trace(go.Scatter(
        x=df[period_col], y=df[y_col], mode="lines+markers",
        name=y_title, line=dict(color="#2166ac", width=2),
    ))
    fig.update_layout(
        title=dict(text=f"Evolution trend: {left_label} vs {right_label} ({mode})", x=0.5),
        height=500, width=900,
        margin=dict(l=70, r=40, t=80, b=50),
    )
    fig.update_yaxes(title_text=y_title)
    fig.update_xaxes(title_text="Period")

    write_html(fig, output_path)
    return fig


# ---- combined multi-indicator small multiples ----

def combine_dominance_data(inputs: Dict[str, Union[str, Path]]) -> Dict[str, dict]:
    """
    Load several `hgh analytics delta --output DIR` results for a combined
    small-multiples view.

    inputs: {indicator_label: delta_output_dir}, e.g.
        {"CNCI": "outputs/world_groups/delta/cnci",
         "Top 10%": "outputs/world_groups/delta/top10"}

    Returns {indicator_label: {"by_period": df, "by_macro": df or None,
    "ct1_label": str, "ct2_label": str}}. by_macro is None if that
    indicator's directory has no dominance_by_macro_period.csv (i.e. its
    `hgh analytics delta` run didn't use --by-macro-trend).
    """
    out: Dict[str, dict] = {}
    for label, d in inputs.items():
        d = Path(d)
        by_period = pd.read_csv(d / "dominance_by_period.csv")
        leads_cols = [c for c in by_period.columns if c.endswith("_leads")]
        if len(leads_cols) != 2:
            raise ValueError(f"{d / 'dominance_by_period.csv'}: expected exactly 2 '*_leads' columns, found {leads_cols}")
        ct1_label = leads_cols[0][: -len("_leads")]
        ct2_label = leads_cols[1][: -len("_leads")]

        macro_path = d / "dominance_by_macro_period.csv"
        by_macro = pd.read_csv(macro_path) if macro_path.exists() else None

        out[label] = {"by_period": by_period, "by_macro": by_macro, "ct1_label": ct1_label, "ct2_label": ct2_label}
    return out


def plot_combined_mean_delta_grid(
    data: Dict[str, dict],
    show_macro: bool = False,
    use_tab10: bool = False,
    output_path: Optional[Path] = None,
) -> go.Figure:
    """
    Small multiples of "mean delta over time", one panel per indicator, each
    with its own y-axis scale (the indicators are not unit-comparable --
    e.g. production's mean delta is in raw documents, CNCI's in a
    world-relative ratio, top10%'s in percentage points). The x-axis
    (period) is shared. One legend for the whole page: the overall mean
    delta line and (if show_macro) each macro area's line are styled
    identically across every panel, so the legend is only shown once (on
    the first panel) rather than repeated per panel.

    data: output of combine_dominance_data().
    show_macro: also draw each panel's per-macro-area lines (requires that
        indicator's directory to have dominance_by_macro_period.csv --
        raises if missing for any selected indicator).
    use_tab10: see plot_delta_trend's use_tab10 (same tuned-toolkit-vs-tab10
        choice, applied identically across all panels).
    """
    from plotly.subplots import make_subplots

    labels = list(data.keys())
    if show_macro:
        missing = [l for l in labels if data[l]["by_macro"] is None]
        if missing:
            raise ValueError(
                f"show_macro=True but these indicators have no dominance_by_macro_period.csv "
                f"(rerun `hgh analytics delta --by-macro-trend` for them): {missing}"
            )

    rows, cols = _grid_shape(len(labels))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=labels, shared_xaxes=True, vertical_spacing=0.12, horizontal_spacing=0.06)

    for i, label in enumerate(labels):
        r, c = divmod(i, cols)
        r, c = r + 1, c + 1
        is_first_panel = (i == 0)
        entry = data[label]
        df = entry["by_period"]

        fig.add_hline(y=0, line_dash="dash", line_color="#999999", row=r, col=c)

        if show_macro:
            by_macro = entry["by_macro"]
            positions = _macro_positions(by_macro)
            macros_ascending = sorted(by_macro["macro"].unique(), key=lambda m: positions.get(m, 0))
            if use_tab10:
                color_of = {m: TAB10_PALETTE[positions.get(m, 0) % len(TAB10_PALETTE)] for m in macros_ascending}
            else:
                color_of = {m: color_for_position(positions.get(m, 0)) for m in macros_ascending}
            # Unlike plot_delta_trend's shared-legendgroup case, this figure's
            # per-macro legendgroups render in the same order traces are added,
            # so draw ascending to read 1..10 top-to-bottom (verified empirically).
            for macro in macros_ascending:
                sub = by_macro[by_macro["macro"] == macro].sort_values("period")
                fig.add_trace(go.Scatter(
                    x=sub["period"], y=sub["mean_delta"], mode="lines", name=macro,
                    line=dict(color=_rgba(color_of[macro], 0.55), width=1.1),
                    legendgroup=f"macro-{macro}", showlegend=is_first_panel,
                ), row=r, col=c)

        fig.add_trace(go.Scatter(
            x=df["period"], y=df["mean_delta"], mode="lines+markers", name="Mean delta (overall)",
            line=dict(color="#0b3d66", width=2.5), marker=dict(size=4),
            legendgroup="overall-mean", showlegend=is_first_panel,
        ), row=r, col=c)

        fig.update_yaxes(title_text=f"{entry['ct1_label']} - {entry['ct2_label']}", row=r, col=c)
        fig.update_xaxes(title_text="Period", row=r, col=c)

    if show_macro:
        # Up to 11 legend entries (10 macro areas + overall mean) would collide
        # with the title/subplot-titles if placed above the grid like the
        # mean-only case below -- put it in a vertical strip on the right instead.
        fig.update_layout(
            title=dict(text="Mean delta over time, by indicator", x=0.5),
            height=380 * rows + 40, width=460 * cols + 220,
            margin=dict(l=60, r=200, t=70, b=60),
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
        )
    else:
        fig.update_layout(
            title=dict(text="Mean delta over time, by indicator", x=0.5),
            height=380 * rows + 80, width=460 * cols,
            margin=dict(l=60, r=40, t=90, b=60),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        )

    write_html(fig, output_path)
    return fig


def plot_combined_mean_delta_grid_by_pair(
    data: Dict[str, Dict[str, dict]],
    use_tab10: bool = False,
    output_path: Optional[Path] = None,
) -> go.Figure:
    """
    Small multiples of "mean delta over time", one panel per indicator
    (same layout as plot_combined_mean_delta_grid), but overlaying one line
    per entity pair instead of one line per macro area -- for comparing
    several entities (e.g. BRICS, G7, Complement) across indicators rather
    than one fixed pair's macro breakdown. These are two different
    breakdown axes and are kept as separate functions rather than merged
    into one with both options: a panel with both per-macro and per-pair
    lines stops being readable (up to 10 macros times 3+ pairs in one
    subplot), so this function intentionally has no by_macro option.

    data: output of hgh.io.incites.pipeline.collect_live_delta_data() --
    {indicator_label: {pair_label: {"by_period": df, "ct1_label": str,
    "ct2_label": str}}}. Pair color is assigned by each pair's position in
    the first indicator's pair ordering (Python dict insertion order),
    kept consistent across every panel.

    use_tab10: see plot_delta_trend's use_tab10 -- same tuned-toolkit-vs-
    tab10 choice, applied identically across all panels and pairs.
    """
    from plotly.subplots import make_subplots

    indicator_labels = list(data.keys())
    if not indicator_labels:
        raise ValueError("data is empty -- no indicators to plot")

    pair_labels = list(next(iter(data.values())).keys())
    if use_tab10:
        pair_color = {p: TAB10_PALETTE[i % len(TAB10_PALETTE)] for i, p in enumerate(pair_labels)}
    else:
        pair_color = {p: color_for_position(i) for i, p in enumerate(pair_labels)}

    rows, cols = _grid_shape(len(indicator_labels))
    fig = make_subplots(
        rows=rows, cols=cols, subplot_titles=indicator_labels,
        shared_xaxes=True, vertical_spacing=0.12, horizontal_spacing=0.06,
    )

    for i, indicator_label in enumerate(indicator_labels):
        r, c = divmod(i, cols)
        r, c = r + 1, c + 1
        is_first_panel = (i == 0)

        fig.add_hline(y=0, line_dash="dash", line_color="#999999", row=r, col=c)

        for pair_label in pair_labels:
            entry = data[indicator_label][pair_label]
            df = entry["by_period"]
            fig.add_trace(go.Scatter(
                x=df["period"], y=df["mean_delta"], mode="lines+markers", name=pair_label,
                line=dict(color=pair_color[pair_label], width=2.2), marker=dict(size=4),
                legendgroup=f"pair-{pair_label}", showlegend=is_first_panel,
            ), row=r, col=c)

        fig.update_yaxes(title_text="mean delta", row=r, col=c)
        fig.update_xaxes(title_text="Period", row=r, col=c)

    fig.update_layout(
        title=dict(text="Mean delta over time, by indicator", x=0.5),
        height=380 * rows + 80, width=460 * cols,
        margin=dict(l=60, r=40, t=90, b=60),
        legend=dict(title="Pair", orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )

    write_html(fig, output_path)
    return fig


def plot_combined_share_grid(
    data: Dict[str, dict],
    output_path: Optional[Path] = None,
) -> go.Figure:
    """
    Small multiples of "share of topics led per period", one stacked-area
    panel per indicator, sharing one legend (the two colors -- ct1 leads /
    ct2 leads -- mean the same thing on every panel, so it's only shown
    once, on the first panel).

    data: output of combine_dominance_data().
    """
    from plotly.subplots import make_subplots

    labels = list(data.keys())
    rows, cols = _grid_shape(len(labels))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=labels, shared_xaxes=True, vertical_spacing=0.12, horizontal_spacing=0.06)

    for i, label in enumerate(labels):
        r, c = divmod(i, cols)
        r, c = r + 1, c + 1
        is_first_panel = (i == 0)
        entry = data[label]
        df = entry["by_period"]
        ct1_label, ct2_label = entry["ct1_label"], entry["ct2_label"]
        leads1_col, leads2_col = f"{ct1_label}_leads", f"{ct2_label}_leads"
        total = (df[leads1_col] + df[leads2_col] + df["ties"]).clip(lower=1)
        ct1_share = 100.0 * df[leads1_col] / total
        ct2_share = 100.0 * df[leads2_col] / total

        fig.add_trace(go.Scatter(
            x=df["period"], y=ct1_share, mode="lines", name=f"{ct1_label} leads",
            stackgroup=f"share-{i}", line=dict(color="#2166ac", width=0.5),
            legendgroup="ct1-leads", showlegend=is_first_panel,
        ), row=r, col=c)
        fig.add_trace(go.Scatter(
            x=df["period"], y=ct2_share, mode="lines", name=f"{ct2_label} leads",
            stackgroup=f"share-{i}", line=dict(color="#b2182b", width=0.5),
            legendgroup="ct2-leads", showlegend=is_first_panel,
        ), row=r, col=c)

        fig.update_yaxes(title_text="% of topics", range=[0, 100], row=r, col=c)
        fig.update_xaxes(title_text="Period", row=r, col=c)

    fig.update_layout(
        title=dict(text="Share of topics led per period, by indicator", x=0.5),
        height=340 * rows + 80, width=460 * cols,
        margin=dict(l=60, r=40, t=90, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )

    write_html(fig, output_path)
    return fig
