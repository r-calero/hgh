from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go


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


# ---- visualization ----

DIVERGING_COLORSCALE = [
    [0.0, "#d73027"],
    [0.25, "#fc8d59"],
    [0.45, "#fee08b"],
    [0.5, "#ffffbf"],
    [0.55, "#d9ef8b"],
    [0.75, "#91cf60"],
    [1.0, "#1a9850"],
]


def plot_delta_heatmap(
    delta_matrix: pd.DataFrame,
    ct1_label: str,
    ct2_label: str,
    output_path: Optional[Path],
    title: str = None,
) -> go.Figure:
    """Create an interactive delta heatmap."""
    if title is None:
        title = f"Delta Heatmap: {ct1_label} - {ct2_label}"

    n_rows = len(delta_matrix.index)
    height = max(400, min(50 + n_rows * 18, 3000))

    fig = go.Figure(data=go.Heatmap(
        z=delta_matrix.values,
        x=[str(c) for c in delta_matrix.columns],
        y=[str(r) for r in delta_matrix.index],
        colorscale=DIVERGING_COLORSCALE,
        zmin=-1, zmax=1,
        colorbar=dict(
            title=f"({ct1_label} - {ct2_label})",
            tickvals=[-1, -0.5, 0, 0.5, 1],
            ticktext=[f"{ct2_label} +1", "-0.5", "0", "+0.5", f"{ct1_label} +1"],
        ),
        hovertemplate="<b>%{y}</b><br><b>%{x}</b><br>Delta: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, x=0.5),
        xaxis=dict(title="Period", tickangle=45, side="top"),
        yaxis=dict(title="Meso Topic", autorange="reversed"),
        height=height, width=1000,
        margin=dict(l=200, r=100, t=100, b=50),
    )
    if output_path is not None:
        fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig


def plot_dominance_map(
    dominance_matrix: pd.DataFrame,
    ct1_label: str,
    ct2_label: str,
    output_path: Optional[Path],
) -> go.Figure:
    """Create a categorical dominance map."""
    n_rows = len(dominance_matrix.index)
    height = max(400, min(50 + n_rows * 18, 3000))

    z_normalized = (dominance_matrix.values + 1) / 2
    colorscale = [[0.0, "#e41a1c"], [0.5, "#f0f0f0"], [1.0, "#4daf4a"]]

    fig = go.Figure(data=go.Heatmap(
        z=z_normalized,
        x=[str(c) for c in dominance_matrix.columns],
        y=[str(r) for r in dominance_matrix.index],
        colorscale=colorscale,
        zmin=0, zmax=1,
        colorbar=dict(
            title="Dominance",
            tickvals=[0, 0.5, 1],
            ticktext=[ct2_label, "Tie", ct1_label],
        ),
        hovertemplate="<b>%{y}</b><br><b>%{x}</b><extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"Dominance Map: {ct1_label} vs {ct2_label}", x=0.5),
        xaxis=dict(title="Period", tickangle=45, side="top"),
        yaxis=dict(title="Meso Topic", autorange="reversed"),
        height=height, width=1000,
        margin=dict(l=200, r=100, t=100, b=50),
    )
    if output_path is not None:
        fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig


# Qualitative palette for up to 10 macro areas (matplotlib "tab10" hex values),
# used only when plot_delta_trend's optional by_macro overlay is requested and
# use_tab10=True is passed explicitly.
_MACRO_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]

# Sample points into hgh.viz.figure.DEFAULT_COLORSCALES, one per macro (in the
# same 1-indexed order the HGH heatmaps assign them). The default 0.75 sample
# collides for macros that share a colorscale family in that list (3 Greens /
# 7 YlGn / 10 BuGn; 1 Blues / 9 PuBu; 2 Reds / 8 YlOrRd all read as nearly the
# same hue at 0.75) -- these points are chosen so each of the 10 stays a
# recognizable member of its real HGH color family while remaining visually
# distinct from the others in a 10-line trend chart.
_TOOLKIT_SAMPLE_POINTS = [0.75, 0.75, 0.85, 0.75, 0.75, 0.75, 0.35, 0.35, 0.35, 0.45]


def _toolkit_macro_color(macro_num: int) -> str:
    """The same colorscale family hgh.viz.figure assigns this macro index,
    sampled at a point chosen to stay distinct from any colliding sibling."""
    from hgh.viz.figure import DEFAULT_COLORSCALES, _sample_colorscale_color

    i = (macro_num - 1) % len(DEFAULT_COLORSCALES)
    point = _TOOLKIT_SAMPLE_POINTS[i % len(_TOOLKIT_SAMPLE_POINTS)]
    rgb = _sample_colorscale_color(DEFAULT_COLORSCALES[i], point)
    r, g, b = (int(v) for v in rgb.strip("rgb()").split(","))
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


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
        macro line in the same colorscale family hgh.viz.figure uses for
        that macro in the HGH heatmaps (tuned to stay distinguishable
        across all 10 -- see _TOOLKIT_SAMPLE_POINTS), so this chart matches
        the rest of the toolkit's macro color identity. True instead uses
        the flatly-categorical "tab10" palette, which separates all 10
        lines more strongly at the cost of matching nothing else in the
        toolkit -- switch to it if a particular by_macro overlay is hard to
        read with the toolkit-matched colors.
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
        def _macro_num(m: str) -> int:
            try:
                return int(m.split(" ", 1)[0])
            except ValueError:
                return 0
        # Color assignment follows ascending macro number regardless of draw order,
        # so it stays stable even though traces are added in reverse (see below).
        macros_ascending = sorted(by_macro["macro"].unique(), key=_macro_num)
        if use_tab10:
            color_of = {m: _MACRO_PALETTE[i % len(_MACRO_PALETTE)] for i, m in enumerate(macros_ascending)}
        else:
            color_of = {m: _toolkit_macro_color(_macro_num(m)) for m in macros_ascending}

        # Plotly renders this legend bottom-up relative to trace insertion order,
        # so traces are added highest-number-first to read 1..10 top-to-bottom.
        macros = sorted(by_macro["macro"].unique(), key=_macro_num, reverse=True)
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

    if output_path is not None:
        fig.write_html(str(output_path), include_plotlyjs="cdn")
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

    if output_path is not None:
        fig.write_html(str(output_path), include_plotlyjs="cdn")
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


def _grid_shape(n: int) -> Tuple[int, int]:
    """Prefer 2 rows for readability; widen columns as needed."""
    if n <= 1:
        return 1, max(n, 1)
    rows = 2 if n > 2 else 1
    cols = -(-n // rows)  # ceil division
    return rows, cols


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

    def _macro_num(m: str) -> int:
        try:
            return int(m.split(" ", 1)[0])
        except ValueError:
            return 0

    for i, label in enumerate(labels):
        r, c = divmod(i, cols)
        r, c = r + 1, c + 1
        is_first_panel = (i == 0)
        entry = data[label]
        df = entry["by_period"]

        fig.add_hline(y=0, line_dash="dash", line_color="#999999", row=r, col=c)

        if show_macro:
            by_macro = entry["by_macro"]
            macros_ascending = sorted(by_macro["macro"].unique(), key=_macro_num)
            if use_tab10:
                color_of = {m: _MACRO_PALETTE[j % len(_MACRO_PALETTE)] for j, m in enumerate(macros_ascending)}
            else:
                color_of = {m: _toolkit_macro_color(_macro_num(m)) for m in macros_ascending}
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

    if output_path is not None:
        fig.write_html(str(output_path), include_plotlyjs="cdn")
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

    if output_path is not None:
        fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig
