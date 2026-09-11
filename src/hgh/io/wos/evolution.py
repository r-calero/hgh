"""Visualise a local-evolution summary CSV produced by compute_indicators."""

from __future__ import annotations

from pathlib import Path
from typing import Union, Optional, Sequence

import pandas as pd
import plotly.graph_objects as go
import plotly.colors as pc
from plotly.subplots import make_subplots

from hgh.io.export import write_html

# Phase annotations derived from typical WoS citation-topic coverage history
_DEFAULT_PHASES = [
    {"x0": None, "x1": 1979, "label": "Latency",   "color": "rgba(200,200,200,0.15)"},
    {"x0": 1980, "x1": 1999, "label": "Emergence", "color": "rgba(255,220,100,0.15)"},
    {"x0": 2000, "x1": None, "label": "Expansion", "color": "rgba(100,180,255,0.12)"},
]


def plot_evolution(
    data: Union[pd.DataFrame, str, Path],
    *,
    title: str = "Citation Evolution",
    show_phases: bool = True,
    output_html: Union[str, Path, None] = None,
    auto_open: bool = False,
    return_figure: bool = False,
) -> Optional[go.Figure]:
    """
    Build an interactive dual-panel evolution chart from a local-evolution CSV.

    Top panel   -  bars: annual citations (n_records);
                 line on secondary Y: cumulative citations (n_records_cumulative).
    Bottom panel  -  line: distinct active topics per year (n_topics).

    Parameters
    ----------
    data:
        DataFrame or path to ``local_evolution_{period}.csv``.
    title:
        Chart title.
    show_phases:
        Overlay shaded regions for Latency / Emergence / Expansion phases.
    output_html:
        Save to HTML when given.  When None the figure is returned or shown.
    auto_open:
        Open the saved HTML in a browser (only when output_html is set).
    return_figure:
        Return the ``go.Figure`` object even when output_html is set.

    Returns
    -------
    ``go.Figure`` when ``output_html`` is None or ``return_figure`` is True,
    otherwise None.
    """
    if not isinstance(data, pd.DataFrame):
        data = pd.read_csv(str(data))

    _check_columns(data)
    df = data.copy()
    years = df["year"].tolist()
    y_min, y_max = min(years), max(years)

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.68, 0.32],
        vertical_spacing=0.06,
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
    )

    # -- Top panel ------------------------------------------------------------
    fig.add_trace(
        go.Bar(
            x=df["year"],
            y=df["n_records"],
            name="Annual citations",
            marker_color="rgba(31, 90, 166, 0.75)",
            hovertemplate="%{x}: %{y:,} citations<extra></extra>",
        ),
        row=1, col=1, secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["n_records_cumulative"],
            name="Cumulative citations",
            mode="lines",
            line=dict(color="rgba(214, 39, 40, 0.85)", width=2, dash="dot"),
            hovertemplate="%{x}: %{y:,} cumulative<extra></extra>",
        ),
        row=1, col=1, secondary_y=True,
    )

    # -- Bottom panel ---------------------------------------------------------
    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["n_topics"],
            name="Active topics",
            mode="lines+markers",
            line=dict(color="rgba(46, 125, 50, 0.9)", width=2),
            marker=dict(size=4),
            hovertemplate="%{x}: %{y} topics<extra></extra>",
        ),
        row=2, col=1,
    )

    # -- Phase shading --------------------------------------------------------
    if show_phases:
        for phase in _DEFAULT_PHASES:
            x0 = phase["x0"] if phase["x0"] is not None else y_min
            x1 = phase["x1"] if phase["x1"] is not None else y_max
            x0 = max(x0, y_min)
            x1 = min(x1, y_max)
            if x0 > x1:
                continue
            fig.add_vrect(
                x0=x0 - 0.5, x1=x1 + 0.5,
                fillcolor=phase["color"],
                line_width=0,
                row=1, col=1,
                annotation_text=phase["label"],
                annotation_position="top left",
                annotation_font_size=10,
                annotation_font_color="grey",
            )
            fig.add_vrect(
                x0=x0 - 0.5, x1=x1 + 0.5,
                fillcolor=phase["color"],
                line_width=0,
                row=2, col=1,
            )

    # -- Layout ---------------------------------------------------------------
    fig.update_layout(
        title=dict(text=title, font_size=14),
        legend=dict(orientation="h", y=1.04, x=0),
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=60, r=80, t=60, b=40),
        height=520,
    )

    fig.update_yaxes(title_text="Annual citations", row=1, col=1, secondary_y=False,
                     gridcolor="rgba(0,0,0,0.06)")
    fig.update_yaxes(title_text="Cumulative", row=1, col=1, secondary_y=True,
                     showgrid=False)
    fig.update_yaxes(title_text="Active topics", row=2, col=1,
                     gridcolor="rgba(0,0,0,0.06)")
    fig.update_xaxes(showgrid=False)

    # -- Output ---------------------------------------------------------------
    if output_html is not None:
        write_html(fig, output_html, auto_open=auto_open)
        return fig if return_figure else None

    return fig


def plot_evolution_comparison(
    sources: Sequence[Union[pd.DataFrame, str, Path]],
    labels: Sequence[str],
    *,
    title: str = "Citation Evolution  -  Comparison",
    output_html: Union[str, Path, None] = None,
    auto_open: bool = False,
    return_figure: bool = False,
) -> Optional[go.Figure]:
    """
    Compare N evolution series on a shared timeline.

    Three panels (shared X axis):
      1. ``n_records`` normalised [0, 1]   -  shape and timing of annual citations
      2. ``n_topics``  absolute            -  topical diversity (same taxonomy for all)
      3. Annual growth rate                -  ``(n[t]-n[t-1])/n[t-1]`` as percentage

    Each series gets a colour from Plotly's qualitative palette (cycles for N > 10).
    A vertical dashed line marks the first year with ``n_records > 0`` for each corpus,
    annotated with the corpus label, so co-occurrence periods are visible.

    Parameters
    ----------
    sources:
        Sequence of DataFrames or paths to ``local_evolution_{period}.csv`` files.
    labels:
        Display name for each source (same order as *sources*).
    title:
        Chart title.
    output_html:
        Save to HTML when given.
    auto_open:
        Open the saved HTML in a browser (only when *output_html* is set).
    return_figure:
        Return the ``go.Figure`` even when *output_html* is set.
    """
    if len(sources) != len(labels):
        raise ValueError("sources and labels must have the same length.")
    if len(sources) < 2:
        raise ValueError("Provide at least 2 sources to compare.")

    palette = pc.qualitative.Plotly  # 10 distinct colours; cycles for N > 10
    series: list[tuple[str, pd.DataFrame]] = []
    for src, lbl in zip(sources, labels):
        df = src if isinstance(src, pd.DataFrame) else pd.read_csv(str(src))
        _check_columns(df)
        series.append((lbl, df.copy()))

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.40, 0.35, 0.25],
        vertical_spacing=0.05,
    )

    for i, (label, df) in enumerate(series):
        color = palette[i % len(palette)]
        df = df.sort_values("year")

        # -- Panel 1: n_records normalised ------------------------------------
        max_r = df["n_records"].max()
        norm = df["n_records"] / max_r if max_r > 0 else df["n_records"]
        fig.add_trace(
            go.Scatter(
                x=df["year"], y=norm,
                name=label,
                mode="lines",
                line=dict(color=color, width=2),
                legendgroup=label,
                hovertemplate=f"{label}  -  %{{x}}: %{{y:.2f}}<extra></extra>",
            ),
            row=1, col=1,
        )

        # -- Panel 2: n_records absolute ---------------------------------------
        fig.add_trace(
            go.Scatter(
                x=df["year"], y=df["n_records"],
                name=label,
                mode="lines",
                line=dict(color=color, width=2),
                legendgroup=label,
                showlegend=False,
                hovertemplate=f"{label}  -  %{{x}}: %{{y:,}} citations<extra></extra>",
            ),
            row=2, col=1,
        )

        # -- Panel 3: n_topics absolute ----------------------------------------
        fig.add_trace(
            go.Scatter(
                x=df["year"], y=df["n_topics"],
                name=label,
                mode="lines",
                line=dict(color=color, width=2),
                legendgroup=label,
                showlegend=False,
                hovertemplate=f"{label}  -  %{{x}}: %{{y}} topics<extra></extra>",
            ),
            row=3, col=1,
        )

        # -- Origin marker: first year with n_records > 0 ---------------------
        active = df.loc[df["n_records"] > 0, "year"]
        if not active.empty:
            origin = int(active.iloc[0])
            for row in (1, 2, 3):
                fig.add_vline(
                    x=origin,
                    line=dict(color=color, width=1.2, dash="dot"),
                    row=row, col=1,
                )
            fig.add_annotation(
                x=origin, y=1.0,
                text=label,
                showarrow=False,
                xref="x", yref="y",
                font=dict(size=9, color=color),
                textangle=-90,
                xanchor="right",
                yanchor="top",
                row=1, col=1,
            )

    # -- Layout ----------------------------------------------------------------
    fig.update_layout(
        title=dict(text=title, font_size=14),
        legend=dict(orientation="h", y=1.04, x=0),
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=60, r=40, t=60, b=40),
        height=620,
    )

    fig.update_yaxes(title_text="Normalised citations", row=1, col=1,
                     range=[-0.02, 1.08], gridcolor="rgba(0,0,0,0.06)")
    fig.update_yaxes(title_text="Annual citations", row=2, col=1,
                     gridcolor="rgba(0,0,0,0.06)")
    fig.update_yaxes(title_text="Active topics", row=3, col=1,
                     gridcolor="rgba(0,0,0,0.06)")
    fig.update_xaxes(showgrid=False)

    # -- Output ----------------------------------------------------------------
    if output_html is not None:
        write_html(fig, output_html, auto_open=auto_open)
        return fig if return_figure else None

    return fig


def _check_columns(df: pd.DataFrame) -> None:
    required = {"year", "n_records", "n_records_cumulative", "n_topics"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in evolution CSV: {', '.join(sorted(missing))}")
