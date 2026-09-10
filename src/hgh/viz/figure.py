from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hgh.palette import (
    DEFAULT_COLORSCALES,
    color_for_position,
    sample_colorscale_color as _sample_colorscale_color,
)


# -- default visual configuration --

DEFAULT_FIGURE_CONFIG: Dict = {
    # Cell sizing (square cells by default)
    "auto_height": True,
    "auto_width": True,
    "cell_height_px": 16,
    "cell_width_px": 16,
    "trace_gap_px": 6,
    "min_height_px": 500,
    "min_width_px": 800,
    "max_height_px": 32000,
    "max_width_px": 32000,

    # Labels and title
    "label_mode": "center",       # "center" | "top"
    "label_orientation": "auto",  # "auto" | "vertical" | "horizontal"
    "char_width_px": 7,           # estimated pixel width per character (used by auto-orientation)
    "y_ticklabel_standoff": 6,
    "title_font_size": 16,
    "x_tickfont_size": 11,
    "y_tickfont_size": 10,

    # Colorbar
    "colorbar_x": 1.02,
    "colorbar_thickness": 12,
    "label_gap_px": 42,

    # Margins
    "margin": {"l": 90, "r": 235, "t": 130, "b": 35},

    # Title
    "title_wrap_chars": 70,
    "title_y": 0.99,
    "title_pad_b": 26,

    # Data range
    "zmin": 0.0,
    "zmax": 1.0,
    "vertical_spacing": 0.0,

    # Overview / image mode (all default False/None  -  no behavior change)
    "hide_row_labels": False,   # suppress y-axis tick labels; auto-shrinks left margin
    "hide_colorbar": False,     # suppress colorbars on all traces
    "hide_macro_labels": False, # skip right-side macro name annotations
    "color_row_labels_by_macro": False,  # tint each meso row's tick label with its macro's color (default black)
    "static_plot": False,       # write HTML with staticPlot:true (non-interactive)
    "detail_link": None,        # URL/path opened on click; also triggers legend injection
}

# -- internal data structures --

@dataclass
class _TraceSpec:
    name: str
    rows: List[str]
    z: np.ndarray
    colorscale: str
    label_color: Optional[str] = None
    accent_color: Optional[str] = None
    row_label_color: Optional[str] = None
    # This macro's tuned identity color (hgh.palette.color_for_position),
    # always populated by the caller regardless of label_color/accent_color/
    # row_label_color -- those three decide *whether* a color shows up
    # somewhere (macro title, accent bar, row labels); this is *what* color,
    # kept in one place so a legend or other fallback never has to re-derive
    # it (and risk falling back to an untuned flat sample of .colorscale).
    identity_color: Optional[str] = None


@dataclass
class _MacroRowData:
    macro: str
    row_labels: List[str]
    z_list: List[pd.DataFrame]
    colorscale: str
    identity_color: Optional[str] = None


def _build_overview_script(
    detail_link: Optional[str],
    legend_entries: List[Tuple[str, str]],
) -> str:
    """
    Return a JS post_script for overview HTML files.

    Adds a click-to-open handler when ``detail_link`` is provided, and injects
    an HTML color legend below the figure when ``legend_entries`` is non-empty.
    """
    parts: List[str] = []

    if detail_link:
        safe = detail_link.replace("'", "\\'")
        parts.append(
            "(function(){"
            "var d=document.querySelector('.js-plotly-plot');"
            "if(!d)return;"
            "d.style.cursor='pointer';"
            "d.title='Click to open interactive view';"
            f"d.addEventListener('click',function(){{window.open('{safe}','_blank');}});"
            "})();"
        )

    if legend_entries:
        items = "".join(
            f"<li style='display:flex;align-items:center;gap:5px;margin:2px 0'>"
            f"<span style='display:inline-block;width:11px;height:11px;"
            f"background:{color};border-radius:2px;flex-shrink:0'></span>"
            f"<span style='font-size:10px;color:#333'>{name}</span></li>"
            for name, color in legend_entries
        )
        parts.append(
            "(function(){"
            "var d=document.querySelector('.js-plotly-plot');"
            "if(!d)return;"
            "var lg=document.createElement('div');"
            "lg.style.cssText='font-family:sans-serif;margin-top:4px;padding:2px 6px';"
            f"lg.innerHTML=\"<ul style='list-style:none;margin:0;padding:0'>{items}</ul>\";"
            "d.parentNode.insertBefore(lg,d.nextSibling);"
            "})();"
        )

    return "\n".join(parts)


# -- StackedHeatmapFigure --

class StackedHeatmapFigure:
    """
    Stacked single-column heatmaps sharing the same X axis.

    Each heatmap (trace) occupies one subplot row, sized proportionally to its
    number of data rows.  Colorbars and macro-level label annotations are placed
    to the right of the plot area.

    Label orientation is controlled by ``label_orientation``:
      - "auto"        -  vertical when the label text fits in the subplot height,
                       horizontal otherwise.  The pixel comparison is:
                           len(label) * char_width_px <= n_rows * cell_height_px
      - "vertical"    -  always rotate 90 degrees
      - "horizontal"  -  always horizontal

    Square cells are achieved by controlling both figure height and width:
      height ~ total_rows * cell_height_px + overhead
      width  ~ n_cols   * cell_width_px  + overhead
    """

    def __init__(
        self,
        title: str,
        year_start: int = 0,
        year_end: int = 0,
        html_path: Optional[Union[str, Path]] = None,
        *,
        x_labels: Optional[Sequence[Union[str, int]]] = None,

        # Auto-height
        auto_height: bool = True,
        cell_height_px: int = 22,
        trace_gap_px: int = 12,
        min_height_px: int = 700,
        max_height_px: int = 32000,

        # Auto-width
        auto_width: bool = True,
        cell_width_px: Optional[int] = None,
        min_width_px: int = 900,
        max_width_px: int = 32000,

        # Fallback explicit dimensions (used when auto_* is False)
        height: int = 900,
        width: int = 1200,

        margin: Optional[dict] = None,
        label_mode: str = "center",           # "center" | "top"
        label_orientation: str = "auto",      # "auto" | "vertical" | "horizontal"
        char_width_px: int = 7,

        # Colorbar positioning
        colorbar_x: float = 1.02,
        colorbar_thickness: int = 16,
        label_gap_px: int = 42,

        title_wrap_chars: int = 70,
        vertical_spacing: float = 0.0,
        zmin: float = 0.0,
        zmax: float = 1.0,

        # Title styling
        title_font_size: int = 28,
        title_y: float = 0.99,
        title_pad_b: int = 26,

        # Margins
        left_margin: int = 95,
        top_margin: int = 150,
        right_margin: int = 240,
        bottom_margin: int = 40,

        # Y label spacing
        y_ticklabel_standoff: int = 8,

        # Tick font sizing
        x_tickfont_size: Optional[int] = None,
        y_tickfont_size: Optional[int] = None,

        # Overview / image mode
        hide_row_labels: bool = False,
        hide_colorbar: bool = False,
        hide_macro_labels: bool = False,

        # Shared colorbar tick overrides (used by relative/diverging value modes)
        colorbar_title: str = "",
        colorbar_tickvals: Optional[Sequence[float]] = None,
        colorbar_ticktext: Optional[Sequence[str]] = None,

        # Per-macro accent bar drawn left of the row labels (macro identity cue)
        accent_width_px: int = 10,
        accent_gap_px: int = 3,

        # Extra horizontal offset added to the macro label when the shared
        # colorbar carries long tick text (e.g. relative/diverging value mode)
        macro_label_extra_shift_px: int = 0,
    ) -> None:
        if label_mode not in {"center", "top"}:
            raise ValueError("label_mode must be 'center' or 'top'")
        if label_orientation not in {"auto", "vertical", "horizontal"}:
            raise ValueError("label_orientation must be 'auto', 'vertical', or 'horizontal'")

        self.title = title
        self.html_path = Path(html_path) if html_path is not None else None

        if x_labels is not None:
            self.years = [str(x) for x in x_labels]
        else:
            if year_end < year_start:
                raise ValueError("year_end must be >= year_start")
            self.years = [str(y) for y in range(year_start, year_end + 1)]

        # Height sizing
        self.auto_height = bool(auto_height)
        self.cell_height_px = int(cell_height_px)
        self.trace_gap_px = int(trace_gap_px)
        self.min_height_px = int(min_height_px)
        self.max_height_px = int(max_height_px)
        self._explicit_height = int(height)

        # Width sizing
        self.auto_width = bool(auto_width)
        self.cell_width_px = int(cell_width_px) if cell_width_px is not None else None
        self.min_width_px = int(min_width_px)
        self.max_width_px = int(max_width_px)
        self._explicit_width = int(width)

        self.margin = margin or dict(l=left_margin, r=right_margin, t=top_margin, b=bottom_margin)

        self.label_mode = label_mode
        self.label_orientation = label_orientation
        self._char_width_px = int(char_width_px)
        self.colorbar_x = float(colorbar_x)
        self.colorbar_thickness = int(colorbar_thickness)
        self.label_gap_px = int(label_gap_px)
        self.title_wrap_chars = int(title_wrap_chars)
        self.vertical_spacing = float(vertical_spacing)
        self.zmin = float(zmin)
        self.zmax = float(zmax)
        self.title_font_size = int(title_font_size)
        self.title_y = max(0.0, min(float(title_y), 1.0))
        self.title_pad_b = int(title_pad_b)
        self.y_ticklabel_standoff = int(y_ticklabel_standoff)
        self.x_tickfont_size = int(x_tickfont_size) if x_tickfont_size is not None else None
        self.y_tickfont_size = int(y_tickfont_size) if y_tickfont_size is not None else None
        self.hide_row_labels = bool(hide_row_labels)
        self.hide_colorbar = bool(hide_colorbar)
        self.hide_macro_labels = bool(hide_macro_labels)

        self.colorbar_title = colorbar_title
        self.colorbar_tickvals = list(colorbar_tickvals) if colorbar_tickvals is not None else None
        self.colorbar_ticktext = list(colorbar_ticktext) if colorbar_ticktext is not None else None
        self.accent_width_px = int(accent_width_px)
        self.accent_gap_px = int(accent_gap_px)
        self.macro_label_extra_shift_px = int(macro_label_extra_shift_px)

        self._traces: List[_TraceSpec] = []
        self._fig: Optional[go.Figure] = None

    def add_heatmap(
        self,
        *,
        name: str,
        row_labels: Sequence[str],
        z: Union[np.ndarray, Sequence],
        colorscale: str,
        invert_display_order: bool = True,
        sort_rows_ascending: Optional[bool] = None,  # deprecated alias
        label_color: Optional[str] = None,
        accent_color: Optional[str] = None,
        row_label_color: Optional[str] = None,
        identity_color: Optional[str] = None,
        preserve_nan: bool = False,
    ) -> None:
        """
        Add one stacked heatmap block.

        ``invert_display_order=True`` reverses the row array so that Plotly
        (which renders y[0] at the bottom) shows the first element at the top.

        ``label_color``/``accent_color`` tint the macro name annotation and
        the accent bar drawn left of the row labels; used to keep the macro
        identity visible when the cell colorscale itself is shared across
        macros (e.g. a diverging value mode) instead of one scale per macro.

        ``row_label_color`` tints this block's meso row tick labels (the
        y-axis text itself, not the macro name annotation) -- independent of
        label_color/accent_color, so it can be turned on in any value mode
        without also triggering the accent bar or a recolored macro title.

        ``preserve_nan=True`` keeps NaN cells as gaps (not filled to zmin)
        instead of the default 0.0 fill  -  used when 0 is a meaningful value
        distinct from "no data".
        """
        if sort_rows_ascending is not None:
            # honour deprecated alias
            invert_display_order = sort_rows_ascending

        rows = list(row_labels)
        z_arr = np.asarray(z, dtype=float)

        if z_arr.ndim != 2:
            raise ValueError("z must be a 2D array-like")
        if z_arr.shape[0] != len(rows):
            raise ValueError("z rows must match len(row_labels)")
        if z_arr.shape[1] != len(self.years):
            raise ValueError(f"z must have {len(self.years)} columns (one per x label)")

        if preserve_nan:
            finite = np.isfinite(z_arr)
            z_arr = np.where(finite, np.clip(z_arr, self.zmin, self.zmax), np.nan)
        else:
            z_arr = np.nan_to_num(z_arr, nan=0.0, posinf=self.zmax, neginf=self.zmin)
            z_arr = np.clip(z_arr, self.zmin, self.zmax)

        if invert_display_order:
            rows = rows[::-1]
            z_arr = z_arr[::-1, :]

        self._traces.append(_TraceSpec(
            name=name, rows=rows, z=z_arr, colorscale=colorscale,
            label_color=label_color, accent_color=accent_color,
            row_label_color=row_label_color, identity_color=identity_color,
        ))
        self._fig = None

    def build(self) -> go.Figure:
        """Build and return the Plotly figure."""
        if not self._traces:
            raise RuntimeError("No heatmaps added. Call add_heatmap() first.")

        n = len(self._traces)
        raw = np.array([max(len(t.rows), 1) for t in self._traces], dtype=float)
        row_heights = (raw / raw.sum()).tolist()

        fig = make_subplots(
            rows=n, cols=1,
            shared_xaxes=True,
            vertical_spacing=self.vertical_spacing,
            row_heights=row_heights,
        )

        base_colorbar = dict(
            title=dict(text=self.colorbar_title), len=0.8,
            thickness=self.colorbar_thickness,
            x=self.colorbar_x,
            outlinewidth=0,
        )
        if self.colorbar_tickvals is not None:
            base_colorbar["tickvals"] = self.colorbar_tickvals
            base_colorbar["ticktext"] = self.colorbar_ticktext

        for i, t in enumerate(self._traces, start=1):
            fig.add_trace(
                go.Heatmap(
                    z=t.z,
                    x=self.years,
                    y=t.rows,
                    colorscale=t.colorscale,
                    zmin=self.zmin,
                    zmax=self.zmax,
                    hovertemplate=(
                        "<b>%{x}</b><br><b>%{y}</b><br>"
                        "Value: %{z:.4f}<br><extra>%{fullData.name}</extra>"
                    ),
                    name=t.name,
                    showscale=not self.hide_colorbar,
                    colorbar=dict(base_colorbar),
                ),
                row=i, col=1,
            )

        # X axis: labels on top row only
        xaxis_kw: dict = {"side": "top", "tickangle": 45, "showticklabels": True}
        if self.x_tickfont_size is not None:
            xaxis_kw["tickfont"] = {"size": self.x_tickfont_size}
        fig.update_xaxes(**xaxis_kw, row=1, col=1)
        for r in range(2, n + 1):
            fig.update_xaxes(showticklabels=False, row=r, col=1)

        # Y axes
        yaxis_kw: dict = {"ticklabelposition": "outside", "ticks": ""}
        try:
            yaxis_kw["ticklabelstandoff"] = self.y_ticklabel_standoff
            if self.y_tickfont_size is not None:
                yaxis_kw["tickfont"] = {"size": self.y_tickfont_size}
            fig.update_yaxes(**yaxis_kw)
            standoff_ok = True
        except ValueError:
            # ticklabelstandoff not supported in this Plotly version  -  apply without it
            standoff_ok = False
            yaxis_kw_fallback: dict = {"ticklabelposition": "outside", "ticks": ""}
            if self.y_tickfont_size is not None:
                yaxis_kw_fallback["tickfont"] = {"size": self.y_tickfont_size}
            fig.update_yaxes(**yaxis_kw_fallback)

        fig_height = self._compute_height() if self.auto_height else self._explicit_height
        fig_width = self._compute_width() if self.auto_width else self._explicit_width

        fig.update_layout(
            title=dict(
                text=_wrap_text(self.title, self.title_wrap_chars),
                x=0.5, xanchor="center",
                y=self.title_y, yanchor="top",
                font=dict(size=self.title_font_size),
                pad=dict(b=self.title_pad_b),
            ),
            title_automargin=True,
            height=fig_height,
            width=fig_width,
            autosize=False,
            margin=self.margin,
        )

        if self.hide_row_labels:
            fig.update_yaxes(showticklabels=False)
            compact_margin = dict(self.margin)
            compact_margin["l"] = min(compact_margin.get("l", 90), 10)
            fig.update_layout(margin=compact_margin)

        for idx, t in enumerate(self._traces):
            # Pad y labels when standoff is not supported
            if not standoff_ok and self.y_ticklabel_standoff > 0:
                pad = " " * max(0, int(round(self.y_ticklabel_standoff / 4)))
                if pad:
                    fig.update_yaxes(
                        tickmode="array",
                        tickvals=t.rows,
                        ticktext=[pad + r for r in t.rows],
                        row=idx + 1, col=1,
                    )

            if t.row_label_color:
                fig.update_yaxes(
                    tickfont=dict(size=self.y_tickfont_size, color=t.row_label_color),
                    row=idx + 1, col=1,
                )

            axis_name = "yaxis" if idx == 0 else f"yaxis{idx + 1}"
            dom = getattr(fig.layout, axis_name).domain
            y0, y1 = float(dom[0]), float(dom[1])
            y_center = (y0 + y1) / 2.0
            subplot_h = max(1e-9, y1 - y0)

            cb_len = subplot_h * 0.99
            tick_fs = self.y_tickfont_size or self.x_tickfont_size or 10
            fig.data[idx].update(colorbar=dict(
                y=y_center, yanchor="middle", len=cb_len,
                tickfont=dict(size=tick_fs),
            ))

            if t.accent_color:
                gap_frac = self.accent_gap_px / max(fig_width, 1)
                bar_frac = self.accent_width_px / max(fig_width, 1)
                fig.add_shape(
                    type="rect", xref="paper", yref="paper",
                    x0=-(gap_frac + bar_frac), x1=-gap_frac, y0=y0, y1=y1,
                    fillcolor=t.accent_color, line_width=0,
                    layer="above",
                )

            if self.label_mode == "top":
                y_label = y1 - min(0.02, subplot_h * 0.15)
                yanchor = "top"
            else:
                y_label = y_center
                yanchor = "middle"

            if self.hide_macro_labels:
                continue

            orientation = self._resolve_orientation(t)
            label_font_size = self.y_tickfont_size or self.x_tickfont_size or 10
            fig.add_annotation(
                x=self.colorbar_x, y=y_label,
                xref="paper", yref="paper",
                text=t.name,
                showarrow=False,
                textangle=90 if orientation == "vertical" else 0,
                xanchor="left",
                yanchor=yanchor,
                align="center" if orientation == "vertical" else "left",
                xshift=self.colorbar_thickness + self.label_gap_px + self.macro_label_extra_shift_px,
                font=dict(size=label_font_size, color=t.label_color) if t.label_color else dict(size=label_font_size),
            )

        self._fig = fig
        return fig

    def show(self) -> None:
        if self._fig is None:
            self.build()
        self._fig.show()

    def to_html(
        self,
        *,
        auto_open: bool = False,
        include_plotlyjs: str = "cdn",
        static_plot: bool = False,
        detail_link: Optional[str] = None,
    ) -> Path:
        if self.html_path is None:
            raise RuntimeError("html_path was not set. Pass html_path= to the constructor.")
        if self._fig is None:
            self.build()
        self.html_path.parent.mkdir(parents=True, exist_ok=True)
        config: Dict = {"staticPlot": True} if static_plot else {}
        show_legend = self.hide_macro_labels or self.hide_colorbar
        post = _build_overview_script(
            detail_link,
            self._legend_entries() if show_legend else [],
        ) or None
        self._fig.write_html(
            str(self.html_path),
            include_plotlyjs=include_plotlyjs,
            auto_open=auto_open,
            config=config,
            post_script=post,
        )
        return self.html_path

    def _legend_entries(self) -> List[Tuple[str, str]]:
        """Return (macro_name, css_color) pairs for the HTML legend."""
        return [
            (t.name, t.accent_color or t.identity_color or _sample_colorscale_color(t.colorscale))
            for t in self._traces
        ]

    def figure(self) -> go.Figure:
        if self._fig is None:
            return self.build()
        return self._fig

    def _resolve_orientation(self, t: _TraceSpec) -> str:
        """Determine label orientation for a single trace."""
        if self.label_orientation != "auto":
            return self.label_orientation
        # Vertical fits when the label (in pixels) is no taller than the subplot
        label_px = len(t.name) * self._char_width_px
        subplot_px = len(t.rows) * self.cell_height_px
        return "vertical" if label_px <= subplot_px else "horizontal"

    def _compute_height(self) -> int:
        if not self._traces:
            return self._explicit_height
        total_rows = sum(max(len(t.rows), 1) for t in self._traces)
        # +10: approximate paper-area space consumed by the rotated x-axis tick labels at the top.
        overhead = int(self.margin.get("t", 0) + self.margin.get("b", 0) + 10)
        body = total_rows * self.cell_height_px + max(0, len(self._traces) - 1) * self.trace_gap_px
        return int(max(self.min_height_px, min(self.max_height_px, overhead + body)))

    def _compute_width(self) -> int:
        n_cols = max(len(self.years), 1)
        cell_px = self.cell_width_px if self.cell_width_px is not None else self.cell_height_px
        overhead = int(self.margin.get("l", 0) + self.margin.get("r", 0))
        return int(max(self.min_width_px, min(self.max_width_px, overhead + n_cols * cell_px)))



# -- ComparisonHeatmapFigure --

class ComparisonHeatmapFigure:
    """
    Side-by-side comparison of N evolution matrices in a macros x columns grid.

    Each row groups one macro area; each column is one matrix (e.g. CT1, CT2).
    Row labels appear only on the leftmost column; colorbars only on the rightmost.
    Macro-level labels are placed to the right of the colorbars.

    When ``align_periods=True``, column sets across all added DataFrames are
    intersected at build time.  When ``False`` (default), all DataFrames must
    share the same column set or ``build()`` raises ``ValueError``.
    """

    def __init__(
        self,
        title: str,
        column_labels: Sequence[str],
        *,
        comparison_gap_px: int = 60,
        delta_col: Optional[int] = None,
        delta_gap_px: int = 100,
        column_cfg: Optional[List[Optional[Dict]]] = None,
        label_orientation: str = "auto",
        align_periods: bool = False,
        figure_cfg: Optional[Dict] = None,
    ) -> None:
        if label_orientation not in {"auto", "vertical", "horizontal"}:
            raise ValueError("label_orientation must be 'auto', 'vertical', or 'horizontal'")
        n = len(column_labels)
        if delta_col is not None and not (0 < delta_col < n):
            raise ValueError(
                f"delta_col must be between 1 and {n - 1} (0-based index of the delta column), "
                f"got {delta_col}"
            )

        self.title = title
        self.column_labels = list(column_labels)
        self.comparison_gap_px = int(comparison_gap_px)
        self.delta_gap_px = int(delta_gap_px)
        self._delta_col = delta_col
        self._column_cfg: List[Optional[Dict]] = list(column_cfg) if column_cfg else [None] * n
        self.align_periods = bool(align_periods)

        cfg = DEFAULT_FIGURE_CONFIG.copy()
        if figure_cfg:
            cfg.update(figure_cfg)
        cfg["label_orientation"] = label_orientation
        self._cfg = cfg

        self._rows: List[_MacroRowData] = []
        self._fig: Optional[go.Figure] = None

    def add_macro_row(
        self,
        macro_name: str,
        row_labels: Sequence[str],
        z_list: Sequence[pd.DataFrame],
        colorscale: str,
        identity_color: Optional[str] = None,
    ) -> None:
        """Add one macro-level row with one DataFrame per column."""
        if len(z_list) != len(self.column_labels):
            raise ValueError(
                f"z_list has {len(z_list)} items but column_labels has "
                f"{len(self.column_labels)}"
            )
        self._rows.append(
            _MacroRowData(
                macro=str(macro_name),
                row_labels=list(row_labels),
                z_list=[df.copy() for df in z_list],
                colorscale=str(colorscale),
                identity_color=identity_color,
            )
        )
        self._fig = None

    def build(self) -> go.Figure:
        """Build and return the Plotly figure."""
        if not self._rows:
            raise RuntimeError("No macro rows added. Call add_macro_row() first.")

        common_cols = self._resolve_columns()
        n_matrices = len(self.column_labels)
        cfg = self._cfg
        delta_col = self._delta_col      # 0-based index of the delta column, or None
        col_cfgs = self._column_cfg      # per-column override dicts

        cell_h = cfg.get("cell_height_px", 16)
        cell_w = cfg.get("cell_width_px", cell_h)
        char_w = cfg.get("char_width_px", 7)
        label_orientation_mode = cfg.get("label_orientation", "auto")
        margin = dict(cfg.get("margin", {"l": 90, "r": 235, "t": 130, "b": 35}))
        hide_row_labels   = bool(cfg.get("hide_row_labels", False))
        hide_colorbar     = bool(cfg.get("hide_colorbar", False))
        hide_macro_labels = bool(cfg.get("hide_macro_labels", False))
        colorbar_thickness = cfg.get("colorbar_thickness", 12)

        # A macro-identity accent strip (opt-in via figure_cfg["macro_accent_strip"])
        # sits left of the row labels, like StackedHeatmapFigure's accent bar. It
        # can't sit between the labels and the axis: Plotly renders categorical
        # y tick labels right-aligned with only a tiny, fixed gap before the axis
        # regardless of the configured margin, so anything placed there overlaps
        # the label text (see hgh.analytics.delta._macro_accent_shapes, which hit
        # the same issue). Placing it outside the labels instead needs the left
        # margin sized for both the strip and the longest label, and Plotly's own
        # automargin turned off so it can't silently widen the plot area past
        # what this was computed against.
        macro_accent_strip = bool(cfg.get("macro_accent_strip", False))
        accent_strip_width_px = int(cfg.get("macro_accent_strip_width_px", 10))
        accent_strip_edge_pad_px = int(cfg.get("macro_accent_strip_edge_pad_px", 6))
        if macro_accent_strip:
            longest_label = max(
                (len(str(lbl)) for r in self._rows for lbl in r.row_labels),
                default=0,
            )
            needed_l = int(longest_label * char_w + 20 + accent_strip_edge_pad_px + accent_strip_width_px)
            margin["l"] = max(margin.get("l", 90), needed_l)

        matrix_width = len(common_cols) * cell_w

        # Total content width: wider gap before the delta column when present.
        if delta_col is not None:
            n_hgh = delta_col
            total_content_width = (
                n_matrices * matrix_width
                + max(0, n_hgh - 1) * self.comparison_gap_px
                + self.delta_gap_px
            )
        else:
            total_content_width = n_matrices * matrix_width + (n_matrices - 1) * self.comparison_gap_px

        fig_width = int(max(
            cfg.get("min_width_px", 800),
            min(
                total_content_width + margin.get("l", 90) + margin.get("r", 235),
                cfg.get("max_width_px", 32000),
            ),
        ))

        n_macro_rows = len(self._rows)
        row_counts = [max(len(r.row_labels), 1) for r in self._rows]
        row_heights_norm = (np.array(row_counts, dtype=float) / sum(row_counts)).tolist()

        fig = make_subplots(
            rows=n_macro_rows,
            cols=n_matrices,
            shared_yaxes=True,
            horizontal_spacing=self.comparison_gap_px / max(fig_width, 1),
            vertical_spacing=cfg.get("vertical_spacing", 0.0),
            row_heights=row_heights_norm,
            subplot_titles=self.column_labels,
        )

        header_font_size = max(12, cfg.get("title_font_size", 16) - 4)
        for ann in fig.layout.annotations:
            if ann.text in self.column_labels:
                ann.update(
                    y=1.0, yanchor="bottom", yshift=30,
                    font=dict(size=header_font_size, family="Arial, sans-serif"),
                )

        # Override x-axis domains to implement the wider gap before the delta column.
        if delta_col is not None:
            plot_area_px = max(fig_width - margin.get("l", 90) - margin.get("r", 235), 1)
            col_w_frac   = matrix_width / plot_area_px
            hgh_gap_frac = self.comparison_gap_px / plot_area_px
            d_gap_frac    = self.delta_gap_px / plot_area_px

            col_lefts: List[float] = []
            cursor = 0.0
            for c in range(n_matrices):
                col_lefts.append(cursor)
                if c < n_matrices - 1:
                    cursor += col_w_frac + (d_gap_frac if c == delta_col - 1 else hgh_gap_frac)

            for r in range(1, n_macro_rows + 1):
                for c_idx, c_left in enumerate(col_lefts):
                    ax_num  = (r - 1) * n_matrices + (c_idx + 1)
                    ax_name = "xaxis" if ax_num == 1 else f"xaxis{ax_num}"
                    getattr(fig.layout, ax_name).domain = [c_left, min(c_left + col_w_frac, 1.0)]

        for row_idx, row_data in enumerate(self._rows, start=1):
            mesos_display = row_data.row_labels[::-1]

            for col_idx, (ct_label, df) in enumerate(
                zip(self.column_labels, row_data.z_list), start=1
            ):
                c0 = col_idx - 1
                c_cfg       = col_cfgs[c0] if c0 < len(col_cfgs) else None
                c_colorscale = (c_cfg.get("colorscale") if c_cfg else None) or row_data.colorscale
                c_zmin       = float(c_cfg.get("zmin", 0.0)) if c_cfg else 0.0
                c_zmax       = float(c_cfg.get("zmax", 1.0)) if c_cfg else 1.0

                z_arr = df.reindex(
                    index=row_data.row_labels, columns=common_cols, fill_value=0.0
                ).values[::-1, :]
                z_arr = np.nan_to_num(z_arr, nan=0.0, posinf=c_zmax, neginf=c_zmin)
                z_arr = np.clip(z_arr, c_zmin, c_zmax)

                # Colorbar visibility:
                #   delta mode   -  HGH cb on last HGH col (all rows);
                #                 delta cb on delta col, first row only (single cb)
                #   normal mode  -  cb on rightmost col (all rows)
                if delta_col is not None:
                    show_cb = (
                        (c0 == delta_col - 1) or (c0 == delta_col and row_idx == 1)
                    ) and not hide_colorbar
                else:
                    show_cb = (col_idx == n_matrices) and not hide_colorbar

                fig.add_trace(
                    go.Heatmap(
                        z=z_arr,
                        x=common_cols,
                        y=mesos_display,
                        colorscale=c_colorscale,
                        zmin=c_zmin, zmax=c_zmax,
                        hovertemplate=(
                            f"<b>{ct_label}</b><br><b>%{{x}}</b><br>"
                            f"<b>%{{y}}</b><br>Value: %{{z:.4f}}"
                            f"<extra>{row_data.macro}</extra>"
                        ),
                        name=row_data.macro,
                        showscale=show_cb,
                        colorbar=dict(
                            title="",
                            thickness=colorbar_thickness,
                            x=1.02, len=0.8, outlinewidth=0,
                        ) if show_cb else None,
                    ),
                    row=row_idx, col=col_idx,
                )

        x_kw: dict = {"side": "top", "tickangle": 45}
        if cfg.get("x_tickfont_size"):
            x_kw["tickfont"] = {"size": cfg["x_tickfont_size"]}
        for col in range(1, n_matrices + 1):
            fig.update_xaxes(**x_kw, row=1, col=col)
            for row in range(2, n_macro_rows + 1):
                fig.update_xaxes(showticklabels=False, row=row, col=col)

        y_kw: dict = {"ticklabelposition": "outside", "ticks": ""}
        if cfg.get("y_ticklabel_standoff"):
            y_kw["ticklabelstandoff"] = cfg["y_ticklabel_standoff"]
        if macro_accent_strip:
            # Pin the margin so it matches what the accent-strip shapes below
            # were computed against -- see the macro_accent_strip block above.
            y_kw["automargin"] = False
        color_row_labels_by_macro = bool(cfg.get("color_row_labels_by_macro", False))
        for row in range(1, n_macro_rows + 1):
            row_y_kw = dict(y_kw)
            tickfont: dict = {}
            if cfg.get("y_tickfont_size"):
                tickfont["size"] = cfg["y_tickfont_size"]
            if color_row_labels_by_macro:
                # Always the row's true per-macro identity color (self._rows[...].identity_color),
                # never the possibly-overridden cell colorscale (c_colorscale/column_cfg) -- same
                # source the macro name annotation already uses, so the two stay in parity.
                row_data = self._rows[row - 1]
                tickfont["color"] = row_data.identity_color or _sample_colorscale_color(row_data.colorscale)
            if tickfont:
                row_y_kw["tickfont"] = tickfont
            fig.update_yaxes(**row_y_kw, row=row, col=1)
            for col in range(2, n_matrices + 1):
                fig.update_yaxes(showticklabels=False, row=row, col=col)

        if hide_row_labels:
            fig.update_yaxes(showticklabels=False)
            compact_margin = dict(margin)
            compact_margin["l"] = min(compact_margin.get("l", 90), 10)
            margin = compact_margin

        total_rows = sum(row_counts)
        # +10: rotated x-axis tick labels; +20: make_subplots subplot title row.
        overhead = margin.get("t", 130) + margin.get("b", 35) + 10 + 20
        body = total_rows * cell_h + max(0, n_macro_rows - 1) * cfg.get("trace_gap_px", 6)
        fig_height = int(max(
            cfg.get("min_height_px", 500),
            min(overhead + body, cfg.get("max_height_px", 32000)),
        ))

        fig.update_layout(
            title=dict(
                text=_wrap_text(self.title, cfg.get("title_wrap_chars", 70)),
                x=0.5, xanchor="center",
                y=cfg.get("title_y", 0.99), yanchor="top",
                font=dict(size=cfg.get("title_font_size", 16)),
                pad=dict(b=cfg.get("title_pad_b", 26)),
            ),
            title_automargin=True,
            height=fig_height,
            width=fig_width,
            autosize=False,
            margin=margin,
        )

        label_gap  = cfg.get("label_gap_px", 42) + cfg.get("macro_label_extra_shift_px", 0)
        label_mode = cfg.get("label_mode", "center")
        tick_fs    = cfg.get("y_tickfont_size") or cfg.get("x_tickfont_size") or 10
        label_fs   = cfg.get("y_tickfont_size") or cfg.get("x_tickfont_size") or 10

        if delta_col is not None:
            # HGH colorbars go in the gap; delta colorbar goes at the right.
            plot_area_px = max(fig_width - margin.get("l", 90) - margin.get("r", 235), 1)

            # Right edge of the last HGH column (paper coords, row 1).
            hgh_ax_num  = delta_col  # 1-based column index of the last HGH col
            hgh_ax_name = "xaxis" if hgh_ax_num == 1 else f"xaxis{hgh_ax_num}"
            hgh_right   = float(getattr(fig.layout, hgh_ax_name).domain[1])
            hgh_cb_x    = hgh_right + 4.0 / plot_area_px   # 4 px padding

            for row_idx, row_data in enumerate(self._rows, start=1):
                n_rows   = len(row_data.row_labels)
                ax_idx   = (row_idx - 1) * n_matrices + n_matrices
                yax_name = "yaxis" if ax_idx == 1 else f"yaxis{ax_idx}"
                dom      = getattr(fig.layout, yax_name).domain
                y0, y1   = float(dom[0]), float(dom[1])
                y_center = (y0 + y1) / 2.0
                subplot_h = max(1e-9, y1 - y0)
                cb_len    = subplot_h * 0.99

                # Reposition HGH colorbar into the gap.
                hgh_trace_idx = (row_idx - 1) * n_matrices + (delta_col - 1)
                fig.data[hgh_trace_idx].update(colorbar=dict(
                    x=hgh_cb_x,
                    y=y_center, yanchor="middle", len=cb_len,
                    tickfont=dict(size=tick_fs), outlinewidth=0,
                ))

                if hide_macro_labels:
                    continue

                if label_mode == "top":
                    y_label   = y1 - min(0.02, subplot_h * 0.15)
                    yanchor   = "top"
                else:
                    y_label   = y_center
                    yanchor   = "middle"

                if label_orientation_mode == "auto":
                    orientation = (
                        "vertical"
                        if len(row_data.macro) * char_w <= n_rows * cell_h
                        else "horizontal"
                    )
                else:
                    orientation = label_orientation_mode

                fig.add_annotation(
                    x=hgh_cb_x, y=y_label,
                    xref="paper", yref="paper",
                    text=row_data.macro, showarrow=False,
                    textangle=90 if orientation == "vertical" else 0,
                    xanchor="left", yanchor=yanchor,
                    align="center" if orientation == "vertical" else "left",
                    xshift=colorbar_thickness + label_gap,
                    font=dict(size=label_fs, color=row_data.identity_color or _sample_colorscale_color(row_data.colorscale)),
                )

            # Single delta colorbar spanning the full vertical range.
            if not hide_colorbar:
                delta_trace_idx = delta_col  # row 1 (0-based): (1-1)*n + delta_col
                fig.data[delta_trace_idx].update(colorbar=dict(
                    x=1.02,
                    y=0.5, yanchor="middle", len=0.9,
                    title=dict(text="Delta", side="right"),
                    tickfont=dict(size=tick_fs),
                    outlinewidth=0, thickness=colorbar_thickness,
                ))

        else:
            # Original behavior: single colorbar stack at x=1.02 (rightmost column).
            colorbar_x_pos = 1.02
            for row_idx, row_data in enumerate(self._rows, start=1):
                n_rows   = len(row_data.row_labels)
                ax_idx   = (row_idx - 1) * n_matrices + n_matrices
                yax_name = "yaxis" if ax_idx == 1 else f"yaxis{ax_idx}"
                dom      = getattr(fig.layout, yax_name).domain
                y0, y1   = float(dom[0]), float(dom[1])
                y_center = (y0 + y1) / 2.0
                subplot_h = max(1e-9, y1 - y0)

                trace_idx = (row_idx - 1) * n_matrices + (n_matrices - 1)
                cb_len    = subplot_h * 0.99
                fig.data[trace_idx].update(colorbar=dict(
                    y=y_center, yanchor="middle", len=cb_len,
                    tickfont=dict(size=tick_fs),
                ))

                if label_mode == "top":
                    y_label = y1 - min(0.02, subplot_h * 0.15)
                    yanchor = "top"
                else:
                    y_label = y_center
                    yanchor = "middle"

                if label_orientation_mode == "auto":
                    orientation = (
                        "vertical"
                        if len(row_data.macro) * char_w <= n_rows * cell_h
                        else "horizontal"
                    )
                else:
                    orientation = label_orientation_mode

                if hide_macro_labels:
                    continue

                fig.add_annotation(
                    x=colorbar_x_pos, y=y_label,
                    xref="paper", yref="paper",
                    text=row_data.macro, showarrow=False,
                    textangle=90 if orientation == "vertical" else 0,
                    xanchor="left", yanchor=yanchor,
                    align="center" if orientation == "vertical" else "left",
                    xshift=colorbar_thickness + label_gap,
                    font=dict(size=label_fs, color=row_data.identity_color or _sample_colorscale_color(row_data.colorscale)),
                )

        if macro_accent_strip:
            plot_area_px = max(fig_width - margin.get("l", 90) - margin.get("r", 235), 1)
            dist_outer_px = margin.get("l", 90) - accent_strip_edge_pad_px
            dist_inner_px = dist_outer_px - accent_strip_width_px
            x0 = -dist_outer_px / plot_area_px
            x1 = -dist_inner_px / plot_area_px
            for row_idx, row_data in enumerate(self._rows, start=1):
                ax_idx   = (row_idx - 1) * n_matrices + 1
                yax_name = "yaxis" if ax_idx == 1 else f"yaxis{ax_idx}"
                dom      = getattr(fig.layout, yax_name).domain
                fig.add_shape(
                    type="rect", xref="paper", yref="paper",
                    x0=x0, x1=x1, y0=float(dom[0]), y1=float(dom[1]),
                    fillcolor=row_data.identity_color or _sample_colorscale_color(row_data.colorscale),
                    line_width=0, layer="above",
                )

        self._fig = fig
        return fig

    def figure(self) -> go.Figure:
        """Return the built figure, building it if necessary."""
        if self._fig is None:
            return self.build()
        return self._fig

    def show(self) -> None:
        """Build if needed and show in browser."""
        if self._fig is None:
            self.build()
        self._fig.show()

    def to_html(
        self,
        path: Union[str, Path],
        *,
        auto_open: bool = False,
        include_plotlyjs: str = "cdn",
        static_plot: bool = False,
        detail_link: Optional[str] = None,
    ) -> Path:
        """Write the figure to an HTML file."""
        if self._fig is None:
            self.build()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        config: Dict = {"staticPlot": True} if static_plot else {}
        show_legend = (
            self._cfg.get("hide_macro_labels", False)
            or self._cfg.get("hide_colorbar", False)
        )
        post = _build_overview_script(
            detail_link,
            self._legend_entries() if show_legend else [],
        ) or None
        self._fig.write_html(
            str(out),
            include_plotlyjs=include_plotlyjs,
            auto_open=auto_open,
            config=config,
            post_script=post,
        )
        return out

    def _legend_entries(self) -> List[Tuple[str, str]]:
        """Return (macro_name, css_color) pairs for the HTML legend."""
        return [
            (r.macro, r.identity_color or _sample_colorscale_color(r.colorscale))
            for r in self._rows
        ]

    def _resolve_columns(self) -> List[str]:
        all_col_sets: List[List[str]] = []
        for row_data in self._rows:
            for df in row_data.z_list:
                if df is not None and not df.empty and len(df.columns) > 0:
                    all_col_sets.append(df.columns.tolist())

        if not all_col_sets:
            raise RuntimeError("No DataFrames with columns found in added macro rows")

        if self.align_periods:
            common = set(all_col_sets[0])
            for cols in all_col_sets[1:]:
                common &= set(cols)
            if not common:
                raise ValueError(
                    "No common periods found across matrices. "
                    "Cannot align with align_periods=True."
                )
            return [c for c in all_col_sets[0] if c in common]
        else:
            ref = all_col_sets[0]
            for i, cols in enumerate(all_col_sets[1:], 1):
                if cols != ref:
                    raise ValueError(
                        f"DataFrames have inconsistent period sets. "
                        "Use align_periods=True to trim to common periods."
                    )
            return ref


# -- internal helpers --

def _wrap_text(text: str, width: int) -> str:
    if width <= 0:
        return text
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "<br>".join(lines)


def _build_macro_meso_map(
    classification_df: pd.DataFrame,
    macro_col: str,
    meso_col: str,
) -> Tuple[List[str], Dict[str, List[str]]]:
    """
    Build an ordered macro list and macro->mesos mapping from DataFrame row order.

    Iteration follows the DataFrame row sequence, preserving the ontology order
    of the source CSV without any automatic sorting.
    """
    if macro_col not in classification_df.columns:
        raise ValueError(f"Column '{macro_col}' not found in classification_df")
    if meso_col not in classification_df.columns:
        raise ValueError(f"Column '{meso_col}' not found in classification_df")

    macros_ordered: List[str] = []
    macro_to_mesos: Dict[str, List[str]] = {}

    for _, row in classification_df.iterrows():
        macro = str(row[macro_col]).strip()
        meso = str(row[meso_col]).strip()
        if not macro or macro == "nan" or not meso or meso == "nan":
            continue
        if macro not in macro_to_mesos:
            macro_to_mesos[macro] = []
            macros_ordered.append(macro)
        if meso not in macro_to_mesos[macro]:
            macro_to_mesos[macro].append(meso)

    return macros_ordered, macro_to_mesos


# -- public plotting functions --

def plot_hierarchical_heatmap(
    evolution_matrix: pd.DataFrame,
    classification_df: pd.DataFrame,
    title: str = "Hierarchical Heatmap",
    *,
    macro_level: str = "macro",
    meso_level: str = "meso",
    years: Optional[List[str]] = None,
    filter_zero_rows: bool = True,
    hide_empty_macros: bool = False,
    macro_filter: Optional[List[str]] = None,
    colorscales: Optional[List[str]] = None,
    figure_kwargs: Optional[dict] = None,
    output_html: Optional[Union[str, Path]] = None,
    auto_open: bool = False,
    return_figure: bool = True,
    value_mode: str = "absolute",
    relative_baseline: float = 1.0,
    relative_log_base: float = 2.0,
    relative_percentile: float = 5.0,
    relative_colorscale: str = "RdBu_r",
    relative_baseline_label: str = "world",
) -> Optional[go.Figure]:
    """
    Create a stacked hierarchical heatmap visualization.

    value_mode:
        "absolute" (default, unchanged behavior): each macro keeps its own
        sequential colorscale, cell intensity reads as raw magnitude.

        "relative_log": for indicators already normalized against a world
        baseline (e.g. CNCI, where 1.0 = world average), cells are colored
        on a single shared diverging scale (``relative_colorscale``) over
        log(value / relative_baseline) / log(relative_log_base), so equal
        distances above and below the baseline get equal color intensity
        (a doubling and a halving are symmetric). The color range is capped
        at the [relative_percentile, 100-relative_percentile] percentile of
        the actual log-ratios in the data (never an arbitrary constant), and
        the shared colorbar is labeled back in the original value's units.
        Cells with no underlying data (structural zero-fill) are left blank
        instead of colored, so "no data" is never confused with "at the
        baseline". Macro identity, no longer carried by cell color, is kept
        visible via a colored accent bar and label next to each macro block
        (colors reused from the same per-macro palette as "absolute" mode).

    Parameters
    ----------
    evolution_matrix:
        DataFrame with meso topics as index and periods as columns.
        Values should be normalized to [0, 1].
    classification_df:
        Hierarchy table with at least ``macro_level`` and ``meso_level`` columns.
        Row order defines the display order (ontology order preserved).
    title:
        Figure title.
    macro_level:
        Column name for the top-level grouping in ``classification_df``.
    meso_level:
        Column name for the row-level grouping in ``classification_df``.
    years:
        X-axis labels. Defaults to the columns of ``evolution_matrix``.
    filter_zero_rows:
        Drop rows that are all zeros.
    hide_empty_macros:
        Skip macro groups where every row is zero.
    macro_filter:
        Subset of macros to display (``None`` = all, in ontology order).
    colorscales:
        Plotly colorscale names, one per macro (cycles if fewer than macros).
    figure_kwargs:
        Overrides for DEFAULT_FIGURE_CONFIG.
    output_html:
        Save the figure to this path if provided.
    auto_open:
        Open the HTML file in a browser after saving.
    return_figure:
        Return the Plotly figure object.
    """
    if evolution_matrix.empty:
        raise ValueError("evolution_matrix is empty")
    if classification_df.empty:
        raise ValueError("classification_df is empty")

    cfg = DEFAULT_FIGURE_CONFIG.copy()
    if figure_kwargs:
        cfg.update(figure_kwargs)
    if "cell_height_px" in cfg and "cell_width_px" not in cfg:
        cfg["cell_width_px"] = cfg["cell_height_px"]

    years_list = (
        [str(y) for y in years]
        if years is not None
        else [str(c) for c in evolution_matrix.columns]
    )

    all_macros, macro_to_mesos = _build_macro_meso_map(classification_df, macro_level, meso_level)

    if macro_filter:
        wanted = {str(m).strip() for m in macro_filter}
        selected_macros = [m for m in all_macros if m in wanted]
    else:
        selected_macros = all_macros

    if not selected_macros:
        raise ValueError("No macros selected after filtering")

    scales = list(colorscales) if colorscales else list(DEFAULT_COLORSCALES)
    if len(scales) < len(all_macros):
        scales = (scales * ((len(all_macros) // len(scales)) + 1))[: len(all_macros)]
    macro_to_cs = {m: scales[i % len(scales)] for i, m in enumerate(all_macros)}
    macro_to_color = {m: color_for_position(i, colorscales=scales) for i, m in enumerate(all_macros)}

    # First pass: resolve each macro's row block once, shared by both value modes.
    macro_subs: Dict[str, pd.DataFrame] = {}
    for macro in selected_macros:
        mesos = macro_to_mesos.get(macro, [])
        available = [m for m in mesos if m in evolution_matrix.index]
        if not available:
            continue

        sub = evolution_matrix.loc[available].reindex(columns=years_list, fill_value=0.0)

        if filter_zero_rows:
            sub = sub[~np.isclose(sub.values.sum(axis=1), 0.0)]

        if sub.empty or np.allclose(sub.values, 0.0):
            if hide_empty_macros or sub.empty:
                continue

        macro_subs[macro] = sub

    relative_mode = value_mode == "relative_log"
    if relative_mode:
        log_subs: Dict[str, pd.DataFrame] = {}
        all_log_values: List[float] = []
        for macro, sub in macro_subs.items():
            ratio = sub / relative_baseline
            with np.errstate(divide="ignore", invalid="ignore"):
                log_vals = np.log(ratio.values) / np.log(relative_log_base)
            # A structural 0.0 fill (no data that year) reads as -inf here;
            # relative_log assumes the indicator can never legitimately be 0
            # (true for ratio measures like CNCI), so treat it as missing.
            log_vals = np.where(sub.values > 0, log_vals, np.nan)
            log_subs[macro] = pd.DataFrame(log_vals, index=sub.index, columns=sub.columns)
            finite = log_vals[np.isfinite(log_vals)]
            if finite.size:
                all_log_values.append(finite)

        if not all_log_values:
            raise ValueError("relative_log: no finite (non-zero) values found to compute a color range")

        flat = np.concatenate(all_log_values)
        p = float(relative_percentile)
        lo, hi = np.percentile(flat, [p, 100.0 - p])
        cap = max(abs(lo), abs(hi), 1e-6)

        tick_step = max(1, round(cap / 3))
        tickvals = list(range(-int(np.ceil(cap)), int(np.ceil(cap)) + 1, tick_step))
        if 0 not in tickvals:
            tickvals.append(0)
            tickvals.sort()

        def _ratio_label(v: int) -> str:
            ratio_val = relative_baseline * (relative_log_base ** v)
            return f"{relative_baseline_label} (1x)" if v == 0 else f"{ratio_val:.3g}x"

        colorbar_tickvals = tickvals
        colorbar_ticktext = [_ratio_label(v) for v in tickvals]
        zmin, zmax = -cap, cap
    else:
        zmin = cfg.get("zmin", 0.0)
        zmax = cfg.get("zmax", 1.0)
        colorbar_tickvals = None
        colorbar_ticktext = None

    fig_builder = StackedHeatmapFigure(
        title=title,
        html_path=output_html,
        x_labels=years_list,
        label_orientation=cfg.get("label_orientation", "auto"),
        char_width_px=cfg.get("char_width_px", 7),
        auto_height=cfg.get("auto_height", True),
        cell_height_px=cfg.get("cell_height_px", 16),
        trace_gap_px=cfg.get("trace_gap_px", 6),
        min_height_px=cfg.get("min_height_px", 500),
        max_height_px=cfg.get("max_height_px", 32000),
        auto_width=cfg.get("auto_width", True),
        cell_width_px=cfg.get("cell_width_px"),
        min_width_px=cfg.get("min_width_px", 800),
        max_width_px=cfg.get("max_width_px", 32000),
        margin=cfg.get("margin"),
        label_mode=cfg.get("label_mode", "center"),
        colorbar_x=cfg.get("colorbar_x", 1.02),
        colorbar_thickness=cfg.get("colorbar_thickness", 12),
        label_gap_px=cfg.get("label_gap_px", 42),
        title_wrap_chars=cfg.get("title_wrap_chars", 70),
        vertical_spacing=cfg.get("vertical_spacing", 0.0),
        zmin=zmin,
        zmax=zmax,
        title_font_size=cfg.get("title_font_size", 16),
        title_y=cfg.get("title_y", 0.99),
        title_pad_b=cfg.get("title_pad_b", 26),
        x_tickfont_size=cfg.get("x_tickfont_size"),
        y_tickfont_size=cfg.get("y_tickfont_size"),
        y_ticklabel_standoff=cfg.get("y_ticklabel_standoff", 6),
        hide_row_labels=cfg.get("hide_row_labels", False),
        hide_colorbar=cfg.get("hide_colorbar", False),
        hide_macro_labels=cfg.get("hide_macro_labels", False),
        colorbar_title=f"value vs. {relative_baseline_label}" if relative_mode else "",
        colorbar_tickvals=colorbar_tickvals,
        colorbar_ticktext=colorbar_ticktext,
        accent_width_px=cfg.get("accent_width_px", 10),
        accent_gap_px=cfg.get("accent_gap_px", 3),
        macro_label_extra_shift_px=cfg.get(
            "macro_label_extra_shift_px", 70 if relative_mode else 0
        ),
    )

    color_row_labels_by_macro = bool(cfg.get("color_row_labels_by_macro", False))

    for macro, sub in macro_subs.items():
        identity_color = macro_to_color.get(macro)
        row_label_color = identity_color if color_row_labels_by_macro else None
        if relative_mode:
            fig_builder.add_heatmap(
                name=macro,
                row_labels=sub.index.tolist(),
                z=log_subs[macro].values,
                colorscale=relative_colorscale,
                invert_display_order=True,
                label_color=identity_color,
                accent_color=identity_color,
                row_label_color=row_label_color,
                identity_color=identity_color,
                preserve_nan=True,
            )
        else:
            fig_builder.add_heatmap(
                name=macro,
                row_labels=sub.index.tolist(),
                z=sub.values,
                colorscale=macro_to_cs.get(macro, scales[0]),
                invert_display_order=True,
                # Parity: if the row (meso) labels get tinted, the macro name
                # annotation next to the block must match, not stay default.
                label_color=row_label_color,
                accent_color=row_label_color,
                row_label_color=row_label_color,
                identity_color=identity_color,
            )

    fig = fig_builder.build()

    if output_html:
        fig_builder.to_html(
            auto_open=auto_open,
            static_plot=cfg.get("static_plot", False),
            detail_link=cfg.get("detail_link"),
        )

    return fig if return_figure else None


def plot_hierarchical_heatmap_comparison(
    evolution_matrices: List[pd.DataFrame],
    ct_labels: List[str],
    classification_df: pd.DataFrame,
    title: str = "Hierarchical Heatmap Comparison",
    *,
    macro_level: str = "macro",
    meso_level: str = "meso",
    years: Optional[List[str]] = None,
    filter_zero_rows: bool = True,
    hide_empty_macros: bool = False,
    macro_filter: Optional[List[str]] = None,
    colorscales: Optional[List[str]] = None,
    comparison_gap_px: int = 60,
    delta_col: Optional[int] = None,
    delta_gap_px: int = 100,
    column_cfg: Optional[List[Optional[Dict]]] = None,
    figure_kwargs: Optional[dict] = None,
    output_html: Optional[Union[str, Path]] = None,
    auto_open: bool = False,
    return_figure: bool = True,
    align_periods: bool = False,
) -> Optional[go.Figure]:
    """
    Display N evolution matrices side-by-side in a ``n_macros x N`` subplot grid.

    Each row groups one macro area; each column corresponds to one matrix
    (e.g. CT1, CT2).  Row labels appear only on the leftmost column; colorbars
    only on the rightmost column.  Macro labels are added to the right of the
    colorbars.

    Parameters
    ----------
    evolution_matrices:
        List of DataFrames to compare.  When ``align_periods=False`` (default),
        all must share the same column set.  When ``align_periods=True``, column
        sets are intersected automatically.
    ct_labels:
        Column header labels (e.g. ["CT1", "CT2"]).
    classification_df:
        Hierarchy table.  Row order defines display order (ontology order).
    align_periods:
        When True, trim all matrices to the intersection of their column sets.
        When False (default), raise ValueError if any columns differ.
    comparison_gap_px:
        Horizontal pixel gap between adjacent matrix columns.
    (remaining parameters identical to ``plot_hierarchical_heatmap``)
    """
    if not evolution_matrices:
        raise ValueError("evolution_matrices cannot be empty")
    if len(evolution_matrices) != len(ct_labels):
        raise ValueError(
            f"Number of matrices ({len(evolution_matrices)}) must match "
            f"number of labels ({len(ct_labels)})"
        )
    if classification_df.empty:
        raise ValueError("classification_df is empty")

    if not align_periods:
        ref = evolution_matrices[0]
        for i, mat in enumerate(evolution_matrices[1:], 1):
            if mat.index.tolist() != ref.index.tolist():
                raise ValueError(f"Matrix {i} has a different index than matrix 0")
            if mat.columns.tolist() != ref.columns.tolist():
                raise ValueError(
                    f"Matrix {i} has different columns than matrix 0. "
                    "Use align_periods=True to trim to common periods."
                )

    cfg = DEFAULT_FIGURE_CONFIG.copy()
    if figure_kwargs:
        cfg.update(figure_kwargs)
    if "cell_height_px" in cfg and "cell_width_px" not in cfg:
        cfg["cell_width_px"] = cfg["cell_height_px"]

    first = evolution_matrices[0]
    all_macros, macro_to_mesos = _build_macro_meso_map(classification_df, macro_level, meso_level)

    if macro_filter:
        wanted = {str(m).strip() for m in macro_filter}
        selected_macros = [m for m in all_macros if m in wanted]
    else:
        selected_macros = all_macros

    if not selected_macros:
        raise ValueError("No macros selected after filtering")

    scales = list(colorscales) if colorscales else list(DEFAULT_COLORSCALES)
    if len(scales) < len(all_macros):
        scales = (scales * ((len(all_macros) // len(scales)) + 1))[: len(all_macros)]
    macro_to_cs = {m: scales[i % len(scales)] for i, m in enumerate(all_macros)}
    macro_to_color = {m: color_for_position(i, colorscales=scales) for i, m in enumerate(all_macros)}

    years_list = [str(y) for y in years] if years is not None else None

    fig_builder = ComparisonHeatmapFigure(
        title=title,
        column_labels=ct_labels,
        comparison_gap_px=comparison_gap_px,
        delta_col=delta_col,
        delta_gap_px=delta_gap_px,
        column_cfg=column_cfg,
        label_orientation=cfg.get("label_orientation", "auto"),
        align_periods=align_periods,
        figure_cfg=cfg,
    )

    for macro in selected_macros:
        mesos = macro_to_mesos.get(macro, [])
        available = [m for m in mesos if m in first.index]
        if not available:
            continue

        if filter_zero_rows:
            keep = np.zeros(len(available), dtype=bool)
            for mat in evolution_matrices:
                sub = mat.reindex(index=available, fill_value=0.0)
                if years_list is not None:
                    sub = sub.reindex(columns=years_list, fill_value=0.0)
                keep |= ~np.isclose(sub.values.sum(axis=1), 0.0)
            available = [m for m, k in zip(available, keep) if k]

        if not available:
            if hide_empty_macros:
                continue
            orig = [m for m in mesos if m in first.index]
            available = [orig[0]] if orig else []

        z_list: List[pd.DataFrame] = []
        for mat in evolution_matrices:
            sub = mat.reindex(index=available, fill_value=0.0)
            if years_list is not None:
                sub = sub.reindex(columns=years_list, fill_value=0.0)
            z_list.append(sub)

        if all(df.empty for df in z_list) and hide_empty_macros:
            continue

        fig_builder.add_macro_row(
            macro, available, z_list, macro_to_cs.get(macro, scales[0]),
            identity_color=macro_to_color.get(macro),
        )

    if not fig_builder._rows:
        raise RuntimeError("No data to display after filtering")

    fig = fig_builder.build()

    if output_html:
        fig_builder.to_html(
            output_html,
            auto_open=auto_open,
            static_plot=cfg.get("static_plot", False),
            detail_link=cfg.get("detail_link"),
        )

    return fig if return_figure else None


# -- convenience helpers --

def create_example_data():
    """Create minimal example data for testing."""
    years = [str(y) for y in range(2015, 2025)]
    mesos = [
        "1.1 Cardiology", "1.2 Neurology", "1.3 Oncology",
        "2.1 Quantum Physics", "2.2 Astrophysics",
        "3.1 Economics", "3.2 Sociology",
    ]
    np.random.seed(42)
    evolution_matrix = pd.DataFrame(
        np.random.rand(len(mesos), len(years)), index=mesos, columns=years
    )
    classification_df = pd.DataFrame({
        "macro": [
            "1 Clinical Sciences", "1 Clinical Sciences", "1 Clinical Sciences",
            "2 Physics", "2 Physics",
            "3 Social Sciences", "3 Social Sciences",
        ],
        "meso": mesos,
    })
    return evolution_matrix, classification_df


def create_comparison_example_data(n_matrices: int = 2):
    """Create example data for the comparison visualization."""
    years = [str(y) for y in range(2015, 2025)]
    mesos = [
        "1.1 Cardiology", "1.2 Neurology", "1.3 Oncology",
        "2.1 Quantum Physics", "2.2 Astrophysics",
        "3.1 Economics", "3.2 Sociology",
    ]
    matrices = []
    for i in range(n_matrices):
        np.random.seed(42 + i * 10)
        matrices.append(pd.DataFrame(
            np.random.rand(len(mesos), len(years)), index=mesos, columns=years
        ))
    classification_df = pd.DataFrame({
        "macro": [
            "1 Clinical Sciences", "1 Clinical Sciences", "1 Clinical Sciences",
            "2 Physics", "2 Physics",
            "3 Social Sciences", "3 Social Sciences",
        ],
        "meso": mesos,
    })
    return matrices, [f"CT{i + 1}" for i in range(n_matrices)], classification_df


def get_figure_for_dash(
    evolution_matrix: pd.DataFrame,
    classification_df: pd.DataFrame,
    title: str = "Hierarchical Heatmap",
    **kwargs,
) -> go.Figure:
    """
    Convenience wrapper for Dash applications.

    Returns a Plotly figure ready to use in a ``dcc.Graph`` component.

    Example
    -------
    >>> fig = get_figure_for_dash(matrix, taxonomy, title="My Heatmap")
    >>> app.layout = html.Div([dcc.Graph(figure=fig)])
    """
    kwargs["return_figure"] = True
    kwargs["output_html"] = None
    return plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title=title,
        **kwargs,
    )
