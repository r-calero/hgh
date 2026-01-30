from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


@dataclass
class _TraceSpec:
    name: str
    rows: List[str]
    z: np.ndarray
    colorscale: str


class StackedHeatmapFigure:
    """
    Stacked heatmaps (one per trace) sharing same X columns.

    Fixes:
      - Auto height based on total rows (cells visible)
      - row_heights normalized
      - z sanitized
      - colorbars constrained to their subplot domain (no overlap)
      - label-to-colorbar separation done in PIXELS (xshift) => robust to resolution/zoom

    Square cells:
      Plotly Heatmap does not provide a direct "square cells" switch. The reliable approach
      is to control BOTH figure height and figure width in pixels:
        - height ≈ total_rows * cell_height_px + overhead
        - width  ≈ n_cols * cell_width_px + overhead
      If cell_width_px == cell_height_px, then cells are square in screen pixels.
    """

    def __init__(
        self,
        title: str,
        year_start: int,
        year_end: int,
        html_path: Union[str, Path],
        *,
        x_labels: Optional[Sequence[Union[str, int]]] = None,

        # auto sizing (height)
        auto_height: bool = True,
        cell_height_px: int = 22,
        trace_gap_px: int = 12,
        min_height_px: int = 700,
        max_height_px: int = 32000,

        # auto sizing (width)  ✅ NEW
        auto_width: bool = True,
        cell_width_px: Optional[int] = None,   # None => use cell_height_px (square cells by default)
        min_width_px: int = 900,
        max_width_px: int = 32000,

        # fallback explicit height/width (used when auto_* is False)
        height: int = 900,
        width: int = 1200,

        margin: Optional[dict] = None,
        label_mode: str = "center",  # "center" or "top"

        # Colorbar positioning
        colorbar_x: float = 1.02,
        colorbar_thickness: int = 16,

        # fixed pixel gap between colorbar and the vertical label
        label_gap_px: int = 42,
        title_wrap_chars: int = 70,
        vertical_spacing: float = 0.0,
        zmin: float = 0.0,
        zmax: float = 1.0,

        # Title styling
        title_font_size: int = 28,
        title_y: float = 0.99,  # in [0,1]
        title_pad_b: int = 26,

        # Margins (IMPORTANT: keep right margin generous so label never gets clipped)
        left_margin: int = 95,
        top_margin: int = 150,
        right_margin: int = 240,
        bottom_margin: int = 40,

        # Y label spacing
        y_ticklabel_standoff: int = 8,

        # Optional tick font sizing (helps preserve clarity when shrinking cell size) ✅ NEW
        x_tickfont_size: Optional[int] = None,
        y_tickfont_size: Optional[int] = None,
    ) -> None:
        if year_end < year_start:
            raise ValueError("year_end must be >= year_start")
        if label_mode not in {"center", "top"}:
            raise ValueError("label_mode must be 'center' or 'top'")

        self.title = title
        self.years = (
            [str(x) for x in x_labels]
            if x_labels is not None
            else [str(y) for y in range(year_start, year_end + 1)]
        )
        self.html_path = Path(html_path)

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

        self._traces: List[_TraceSpec] = []
        self._fig: Optional[go.Figure] = None

    def add_heatmap(
        self,
        *,
        name: str,
        row_labels: Sequence[str],
        z: Union[np.ndarray, Sequence[Sequence[float]]],
        colorscale: str,
        sort_rows_ascending: bool = True,
    ) -> None:
        rows = list(row_labels)
        z_arr = np.asarray(z, dtype=float)

        if z_arr.ndim != 2:
            raise ValueError("z must be a 2D array-like")
        if z_arr.shape[0] != len(rows):
            raise ValueError("z rows must match len(row_labels)")
        if z_arr.shape[1] != len(self.years):
            raise ValueError(f"z must have {len(self.years)} columns")

        # sanitize z
        z_arr = np.nan_to_num(z_arr, nan=0.0, posinf=self.zmax, neginf=self.zmin)
        z_arr = np.clip(z_arr, self.zmin, self.zmax)

        # Make ascending rows appear top->bottom
        if sort_rows_ascending:
            rows = rows[::-1]
            z_arr = z_arr[::-1, :]

        self._traces.append(_TraceSpec(name=name, rows=rows, z=z_arr, colorscale=colorscale))
        self._fig = None

    def _compute_height(self) -> int:
        if not self._traces:
            return self._explicit_height

        total_rows = sum(max(len(t.rows), 1) for t in self._traces)
        n_traces = len(self._traces)

        overhead = int(self.margin.get("t", 0) + self.margin.get("b", 0) + 60)
        body = total_rows * self.cell_height_px + max(0, n_traces - 1) * self.trace_gap_px

        h = overhead + body
        h = max(self.min_height_px, min(self.max_height_px, h))
        return int(h)

    def _compute_width(self) -> int:
        """
        Compute a fixed figure width in pixels so cells can remain square.

        If cell_width_px is None, it defaults to cell_height_px (square cells).
        """
        n_cols = max(len(self.years), 1)
        cell_px = self.cell_width_px if self.cell_width_px is not None else self.cell_height_px

        overhead = int(self.margin.get("l", 0) + self.margin.get("r", 0))
        body = n_cols * int(cell_px)

        w = overhead + body
        w = max(self.min_width_px, min(self.max_width_px, w))
        return int(w)

    def build(self) -> go.Figure:
        if not self._traces:
            raise RuntimeError("No heatmaps added. Call add_heatmap() first.")

        n = len(self._traces)

        # Plotly expects row_heights as proportions
        raw = np.array([max(len(t.rows), 1) for t in self._traces], dtype=float)
        raw_sum = float(raw.sum())
        row_heights = (raw / raw_sum).tolist() if raw_sum > 0 else ([1.0 / n] * n)

        fig = make_subplots(
            rows=n,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=self.vertical_spacing,
            row_heights=row_heights,
        )

        for i, t in enumerate(self._traces, start=1):
            hovertemplate = (
                "<b>%{x}</b><br>"
                "<b>%{y}</b><br>"
                "Valor: %{z:.4f}<br>"
                "<extra>%{fullData.name}</extra>"
            )

            fig.add_trace(
                go.Heatmap(
                    z=t.z,
                    x=self.years,
                    y=t.rows,
                    colorscale=t.colorscale,
                    zmin=self.zmin,
                    zmax=self.zmax,
                    hovertemplate=hovertemplate,
                    name=t.name,
                    colorbar=dict(
                        title="",
                        len=0.8,  # adjusted later
                        thickness=self.colorbar_thickness,
                        x=self.colorbar_x,
                        outlinewidth=0,
                    ),
                ),
                row=i,
                col=1,
            )

        # X ticks only on top, 45°
        xaxis_kwargs = dict(side="top", tickangle=45, showticklabels=True)
        if self.x_tickfont_size is not None:
            xaxis_kwargs["tickfont"] = dict(size=self.x_tickfont_size)
        fig.update_xaxes(**xaxis_kwargs, row=1, col=1)

        for r in range(2, n + 1):
            fig.update_xaxes(showticklabels=False, row=r, col=1)

        # Y labels outside + gap
        _standoff_supported = True
        try:
            yaxis_kwargs = dict(
                ticklabelposition="outside",
                ticklabelstandoff=self.y_ticklabel_standoff,
                ticks="",
            )
            if self.y_tickfont_size is not None:
                yaxis_kwargs["tickfont"] = dict(size=self.y_tickfont_size)
            fig.update_yaxes(**yaxis_kwargs)
        except Exception:
            _standoff_supported = False
            yaxis_kwargs = dict(ticklabelposition="outside", ticks="")
            if self.y_tickfont_size is not None:
                yaxis_kwargs["tickfont"] = dict(size=self.y_tickfont_size)
            fig.update_yaxes(**yaxis_kwargs)

        # Apply auto height/width
        fig_height = self._compute_height() if self.auto_height else self._explicit_height
        fig_width = self._compute_width() if self.auto_width else self._explicit_width

        def _wrap_title(text: str, width: int) -> str:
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

        title_text = _wrap_title(self.title, self.title_wrap_chars)

        fig.update_layout(
            title=dict(
                text=title_text,
                x=0.5,
                xanchor="center",
                y=self.title_y,
                yanchor="top",
                font=dict(size=self.title_font_size),
                pad=dict(b=self.title_pad_b),
            ),
            title_automargin=True,
            height=fig_height,
            width=fig_width,     # ✅ critical for square cells
            autosize=False,      # ✅ prevents stretching to screen width
            margin=self.margin,
        )

        # Center colorbars + labels per subplot domain
        for idx in range(n):
            if not _standoff_supported and self.y_ticklabel_standoff > 0:
                pad_chars = max(0, int(round(self.y_ticklabel_standoff / 4)))
                if pad_chars > 0:
                    pad = "\u00A0" * pad_chars
                    axis_rows = self._traces[idx].rows
                    fig.update_yaxes(
                        tickmode="array",
                        tickvals=axis_rows,
                        ticktext=[pad + r for r in axis_rows],
                        row=idx + 1,
                        col=1,
                    )

            axis_name = "yaxis" if idx == 0 else f"yaxis{idx + 1}"
            dom = getattr(fig.layout, axis_name).domain
            y0, y1 = float(dom[0]), float(dom[1])
            y_center = (y0 + y1) / 2.0
            subplot_h = max(1e-9, (y1 - y0))

            # colorbar strictly inside the subplot domain
            cb_len = max(0.01, subplot_h * 0.92)
            cb_len = min(cb_len, subplot_h * 0.98)

            fig.data[idx].update(
                colorbar=dict(
                    y=y_center,
                    yanchor="middle",
                    len=cb_len,
                )
            )

            # Label position in the same domain
            if self.label_mode == "top":
                y_label = y1 - min(0.02, subplot_h * 0.15)
                yanchor = "top"
            else:
                y_label = y_center
                yanchor = "middle"

            # Put label at the SAME x as the colorbar, then push it to the right in PIXELS.
            fig.add_annotation(
                x=self.colorbar_x,
                y=y_label,
                xref="paper",
                yref="paper",
                text=self._traces[idx].name,
                showarrow=False,
                textangle=90,
                xanchor="left",
                yanchor=yanchor,
                align="center",
                xshift=self.colorbar_thickness + self.label_gap_px,
            )

        self._fig = fig
        return fig

    def show(self) -> None:
        if self._fig is None:
            self.build()
        self._fig.show()

    def to_html(self, *, auto_open: bool = False, include_plotlyjs: str = "cdn") -> Path:
        if self._fig is None:
            self.build()
        self.html_path.parent.mkdir(parents=True, exist_ok=True)
        self._fig.write_html(str(self.html_path), include_plotlyjs=include_plotlyjs, auto_open=auto_open)
        return self.html_path

    def figure(self) -> go.Figure:
        if self._fig is None:
            return self.build()
        return self._fig


# Backward-compatible alias
StackableHeatmapFigure = StackedHeatmapFigure
