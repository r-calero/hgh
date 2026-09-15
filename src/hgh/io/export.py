from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go

# (width_in, height_in); None height = auto from figure aspect ratio.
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

# Kaleido's raster backends (png/webp/tiff) silently fail to rasterize
# rotated (textangle != 0) annotations -- macro-name labels on tall HGH
# heatmaps often are rotated 90 degrees when their block is too short to
# fit the name horizontally. Vector formats (pdf/svg/eps) render them
# correctly, so only raster exports need the workaround below.
_RASTER_FORMATS = {"png", "webp", "tiff"}


def _flatten_rotated_annotations(fig: go.Figure) -> go.Figure:
    """Return a copy of ``fig`` with every rotated annotation's textangle
    reset to 0, for a raster export -- see _RASTER_FORMATS. Left as-is if
    there's nothing rotated, and never mutates the caller's figure."""
    if not any(getattr(a, "textangle", 0) for a in fig.layout.annotations):
        return fig
    flattened = go.Figure(fig)
    flattened.update_annotations(textangle=0)
    return flattened


def write_html(fig: go.Figure, output_path, *, auto_open: bool = False) -> None:
    """Save ``fig`` to ``output_path`` as an interactive HTML file that
    references Plotly.js from a CDN rather than embedding the ~4MB library
    inline (a ~10x smaller file, at the cost of needing internet to view
    it) -- the single place this toolkit's figures get written to disk, so
    every command produces the same kind of HTML file. No-op if
    ``output_path`` is None; creates parent directories as needed.
    """
    if output_path is None:
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs="cdn", auto_open=auto_open)


def build_static_export_cfg(
    *,
    pdf: bool = False,
    png: bool = False,
    svg: bool = False,
    paper: Optional[str] = None,
    dpi: int = 150,
) -> Optional[dict]:
    """Build an ``export_figure`` config dict from a CLI's
    --pdf/--png/--svg/--paper/--dpi flags -- the shared translation from
    "which static formats + page size did the user ask for" to the dict
    ``export_figure`` expects, so every command that offers these flags
    builds the dict the same way. Returns None if none of pdf/png/svg were
    requested (nothing for ``export_figure`` to do).
    """
    cfg: dict = {}
    if pdf:
        cfg["pdf"] = True
    if png:
        cfg["png"] = True
    if svg:
        cfg["svg"] = True
    if paper:
        cfg["paper"] = paper
    if cfg:
        cfg["dpi"] = dpi
    return cfg or None


def export_matrices(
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


def export_figure(
    fig: go.Figure,
    export: Optional[dict],
    *,
    html_path: Optional[Path],
    auto_open: bool,
    show: bool,
) -> None:
    """
    Write a figure to HTML and/or static formats as specified by the export dict.

    export keys: html, pdf, png, svg, webp, paper, dpi, width, height, matrices_dir.
    Static export requires kaleido (pip install hgh[export]).
    Precedence for pixel dimensions: explicit width/height > paper+dpi > fig.layout.
    """
    cfg = export or {}

    dpi   = cfg.get("dpi", 150)
    paper = cfg.get("paper")
    fw    = fig.layout.width  or 1200
    fh    = fig.layout.height or 800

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

    write_html(fig, html_path, auto_open=auto_open)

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
                "kaleido is required for static export (PDF/SVG/PNG).\n"
                "Install it with:  pip install hgh[export]"
            )
        raster_fig = None
        for fmt, out_path in static_jobs.items():
            if out_path is None:
                continue
            if fmt in _RASTER_FORMATS:
                if raster_fig is None:
                    raster_fig = _flatten_rotated_annotations(fig)
                raster_fig.write_image(str(out_path), width=w_px, height=h_px, scale=1)
            else:
                fig.write_image(str(out_path), width=w_px, height=h_px, scale=1)

    if html_path is None and not static_jobs and show:
        fig.show()
