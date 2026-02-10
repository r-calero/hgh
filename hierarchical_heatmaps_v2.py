"""
Hierarchical Heatmap Visualization Package
===========================================

A standalone package for creating stacked hierarchical heatmaps from evolution matrices.

Usage:
------
    from hierarchical_heatmap import plot_hierarchical_heatmap
    
    fig = plot_hierarchical_heatmap(
        evolution_matrix=df,           # DataFrame with normalized values [0,1]
        classification_df=tax_df,      # DataFrame with hierarchy columns
        title="My Heatmap",
        macro_level="macro",           # Top level column name
        meso_level="meso",             # Middle level column name
        years=None,                    # Optional: list of year labels for columns
        filter_zero_rows=True,         # Remove all-zero rows
        hide_empty_macros=False,       # Hide macro topics with no data
        macro_filter=None,             # List of macro topics to show (None = all)
        colorscales=None,              # Custom colorscale list
        figure_kwargs=None,            # Override visual parameters
        output_html=None,              # Path to save HTML
        auto_open=False,               # Open HTML in browser
        return_figure=True,            # Return plotly figure object
    )
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================================
# DEFAULT VISUAL CONFIGURATION
# ============================================================================

DEFAULT_FIGURE_CONFIG = {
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
    "label_mode": "center",  # "center" or "top"
    "label_orientation": "vertical",  # "vertical" or "horizontal"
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
}

DEFAULT_COLORSCALES = [
    "Blues", "Reds", "Greens", "Purples", "Oranges",
    "Greys", "YlGn", "YlOrRd", "PuBu", "BuGn",
]


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def _natural_sort_key(s: str):
    """Natural sort for hierarchical labels like '1 Topic', '10.2 Subtopic'"""
    s = str(s).strip()
    head, *rest = s.split(" ", 1)
    tail = rest[0] if rest else ""
    
    nums: List[int] = []
    buf = head.replace(".", " ").replace("-", " ").split()
    for token in buf:
        if token.isdigit():
            nums.append(int(token))
        else:
            nums = []
            break
    
    if nums:
        return (0, tuple(nums), tail.lower(), s.lower())
    return (1, s.lower())


def natural_sort(items: Sequence[str]) -> List[str]:
    """Sort items naturally (handling numeric prefixes)"""
    return sorted([str(x) for x in items], key=_natural_sort_key)


def _wrap_text(text: str, width: int) -> str:
    """Wrap text for titles"""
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


# ============================================================================
# HIERARCHY MAPPER
# ============================================================================

class HierarchyMapper:
    """Maps meso topics to their parent macro topics"""
    
    def __init__(self, classification_df: pd.DataFrame, macro_col: str, meso_col: str):
        """
        Parameters
        ----------
        classification_df : DataFrame
            Classification hierarchy with at least macro and meso columns
        macro_col : str
            Name of the macro (top-level) column
        meso_col : str
            Name of the meso (mid-level) column
        """
        if macro_col not in classification_df.columns:
            raise ValueError(f"Column '{macro_col}' not found in classification")
        if meso_col not in classification_df.columns:
            raise ValueError(f"Column '{meso_col}' not found in classification")
        
        self.df = classification_df[[macro_col, meso_col]].copy()
        self.df[macro_col] = self.df[macro_col].astype(str).str.strip()
        self.df[meso_col] = self.df[meso_col].astype(str).str.strip()
        
        # Remove invalid rows
        self.df = self.df[
            (self.df[macro_col] != "") & 
            (self.df[macro_col] != "nan") &
            (self.df[meso_col] != "") & 
            (self.df[meso_col] != "nan")
        ]
        
        self.macro_col = macro_col
        self.meso_col = meso_col
        
        # Build mappings
        self._build_mappings()
    
    def _build_mappings(self):
        """Build meso->macro and macro->mesos mappings"""
        # Meso to macro (many mesos can map to same macro)
        self.meso_to_macro: Dict[str, str] = {}
        for _, row in self.df.iterrows():
            meso = row[self.meso_col]
            macro = row[self.macro_col]
            if meso and macro:
                self.meso_to_macro[meso] = macro
        
        # Macro to mesos (one macro has many mesos)
        self.macro_to_mesos: Dict[str, List[str]] = {}
        for meso, macro in self.meso_to_macro.items():
            if macro not in self.macro_to_mesos:
                self.macro_to_mesos[macro] = []
            if meso not in self.macro_to_mesos[macro]:
                self.macro_to_mesos[macro].append(meso)
        
        # Natural sort mesos within each macro
        for macro in self.macro_to_mesos:
            self.macro_to_mesos[macro] = natural_sort(self.macro_to_mesos[macro])
    
    def get_all_macros(self) -> List[str]:
        """Get all macro topics in natural sort order"""
        return natural_sort(list(self.macro_to_mesos.keys()))
    
    def get_mesos_for_macro(self, macro: str) -> List[str]:
        """Get all meso topics under a macro (naturally sorted)"""
        return self.macro_to_mesos.get(str(macro), [])


# ============================================================================
# STACKED HEATMAP BUILDER
# ============================================================================

class StackedHeatmapBuilder:
    """Builds a stacked heatmap figure with multiple traces"""
    
    def __init__(self, config: dict, x_labels: List[str], title: str):
        self.config = config.copy()
        self.x_labels = list(x_labels)
        self.title = title
        self.traces = []
        
        # Validate label_orientation
        if self.config.get("label_orientation", "vertical") not in {"vertical", "horizontal"}:
            raise ValueError("label_orientation must be 'vertical' or 'horizontal'")
    
    def add_trace(
        self, 
        name: str, 
        row_labels: List[str], 
        z_values: np.ndarray, 
        colorscale: str
    ):
        """Add a heatmap trace"""
        if z_values.shape[0] != len(row_labels):
            raise ValueError("z_values rows must match row_labels length")
        if z_values.shape[1] != len(self.x_labels):
            raise ValueError(f"z_values must have {len(self.x_labels)} columns")
        
        # Sanitize data
        z_clean = np.nan_to_num(
            z_values, 
            nan=0.0, 
            posinf=self.config["zmax"], 
            neginf=self.config["zmin"]
        )
        z_clean = np.clip(z_clean, self.config["zmin"], self.config["zmax"])
        
        # Reverse for top-to-bottom display
        row_labels_rev = row_labels[::-1]
        z_clean_rev = z_clean[::-1, :]
        
        self.traces.append({
            "name": name,
            "rows": row_labels_rev,
            "z": z_clean_rev,
            "colorscale": colorscale,
        })
    
    def build(self) -> go.Figure:
        """Build the complete figure"""
        if not self.traces:
            raise RuntimeError("No traces added")
        
        n_traces = len(self.traces)
        
        # Calculate row heights (proportional to number of rows)
        raw_heights = np.array([max(len(t["rows"]), 1) for t in self.traces], dtype=float)
        row_heights = (raw_heights / raw_heights.sum()).tolist()
        
        # Create subplots
        fig = make_subplots(
            rows=n_traces,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=self.config["vertical_spacing"],
            row_heights=row_heights,
        )
        
        # Add traces
        for i, trace in enumerate(self.traces, start=1):
            hovertemplate = (
                "<b>%{x}</b><br>"
                "<b>%{y}</b><br>"
                "Value: %{z:.4f}<br>"
                "<extra>%{fullData.name}</extra>"
            )
            
            fig.add_trace(
                go.Heatmap(
                    z=trace["z"],
                    x=self.x_labels,
                    y=trace["rows"],
                    colorscale=trace["colorscale"],
                    zmin=self.config["zmin"],
                    zmax=self.config["zmax"],
                    hovertemplate=hovertemplate,
                    name=trace["name"],
                    colorbar=dict(
                        title="",
                        len=0.8,
                        thickness=self.config["colorbar_thickness"],
                        x=self.config["colorbar_x"],
                        outlinewidth=0,
                    ),
                ),
                row=i,
                col=1,
            )
        
        # Configure axes
        self._configure_axes(fig, n_traces)
        
        # Calculate dimensions
        fig_height = self._compute_height()
        fig_width = self._compute_width()
        
        # Update layout
        title_text = _wrap_text(self.title, self.config["title_wrap_chars"])
        fig.update_layout(
            title=dict(
                text=title_text,
                x=0.5,
                xanchor="center",
                y=self.config["title_y"],
                yanchor="top",
                font=dict(size=self.config["title_font_size"]),
                pad=dict(b=self.config["title_pad_b"]),
            ),
            title_automargin=True,
            height=fig_height,
            width=fig_width,
            autosize=False,
            margin=self.config["margin"],
        )
        
        # Position colorbars and labels
        self._position_colorbars_and_labels(fig, n_traces)
        
        return fig
    
    def _configure_axes(self, fig: go.Figure, n_traces: int):
        """Configure x and y axes"""
        # X axis (top, angled)
        xaxis_kwargs = {"side": "top", "tickangle": 45, "showticklabels": True}
        if self.config.get("x_tickfont_size"):
            xaxis_kwargs["tickfont"] = {"size": self.config["x_tickfont_size"]}
        fig.update_xaxes(**xaxis_kwargs, row=1, col=1)
        
        for r in range(2, n_traces + 1):
            fig.update_xaxes(showticklabels=False, row=r, col=1)
        
        # Y axes
        yaxis_kwargs = {
            "ticklabelposition": "outside",
            "ticks": "",
        }
        if self.config.get("y_ticklabel_standoff"):
            yaxis_kwargs["ticklabelstandoff"] = self.config["y_ticklabel_standoff"]
        if self.config.get("y_tickfont_size"):
            yaxis_kwargs["tickfont"] = {"size": self.config["y_tickfont_size"]}
        
        fig.update_yaxes(**yaxis_kwargs)
    
    def _compute_height(self) -> int:
        """Compute figure height"""
        if not self.config["auto_height"]:
            return 900
        
        total_rows = sum(max(len(t["rows"]), 1) for t in self.traces)
        n_traces = len(self.traces)
        
        margin = self.config["margin"]
        overhead = margin.get("t", 0) + margin.get("b", 0) + 60
        body = (
            total_rows * self.config["cell_height_px"] + 
            max(0, n_traces - 1) * self.config["trace_gap_px"]
        )
        
        h = overhead + body
        h = max(self.config["min_height_px"], min(self.config["max_height_px"], h))
        return int(h)
    
    def _compute_width(self) -> int:
        """Compute figure width"""
        if not self.config["auto_width"]:
            return 1200
        
        n_cols = max(len(self.x_labels), 1)
        cell_w = self.config.get("cell_width_px") or self.config["cell_height_px"]
        
        margin = self.config["margin"]
        overhead = margin.get("l", 0) + margin.get("r", 0)
        body = n_cols * cell_w
        
        w = overhead + body
        w = max(self.config["min_width_px"], min(self.config["max_width_px"], w))
        return int(w)
    
    def _position_colorbars_and_labels(self, fig: go.Figure, n_traces: int):
        """Position colorbars and macro labels"""
        for idx in range(n_traces):
            axis_name = "yaxis" if idx == 0 else f"yaxis{idx + 1}"
            dom = getattr(fig.layout, axis_name).domain
            y0, y1 = float(dom[0]), float(dom[1])
            y_center = (y0 + y1) / 2.0
            subplot_h = max(1e-9, (y1 - y0))
            
            # Colorbar
            cb_len = min(subplot_h * 0.92, subplot_h * 0.98)
            fig.data[idx].update(
                colorbar=dict(
                    y=y_center,
                    yanchor="middle",
                    len=cb_len,
                )
            )
            
            # Label position
            if self.config["label_mode"] == "top":
                y_label = y1 - min(0.02, subplot_h * 0.15)
                yanchor = "top"
            else:
                y_label = y_center
                yanchor = "middle"
            
            # Determine orientation
            label_orientation = self.config.get("label_orientation", "vertical")
            
            # Add label annotation
            if label_orientation == "horizontal":
                # Horizontal label (for small traces)
                fig.add_annotation(
                    x=self.config["colorbar_x"],
                    y=y_label,
                    xref="paper",
                    yref="paper",
                    text=self.traces[idx]["name"],
                    showarrow=False,
                    textangle=0,  # Horizontal
                    xanchor="left",
                    yanchor=yanchor,
                    align="left",
                    xshift=self.config["colorbar_thickness"] + self.config["label_gap_px"],
                )
            else:
                # Vertical label (default)
                fig.add_annotation(
                    x=self.config["colorbar_x"],
                    y=y_label,
                    xref="paper",
                    yref="paper",
                    text=self.traces[idx]["name"],
                    showarrow=False,
                    textangle=90,  # Vertical
                    xanchor="left",
                    yanchor=yanchor,
                    align="center",
                    xshift=self.config["colorbar_thickness"] + self.config["label_gap_px"],
                )


# ============================================================================
# MAIN PLOTTING FUNCTION
# ============================================================================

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
) -> Optional[go.Figure]:
    """
    Create a hierarchical stacked heatmap visualization.
    
    Parameters
    ----------
    evolution_matrix : DataFrame
        Matrix with meso topics as index and years as columns.
        Values should be normalized to [0, 1] range.
    classification_df : DataFrame
        Hierarchy classification with at least macro_level and meso_level columns.
    title : str, default "Hierarchical Heatmap"
        Title for the visualization.
    macro_level : str, default "macro"
        Name of the macro (top-level) column in classification_df.
    meso_level : str, default "meso"
        Name of the meso (mid-level) column in classification_df.
    years : list of str, optional
        List of year labels for columns. If None, uses evolution_matrix columns.
    filter_zero_rows : bool, default True
        Remove rows that are all zeros.
    hide_empty_macros : bool, default False
        Hide macro topics where all meso rows are zero.
    macro_filter : list of str, optional
        List of macro topics to include. If None or empty, includes all.
    colorscales : list of str, optional
        List of Plotly colorscale names. If None, uses defaults.
    figure_kwargs : dict, optional
        Override default figure configuration parameters. Key options:
        - 'cell_height_px': Cell height in pixels (default: 16)
        - 'cell_width_px': Cell width in pixels (default: same as height)
        - 'label_orientation': 'vertical' or 'horizontal' for macro labels (default: 'vertical')
        - 'label_mode': 'center' or 'top' for label positioning (default: 'center')
        - 'trace_gap_px': Gap between macro groups (default: 6)
        - 'colorbar_thickness': Colorbar width (default: 12)
        - 'margin': Dict with 'l', 'r', 't', 'b' margins
        See DEFAULT_FIGURE_CONFIG for all options.
    output_html : str or Path, optional
        Path to save HTML file. If None, doesn't save.
    auto_open : bool, default False
        Open HTML file in browser after saving.
    return_figure : bool, default True
        Return the Plotly figure object.
    
    Returns
    -------
    Figure or None
        Plotly figure object if return_figure=True, otherwise None.
    
    Examples
    --------
    >>> # Basic usage
    >>> fig = plot_hierarchical_heatmap(
    ...     evolution_matrix=normalized_df,
    ...     classification_df=taxonomy_df,
    ...     title="Research Evolution 2015-2024",
    ...     macro_filter=["1 Clinical Sciences", "2 Physics"],
    ...     output_html="output.html"
    ... )
    
    >>> # With horizontal labels (useful when many zero rows are filtered)
    >>> fig = plot_hierarchical_heatmap(
    ...     evolution_matrix=normalized_df,
    ...     classification_df=taxonomy_df,
    ...     title="Compact View",
    ...     filter_zero_rows=True,
    ...     figure_kwargs={'label_orientation': 'horizontal'},
    ...     output_html="output.html"
    ... )
    """
    # Validate inputs
    if evolution_matrix.empty:
        raise ValueError("evolution_matrix is empty")
    if classification_df.empty:
        raise ValueError("classification_df is empty")
    
    # Prepare configuration
    config = DEFAULT_FIGURE_CONFIG.copy()
    if figure_kwargs:
        config.update(figure_kwargs)
    
    # Ensure square cells if only cell_height_px provided
    if "cell_height_px" in config and "cell_width_px" not in config:
        config["cell_width_px"] = config["cell_height_px"]
    
    # Prepare year labels
    if years is None:
        years = [str(col) for col in evolution_matrix.columns]
    else:
        years = [str(y) for y in years]
    
    # Initialize hierarchy mapper
    mapper = HierarchyMapper(classification_df, macro_level, meso_level)
    
    # Get all macros and apply filter
    all_macros = mapper.get_all_macros()
    if macro_filter is None or len(macro_filter) == 0:
        selected_macros = all_macros
    else:
        macro_filter_set = {str(m).strip() for m in macro_filter}
        selected_macros = [m for m in all_macros if m in macro_filter_set]
    
    if not selected_macros:
        raise ValueError("No macros selected after filtering")
    
    # Prepare colorscales (stable mapping)
    scales = list(colorscales) if colorscales else list(DEFAULT_COLORSCALES)
    if len(scales) < len(all_macros):
        scales = (scales * ((len(all_macros) // len(scales)) + 1))[:len(all_macros)]
    
    macro_to_colorscale = {
        macro: scales[idx % len(scales)] 
        for idx, macro in enumerate(all_macros)
    }
    
    # Build figure
    builder = StackedHeatmapBuilder(config, years, title)
    
    for macro in selected_macros:
        # Get meso topics for this macro
        mesos = mapper.get_mesos_for_macro(macro)
        if not mesos:
            continue
        
        # Extract data for these mesos
        available_mesos = [m for m in mesos if m in evolution_matrix.index]
        if not available_mesos:
            continue
        
        sub_matrix = evolution_matrix.loc[available_mesos, :].reindex(
            columns=years, fill_value=0.0
        )
        
        # Filter zero rows if requested
        if filter_zero_rows:
            non_zero_mask = ~np.isclose(sub_matrix.values.sum(axis=1), 0.0)
            sub_matrix = sub_matrix[non_zero_mask]
        
        # Skip empty traces
        if sub_matrix.empty or np.allclose(sub_matrix.values, 0.0):
            if hide_empty_macros:
                continue
            else:
                # Keep at least one row to show the macro exists
                if sub_matrix.empty:
                    continue
        
        # Add trace
        builder.add_trace(
            name=macro,
            row_labels=sub_matrix.index.tolist(),
            z_values=sub_matrix.values,
            colorscale=macro_to_colorscale.get(macro, scales[0]),
        )
    
    # Build figure
    fig = builder.build()
    
    # Save HTML if requested
    if output_html:
        output_path = Path(output_html)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(
            str(output_path), 
            include_plotlyjs="cdn", 
            auto_open=auto_open
        )
    
    return fig if return_figure else None


# ============================================================================
# COMPARISON VISUALIZATION FUNCTION
# ============================================================================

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
    comparison_gap_px: int = 60,  # NEW: Gap between CT heatmaps
    figure_kwargs: Optional[dict] = None,
    output_html: Optional[Union[str, Path]] = None,
    auto_open: bool = False,
    return_figure: bool = True,
) -> Optional[go.Figure]:
    """
    Create a comparison visualization with multiple evolution matrices side by side.
    
    This function displays N matrices (CT1, CT2, ..., CTN) horizontally next to each other,
    sharing the same row labels on the left. Perfect for comparing different citation topics,
    time periods, or normalization methods.
    
    Parameters
    ----------
    evolution_matrices : list of DataFrame
        List of evolution matrices to compare. All must have the same index (meso topics)
        and same columns (years). Values should be normalized to [0, 1] range.
    ct_labels : list of str
        Labels for each matrix (e.g., ["CT1", "CT2", "CT3"]). 
        Must have same length as evolution_matrices.
    classification_df : DataFrame
        Hierarchy classification with at least macro_level and meso_level columns.
    title : str, default "Hierarchical Heatmap Comparison"
        Title for the visualization.
    macro_level : str, default "macro"
        Name of the macro (top-level) column in classification_df.
    meso_level : str, default "meso"
        Name of the meso (mid-level) column in classification_df.
    years : list of str, optional
        List of year labels for columns. If None, uses first matrix columns.
    filter_zero_rows : bool, default True
        Remove rows that are all zeros across ALL matrices.
    hide_empty_macros : bool, default False
        Hide macro topics where all meso rows are zero across ALL matrices.
    macro_filter : list of str, optional
        List of macro topics to include. If None or empty, includes all.
    colorscales : list of str, optional
        List of Plotly colorscale names. If None, uses defaults.
    comparison_gap_px : int, default 60
        Horizontal gap in pixels between CT heatmaps. Increase for more separation,
        decrease for more compact layout.
    figure_kwargs : dict, optional
        Override default figure configuration parameters.
        Note: 'auto_width' is disabled for comparison mode to ensure proper layout.
    output_html : str or Path, optional
        Path to save HTML file. If None, doesn't save.
    auto_open : bool, default False
        Open HTML file in browser after saving.
    return_figure : bool, default True
        Return the Plotly figure object.
    
    Returns
    -------
    Figure or None
        Plotly figure object if return_figure=True, otherwise None.
    
    Examples
    --------
    >>> # Compare two citation topics
    >>> ct1_matrix = pd.read_csv('ct1_matrix.csv', index_col=0)
    >>> ct2_matrix = pd.read_csv('ct2_matrix.csv', index_col=0)
    >>> 
    >>> fig = plot_hierarchical_heatmap_comparison(
    ...     evolution_matrices=[ct1_matrix, ct2_matrix],
    ...     ct_labels=["CT1", "CT2"],
    ...     classification_df=taxonomy_df,
    ...     title="CT1 vs CT2 Comparison",
    ...     output_html="comparison.html"
    ... )
    
    >>> # Compare multiple normalizations
    >>> matrices = [coverage_matrix, maxrow_matrix, hill_matrix]
    >>> labels = ["Coverage", "Max Row", "Hill"]
    >>> 
    >>> fig = plot_hierarchical_heatmap_comparison(
    ...     evolution_matrices=matrices,
    ...     ct_labels=labels,
    ...     classification_df=taxonomy_df,
    ...     title="Normalization Comparison",
    ...     output_html="norm_comparison.html"
    ... )
    """
    # Validate inputs
    if not evolution_matrices:
        raise ValueError("evolution_matrices cannot be empty")
    if len(evolution_matrices) != len(ct_labels):
        raise ValueError(f"Number of matrices ({len(evolution_matrices)}) must match number of labels ({len(ct_labels)})")
    
    n_matrices = len(evolution_matrices)
    
    # Validate all matrices have same shape
    first_shape = evolution_matrices[0].shape
    for i, matrix in enumerate(evolution_matrices[1:], 1):
        if matrix.shape != first_shape:
            raise ValueError(
                f"All matrices must have the same shape. "
                f"Matrix 0: {first_shape}, Matrix {i}: {matrix.shape}"
            )
    
    # Validate all matrices have same index and columns
    first_index = evolution_matrices[0].index.tolist()
    first_columns = evolution_matrices[0].columns.tolist()
    for i, matrix in enumerate(evolution_matrices[1:], 1):
        if matrix.index.tolist() != first_index:
            raise ValueError(f"Matrix {i} has different index than matrix 0")
        if matrix.columns.tolist() != first_columns:
            raise ValueError(f"Matrix {i} has different columns than matrix 0")
    
    if classification_df.empty:
        raise ValueError("classification_df is empty")
    
    # Prepare configuration
    config = DEFAULT_FIGURE_CONFIG.copy()
    if figure_kwargs:
        config.update(figure_kwargs)
    
    # Disable auto_width for comparison mode - we need manual control
    config['auto_width'] = False
    
    # Ensure square cells if only cell_height_px provided
    if "cell_height_px" in config and "cell_width_px" not in config:
        config["cell_width_px"] = config["cell_height_px"]
    
    # Prepare year labels
    if years is None:
        years = [str(col) for col in evolution_matrices[0].columns]
    else:
        years = [str(y) for y in years]
    
    # Initialize hierarchy mapper
    mapper = HierarchyMapper(classification_df, macro_level, meso_level)
    
    # Get all macros and apply filter
    all_macros = mapper.get_all_macros()
    if macro_filter is None or len(macro_filter) == 0:
        selected_macros = all_macros
    else:
        macro_filter_set = {str(m).strip() for m in macro_filter}
        selected_macros = [m for m in all_macros if m in macro_filter_set]
    
    if not selected_macros:
        raise ValueError("No macros selected after filtering")
    
    # Prepare colorscales (stable mapping)
    scales = list(colorscales) if colorscales else list(DEFAULT_COLORSCALES)
    if len(scales) < len(all_macros):
        scales = (scales * ((len(all_macros) // len(scales)) + 1))[:len(all_macros)]
    
    macro_to_colorscale = {
        macro: scales[idx % len(scales)] 
        for idx, macro in enumerate(all_macros)
    }
    
    # Calculate figure dimensions
    n_cols = len(years)
    cell_h = config.get("cell_height_px", 16)
    cell_w = config.get("cell_width_px", cell_h)
    
    # For comparison: width = n_matrices * (n_cols * cell_w) + margins + gaps
    matrix_width = n_cols * cell_w
    total_matrix_width = n_matrices * matrix_width + (n_matrices - 1) * comparison_gap_px
    
    margin = config.get("margin", {})
    fig_width = total_matrix_width + margin.get("l", 90) + margin.get("r", 235)
    fig_width = int(max(config.get("min_width_px", 800), min(fig_width, config.get("max_width_px", 32000))))
    
    # Build the comparison figure
    # We'll create subplots: n_macros rows × n_matrices columns
    # Each macro gets one row, each CT gets one column
    
    # First, collect all data organized by macro
    macro_data = {}  # macro -> list of (meso_labels, [z_matrix1, z_matrix2, ...])
    
    for macro in selected_macros:
        mesos = mapper.get_mesos_for_macro(macro)
        if not mesos:
            continue
        
        # Get available mesos in all matrices
        available_mesos = [m for m in mesos if m in evolution_matrices[0].index]
        if not available_mesos:
            continue
        
        # Extract data from all matrices
        z_matrices = []
        for matrix in evolution_matrices:
            sub_matrix = matrix.loc[available_mesos, :].reindex(columns=years, fill_value=0.0)
            
            # Filter zero rows if requested (check across all matrices)
            if filter_zero_rows:
                # A row is kept if it's non-zero in at least one matrix
                keep_mask = np.zeros(len(sub_matrix), dtype=bool)
                for mat in evolution_matrices:
                    mat_sub = mat.loc[available_mesos, :].reindex(columns=years, fill_value=0.0)
                    keep_mask |= ~np.isclose(mat_sub.values.sum(axis=1), 0.0)
                
                sub_matrix = sub_matrix[keep_mask]
                available_mesos = [m for m, keep in zip(available_mesos, keep_mask) if keep]
            
            if sub_matrix.empty:
                z_matrices.append(None)
            else:
                z_matrices.append(sub_matrix)
        
        # Skip if all matrices are empty for this macro
        if all(z is None for z in z_matrices):
            if hide_empty_macros:
                continue
        
        # Skip if no data at all
        if not available_mesos:
            if hide_empty_macros:
                continue
            else:
                # Keep at least one dummy row
                available_mesos = [mesos[0]] if mesos else []
                z_matrices = [pd.DataFrame(0.0, index=available_mesos, columns=years) for _ in range(n_matrices)]
        
        macro_data[macro] = (available_mesos, z_matrices)
    
    if not macro_data:
        raise RuntimeError("No data to display after filtering")
    
    n_macro_rows = len(macro_data)
    
    # Calculate row heights for subplots
    row_heights = []
    for macro in selected_macros:
        if macro in macro_data:
            mesos, _ = macro_data[macro]
            row_heights.append(max(len(mesos), 1))
    
    row_heights_normalized = np.array(row_heights, dtype=float)
    row_heights_normalized = (row_heights_normalized / row_heights_normalized.sum()).tolist()
    
    # Create subplots: n_macro_rows × n_matrices
    fig = make_subplots(
        rows=n_macro_rows,
        cols=n_matrices,
        shared_yaxes=True,
        horizontal_spacing=comparison_gap_px / fig_width,  # Normalize to figure width
        vertical_spacing=config.get("vertical_spacing", 0.0),
        row_heights=row_heights_normalized,
        subplot_titles=ct_labels,  # CT1, CT2, ... at the top
        x_title="",
        y_title="",
    )
    
    # Adjust subplot title position and styling to avoid overlap
    # The subplot_titles are added as annotations, so we modify them
    for i, annotation in enumerate(fig.layout.annotations):
        if i < n_matrices and annotation.text in ct_labels:
            # Move CT labels significantly higher and make them smaller
            annotation.update(
                y=1.0,  # Position at very top
                yanchor="bottom",  # Anchor from bottom
                font=dict(
                    size=max(14, config.get("title_font_size", 24) - 10),  # Much smaller
                    family="Arial, sans-serif",
                    color="#2c3e50",
                    weight="normal"
                ),
                yshift=35  # More pixels upward (was 10)
            )
    
    # Add heatmaps
    row_idx = 1
    for macro in selected_macros:
        if macro not in macro_data:
            continue
        
        mesos, z_matrices = macro_data[macro]
        
        # Reverse for top-to-bottom display
        mesos_display = mesos[::-1]
        
        for col_idx, (ct_label, z_matrix) in enumerate(zip(ct_labels, z_matrices), 1):
            if z_matrix is None or z_matrix.empty:
                # Add empty heatmap
                z_display = np.zeros((len(mesos_display), len(years)))
            else:
                z_display = z_matrix.values[::-1, :]
            
            # Sanitize
            z_display = np.nan_to_num(z_display, nan=0.0, posinf=1.0, neginf=0.0)
            z_display = np.clip(z_display, 0.0, 1.0)
            
            hovertemplate = (
                f"<b>{ct_label}</b><br>"
                "<b>%{x}</b><br>"
                "<b>%{y}</b><br>"
                "Value: %{z:.4f}<br>"
                f"<extra>{macro}</extra>"
            )
            
            # Show colorbar only on the last column
            show_colorbar = (col_idx == n_matrices)
            
            fig.add_trace(
                go.Heatmap(
                    z=z_display,
                    x=years,
                    y=mesos_display,
                    colorscale=macro_to_colorscale.get(macro, scales[0]),
                    zmin=0.0,
                    zmax=1.0,
                    hovertemplate=hovertemplate,
                    name=macro,
                    showscale=show_colorbar,
                    colorbar=dict(
                        title="",
                        thickness=config.get("colorbar_thickness", 12),
                        x=1.02,
                        len=0.8,
                        outlinewidth=0,
                    ) if show_colorbar else None,
                ),
                row=row_idx,
                col=col_idx,
            )
        
        row_idx += 1
    
    # Configure axes
    # X axes: show ticks only on top row
    for col in range(1, n_matrices + 1):
        xaxis_kwargs = {"side": "top", "tickangle": 45}
        if config.get("x_tickfont_size"):
            xaxis_kwargs["tickfont"] = {"size": config["x_tickfont_size"]}
        fig.update_xaxes(**xaxis_kwargs, row=1, col=col)
        
        # Hide x ticks for other rows
        for row in range(2, n_macro_rows + 1):
            fig.update_xaxes(showticklabels=False, row=row, col=col)
    
    # Y axes: show labels only on leftmost column
    yaxis_kwargs = {
        "ticklabelposition": "outside",
        "ticks": "",
    }
    if config.get("y_ticklabel_standoff"):
        yaxis_kwargs["ticklabelstandoff"] = config["y_ticklabel_standoff"]
    if config.get("y_tickfont_size"):
        yaxis_kwargs["tickfont"] = {"size": config["y_tickfont_size"]}
    
    for row in range(1, n_macro_rows + 1):
        fig.update_yaxes(**yaxis_kwargs, row=row, col=1)
        
        # Hide y labels for other columns
        for col in range(2, n_matrices + 1):
            fig.update_yaxes(showticklabels=False, row=row, col=col)
    
    # Calculate height
    total_rows = sum(row_heights)
    overhead = margin.get("t", 130) + margin.get("b", 35) + 60
    
    # Add extra space for CT labels in comparison mode
    ct_label_space = 40  # Extra pixels for CT labels
    overhead += ct_label_space
    
    body = total_rows * cell_h + max(0, n_macro_rows - 1) * config.get("trace_gap_px", 6)
    fig_height = overhead + body
    fig_height = int(max(config.get("min_height_px", 500), min(fig_height, config.get("max_height_px", 32000))))
    
    # Update layout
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
    
    title_text = _wrap_text(title, config.get("title_wrap_chars", 70))
    
    fig.update_layout(
        title=dict(
            text=title_text,
            x=0.5,
            xanchor="center",
            y=config.get("title_y", 0.99),
            yanchor="top",
            font=dict(size=config.get("title_font_size", 24)),
            pad=dict(b=config.get("title_pad_b", 26)),
        ),
        title_automargin=True,
        height=fig_height,
        width=fig_width,
        autosize=False,
        margin=margin,
    )
    
    # Position colorbars and add macro labels (on the right side)
    label_orientation = config.get("label_orientation", "vertical")
    
    for idx, macro in enumerate([m for m in selected_macros if m in macro_data]):
        row = idx + 1
        
        # Get the domain of the last column for this row (where colorbar is)
        yaxis_name = f"yaxis{(row - 1) * n_matrices + n_matrices}" if row > 1 or n_matrices > 1 else "yaxis"
        dom = getattr(fig.layout, yaxis_name).domain
        y0, y1 = float(dom[0]), float(dom[1])
        y_center = (y0 + y1) / 2.0
        subplot_h = max(1e-9, (y1 - y0))
        
        # Update colorbar position
        trace_idx = row * n_matrices - 1  # Last trace in this row
        cb_len = min(subplot_h * 0.92, subplot_h * 0.98)
        fig.data[trace_idx].update(
            colorbar=dict(
                y=y_center,
                yanchor="middle",
                len=cb_len,
            )
        )
        
        # Add macro label
        if config.get("label_mode", "center") == "top":
            y_label = y1 - min(0.02, subplot_h * 0.15)
            yanchor = "top"
        else:
            y_label = y_center
            yanchor = "middle"
        
        if label_orientation == "horizontal":
            fig.add_annotation(
                x=1.02,
                y=y_label,
                xref="paper",
                yref="paper",
                text=macro,
                showarrow=False,
                textangle=0,
                xanchor="left",
                yanchor=yanchor,
                align="left",
                xshift=config.get("colorbar_thickness", 12) + config.get("label_gap_px", 42),
            )
        else:
            fig.add_annotation(
                x=1.02,
                y=y_label,
                xref="paper",
                yref="paper",
                text=macro,
                showarrow=False,
                textangle=90,
                xanchor="left",
                yanchor=yanchor,
                align="center",
                xshift=config.get("colorbar_thickness", 12) + config.get("label_gap_px", 42),
            )
    
    # Save HTML if requested
    if output_html:
        output_path = Path(output_html)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(
            str(output_path), 
            include_plotlyjs="cdn", 
            auto_open=auto_open
        )
    
    return fig if return_figure else None


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def create_example_data():
    """Create example data for testing"""
    # Example evolution matrix
    years = [str(y) for y in range(2015, 2025)]
    mesos = [
        "1.1 Cardiology", "1.2 Neurology", "1.3 Oncology",
        "2.1 Quantum Physics", "2.2 Astrophysics",
        "3.1 Economics", "3.2 Sociology",
    ]
    
    np.random.seed(42)
    data = np.random.rand(len(mesos), len(years))
    evolution_matrix = pd.DataFrame(data, index=mesos, columns=years)
    
    # Example classification
    classification_data = {
        "macro": [
            "1 Clinical Sciences", "1 Clinical Sciences", "1 Clinical Sciences",
            "2 Physics", "2 Physics",
            "3 Social Sciences", "3 Social Sciences",
        ],
        "meso": mesos,
    }
    classification_df = pd.DataFrame(classification_data)
    
    return evolution_matrix, classification_df


def create_comparison_example_data(n_matrices: int = 2):
    """
    Create example data for comparison visualization.
    
    Parameters
    ----------
    n_matrices : int
        Number of matrices to generate (e.g., 2 for CT1 vs CT2)
    
    Returns
    -------
    tuple
        (list of matrices, list of CT labels, classification_df)
    
    Examples
    --------
    >>> matrices, labels, taxonomy = create_comparison_example_data(n_matrices=3)
    >>> fig = plot_hierarchical_heatmap_comparison(
    ...     matrices, labels, taxonomy,
    ...     title="CT1 vs CT2 vs CT3"
    ... )
    """
    years = [str(y) for y in range(2015, 2025)]
    mesos = [
        "1.1 Cardiology", "1.2 Neurology", "1.3 Oncology",
        "2.1 Quantum Physics", "2.2 Astrophysics",
        "3.1 Economics", "3.2 Sociology",
    ]
    
    # Generate n_matrices with different random patterns
    matrices = []
    for i in range(n_matrices):
        np.random.seed(42 + i * 10)  # Different seed for each matrix
        data = np.random.rand(len(mesos), len(years))
        matrix = pd.DataFrame(data, index=mesos, columns=years)
        matrices.append(matrix)
    
    # Labels
    ct_labels = [f"CT{i+1}" for i in range(n_matrices)]
    
    # Classification
    classification_data = {
        "macro": [
            "1 Clinical Sciences", "1 Clinical Sciences", "1 Clinical Sciences",
            "2 Physics", "2 Physics",
            "3 Social Sciences", "3 Social Sciences",
        ],
        "meso": mesos,
    }
    classification_df = pd.DataFrame(classification_data)
    
    return matrices, ct_labels, classification_df


# ============================================================================
# DASH INTEGRATION HELPER
# ============================================================================

def get_figure_for_dash(
    evolution_matrix: pd.DataFrame,
    classification_df: pd.DataFrame,
    title: str = "Hierarchical Heatmap",
    **kwargs
) -> go.Figure:
    """
    Convenience function for Dash applications.
    
    Returns a Plotly figure object ready to be used in a dcc.Graph component.
    
    Example for Dash:
    -----------------
    import dash
    from dash import dcc, html
    from hierarchical_heatmap import get_figure_for_dash
    
    app = dash.Dash(__name__)
    
    fig = get_figure_for_dash(
        evolution_matrix=your_df,
        classification_df=your_taxonomy,
        title="Interactive Heatmap"
    )
    
    app.layout = html.Div([
        dcc.Graph(figure=fig)
    ])
    """
    kwargs['return_figure'] = True
    kwargs['output_html'] = None
    return plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title=title,
        **kwargs
    )


if __name__ == "__main__":
    # Demo usage
    print("Creating example visualization...")
    
    # evolution_matrix, classification_df = create_example_data()
    
    # fig = plot_hierarchical_heatmap(
    #     evolution_matrix=evolution_matrix,
    #     classification_df=classification_df,
    #     title="Example Hierarchical Heatmap (2015-2024)",
    #     macro_level="macro",
    #     meso_level="meso",
    #     filter_zero_rows=True,
    #     hide_empty_macros=False,
    #     output_html="example_heatmap.html",
    #     auto_open=False,
    # )
    

    # production_matrix = pd.read_csv('evolution_matrices/production_coverage_meso.csv', index_col=0)
    # impact_matrix = pd.read_csv('evolution_matrices/impact_coverage_meso.csv', index_col=0)
    # impact_matrix_max_row = pd.read_csv('evolution_matrices/impact_max_row_meso.csv', index_col=0)    
    # impact_matrix_max_observed_row = pd.read_csv('evolution_matrices/impact_max_observed_row_meso.csv', index_col=0)    

    # taxonomy = pd.read_csv('data/citation_topics_2025_lean.csv')

    # # Crear comparación
    # fig = plot_hierarchical_heatmap_comparison(
    #     evolution_matrices=[impact_matrix, impact_matrix_max_observed_row, impact_matrix_max_row],
    #     ct_labels=["impact_coverage", "impact_max_observed_row", "impact_max_row"],
    #     classification_df=taxonomy,
    #     title="CT1 vs CT2 Comparison (2015-2024)",
    #     output_html="comparison.html"
    # )   


    cs_impact_matrix = pd.read_csv('cs_evolution_matrices/impact_coverage_meso.csv', index_col=0)
    ca_impact_matrix = pd.read_csv('ca_evolution_matrices/impact_coverage_meso.csv', index_col=0)    
    #impact_matrix_max_observed_row = pd.read_csv('evolution_matrices/impact_max_observed_row_meso.csv', index_col=0)    

    taxonomy = pd.read_csv('data/citation_topics_2025_lean.csv')

    # Crear comparación
    fig = plot_hierarchical_heatmap_comparison(
        evolution_matrices=[cs_impact_matrix, ca_impact_matrix],
        ct_labels=["Cognitive Systems - impact (coverage)", "Clustering Algorithms - impact (coverage)"],
        classification_df=taxonomy,
        title="Cognitive Systems vs Clustering Algorithms Comparison (1980-2025)",
        output_html="iats_comparison.html"
    )  
    print("Example saved to: iats_comparison.html")
    print("Figure object created successfully")