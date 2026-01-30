# ghm.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from hir import HierarchyIndex
from ewb import EvolutionWorkbook
from shmf import StackedHeatmapFigure


# -----------------------------
# Defaults: compact but readable
# -----------------------------

DEFAULT_FIGURE_KWARGS = dict(
    # Square cells: keep cell_height_px == cell_width_px
    auto_height=True,
    auto_width=True,
    cell_height_px=16,
    cell_width_px=16,
    trace_gap_px=6,
    min_height_px=500,
    min_width_px=800,

    # Labels / title
    label_mode="center",
    y_ticklabel_standoff=6,
    title_font_size=24,
    x_tickfont_size=11,
    y_tickfont_size=10,

    # Colorbar / label spacing
    colorbar_thickness=12,
    label_gap_px=42,

    # Margins (tuned to avoid clipping)
    margin=dict(l=90, r=235, t=130, b=35),
)


DEFAULT_COLORSCALES = [
    "Blues",
    "Reds",
    "Greens",
    "Purples",
    "Oranges",
    "Greys",
    "YlGn",
    "YlOrRd",
    "PuBu",
    "BuGn",
]


# -----------------------------
# Sorting helpers
# -----------------------------

def _natural_key(s: str):
    """
    Natural sort for labels like:
      - "1 Clinical & Life Sciences"
      - "10.2 Something"
      - "3.7 Foo"
    """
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
    return sorted([str(x) for x in items], key=_natural_key)


# -----------------------------
# Output naming helpers
# -----------------------------

def _norm_tag(norm: str, hill_q: float, hill_base: str) -> str:
    norm = str(norm).strip()
    if norm != "hill":
        return norm
    q_str = f"{hill_q:g}".replace(".", "p")
    return f"hill_q{q_str}_{hill_base}"


def _append_suffix_to_html(path: Union[str, Path], suffix: str) -> Path:
    p = Path(path)
    if p.suffix.lower() != ".html":
        p = p.with_suffix(".html")
    if p.stem.endswith(suffix):
        return p
    return p.with_name(f"{p.stem}{suffix}{p.suffix}")


def _periods_suffix(period_start: Optional[str], period_end: Optional[str]) -> str:
    if period_start is None and period_end is None:
        return ""
    if period_start is None:
        return f"__to_{period_end}"
    if period_end is None:
        return f"__from_{period_start}"
    return f"__{period_start}_{period_end}"


# -----------------------------
# Period utilities
# -----------------------------

def _try_int(x: str) -> Optional[int]:
    try:
        return int(str(x))
    except Exception:
        return None


def filter_periods(periods: Sequence[str], start: Optional[str], end: Optional[str]) -> List[str]:
    """
    Filter periods (usually years). If all are ints, filter numerically.
    Otherwise, use lexicographic comparison.
    """
    ints = [_try_int(p) for p in periods]
    if all(v is not None for v in ints):
        p_ints = [int(p) for p in periods]
        s = int(start) if start is not None else min(p_ints)
        e = int(end) if end is not None else max(p_ints)
        return [str(p) for p in periods if s <= int(p) <= e]

    s = start if start is not None else min(periods)
    e = end if end is not None else max(periods)
    return [p for p in periods if str(s) <= str(p) <= str(e)]


def periods_to_year_range(periods: Sequence[str]) -> Tuple[int, int, List[str]]:
    """
    Convert selected periods to [year_start, year_end] and the full year list (strings).
    Requires periods to be integer years.
    """
    ints = [_try_int(p) for p in periods]
    if not periods or any(v is None for v in ints):
        raise ValueError(
            "This helper requires periods to be integer years. "
            f"Received: {list(periods)[:10]}"
        )
    year_start = int(min(ints))
    year_end = int(max(ints))
    years = [str(y) for y in range(year_start, year_end + 1)]
    return year_start, year_end, years


# -----------------------------
# Main helper (portable entry)
# -----------------------------

def build_grid_heatmap(
    *,
    excel_path: Union[str, Path],
    classification_csv: Union[str, Path],
    out_html: Union[str, Path],
    measure: str,  # "production" | "impact" | "both"
    normalization: str,  # "auto|max_row|period_max|coverage|hill|impacted_max_row|..."
    title: Optional[str] = None,

    # Mapping (ontology levels)
    trace_level: str = "macro",
    row_level: str = "meso",
    leaf_level_in_data: str = "micro",

    # Data choice
    value_field: str = "count",  # "count" | "percent"
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,

    # Hill parameters (used only if normalization == "hill")
    hill_q: float = 1.0,
    hill_base: str = "possible",  # "possible" | "observed"

    # Optional macro filter: if empty/None => show all
    macro_filter: Optional[Sequence[str]] = None,

    # Visual customization (optional overrides over DEFAULT_FIGURE_KWARGS)
    figure_overrides: Optional[dict] = None,

    # Colorscales (optional override)
    colorscales: Optional[Sequence[str]] = None,

    # Behavior
    auto_open: bool = False,
    show: bool = True,
) -> Dict[str, Path]:
    """
    Build the stacked hierarchical grid heatmap in a single call.

    Parameters
    ----------
    excel_path:
        Path to the evolution workbook (sheets: YYYY for production, YYYY_c for impact).
    classification_csv:
        Path to the hierarchy CSV (left-to-right levels, e.g., macro->meso->micro).
    out_html:
        Base output HTML path. The function will append suffixes for:
          - measure ("production"/"impact")
          - normalization tag
          - period range (optional)
        If measure == "both", two HTMLs are produced.
    measure:
        "production", "impact", or "both".
    normalization:
        Name understood by EvolutionWorkbook.evolution_matrix(..., normalization_mode=...).
    macro_filter:
        A list of macro labels to show. If None or empty, show all macros.
    figure_overrides:
        Dict merged into DEFAULT_FIGURE_KWARGS to customize appearance.
        Example: {"cell_height_px": 14, "cell_width_px": 14, "title_font_size": 22}
    Returns
    -------
    dict:
        {"production": Path(...)} and/or {"impact": Path(...)} depending on measure.
    """
    excel_path = Path(excel_path)
    classification_csv = Path(classification_csv)
    out_html = Path(out_html)

    measure = str(measure).strip().lower()
    if measure not in {"production", "impact", "both"}:
        raise ValueError("measure must be 'production', 'impact', or 'both'")

    kinds = ["production", "impact"] if measure == "both" else [measure]

    # Load once
    hierarchy = HierarchyIndex.from_csv(str(classification_csv))
    wb = EvolutionWorkbook(str(excel_path))

    # Build a robust macro list from the CSV itself (no extra hierarchy API needed)
    tax_df = pd.read_csv(str(classification_csv))
    if trace_level not in tax_df.columns:
        raise ValueError(f"trace_level='{trace_level}' not found in classification CSV columns: {list(tax_df.columns)}")

    all_macros = [m for m in tax_df[trace_level].dropna().astype(str).str.strip().unique().tolist() if m]
    all_macros = natural_sort(all_macros)

    selected_macros: List[str]
    if macro_filter is None or len(list(macro_filter)) == 0:
        selected_macros = all_macros
    else:
        wanted = {str(x).strip() for x in macro_filter if str(x).strip()}
        selected_macros = [m for m in all_macros if m in wanted]

    # Colors (stable macro -> colorscale identity mapping)
    scales = list(colorscales) if colorscales is not None else list(DEFAULT_COLORSCALES)

    # IMPORTANT:
    # Ensure we have enough palette slots to cover ALL macros, not just the filtered set,
    # so macro identity keeps the same colorscale across runs.
    if len(scales) < max(1, len(all_macros)):
        scales = (scales * ((len(all_macros) // len(scales)) + 1))[: len(all_macros)]

    # Stable mapping: macro label -> colorscale (based on global macro ordering)
    macro_to_colorscale: Dict[str, str] = {
        m: scales[idx % len(scales)] for idx, m in enumerate(all_macros)
    }

    # Figure kwargs
    fig_kwargs = dict(DEFAULT_FIGURE_KWARGS)
    if figure_overrides:
        # Shallow merge; for margin you can pass a dict to fully override
        fig_kwargs.update(figure_overrides)

    # Auto-ensure square cells if user only passes cell_height_px
    if "cell_height_px" in fig_kwargs and "cell_width_px" not in fig_kwargs:
        fig_kwargs["cell_width_px"] = fig_kwargs["cell_height_px"]

    outputs: Dict[str, Path] = {}

    for kind in kinds:
        # Period selection per kind
        available = wb.periods(kind)
        selected = filter_periods(available, period_start, period_end)
        if not selected:
            raise ValueError(
                f"No periods selected for kind='{kind}' with start={period_start} end={period_end}. "
                f"Available: {available}"
            )

        year_start, year_end, full_years = periods_to_year_range(selected)

        # Build evolution matrix at row_level (normalized to [0,1])
        mat = wb.evolution_matrix(
            hierarchy=hierarchy,
            leaf_level_in_data=leaf_level_in_data,
            target_level=row_level,
            kind=kind,
            value_field=value_field,
            normalization_mode=normalization,
            hill_q=hill_q,
            hill_base=hill_base,
            drop_all_zero_rows=False,
        ).reindex(columns=full_years, fill_value=0.0)

        # Output naming
        tag = _norm_tag(normalization, hill_q, hill_base)
        pr = _periods_suffix(period_start, period_end)
        suffix = f"__{kind}__{tag}{pr}"
        out_kind = _append_suffix_to_html(out_html, suffix)

        # Title
        effective_title = title if title is not None else f"GridHeatMap | {kind} | {trace_level}→{row_level} (leaf={leaf_level_in_data}) | {tag} | {year_start}-{year_end}"

        fig = StackedHeatmapFigure(
            title=effective_title,
            year_start=year_start,
            year_end=year_end,
            html_path=str(out_kind),
            x_labels=full_years,  # ensure exact column labels
            **fig_kwargs,
        )

        traces_added = 0

        for macro in selected_macros:
            # Descendants rows under macro
            try:
                rows = hierarchy.descendants(str(macro), level=trace_level, to_level=row_level)
            except Exception:
                rows = []

            rows = list(dict.fromkeys([str(r).strip() for r in rows if str(r).strip()]))
            rows = natural_sort(rows)

            sub = mat.reindex(index=rows, columns=full_years, fill_value=0.0)

            # Skip empty traces (keeps output smaller)
            if sub.shape[0] == 0 or np.allclose(sub.values, 0.0):
                continue

            fig.add_heatmap(
                name=str(macro),
                row_labels=sub.index.tolist(),
                z=sub.values.tolist(),
                colorscale=macro_to_colorscale.get(str(macro), scales[0]),
                sort_rows_ascending=True,
            )
            traces_added += 1

        if traces_added == 0:
            raise RuntimeError(
                f"No non-empty traces were added for kind='{kind}'. "
                "This often means the Excel topics do not map to the taxonomy at leaf_level_in_data."
            )

        outputs[kind] = fig.to_html(auto_open=auto_open)
        if show:
            fig.show()

    return outputs
