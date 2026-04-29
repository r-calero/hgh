#!/usr/bin/env python3
"""
ct_cross_topic_heatmap.py

Generates a Hierarchical Grid Heatmap where:
  - Rows   = meso topics (grouped by macro)
  - Columns = micro topics from Excel sheet tabs (instead of years)
  - Values  = normalized citation counts/percentages

Each Excel sheet whose name follows the micro-topic pattern
(e.g. "4.61.1124 Rough-Fuzzy Analysis") contains the cross-citation
profile of that micro topic: which other topics cite it, with counts
and percentages.

Uses the same core infrastructure as the temporal evolution heatmaps:
  core/hir.py  -> HierarchyIndex  (taxonomy navigation)
  core/shmf.py -> StackedHeatmapFigure  (Plotly stacked visualization)
  core/ghm.py  -> natural_sort, DEFAULT_*  (helpers)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Add core/ to import path
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))

from hir import HierarchyIndex
from shmf import StackedHeatmapFigure
from ghm import natural_sort, DEFAULT_FIGURE_KWARGS, DEFAULT_COLORSCALES


# ---------------------------------------------------------------------------
# Regular expressions
# ---------------------------------------------------------------------------

# Matches sheet names like "4.61.1124 Rough-Fuzzy Analysis"
MICRO_TOPIC_RE = re.compile(r"^(\d+\.\d+\.\d+)\s+(.+)")

# Extracts the numeric prefix from any topic string
PREFIX_RE = re.compile(r"^(\d+(?:\.\d+)*)")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_prefix(topic: str) -> Optional[str]:
    """Extract numeric prefix from a topic string (e.g. '4.61.1124')."""
    m = PREFIX_RE.match(topic.strip())
    return m.group(1) if m else None


def _build_prefix_map(hierarchy: HierarchyIndex, level: str) -> Dict[str, str]:
    """Map numeric prefix -> canonical term name at *level* in the taxonomy."""
    terms = hierarchy.terms_in_level(level, sort="none")
    pmap: Dict[str, str] = {}
    for term in terms:
        prefix = _extract_prefix(term)
        if prefix:
            pmap[prefix] = term
    return pmap


def _canonicalize(raw: str, prefix_map: Dict[str, str]) -> str:
    """Resolve a raw topic string to its canonical form in the taxonomy."""
    prefix = _extract_prefix(raw)
    if prefix and prefix in prefix_map:
        return prefix_map[prefix]
    return raw.strip()


# ---------------------------------------------------------------------------
# Sheet discovery
# ---------------------------------------------------------------------------

def identify_topic_sheets(
    excel_path: str,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """
    Scan the workbook for sheets whose name matches the micro-topic pattern.

    Returns
    -------
    with_data : list of (sheet_name, full_topic_name)
        Sheets that have at least one data row with the expected columns.
    without_data : list of sheet_name
        Sheets that match the pattern but are empty / lack expected columns.
    """
    xls = pd.ExcelFile(excel_path)
    with_data: List[Tuple[str, str]] = []
    without_data: List[str] = []

    for name in xls.sheet_names:
        m = MICRO_TOPIC_RE.match(name)
        if not m:
            continue

        df = pd.read_excel(excel_path, sheet_name=name)
        if "topic" not in df.columns or len(df) == 0:
            without_data.append(name)
            continue

        # The first row usually contains the sheet's own topic with the
        # full (untruncated) name.  Use it if the numeric prefix matches.
        first_topic = str(df.iloc[0]["topic"]).strip()
        sheet_prefix = m.group(1)
        first_prefix = _extract_prefix(first_topic)

        full_name = first_topic if first_prefix == sheet_prefix else name
        with_data.append((name, full_name))

    return with_data, without_data


# ---------------------------------------------------------------------------
# Matrix construction
# ---------------------------------------------------------------------------

# Composition type: column -> target_term -> set of leaf terms with w > 0
Composition = Dict[str, Dict[str, set]]


def build_cross_topic_matrix(
    excel_path: str,
    sheets: List[Tuple[str, str]],
    hierarchy: HierarchyIndex,
    micro_prefix_map: Dict[str, str],
    *,
    leaf_level: str = "micro",
    target_level: str = "meso",
    value_field: str = "count",
) -> Tuple[pd.DataFrame, List[str], Composition]:
    """
    Build a matrix where:
      index   = target_level terms (e.g. meso topics)
      columns = micro topics (one per sheet)
      values  = aggregated *value_field* mapped leaf->target via hierarchy

    Returns (raw_matrix, column_labels, composition).
    The *composition* dict tracks which leaf terms contribute to each
    (column, target) cell — needed for coverage / hill normalizations.
    """
    column_labels: List[str] = []
    records: List[Tuple[str, str, float]] = []
    composition: Composition = {}

    for sheet_name, full_name in sheets:
        df = pd.read_excel(excel_path, sheet_name=sheet_name)
        if "topic" not in df.columns or value_field not in df.columns:
            continue

        column_labels.append(full_name)

        for _, row in df.iterrows():
            raw_topic = str(row["topic"]).strip()
            w = float(row[value_field]) if pd.notna(row[value_field]) else 0.0
            if w <= 0:
                continue

            canonical = _canonicalize(raw_topic, micro_prefix_map)

            # Map leaf -> target
            if leaf_level == target_level:
                target = canonical
            else:
                try:
                    anc = hierarchy.ancestors_map(canonical, level=leaf_level)
                    target = anc.get(target_level)
                except Exception:
                    target = None

            if target:
                records.append((target, full_name, w))
                composition.setdefault(full_name, {}).setdefault(target, set()).add(canonical)

    if not records:
        raise ValueError(
            "No mappable rows produced.  "
            "Check that the taxonomy CSV matches the topic names in the Excel."
        )

    mat = (
        pd.DataFrame(records, columns=["term", "column", "value"])
        .groupby(["term", "column"], as_index=False)["value"]
        .sum()
        .pivot(index="term", columns="column", values="value")
        .fillna(0.0)
    )

    # Ensure all columns present and in the requested order
    mat = mat.reindex(columns=column_labels, fill_value=0.0)
    return mat, column_labels, composition


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def _normalize_coverage(
    composition: Composition,
    hierarchy: HierarchyIndex,
    leaf_level: str,
    target_level: str,
    target_terms: List[str],
    columns: List[str],
) -> pd.DataFrame:
    """
    Coverage (N1): for each (meso, column) cell, compute
        K / S_g
    where K  = number of distinct leaf terms observed under meso *g* in that column,
          S_g = total possible leaf terms under *g* according to the hierarchy.
    """
    # S_g = number of possible leaves under each target term
    Sg: Dict[str, int] = {}
    for g in target_terms:
        try:
            leaves = hierarchy.descendants(g, level=target_level, to_level=leaf_level)
            Sg[g] = max(len(leaves), 1)
        except Exception:
            Sg[g] = 1

    out = pd.DataFrame(0.0, index=target_terms, columns=columns)
    for col in columns:
        comp_col = composition.get(col, {})
        for g in target_terms:
            observed = comp_col.get(g, set())
            K = float(len(observed))
            out.at[g, col] = min(K / float(Sg[g]), 1.0)

    return out


def _normalize(
    mat: pd.DataFrame,
    mode: str,
    *,
    composition: Optional[Composition] = None,
    hierarchy: Optional[HierarchyIndex] = None,
    leaf_level: str = "micro",
    target_level: str = "meso",
) -> pd.DataFrame:
    if mode == "max_row":
        denom = mat.max(axis=1).replace(0, np.nan)
        return mat.div(denom, axis=0).fillna(0.0).clip(0.0, 1.0)
    elif mode == "column_max":
        denom = mat.max(axis=0).replace(0, np.nan)
        return mat.div(denom, axis=1).fillna(0.0).clip(0.0, 1.0)
    elif mode == "coverage":
        if composition is None or hierarchy is None:
            raise ValueError("coverage normalization requires composition and hierarchy")
        return _normalize_coverage(
            composition=composition,
            hierarchy=hierarchy,
            leaf_level=leaf_level,
            target_level=target_level,
            target_terms=list(mat.index),
            columns=list(mat.columns),
        ).clip(0.0, 1.0)
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_cross_topic_heatmap(
    *,
    excel_path: str = "data/ct_paper_evolution.xlsx",
    classification_csv: str = "data/citation_topics_2025_lean.csv",
    out_html: str = "outputs/ct_cross_topic_heatmap.html",
    leaf_level: str = "micro",
    target_level: str = "meso",
    trace_level: str = "macro",
    value_field: str = "percent",
    normalization: str = "coverage",
    title: Optional[str] = None,
    figure_overrides: Optional[dict] = None,
    colorscales: Optional[Sequence[str]] = None,
    auto_open: bool = False,
    show: bool = True,
) -> Path:
    """
    End-to-end builder for the cross-topic heatmap.

    Parameters
    ----------
    excel_path : path to the workbook with micro-topic sheets.
    classification_csv : taxonomy CSV (macro, meso, micro columns).
    out_html : output HTML path.
    leaf_level / target_level / trace_level : hierarchy mapping levels.
    value_field : "count" or "percent".
    normalization : "coverage" (N1: observed/possible leaves per meso),
        "max_row" (per-row max), or "column_max" (per-column max).
    """
    excel_path = str(Path(excel_path))
    classification_csv = str(Path(classification_csv))
    out_html_path = Path(out_html)

    # ---- Load hierarchy ----
    hierarchy = HierarchyIndex.from_csv(classification_csv)
    micro_prefix_map = _build_prefix_map(hierarchy, leaf_level)

    # ---- Discover topic sheets ----
    with_data, without_data = identify_topic_sheets(excel_path)

    print(f"\nSheets with data ({len(with_data)}):")
    for sheet_name, full_name in with_data:
        tag = f"  (tab: {sheet_name})" if full_name != sheet_name else ""
        print(f"  + {full_name}{tag}")

    if without_data:
        print(f"\nSheets WITHOUT data ({len(without_data)}) — discarded:")
        for name in without_data:
            print(f"  - {name}")

    if not with_data:
        raise RuntimeError("No micro-topic sheets with data found in the workbook.")

    # ---- Build raw matrix ----
    print(f"\nBuilding cross-topic matrix ({target_level} rows x micro-topic columns) ...")
    raw_mat, col_labels, composition = build_cross_topic_matrix(
        excel_path,
        with_data,
        hierarchy,
        micro_prefix_map,
        leaf_level=leaf_level,
        target_level=target_level,
        value_field=value_field,
    )
    print(f"  Raw matrix shape: {raw_mat.shape[0]} {target_level} topics x {raw_mat.shape[1]} columns")

    # ---- Normalize ----
    norm_mat = _normalize(
        raw_mat,
        normalization,
        composition=composition,
        hierarchy=hierarchy,
        leaf_level=leaf_level,
        target_level=target_level,
    )

    # Drop all-zero rows
    norm_mat = norm_mat.loc[norm_mat.sum(axis=1) > 0.0]
    print(f"  After normalization & zero-row removal: {norm_mat.shape[0]} rows")

    # ---- Sort columns naturally ----
    sorted_cols = natural_sort(col_labels)
    norm_mat = norm_mat.reindex(columns=sorted_cols, fill_value=0.0)

    # ---- Prepare macro ordering & colorscales ----
    tax_df = pd.read_csv(classification_csv)
    all_macros = natural_sort(
        [m for m in tax_df[trace_level].dropna().astype(str).str.strip().unique() if m]
    )

    scales = list(colorscales) if colorscales else list(DEFAULT_COLORSCALES)
    if len(scales) < len(all_macros):
        scales = (scales * ((len(all_macros) // len(scales)) + 1))[: len(all_macros)]
    macro_to_cs: Dict[str, str] = {
        m: scales[i % len(scales)] for i, m in enumerate(all_macros)
    }

    # ---- Figure configuration ----
    n_cols = len(sorted_cols)

    fig_kwargs = dict(DEFAULT_FIGURE_KWARGS)
    fig_kwargs.update(
        cell_width_px=52,
        cell_height_px=16,
        x_tickfont_size=9,
        y_tickfont_size=10,
        margin=dict(l=90, r=235, t=280, b=35),
    )
    if figure_overrides:
        fig_kwargs.update(figure_overrides)

    effective_title = title or (
        f"Cross-Citation Profile | {target_level} topics by micro topics of 4.61 AI & ML"
        f" | {normalization} | {value_field}"
    )

    fig = StackedHeatmapFigure(
        title=effective_title,
        year_start=0,
        year_end=max(n_cols - 1, 1),
        html_path=str(out_html_path),
        x_labels=sorted_cols,
        **fig_kwargs,
    )

    # ---- Add one trace per macro ----
    traces_added = 0

    for macro in all_macros:
        try:
            meso_terms = hierarchy.descendants(
                macro, level=trace_level, to_level=target_level
            )
        except Exception:
            meso_terms = []

        meso_terms = natural_sort([str(t) for t in meso_terms if str(t).strip()])

        sub = norm_mat.reindex(index=meso_terms, columns=sorted_cols, fill_value=0.0)
        # Keep only rows that have any non-zero value
        sub = sub.loc[sub.sum(axis=1) > 0.0]

        if sub.shape[0] == 0:
            continue

        fig.add_heatmap(
            name=str(macro),
            row_labels=sub.index.tolist(),
            z=sub.values.tolist(),
            colorscale=macro_to_cs.get(macro, scales[0]),
            sort_rows_ascending=True,
        )
        traces_added += 1

    if traces_added == 0:
        raise RuntimeError(
            "No non-empty traces generated. "
            "Check that the taxonomy matches the topics in the Excel sheets."
        )

    print(f"\n{traces_added} macro traces added to the heatmap.")

    out_path = fig.to_html(auto_open=auto_open)
    print(f"Heatmap saved to: {out_path}")

    if show:
        fig.show()

    return out_path


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    build_cross_topic_heatmap()
