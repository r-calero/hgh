#!/usr/bin/env python3
"""
microbiome_heatmap.py

Hierarchical Grid Heatmap for gut-microbiome data.

Taxonomy is extracted directly from CSV column names:
  d__Domain;p__Phylum;c__Class;o__Order;f__Family;g__Genus;s__Species

The three hierarchy levels used for the heatmap are configurable:
  trace_level (macro) — stacked trace grouping   (default: phylum)
  row_level   (meso)  — heatmap rows             (default: genus)
  leaf_level  (micro) — leaf for normalization    (default: column)

Two-level mode:
  When leaf_level=None, only trace and row levels are used.  The matrix
  contains raw abundance sums per row term, normalised with max_row.
  Useful for drilling into a specific trace (e.g. top 5 genera → species).

Filtering:
  trace_filter — explicit list of trace-level terms to include.
  top_n_traces — automatically select the N most abundant trace terms.

Evolution through visit_id (1 → 4).

Outputs (three-level mode):
  1. Coverage heatmap   (N1 — fraction of possible leaves observed per row)
  2. Hill q=1 heatmap   (N3 — effective leaf evenness per row)
  3. Comparison heatmap  (both normalizations side by side)

Outputs (two-level mode, leaf_level=None):
  1. Max-row heatmap    (abundance per row, normalised by row max)

Supports global analysis (all patients) or per-patient filtering
through the `patient_id` parameter.

Uses core infrastructure:
  core/shmf.py -> StackedHeatmapFigure
  core/ghm.py  -> natural_sort, DEFAULT_FIGURE_KWARGS
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Add core/ to import path
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))

from shmf import StackedHeatmapFigure
from ghm import natural_sort, DEFAULT_FIGURE_KWARGS


# ---------------------------------------------------------------------------
# Extended palette — 35 sequential Plotly colorscales for many traces
# ---------------------------------------------------------------------------

EXTENDED_COLORSCALES = [
    "Blues", "Reds", "Greens", "Purples", "Oranges",
    "YlGn", "YlOrRd", "PuBu", "BuGn", "RdPu",
    "BuPu", "GnBu", "OrRd", "PuRd", "PuBuGn",
    "YlOrBr", "YlGnBu", "Teal", "Tealgrn", "Mint",
    "Pinkyl", "Oryel", "Peach", "Sunset", "Sunsetdark",
    "amp", "deep", "dense", "matter", "solar",
    "speed", "tempo", "turbid", "Greys", "Hot",
]


# ---------------------------------------------------------------------------
# Taxonomy — level-agnostic
# ---------------------------------------------------------------------------

# The 7 standard ranks in a QIIME-style taxonomy string, left → right.
RANKS: Tuple[str, ...] = (
    "domain", "phylum", "class", "order", "family", "genus", "species",
)
RANK_INDEX: Dict[str, int] = {r: i for i, r in enumerate(RANKS)}
RANK_PREFIX: Dict[str, str] = {
    "domain": "d__", "phylum": "p__", "class": "c__", "order": "o__",
    "family": "f__", "genus": "g__", "species": "s__",
}


class MicrobiomeTaxonomy:
    """
    Taxonomy extracted from microbiome column names.

    Configurable with any combination of three hierarchy levels drawn
    from the 7 standard ranks (domain → species).

    Parameters
    ----------
    trace_level : rank used for stacked-trace grouping  (macro).
    row_level   : rank used for heatmap rows             (meso).
    leaf_level  : rank used as the leaf for normalization (micro).
                  If ``"column"`` (default when the column-name itself
                  is the finest grain), every unique OTU column counts
                  as a separate leaf.

    Only columns with a **valid, non-empty** term at both *trace_level*
    and *row_level* are kept.  When ``leaf_level`` is a named rank, the
    column must also have a valid term at that rank.
    """

    def __init__(
        self,
        trace_level: str = "phylum",
        row_level: str = "genus",
        leaf_level: Optional[str] = "column",
    ) -> None:
        self._validate_levels(trace_level, row_level, leaf_level)
        self.trace_level = trace_level
        self.row_level = row_level
        self.leaf_level = leaf_level  # "column" means OTU column itself

        # Core lookups (populated by _parse)
        self.columns: List[str] = []
        self.col_trace: Dict[str, str] = {}           # col → trace term
        self.col_row: Dict[str, str] = {}             # col → row term
        self.col_leaf: Dict[str, str] = {}            # col → leaf term
        self.row_trace: Dict[str, str] = {}           # row term → trace term
        self.trace_rows: Dict[str, List[str]] = {}    # trace → sorted rows
        self.row_leaves: Dict[str, Set[str]] = {}     # row → set of leaves

    # ---- factory ----------------------------------------------------------

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        trace_level: str = "phylum",
        row_level: str = "genus",
        leaf_level: Optional[str] = "column",
    ) -> "MicrobiomeTaxonomy":
        meta = {"index", "visit_id", "patient_id"}
        all_cols = [c for c in df.columns if c not in meta]
        tax = cls(trace_level=trace_level, row_level=row_level, leaf_level=leaf_level)
        tax._parse(all_cols)
        return tax

    # ---- internals --------------------------------------------------------

    @staticmethod
    def _validate_levels(trace: str, row: str, leaf: Optional[str]) -> None:
        for lvl in (trace, row):
            if lvl not in RANK_INDEX:
                raise ValueError(
                    f"Unknown rank '{lvl}'. Choose from: {', '.join(RANKS)}"
                )
        if leaf is not None and leaf != "column" and leaf not in RANK_INDEX:
            raise ValueError(
                f"Unknown leaf rank '{leaf}'. Choose from: {', '.join(RANKS)}, 'column', or None"
            )
        if RANK_INDEX[trace] >= RANK_INDEX[row]:
            raise ValueError(
                f"trace_level ('{trace}') must be a higher rank than "
                f"row_level ('{row}')"
            )
        if leaf is not None and leaf != "column" and RANK_INDEX[row] >= RANK_INDEX[leaf]:
            raise ValueError(
                f"row_level ('{row}') must be a higher rank than "
                f"leaf_level ('{leaf}')"
            )

    @staticmethod
    def _is_valid_term(term: str, rank: str) -> bool:
        """True if *term* is a non-empty classified value at *rank*."""
        if term in ("__", ""):
            return False
        prefix = RANK_PREFIX[rank]
        if not term.startswith(prefix):
            return False
        return len(term) > len(prefix)

    def _parse(self, all_columns: List[str]) -> None:
        trace_idx = RANK_INDEX[self.trace_level]
        row_idx = RANK_INDEX[self.row_level]
        leaf_idx = (
            RANK_INDEX[self.leaf_level]
            if self.leaf_level is not None and self.leaf_level != "column"
            else None
        )

        for col in all_columns:
            parts = col.split(";")
            if len(parts) < 7:
                continue

            trace_term = parts[trace_idx].strip()
            row_term = parts[row_idx].strip()

            if not self._is_valid_term(trace_term, self.trace_level):
                continue
            if not self._is_valid_term(row_term, self.row_level):
                continue

            # Determine leaf identifier
            if self.leaf_level is None:
                leaf_term = None  # two-level mode: no leaf tracking
            elif leaf_idx is not None:
                leaf_term = parts[leaf_idx].strip()
                if not self._is_valid_term(leaf_term, self.leaf_level):
                    continue
            else:
                leaf_term = col  # OTU column itself

            self.columns.append(col)
            self.col_trace[col] = trace_term
            self.col_row[col] = row_term
            self.row_trace[row_term] = trace_term
            if leaf_term is not None:
                self.col_leaf[col] = leaf_term
                self.row_leaves.setdefault(row_term, set()).add(leaf_term)

        # Build trace → rows mapping (sorted)
        for row_term, trace_term in self.row_trace.items():
            self.trace_rows.setdefault(trace_term, [])
            if row_term not in self.trace_rows[trace_term]:
                self.trace_rows[trace_term].append(row_term)
        for t in self.trace_rows:
            self.trace_rows[t] = natural_sort(self.trace_rows[t])

    # ---- public helpers ---------------------------------------------------

    def possible_leaves(self, row_term: str) -> int:
        """Number of possible leaf terms under *row_term*."""
        if self.leaf_level is None:
            return 1
        return max(len(self.row_leaves.get(row_term, set())), 1)

    @property
    def all_traces(self) -> List[str]:
        return natural_sort(list(self.trace_rows.keys()))

    @property
    def all_rows(self) -> List[str]:
        return natural_sort(list(self.row_trace.keys()))


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_by_visit(
    df: pd.DataFrame,
    taxonomy: MicrobiomeTaxonomy,
    patient_id: Optional[int] = None,
) -> Dict[str, pd.Series]:
    """
    Sum abundances across samples for each visit.

    Returns dict  visit_id (str) → Series[column_name → total_abundance].
    """
    subset = df if patient_id is None else df[df["patient_id"] == patient_id]
    if subset.empty:
        raise ValueError(f"No data for patient_id={patient_id}")

    visits = sorted(subset["visit_id"].unique())
    result: Dict[str, pd.Series] = {}
    for v in visits:
        result[str(v)] = subset.loc[subset["visit_id"] == v, taxonomy.columns].sum(axis=0)
    return result


# ---------------------------------------------------------------------------
# Hill number
# ---------------------------------------------------------------------------

def _hill_number(p: np.ndarray, q: float) -> float:
    """Hill diversity of order *q* from a proportion vector *p*."""
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    if q == 1:
        return float(np.exp(-np.sum(p * np.log(p))))
    if q == 0:
        return float(p.size)
    return float(np.sum(p ** q) ** (1.0 / (1.0 - q)))


# ---------------------------------------------------------------------------
# Matrix construction + normalization
# ---------------------------------------------------------------------------

def build_evolution_matrix(
    visit_abundances: Dict[str, pd.Series],
    taxonomy: MicrobiomeTaxonomy,
    normalization: str = "coverage",
    hill_q: float = 1.0,
    hill_base: str = "possible",
) -> pd.DataFrame:
    """
    Build a normalised row_level × visit matrix.

    normalization
    -------------
    "coverage" : N1 — observed_leaves / possible_leaves per row term.
    "hill"     : N3 — Hill_q / denominator (possible or observed leaves).
    "max_row"  : N2 — each row divided by its own max across visits.

    When taxonomy.leaf_level is None (two-level mode), only "max_row"
    is supported: the matrix contains raw abundance sums per row term.
    """
    if taxonomy.leaf_level is None and normalization in ("coverage", "hill"):
        raise ValueError(
            f"'{normalization}' normalization requires a leaf_level. "
            f"Use 'max_row' when leaf_level is None (two-level mode)."
        )

    rows = taxonomy.all_rows
    visits = natural_sort(list(visit_abundances.keys()))

    # Pre-compute: for each row term, which columns belong to it and
    # which leaf each column maps to.
    row_col_map: Dict[str, List[str]] = {}
    col_leaf = taxonomy.col_leaf
    col_row = taxonomy.col_row
    for col in taxonomy.columns:
        r = col_row[col]
        row_col_map.setdefault(r, []).append(col)

    if normalization == "coverage":
        mat = pd.DataFrame(0.0, index=rows, columns=visits)
        for v in visits:
            sums = visit_abundances[v]
            for r in rows:
                cols = row_col_map.get(r, [])
                # Count distinct leaves with abundance > 0
                observed_leaves: Set[str] = set()
                for c in cols:
                    if sums.get(c, 0.0) > 0:
                        observed_leaves.add(col_leaf[c])
                mat.at[r, v] = min(
                    float(len(observed_leaves)) / float(taxonomy.possible_leaves(r)),
                    1.0,
                )
        return mat.clip(0.0, 1.0)

    if normalization == "hill":
        mat = pd.DataFrame(0.0, index=rows, columns=visits)
        for v in visits:
            sums = visit_abundances[v]
            for r in rows:
                cols = row_col_map.get(r, [])
                # Aggregate abundance per leaf
                leaf_weight: Dict[str, float] = {}
                for c in cols:
                    w = sums.get(c, 0.0)
                    if w > 0:
                        lf = col_leaf[c]
                        leaf_weight[lf] = leaf_weight.get(lf, 0.0) + w
                if not leaf_weight:
                    continue
                weights = np.array(list(leaf_weight.values()), dtype=float)
                proportions = weights / weights.sum()
                Dq = _hill_number(proportions, hill_q)
                denom = (
                    float(taxonomy.possible_leaves(r))
                    if hill_base == "possible"
                    else float(len(leaf_weight))
                )
                mat.at[r, v] = 0.0 if denom <= 0 else min(Dq / denom, 1.0)
        return mat.clip(0.0, 1.0)

    if normalization == "max_row":
        mat = pd.DataFrame(0.0, index=rows, columns=visits)
        for v in visits:
            sums = visit_abundances[v]
            for r in rows:
                cols = row_col_map.get(r, [])
                mat.at[r, v] = sum(sums.get(c, 0.0) for c in cols)
        denom = mat.max(axis=1).replace(0, np.nan)
        return mat.div(denom, axis=0).fillna(0.0).clip(0.0, 1.0)

    raise ValueError(f"Unknown normalization: {normalization}")


# ---------------------------------------------------------------------------
# Heatmap rendering
# ---------------------------------------------------------------------------

OTHER_TRACE_LABEL = "Other"
OTHER_TRACE_COLORSCALE = "Greys"


def _compute_trace_totals(
    visit_abundances: Dict[str, pd.Series],
    taxonomy: MicrobiomeTaxonomy,
) -> Dict[str, float]:
    """Sum total abundance per trace-level term across all visits."""
    totals: Dict[str, float] = {}
    for sums in visit_abundances.values():
        for col in taxonomy.columns:
            w = sums.get(col, 0.0)
            if w > 0:
                trace = taxonomy.col_trace[col]
                totals[trace] = totals.get(trace, 0.0) + w
    return totals


def _plan_traces(
    norm_mat: pd.DataFrame,
    taxonomy: MicrobiomeTaxonomy,
    x_labels: List[str],
    min_rows_per_trace: int = 5,
    trace_filter: Optional[List[str]] = None,
) -> List[Tuple[str, pd.DataFrame]]:
    """
    Group trace-level terms into traces, merging small ones into *Other*.

    Traces with fewer than *min_rows_per_trace* non-zero rows are
    collected into a single "Other" trace to prevent Plotly axis-scaling
    errors caused by extremely small subplots.

    If *trace_filter* is given, only those trace-level terms are included
    and small-trace grouping is disabled.
    """
    mat = norm_mat.loc[norm_mat.sum(axis=1) > 0.0]

    if trace_filter is not None:
        filter_set = set(trace_filter)
        active_traces = [t for t in taxonomy.all_traces if t in filter_set]
        min_rows_per_trace = 0  # disable grouping for explicit filters
    else:
        active_traces = taxonomy.all_traces

    main_traces: List[Tuple[str, pd.DataFrame]] = []
    other_row_terms: List[str] = []
    other_trace_names: List[str] = []

    for trace_term in active_traces:
        row_terms = natural_sort(taxonomy.trace_rows.get(trace_term, []))
        sub = mat.reindex(index=row_terms, columns=x_labels, fill_value=0.0)
        sub = sub.loc[sub.sum(axis=1) > 0.0]

        if sub.shape[0] == 0:
            continue

        if sub.shape[0] < min_rows_per_trace:
            other_row_terms.extend(sub.index.tolist())
            other_trace_names.append(trace_term)
        else:
            main_traces.append((trace_term, sub))

    if other_row_terms:
        other_row_terms = natural_sort(other_row_terms)
        other_sub = mat.reindex(index=other_row_terms, columns=x_labels, fill_value=0.0)
        other_sub = other_sub.loc[other_sub.sum(axis=1) > 0.0]
        if other_sub.shape[0] > 0:
            label = f"{OTHER_TRACE_LABEL} ({len(other_trace_names)})"
            main_traces.append((label, other_sub))
            print(
                f"  Grouped {len(other_trace_names)} small {taxonomy.trace_level} "
                f"into \"{label}\": {', '.join(other_trace_names)}"
            )

    return main_traces


def _render_heatmap(
    norm_mat: pd.DataFrame,
    taxonomy: MicrobiomeTaxonomy,
    title: str,
    out_html: str,
    x_labels: List[str],
    *,
    min_rows_per_trace: int = 5,
    trace_filter: Optional[List[str]] = None,
    figure_overrides: Optional[dict] = None,
    show: bool = True,
    auto_open: bool = False,
) -> Path:
    """Render a single stacked heatmap and return the output path."""
    n_cols = len(x_labels)

    traces = _plan_traces(norm_mat, taxonomy, x_labels, min_rows_per_trace, trace_filter)
    if not traces:
        raise RuntimeError("No non-empty traces generated.")

    # Colorscale mapping (stable: same trace term → same colour)
    all_trace_terms = taxonomy.all_traces
    scales = list(EXTENDED_COLORSCALES)
    if len(scales) < len(all_trace_terms):
        scales = (scales * ((len(all_trace_terms) // len(scales)) + 1))[: len(all_trace_terms)]
    term_to_cs = {t: scales[i] for i, t in enumerate(all_trace_terms)}

    fig_kwargs = dict(DEFAULT_FIGURE_KWARGS)
    fig_kwargs.update(
        cell_height_px=14,
        cell_width_px=40,
        x_tickfont_size=11,
        y_tickfont_size=8,
        margin=dict(l=300, r=235, t=200, b=35),
    )
    if figure_overrides:
        fig_kwargs.update(figure_overrides)

    fig = StackedHeatmapFigure(
        title=title,
        year_start=0,
        year_end=max(n_cols - 1, 1),
        html_path=str(out_html),
        x_labels=x_labels,
        **fig_kwargs,
    )

    for trace_name, sub in traces:
        cs = term_to_cs.get(trace_name, OTHER_TRACE_COLORSCALE)
        if trace_name.startswith(OTHER_TRACE_LABEL):
            cs = OTHER_TRACE_COLORSCALE
        fig.add_heatmap(
            name=trace_name,
            row_labels=sub.index.tolist(),
            z=sub.values.tolist(),
            colorscale=cs,
            sort_rows_ascending=True,
        )

    print(f"  {len(traces)} traces added.")
    out_path = fig.to_html(auto_open=auto_open)
    if show:
        fig.show()
    return out_path


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_microbiome_heatmap(
    *,
    csv_path: str = "data/merged_microbiome.csv",
    out_dir: str = "outputs",
    patient_id: Optional[int] = None,
    trace_level: str = "phylum",
    row_level: str = "genus",
    leaf_level: Optional[str] = "column",
    trace_filter: Optional[List[str]] = None,
    top_n_traces: Optional[int] = None,
    hill_q: float = 1.0,
    hill_base: str = "possible",
    min_rows_per_trace: int = 5,
    show: bool = True,
    figure_overrides: Optional[dict] = None,
) -> Dict[str, Path]:
    """
    Generate microbiome heatmaps.

    Three-level mode (default): coverage, Hill, and comparison heatmaps.
    Two-level mode (leaf_level=None): single max-row abundance heatmap.

    Parameters
    ----------
    csv_path     : path to the microbiome CSV.
    out_dir      : output directory for HTML files.
    patient_id   : None → global (all patients), int → single patient.
    trace_level  : taxonomy rank for stacked-trace grouping (macro).
                   One of: domain, phylum, class, order, family, genus.
    row_level    : taxonomy rank for heatmap rows (meso).
                   Must be a lower rank than trace_level.
    leaf_level   : taxonomy rank for normalization counting (micro).
                   Must be a lower rank than row_level, or "column" to
                   treat every OTU column as a distinct leaf (default).
                   Set to None for two-level mode (max_row on raw abundance).
    trace_filter : list of trace-level terms to include (e.g. specific phyla).
                   If None, all traces are shown.
    top_n_traces : automatically select the N most abundant trace-level terms.
                   Ignored when trace_filter is also provided.
    hill_q       : Hill diversity order (default 1.0 = Shannon).
    hill_base    : "possible" or "observed" for Hill denominator.
    min_rows_per_trace : traces with fewer non-zero rows are grouped
        into an "Other" trace to prevent Plotly axis-scaling errors.
    show         : open in browser after generation.
    figure_overrides : dict merged into default figure kwargs.

    Returns
    -------
    dict with keys → Path to each HTML.
    Three-level: "coverage", "hill", "comparison".
    Two-level:   "max_row".
    """
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    scope = "global" if patient_id is None else f"patient_{patient_id}"

    # ---- Load data ----
    print(f"\nLoading {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"  Shape: {df.shape}")
    print(f"  Scope: {scope}")
    if patient_id is not None:
        n_rows = (df["patient_id"] == patient_id).sum()
        print(f"  Rows for patient {patient_id}: {n_rows}")
        if n_rows == 0:
            raise ValueError(f"patient_id={patient_id} not found in data.")

    # ---- Parse taxonomy ----
    taxonomy = MicrobiomeTaxonomy.from_dataframe(
        df, trace_level=trace_level, row_level=row_level, leaf_level=leaf_level,
    )
    leaf_desc = leaf_level if leaf_level != "column" else "column (OTU)"
    print(
        f"\nTaxonomy: {len(taxonomy.columns)} valid columns | "
        f"trace={trace_level} ({len(taxonomy.all_traces)}) | "
        f"row={row_level} ({len(taxonomy.all_rows)}) | "
        f"leaf={leaf_desc}"
    )

    # ---- Aggregate ----
    visit_abundances = aggregate_by_visit(df, taxonomy, patient_id=patient_id)
    visits = natural_sort(list(visit_abundances.keys()))
    visit_labels = [f"Visit {v}" for v in visits]
    print(f"Visits: {visits}")

    # ---- Resolve trace filter ----
    effective_filter = trace_filter
    if effective_filter is None and top_n_traces is not None:
        totals = _compute_trace_totals(visit_abundances, taxonomy)
        sorted_traces = sorted(totals, key=lambda t: totals[t], reverse=True)
        effective_filter = sorted_traces[:top_n_traces]
        print(f"\nTop {top_n_traces} {trace_level} by total abundance:")
        for t in effective_filter:
            print(f"  {t}: {totals[t]:,.0f}")

    if effective_filter is not None:
        print(f"\nTrace filter active: {len(effective_filter)} {trace_level}(s)")

    outputs: Dict[str, Path] = {}

    # ---- Two-level mode (leaf_level=None) → max_row only ----
    if leaf_level is None:
        print("\nTwo-level mode: using max_row normalization on raw abundances.")
        mat = build_evolution_matrix(visit_abundances, taxonomy, normalization="max_row")
        non_zero = (mat.sum(axis=1) > 0).sum()
        print(f"  Non-zero {row_level}: {non_zero}")

        labeled = mat.copy()
        labeled.columns = visit_labels
        outputs["max_row"] = _render_heatmap(
            labeled, taxonomy,
            title=f"Microbiome | Abundance (max-row) | {trace_level} → {row_level} | {scope}",
            out_html=str(out_dir_path / f"microbiome__{scope}__max_row.html"),
            x_labels=visit_labels,
            min_rows_per_trace=min_rows_per_trace,
            trace_filter=effective_filter,
            figure_overrides=figure_overrides, show=show,
        )
        print(f"  → {outputs['max_row']}")
        return outputs

    # ---- Three-level mode: coverage + hill + comparison ----
    print("\nBuilding coverage matrix ...")
    mat_cov = build_evolution_matrix(visit_abundances, taxonomy, normalization="coverage")
    print(f"  Non-zero {row_level}: {(mat_cov.sum(axis=1) > 0).sum()}")

    q_tag = f"{hill_q:g}".replace(".", "p")
    print(f"Building Hill q={hill_q} matrix ...")
    mat_hill = build_evolution_matrix(
        visit_abundances, taxonomy,
        normalization="hill", hill_q=hill_q, hill_base=hill_base,
    )
    print(f"  Non-zero {row_level}: {(mat_hill.sum(axis=1) > 0).sum()}")

    # ---- 1. Coverage heatmap ----
    print("\n--- Coverage heatmap ---")
    cov_labeled = mat_cov.copy()
    cov_labeled.columns = visit_labels
    outputs["coverage"] = _render_heatmap(
        cov_labeled, taxonomy,
        title=f"Microbiome | Coverage ({leaf_desc} / possible) | {scope}",
        out_html=str(out_dir_path / f"microbiome__{scope}__coverage.html"),
        x_labels=visit_labels,
        min_rows_per_trace=min_rows_per_trace,
        trace_filter=effective_filter,
        figure_overrides=figure_overrides, show=show,
    )
    print(f"  → {outputs['coverage']}")

    # ---- 2. Hill heatmap ----
    print(f"\n--- Hill q={hill_q} heatmap ---")
    hill_labeled = mat_hill.copy()
    hill_labeled.columns = visit_labels
    outputs["hill"] = _render_heatmap(
        hill_labeled, taxonomy,
        title=f"Microbiome | Hill q={hill_q} (evenness) | {scope}",
        out_html=str(out_dir_path / f"microbiome__{scope}__hill_q{q_tag}.html"),
        x_labels=visit_labels,
        min_rows_per_trace=min_rows_per_trace,
        trace_filter=effective_filter,
        figure_overrides=figure_overrides, show=show,
    )
    print(f"  → {outputs['hill']}")

    # ---- 3. Comparison heatmap (coverage | hill side by side) ----
    print("\n--- Comparison heatmap ---")
    cov_comp_cols = [f"V{v} (cov)" for v in visits]
    hill_comp_cols = [f"V{v} (Hill)" for v in visits]

    cov_comp = mat_cov.copy()
    cov_comp.columns = cov_comp_cols
    hill_comp = mat_hill.copy()
    hill_comp.columns = hill_comp_cols

    combined = pd.concat([cov_comp, hill_comp], axis=1)
    combined_labels = cov_comp_cols + hill_comp_cols

    outputs["comparison"] = _render_heatmap(
        combined, taxonomy,
        title=f"Microbiome | Coverage vs Hill q={hill_q} | {scope}",
        out_html=str(out_dir_path / f"microbiome__{scope}__comparison.html"),
        x_labels=combined_labels,
        min_rows_per_trace=min_rows_per_trace,
        trace_filter=effective_filter,
        figure_overrides=figure_overrides, show=show,
    )
    print(f"  → {outputs['comparison']}")

    return outputs


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    build_microbiome_heatmap()
