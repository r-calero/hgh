"""
Demo 3: Real Data — C3 Corpus (2008-2025)
==========================================

Full pipeline on the actual C3 corpus workbook using the 2025 citation-topic
taxonomy (3 hierarchy levels: macro → meso → micro, 326 meso topics).

Steps
-----
  1. Load c3.xlsx and citation_topics_2025_lean.csv
  2. Compute production and impact evolution matrices (coverage normalization)
  3. Visualise production heatmap
  4. Visualise impact heatmap
  5. Side-by-side production vs impact comparison

Output files written to demo_output/:
  c3_matrix_production.csv
  c3_matrix_impact.csv
  c3_heatmap_production.html
  c3_heatmap_impact.html
  c3_comparison_production_vs_impact.html

Run
---
  python docs/demo_3_c3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hghm import EvolutionWorkbook, HierarchyIndex
from hghm.viz.figure import (
    plot_hierarchical_heatmap,
    plot_hierarchical_heatmap_comparison,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"

INST = "michigan"
WORKBOOK  = DATA / f"{INST}.xlsx"
TAXONOMY  = DATA / "citation_topics" / "citation_topics_2025_lean.csv"
OUT       = ROOT / "demo_output"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Compact figure settings for 326 meso rows
# ---------------------------------------------------------------------------
# At 10 px/cell the full figure is ~3 500 px tall — scroll in a browser.
# label_gap_px=40 prevents colorbar tick values from overlapping macro labels.
COMPACT = {
    "cell_height_px":       10,
    "cell_width_px":        10,
    "trace_gap_px":         4,
    "min_height_px":        80,
    "min_width_px":         100,
    "y_tickfont_size":      6,
    "x_tickfont_size":      6,
    "y_ticklabel_standoff": 1,
    "label_gap_px":         40,
    "colorbar_thickness":   6,
    "title_font_size":      13,
    "label_orientation": "vertical",
    "margin": {"l": 160, "r": 210, "t": 55, "b": 20},
}

# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 1: Load workbook and taxonomy")
print("=" * 60)

wb        = EvolutionWorkbook(WORKBOOK)
hierarchy = HierarchyIndex.from_csv(TAXONOMY, levels=["macro", "meso", "micro"])

import pandas as pd
classification_df = pd.read_csv(TAXONOMY)

print(f"  Production periods : {wb.periods('production')}")
print(f"  Impact periods     : {wb.periods('impact')}")
print(f"  Macro groups       : {hierarchy.terms_in_level('macro', sort='none')}")
print(f"  Meso topics        : {len(hierarchy.terms_in_level('meso', sort='none'))}")
print(f"  Micro topics       : {len(hierarchy.terms_in_level('micro', sort='none'))}")
print()


# ---------------------------------------------------------------------------
# Step 2: Compute evolution matrices
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 2: Compute production and impact matrices (coverage N1)")
print("=" * 60)

shared = dict(
    hierarchy=hierarchy,
    leaf_level_in_data="micro",
    target_level="meso",
    normalization_mode="coverage",
)

matrix_production = wb.evolution_matrix(**shared, kind="production")
matrix_impact     = wb.evolution_matrix(**shared, kind="impact")

for label, mat in [("Production", matrix_production), ("Impact", matrix_impact)]:
    print(f"  {label:12s}  shape={mat.shape}  "
          f"mean={mat.values.mean():.3f}  max={mat.values.max():.3f}")

matrix_production.to_csv(OUT / f"{INST}_matrix_production.csv")
matrix_impact.to_csv(OUT / f"{INST}_matrix_impact.csv")
print(f"  saved: {OUT / f'{INST}_matrix_production.csv'}")
print(f"  saved: {OUT / f'{INST}_matrix_impact.csv'}")
print()


# ---------------------------------------------------------------------------
# Step 3: Production heatmap
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 3: Production heatmap")
print("=" * 60)

output_prod = OUT / f"{INST}_heatmap_production.html"
plot_hierarchical_heatmap(
    evolution_matrix=matrix_production,
    classification_df=classification_df,
    title=f"{INST} — Research Production (2008-2025) | Coverage Normalization",
    macro_level="macro",
    meso_level="meso",
    filter_zero_rows=False,
    output_html=output_prod,
    figure_kwargs=COMPACT,
)
print(f"  saved: {output_prod}")
print()


# ---------------------------------------------------------------------------
# Step 4: Impact heatmap
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 4: Impact heatmap")
print("=" * 60)

output_imp = OUT / f"{INST}_heatmap_impact.html"
plot_hierarchical_heatmap(
    evolution_matrix=matrix_impact,
    classification_df=classification_df,
    title=f"{INST} — Citation Impact (2008-2025) | Coverage Normalization",
    macro_level="macro",
    meso_level="meso",
    filter_zero_rows=False,
    output_html=output_imp,
    figure_kwargs=COMPACT,
)
print(f"  saved: {output_imp}")
print()


# ---------------------------------------------------------------------------
# Step 5: Side-by-side comparison
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 5: Production vs Impact — side-by-side comparison")
print("=" * 60)

output_cmp = OUT / f"{INST}_comparison_production_vs_impact.html"
plot_hierarchical_heatmap_comparison(
    evolution_matrices=[matrix_production, matrix_impact],
    ct_labels=["Production", "Impact"],
    classification_df=classification_df,
    title=f"{INST} — Production vs Impact (2008-2025) | Coverage Normalization",
    macro_level="macro",
    meso_level="meso",
    align_periods=True,
    filter_zero_rows=False,
    output_html=output_cmp,
    figure_kwargs=COMPACT,
)
print(f"  saved: {output_cmp}")
print()

print("=" * 60)
print("Done. Open the HTML files in a browser to explore.")
print("=" * 60)
