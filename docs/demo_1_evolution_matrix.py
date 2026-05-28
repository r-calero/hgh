"""
Demo 1: From Workbook to Hierarchical Heatmap
==============================================

Shows the full pipeline:
  1. Load bibliometric data from an Excel file with EvolutionWorkbook
  2. Load a three-level taxonomy with HierarchyIndex
  3. Compute an evolution matrix using 'coverage' normalization
  4. Visualize the result as a hierarchical heatmap

Data model
----------
  Excel sheets:
    'YYYY'   -> production counts per year
    'YYYY_c' -> citation-impact counts per year
  Each sheet has columns: topic, count, percent

  Taxonomy CSV columns: macro, meso, micro  (3 hierarchy levels)

Coverage normalization (N1)
---------------------------
  value[meso, year] = distinct active micro-topics under meso in year
                      --------------------------------------------------
                      total micro-topics defined under meso in taxonomy

  Range: [0, 1].  A value of 0.75 means 75% of the sub-topics under
  that meso field were active in that year.

Run
---
  python docs/demo_1_evolution_matrix.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from any directory without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd

from hghm import EvolutionWorkbook, HierarchyIndex
from hghm.viz.figure import plot_hierarchical_heatmap

# Shared data generation helper (also used by demo_2 and demo_3)
sys.path.insert(0, str(Path(__file__).parent))
from _demo_data import generate_demo_files, get_classification_df, TAXONOMY

OUT = Path("demo_output")
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Step 0: Generate synthetic data files
# ---------------------------------------------------------------------------
# In a real workflow you would skip this step and point to your own files.
# The helper gives each micro topic a random activation year so that
# coverage values vary realistically across the time span.

taxonomy_path, wb_path = generate_demo_files(OUT)
print(f"taxonomy : {taxonomy_path}")
print(f"workbook : {wb_path}")
print()


# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 1: Load workbook and taxonomy")
print("=" * 60)

wb = EvolutionWorkbook(wb_path)
hierarchy = HierarchyIndex.from_csv(taxonomy_path, levels=["macro", "meso", "micro"])

print(f"  Production periods : {wb.periods('production')}")
print(f"  Impact periods     : {wb.periods('impact')}")
print(f"  Hierarchy levels   : {hierarchy.levels}")
print(f"  Meso topics        : {hierarchy.terms_in_level('meso', sort='none')}")
print()


# ---------------------------------------------------------------------------
# Step 2: Build evolution matrix (production, coverage normalization)
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 2: Compute evolution matrix (coverage normalization)")
print("=" * 60)

matrix = wb.evolution_matrix(
    hierarchy=hierarchy,
    leaf_level_in_data="micro",   # Excel data is at micro level
    target_level="meso",          # aggregate up to meso level
    kind="production",
    normalization_mode="coverage",
)

print(f"  Shape  : {matrix.shape}  (meso topics x years)")
print(f"  Range  : [{matrix.values.min():.3f}, {matrix.values.max():.3f}]")
print(f"  Mean   : {matrix.values.mean():.3f}")
print()
print(matrix.round(2))
print()

matrix.to_csv(OUT / "matrix_production_coverage.csv")
print(f"  saved: {OUT / 'matrix_production_coverage.csv'}")
print()


# ---------------------------------------------------------------------------
# Step 3: Visualize
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 3: Visualize as hierarchical heatmap")
print("=" * 60)

classification_df = get_classification_df()

output_html = OUT / "demo1_heatmap_production_coverage.html"

plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=classification_df,
    title="Research Production (2015-2024) | Coverage Normalization",
    output_html=output_html,
)

print(f"  saved: {output_html}")
print()
print("Coverage value interpretation:")
print("  0.0  -  none of the sub-topics were active that year")
print("  0.5  -  half the sub-topics under this meso field were active")
print("  1.0  -  all sub-topics under this meso field were active")
print()
print("Darker cells indicate broader research coverage.")
print("A brightening gradient over years signals a growing field.")
print()


# ---------------------------------------------------------------------------
# Step 4: Compact view  -  minimum legible cell size
# ---------------------------------------------------------------------------
# These figure_kwargs push cell height and width to the smallest size where
# 10 px row labels remain readable.  The min_height_px and min_width_px
# floors are lowered so that the auto-sizing math actually drives the result.
print("=" * 60)
print("Step 4: Compact view (minimum cell size)")
print("=" * 60)

COMPACT = {
    # Minimum viable cell for ~326 rows:
    #   10 px cells + 8 px font -> ~3 400 px total height (scrollable HTML).
    #   Going below cell_height_px=10 causes label overlap.
    "cell_height_px": 10,
    "cell_width_px":  10,       # square cells
    "trace_gap_px":   4,
    "min_height_px":  80,       # disables the height floor
    "min_width_px":   100,      # disables the width floor
    "y_tickfont_size": 8,
    "x_tickfont_size": 8,
    "y_ticklabel_standoff": 1,
    "label_gap_px":   40,       # must clear colorbar tick values ("0", "0.5", "1")
    "colorbar_thickness": 8,
    "title_font_size": 12,
    "margin": {"l": 100, "r": 165, "t": 55, "b": 20},
}

output_compact = OUT / "demo1_heatmap_production_compact.html"

plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=classification_df,
    title="Research Production (2015-2024) | Compact",
    output_html=output_compact,
    figure_kwargs=COMPACT,
)

print(f"  saved: {output_compact}")
