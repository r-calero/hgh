"""
Demo 2: Production vs Impact  -  Side-by-Side Comparison
=======================================================

Builds on Demo 1. Computes two evolution matrices from the same workbook:
  - Production  : how many sub-topics were active each year
  - Impact       : how much citation activity those sub-topics generated

Both use 'coverage' normalization so values are directly comparable:
  value[meso, year] = distinct active micro-topics / total micro-topics

The comparison visualization places both matrices side by side, one column
per measure, sharing Y-axis labels and colorscales.

Also shows batch_evolution_matrices() to compute all (measure, norm)
combinations in one call.

Run
---
  python docs/demo_2_comparison.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from _demo_data import generate_demo_files, get_classification_df

from hghm import EvolutionWorkbook, HierarchyIndex
from hghm.viz.figure import plot_hierarchical_heatmap_comparison

OUT = Path("demo_output")
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Prepare data
# ---------------------------------------------------------------------------
taxonomy_path, wb_path = generate_demo_files(OUT)
wb = EvolutionWorkbook(wb_path)
hierarchy = HierarchyIndex.from_csv(taxonomy_path, levels=["macro", "meso", "micro"])
classification_df = get_classification_df()

shared_kwargs = dict(
    hierarchy=hierarchy,
    leaf_level_in_data="micro",
    target_level="meso",
    normalization_mode="coverage",
)

# ---------------------------------------------------------------------------
# Step 1: Compute production and impact matrices
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 1: Compute production and impact matrices")
print("=" * 60)

matrix_production = wb.evolution_matrix(**shared_kwargs, kind="production")
matrix_impact     = wb.evolution_matrix(**shared_kwargs, kind="impact")

for label, mat in [("Production", matrix_production), ("Impact", matrix_impact)]:
    print(f"  {label:12s}  shape={mat.shape}  "
          f"mean={mat.values.mean():.3f}  max={mat.values.max():.3f}")

# Save for demo_3
matrix_production.to_csv(OUT / "matrix_production_coverage.csv")
matrix_impact.to_csv(OUT / "matrix_impact_coverage.csv")
print()


# ---------------------------------------------------------------------------
# Step 2: Side-by-side comparison (Production | Impact)
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 2: Production vs Impact  -  side-by-side visualization")
print("=" * 60)

plot_hierarchical_heatmap_comparison(
    evolution_matrices=[matrix_production, matrix_impact],
    ct_labels=["Production", "Impact"],
    classification_df=classification_df,
    title="Research Evolution (2015-2024) | Coverage Normalization",
    output_html=OUT / "demo2_production_vs_impact.html",
)
print(f"  saved: {OUT / 'demo2_production_vs_impact.html'}")
print()
print("  Reading the chart:")
print("  - Each row is one meso field (e.g. '1.2 Neurology')")
print("  - Left column  = Production coverage")
print("  - Right column = Impact coverage")
print("  - Because both use coverage norm, brightness is directly comparable")
print("  - Bright production + dim impact = field produces but is not yet cited")
print("  - Bright impact + dim production = highly cited niche field")
print()


# ---------------------------------------------------------------------------
# Step 3: Batch generation  -  all (measure, normalization) combinations
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 3: Batch generation (all measures x normalizations)")
print("=" * 60)

# batch_evolution_matrices computes every combination in one call
# Returns dict: {(measure, normalization): DataFrame}
matrices = wb.batch_evolution_matrices(
    hierarchy,
    normalizations=["coverage", "max_row"],
    measures=["production", "impact"],
    target_level="meso",
    leaf_level_in_data="micro",
)

print("  Key                        mean    max")
print("  " + "-" * 42)
for (measure, norm), mat in sorted(matrices.items()):
    print(f"  ({measure:10s}, {norm:8s})   "
          f"{mat.values.mean():.3f}   {mat.values.max():.3f}")
print()

# Compare the two production normalizations side by side
plot_hierarchical_heatmap_comparison(
    evolution_matrices=[
        matrices[("production", "coverage")],
        matrices[("production", "max_row")],
    ],
    ct_labels=["Coverage N1", "Max-Row N2"],
    classification_df=classification_df,
    title="Production  -  Coverage (N1) vs Max-Row (N2) Normalization (2015-2024)",
    output_html=OUT / "demo2_normalizations_compared.html",
)
print(f"  saved: {OUT / 'demo2_normalizations_compared.html'}")
print()
print("  N1 (Coverage) : fraction of possible sub-topics active in the year")
print("  N2 (Max-Row)  : each meso normalized by its own historical peak")
print("  Use N1 for cross-field comparison; N2 for within-field trend.")
print()


# ---------------------------------------------------------------------------
# Step 4: Compact comparison  -  minimum legible cell size
# ---------------------------------------------------------------------------
print("=" * 60)
print("Step 4: Compact comparison (minimum cell size)")
print("=" * 60)

COMPACT = {
    "cell_height_px": 10,
    "cell_width_px":  10,
    "trace_gap_px":   4,
    "min_height_px":  80,
    "min_width_px":   100,
    "y_tickfont_size": 8,
    "x_tickfont_size": 9,
    "y_ticklabel_standoff": 1,
    "label_gap_px":   40,
    "colorbar_thickness": 8,
    "title_font_size": 12,
    "margin": {"l": 100, "r": 165, "t": 55, "b": 20},
}

output_compact = OUT / "demo2_compact_comparison.html"

plot_hierarchical_heatmap_comparison(
    evolution_matrices=[matrix_production, matrix_impact],
    ct_labels=["Production", "Impact"],
    classification_df=classification_df,
    title="Research Evolution (Compact) | Coverage Normalization",
    output_html=output_compact,
    figure_kwargs=COMPACT,
)

print(f"  saved: {output_compact}")
