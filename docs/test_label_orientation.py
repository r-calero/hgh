"""
Hierarchical Heatmap - Label Orientation Tests
===============================================

Demonstrates vertical, horizontal, and auto label orientation for
macro-level group labels in the hierarchical heatmap.
"""

import numpy as np
import pandas as pd

from hghm.viz.figure import plot_hierarchical_heatmap

years = [str(y) for y in range(2015, 2025)]

mesos = [
    "1.1 Topic A", "1.2 Topic B", "1.3 Topic C",
    "2.1 Topic D",
    "3.1 Topic E", "3.2 Topic F", "3.3 Topic G", "3.4 Topic H",
]

np.random.seed(42)
data = np.random.rand(len(mesos), len(years))
data[1, :] = 0.0  # 1.2 Topic B will be filtered

evolution_matrix = pd.DataFrame(data, index=mesos, columns=years)

classification = pd.DataFrame({
    "macro": [
        "1 Category A", "1 Category A", "1 Category A",
        "2 Small Category",
        "3 Category B", "3 Category B", "3 Category B", "3 Category B",
    ],
    "meso": mesos,
})

print("=" * 70)
print("LABEL ORIENTATION TESTS")
print("=" * 70)


# Test 1: Vertical labels (explicit)
print("\n1. Vertical labels (explicit)...")
fig1 = plot_hierarchical_heatmap(
    evolution_matrix=evolution_matrix,
    classification_df=classification,
    title="Test: Vertical Labels",
    filter_zero_rows=True,
    figure_kwargs={"label_orientation": "vertical"},
    output_html="test_vertical_labels.html",
    return_figure=True,
)
print("   saved: test_vertical_labels.html")


# Test 2: Horizontal labels
print("\n2. Horizontal labels...")
fig2 = plot_hierarchical_heatmap(
    evolution_matrix=evolution_matrix,
    classification_df=classification,
    title="Test: Horizontal Labels",
    filter_zero_rows=True,
    figure_kwargs={"label_orientation": "horizontal"},
    output_html="test_horizontal_labels.html",
    return_figure=True,
)
print("   saved: test_horizontal_labels.html")


# Test 3: Auto orientation (default)
# '2 Small Category' has only 1 row after filtering -> horizontal
# Other macros have enough rows -> vertical
print("\n3. Auto orientation (default)...")
fig3 = plot_hierarchical_heatmap(
    evolution_matrix=evolution_matrix,
    classification_df=classification,
    title="Test: Auto Label Orientation",
    filter_zero_rows=True,
    output_html="test_auto_orientation.html",
    return_figure=True,
)
print("   saved: test_auto_orientation.html")
print("   '2 Small Category' (1 row) -> horizontal; others -> vertical")


# Test 4: Compact style with horizontal labels
print("\n4. Compact style with horizontal labels...")
fig4 = plot_hierarchical_heatmap(
    evolution_matrix=evolution_matrix,
    classification_df=classification,
    title="Test: Compact Style + Horizontal Labels",
    filter_zero_rows=True,
    figure_kwargs={
        "label_orientation": "horizontal",
        "cell_height_px": 12,
        "cell_width_px": 12,
        "trace_gap_px": 4,
        "y_tickfont_size": 8,
    },
    output_html="test_compact_horizontal.html",
    return_figure=True,
)
print("   saved: test_compact_horizontal.html")


print("\n" + "=" * 70)
print("ALL TESTS COMPLETED")
print("=" * 70)
print("\nGenerated files:")
print("  - test_vertical_labels.html    (explicit vertical)")
print("  - test_horizontal_labels.html  (explicit horizontal)")
print("  - test_auto_orientation.html   (auto per macro)")
print("  - test_compact_horizontal.html (compact + horizontal)")
