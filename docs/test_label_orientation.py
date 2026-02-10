"""
Test script for label_orientation feature
Shows vertical vs horizontal macro labels
"""

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, '/mnt/user-data/outputs')

from hierarchical_heatmap import plot_hierarchical_heatmap

# Create test data with some zero rows to simulate filtering
years = [str(y) for y in range(2015, 2025)]

# Create data where some macros have few rows after filtering
mesos = [
    "1.1 Topic A", "1.2 Topic B", "1.3 Topic C",  # Macro 1: 3 rows
    "2.1 Topic D",  # Macro 2: only 1 row (small!)
    "3.1 Topic E", "3.2 Topic F", "3.3 Topic G", "3.4 Topic H",  # Macro 3: 4 rows
]

np.random.seed(42)
data = np.random.rand(len(mesos), len(years))

# Make some topics zero (to simulate filtering effect)
data[1, :] = 0.0  # 1.2 will be filtered

evolution_matrix = pd.DataFrame(data, index=mesos, columns=years)

classification = pd.DataFrame({
    "macro": [
        "1 Category A", "1 Category A", "1 Category A",
        "2 Small Category",  # This will have only 1 row
        "3 Category B", "3 Category B", "3 Category B", "3 Category B",
    ],
    "meso": mesos
})

print("="*70)
print("LABEL ORIENTATION TEST")
print("="*70)

# Test 1: Vertical labels (default)
print("\n1. Creating heatmap with VERTICAL labels (default)...")
fig1 = plot_hierarchical_heatmap(
    evolution_matrix=evolution_matrix,
    classification_df=classification,
    title="Test: Vertical Labels (Default)",
    filter_zero_rows=True,
    output_html="/mnt/user-data/outputs/test_vertical_labels.html",
    return_figure=True
)
print("   ✓ Saved to: test_vertical_labels.html")

# Test 2: Horizontal labels
print("\n2. Creating heatmap with HORIZONTAL labels...")
fig2 = plot_hierarchical_heatmap(
    evolution_matrix=evolution_matrix,
    classification_df=classification,
    title="Test: Horizontal Labels",
    filter_zero_rows=True,
    figure_kwargs={
        'label_orientation': 'horizontal',
    },
    output_html="/mnt/user-data/outputs/test_horizontal_labels.html",
    return_figure=True
)
print("   ✓ Saved to: test_horizontal_labels.html")

# Test 3: Horizontal with custom styling for small traces
print("\n3. Creating compact heatmap with horizontal labels...")
fig3 = plot_hierarchical_heatmap(
    evolution_matrix=evolution_matrix,
    classification_df=classification,
    title="Test: Compact Style + Horizontal Labels",
    filter_zero_rows=True,
    figure_kwargs={
        'label_orientation': 'horizontal',
        'cell_height_px': 12,
        'cell_width_px': 12,
        'trace_gap_px': 4,
        'y_tickfont_size': 8,
    },
    output_html="/mnt/user-data/outputs/test_compact_horizontal.html",
    return_figure=True
)
print("   ✓ Saved to: test_compact_horizontal.html")

print("\n" + "="*70)
print("TESTS COMPLETED!")
print("="*70)
print("\nFiles created:")
print("  - test_vertical_labels.html (default vertical orientation)")
print("  - test_horizontal_labels.html (horizontal orientation)")
print("  - test_compact_horizontal.html (compact + horizontal)")
print("\nNote: 'macro': '2 Small Category' has only 1 row after filtering,")
print("making horizontal labels more readable.")