"""
Test Script for Hierarchical Heatmap Comparison
================================================

This script demonstrates the comparison visualization feature that allows
displaying multiple evolution matrices side by side (CT1 vs CT2 vs ... vs CTN).
"""

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, '/mnt/user-data/outputs')

from hierarchical_heatmap import (
    plot_hierarchical_heatmap_comparison,
    create_comparison_example_data
)

print("="*70)
print("HIERARCHICAL HEATMAP COMPARISON - TEST SUITE")
print("="*70)


# =============================================================================
# TEST 1: Basic Comparison (2 matrices - CT1 vs CT2)
# =============================================================================

print("\n" + "="*70)
print("TEST 1: CT1 vs CT2 Comparison")
print("="*70)

matrices, labels, taxonomy = create_comparison_example_data(n_matrices=2)

print(f"\nGenerated {len(matrices)} matrices:")
for i, (matrix, label) in enumerate(zip(matrices, labels)):
    print(f"  {label}: shape {matrix.shape}, range [{matrix.min().min():.3f}, {matrix.max().max():.3f}]")

fig1 = plot_hierarchical_heatmap_comparison(
    evolution_matrices=matrices,
    ct_labels=labels,
    classification_df=taxonomy,
    title="Test 1: CT1 vs CT2 Comparison (2015-2024)",
    output_html="/mnt/user-data/outputs/test_comparison_2ct.html",
    return_figure=True
)

print("\n✓ Saved to: test_comparison_2ct.html")


# =============================================================================
# TEST 2: Three-way Comparison (CT1 vs CT2 vs CT3)
# =============================================================================

print("\n" + "="*70)
print("TEST 2: CT1 vs CT2 vs CT3 Comparison")
print("="*70)

matrices, labels, taxonomy = create_comparison_example_data(n_matrices=3)

print(f"\nGenerated {len(matrices)} matrices")

fig2 = plot_hierarchical_heatmap_comparison(
    evolution_matrices=matrices,
    ct_labels=labels,
    classification_df=taxonomy,
    title="Test 2: Three-way Comparison (CT1 vs CT2 vs CT3)",
    output_html="/mnt/user-data/outputs/test_comparison_3ct.html",
    return_figure=True
)

print("✓ Saved to: test_comparison_3ct.html")


# =============================================================================
# TEST 3: Comparing Different Normalizations
# =============================================================================

print("\n" + "="*70)
print("TEST 3: Comparing Different Normalizations")
print("="*70)

# Simulate different normalizations of the same data
years = [str(y) for y in range(2015, 2025)]
mesos = [
    "1.1 Cardiology", "1.2 Neurology", "1.3 Oncology",
    "2.1 Quantum Physics", "2.2 Astrophysics",
    "3.1 Economics", "3.2 Sociology",
]

np.random.seed(100)
raw_data = np.random.randint(10, 200, size=(len(mesos), len(years)))

# Normalization 1: Max row
norm1 = raw_data / raw_data.max(axis=1, keepdims=True)
matrix1 = pd.DataFrame(norm1, index=mesos, columns=years)

# Normalization 2: Period max
norm2 = raw_data / raw_data.max(axis=0, keepdims=True)
matrix2 = pd.DataFrame(norm2, index=mesos, columns=years)

# Normalization 3: Global max
norm3 = raw_data / raw_data.max()
matrix3 = pd.DataFrame(norm3, index=mesos, columns=years)

matrices_norm = [matrix1, matrix2, matrix3]
labels_norm = ["Max Row", "Period Max", "Global Max"]

classification_data = {
    "macro": [
        "1 Clinical Sciences", "1 Clinical Sciences", "1 Clinical Sciences",
        "2 Physics", "2 Physics",
        "3 Social Sciences", "3 Social Sciences",
    ],
    "meso": mesos,
}
taxonomy_norm = pd.DataFrame(classification_data)

fig3 = plot_hierarchical_heatmap_comparison(
    evolution_matrices=matrices_norm,
    ct_labels=labels_norm,
    classification_df=taxonomy_norm,
    title="Test 3: Normalization Comparison (Max Row vs Period Max vs Global Max)",
    figure_kwargs={
        'cell_height_px': 16,
        'label_orientation': 'horizontal',
    },
    output_html="/mnt/user-data/outputs/test_comparison_normalizations.html",
    return_figure=True
)

print("✓ Saved to: test_comparison_normalizations.html")


# =============================================================================
# TEST 4: Compact Comparison with Filtering
# =============================================================================

print("\n" + "="*70)
print("TEST 4: Compact Comparison with Macro Filtering")
print("="*70)

# Create larger dataset
years_large = [str(y) for y in range(2008, 2025)]
mesos_large = []
macros_large = []

for i in range(1, 4):
    for j in range(1, 6):
        mesos_large.append(f"{i}.{j} Topic {i}.{j}")
        macros_large.append(f"{i} Category {i}")

np.random.seed(200)
data_ct1 = np.random.rand(len(mesos_large), len(years_large))
data_ct2 = np.random.rand(len(mesos_large), len(years_large))

matrix_ct1 = pd.DataFrame(data_ct1, index=mesos_large, columns=years_large)
matrix_ct2 = pd.DataFrame(data_ct2, index=mesos_large, columns=years_large)

taxonomy_large = pd.DataFrame({
    "macro": macros_large,
    "meso": mesos_large
})

fig4 = plot_hierarchical_heatmap_comparison(
    evolution_matrices=[matrix_ct1, matrix_ct2],
    ct_labels=["CT1", "CT2"],
    classification_df=taxonomy_large,
    title="Test 4: Filtered Comparison (Categories 1 & 2 Only)",
    macro_filter=["1 Category 1", "2 Category 2"],
    filter_zero_rows=True,
    figure_kwargs={
        'cell_height_px': 12,
        'cell_width_px': 12,
        'label_orientation': 'horizontal',
        'y_tickfont_size': 8,
        'x_tickfont_size': 9,
        'trace_gap_px': 4,
    },
    output_html="/mnt/user-data/outputs/test_comparison_filtered.html",
    return_figure=True
)

print("✓ Saved to: test_comparison_filtered.html")


# =============================================================================
# TEST 5: Real-world Simulation (Production vs Impact)
# =============================================================================

print("\n" + "="*70)
print("TEST 5: Production vs Impact Comparison")
print("="*70)

years_real = [str(y) for y in range(2015, 2025)]
mesos_real = [
    "1.5 Neuroscience",
    "1.6 Immunology",
    "1.7 Neuroscanning",
    "1.14 Nursing",
    "1.21 Psychiatry",
    "2.1 Quantum Computing",
    "2.2 Particle Physics",
    "2.3 Astrophysics",
]

# Simulate production data (more uniform growth)
np.random.seed(300)
prod_base = np.random.uniform(0.3, 0.5, size=(len(mesos_real), 1))
prod_growth = np.linspace(0, 0.3, len(years_real)).reshape(1, -1)
prod_noise = np.random.normal(0, 0.05, size=(len(mesos_real), len(years_real)))
prod_data = np.clip(prod_base + prod_growth + prod_noise, 0, 1)
matrix_production = pd.DataFrame(prod_data, index=mesos_real, columns=years_real)

# Simulate impact data (more volatile, delayed)
np.random.seed(301)
impact_base = np.random.uniform(0.2, 0.4, size=(len(mesos_real), 1))
impact_growth = np.linspace(0, 0.5, len(years_real)).reshape(1, -1)
impact_noise = np.random.normal(0, 0.1, size=(len(mesos_real), len(years_real)))
impact_data = np.clip(impact_base + impact_growth + impact_noise, 0, 1)
matrix_impact = pd.DataFrame(impact_data, index=mesos_real, columns=years_real)

taxonomy_real = pd.DataFrame({
    "macro": [
        "1 Clinical & Life Sciences",
        "1 Clinical & Life Sciences",
        "1 Clinical & Life Sciences",
        "1 Clinical & Life Sciences",
        "1 Clinical & Life Sciences",
        "2 Physical Sciences",
        "2 Physical Sciences",
        "2 Physical Sciences",
    ],
    "meso": mesos_real
})

fig5 = plot_hierarchical_heatmap_comparison(
    evolution_matrices=[matrix_production, matrix_impact],
    ct_labels=["Production", "Impact"],
    classification_df=taxonomy_real,
    title="Test 5: Production vs Impact Evolution (2015-2024)",
    figure_kwargs={
        'cell_height_px': 14,
        'label_orientation': 'horizontal',
        'title_font_size': 20,
    },
    output_html="/mnt/user-data/outputs/test_comparison_prod_vs_impact.html",
    return_figure=True
)

print("✓ Saved to: test_comparison_prod_vs_impact.html")


# =============================================================================
# SUMMARY
# =============================================================================

print("\n" + "="*70)
print("ALL TESTS COMPLETED!")
print("="*70)

print("\nGenerated files:")
print("  1. test_comparison_2ct.html - Basic 2-way comparison")
print("  2. test_comparison_3ct.html - Three-way comparison")
print("  3. test_comparison_normalizations.html - Compare normalization methods")
print("  4. test_comparison_filtered.html - Filtered + compact style")
print("  5. test_comparison_prod_vs_impact.html - Production vs Impact")

print("\n" + "="*70)
print("COMPARISON FEATURE READY TO USE!")
print("="*70)

print("\nKey features:")
print("  ✓ Compare N matrices side by side (N ≥ 2)")
print("  ✓ Shared row labels (displayed once on left)")
print("  ✓ Independent CT labels on top")
print("  ✓ Same colorscales for consistency")
print("  ✓ All standard filtering options work")
print("  ✓ Customizable styling per usual")

print("\nOpen any HTML file to view the comparison visualization!")