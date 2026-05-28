# Comparison Feature - Quick Reference

## One-Liner: Compare Two Matrices

```python
from hierarchical_heatmap import plot_hierarchical_heatmap_comparison
import pandas as pd

# Load matrices (must have same structure)
ct1 = pd.read_csv('ct1_matrix.csv', index_col=0)
ct2 = pd.read_csv('ct2_matrix.csv', index_col=0)
taxonomy = pd.read_csv('taxonomy.csv')

# Compare
fig = plot_hierarchical_heatmap_comparison(
    evolution_matrices=[ct1, ct2],
    ct_labels=["CT1", "CT2"],
    classification_df=taxonomy,
    title="CT1 vs CT2",
    output_html="comparison.html"
)
```

## Common Patterns

### Pattern 1: Compare 2 Citation Topics
```python
fig = plot_hierarchical_heatmap_comparison(
    evolution_matrices=[ct1_matrix, ct2_matrix],
    ct_labels=["CT1", "CT2"],
    classification_df=taxonomy,
    title="CT1 vs CT2 Comparison"
)
```

### Pattern 2: Compare 3+ Matrices
```python
fig = plot_hierarchical_heatmap_comparison(
    evolution_matrices=[m1, m2, m3, m4],
    ct_labels=["A", "B", "C", "D"],
    classification_df=taxonomy,
    title="4-Way Comparison"
)
```

### Pattern 3: Compare Normalizations
```python
matrices = [coverage_mat, maxrow_mat, hill_mat]
labels = ["Coverage", "Max Row", "Hill"]

fig = plot_hierarchical_heatmap_comparison(
    evolution_matrices=matrices,
    ct_labels=labels,
    classification_df=taxonomy,
    title="Normalization Comparison"
)
```

### Pattern 4: Production vs Impact
```python
prod = calculate_evolution_matrix(..., measure="production")
impact = calculate_evolution_matrix(..., measure="impact")

fig = plot_hierarchical_heatmap_comparison(
    evolution_matrices=[prod, impact],
    ct_labels=["Production", "Impact"],
    classification_df=taxonomy,
    title="Production vs Impact"
)
```

### Pattern 5: Before/After
```python
before = calculate_evolution_matrix(..., period_end="2015")
after = calculate_evolution_matrix(..., period_start="2015")

fig = plot_hierarchical_heatmap_comparison(
    evolution_matrices=[before, after],
    ct_labels=["Before 2015", "After 2015"],
    classification_df=taxonomy,
    title="Before/After Analysis"
)
```

## Requirements Checklist

[ok] All matrices must have:
- [ ] Same number of rows
- [ ] Same number of columns  
- [ ] Same row labels (meso topics)
- [ ] Same column labels (years)
- [ ] Values in [0, 1] range

[ok] Labels:
- [ ] Number of labels = Number of matrices

## Styling Options

```python
fig = plot_hierarchical_heatmap_comparison(
    evolution_matrices=[ct1, ct2],
    ct_labels=["CT1", "CT2"],
    classification_df=taxonomy,
    title="Styled Comparison",
    
    # Filtering
    macro_filter=["1 Clinical Sciences"],
    filter_zero_rows=True,
    
    # Styling
    figure_kwargs={
        'cell_height_px': 14,
        'cell_width_px': 14,
        'label_orientation': 'horizontal',  # or 'vertical'
        'trace_gap_px': 4,
        'y_tickfont_size': 9,
    }
)
```

## Quick Validation

```python
# Before comparing, validate:
assert len(matrices) == len(ct_labels)
assert all(m.shape == matrices[0].shape for m in matrices)
assert all(m.index.tolist() == matrices[0].index.tolist() for m in matrices)
assert all(m.columns.tolist() == matrices[0].columns.tolist() for m in matrices)
```

## Complete Workflow

```python
from evolution_matrix_calculator import calculate_evolution_matrix
from hierarchical_heatmap import plot_hierarchical_heatmap_comparison
import pandas as pd

# 1. Calculate matrices
ct1 = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    measure="impact",
    normalization="coverage",
    output_csv="ct1.csv"
)

ct2 = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    measure="production",
    normalization="coverage",
    output_csv="ct2.csv"
)

# 2. Load taxonomy
taxonomy = pd.read_csv("taxonomy.csv")

# 3. Compare
fig = plot_hierarchical_heatmap_comparison(
    evolution_matrices=[ct1, ct2],
    ct_labels=["Impact", "Production"],
    classification_df=taxonomy,
    title="Impact vs Production",
    output_html="comparison.html"
)
```

## Test It

```bash
# Run test suite
python test_comparison.py

# Generates:
# - test_comparison_2ct.html
# - test_comparison_3ct.html
# - test_comparison_normalizations.html
# - test_comparison_filtered.html
# - test_comparison_prod_vs_impact.html
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Shape mismatch | Ensure all matrices have same dimensions |
| Index mismatch | Use `.reindex()` to align indices |
| Column mismatch | Use `.reindex()` to align columns |
| Too wide | Reduce cell_width_px or use fewer matrices |
| Labels cut off | Increase margin['r'] |

## Key Differences from Single Heatmap

| Feature | Single Heatmap | Comparison |
|---------|----------------|------------|
| Input | 1 matrix | N matrices (list) |
| Labels | None | CT labels (list) |
| Width | Auto-calculated | Manual control |
| Row labels | Once (left) | Once (left) |
| Top labels | Years only | CT + Years |

## Tips

1. **Use 2-4 matrices** for best readability
2. **Same normalization** for fair comparison
3. **Horizontal labels** for compact view
4. **Descriptive CT labels** for clarity
5. **Validate alignment** before plotting