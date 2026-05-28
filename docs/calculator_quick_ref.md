# Evolution Matrix Calculator - Quick Reference

## One-Liner: Calculate and Save Matrix

```python
from evolution_matrix_calculator import calculate_evolution_matrix

matrix = calculate_evolution_matrix(
    excel_path="c3.xlsx",
    classification_csv="taxonomy.csv",
    measure="impact",              # or "production"
    normalization="coverage",      # see options below
    output_csv="matrix.csv"        # saves CSV
)
```

## Normalization Options

| Method | Best For | Requirements |
|--------|----------|--------------|
| `"max_row"` | Relative trends per topic | Any hierarchy |
| `"coverage"` | Research breadth/coverage | Depth >= 3 |
| `"hill"` | Diversity/specialization | Depth >= 3 |
| `"period_max"` | Compare within periods | Any hierarchy |
| `"impacted_max_row"` | Coverage over time | Depth >= 3 |

## Common Patterns

### Pattern 1: Single Matrix
```python
matrix = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    measure="impact",
    normalization="coverage",
    output_csv="impact.csv"
)
```

### Pattern 2: Batch Processing
```python
from evolution_matrix_calculator import calculate_multiple_matrices

matrices = calculate_multiple_matrices(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    output_dir="matrices",
    measures=["production", "impact"],
    normalizations=["coverage", "max_row"]
)
# Creates 4 CSV files in matrices/
```

### Pattern 3: Calculate + Visualize
```python
from evolution_matrix_calculator import calculate_evolution_matrix
from hierarchical_heatmap import plot_hierarchical_heatmap
import pandas as pd

# Calculate
matrix = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    measure="impact",
    normalization="coverage",
    output_csv="matrix.csv"
)

# Visualize
taxonomy = pd.read_csv("taxonomy.csv")
fig = plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=taxonomy,
    title="Impact Evolution",
    output_html="viz.html"
)
```

### Pattern 4: Load Existing Matrix
```python
import pandas as pd
from hierarchical_heatmap import plot_hierarchical_heatmap

# Load pre-calculated matrix
matrix = pd.read_csv("matrix.csv", index_col=0)
taxonomy = pd.read_csv("taxonomy.csv")

# Visualize
fig = plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=taxonomy,
    title="My Visualization",
    output_html="output.html"
)
```

## Parameters Quick Lookup

```python
calculate_evolution_matrix(
    # REQUIRED
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    
    # COMMON
    measure="impact",                    # "production" or "impact"
    normalization="coverage",            # see table above
    output_csv="matrix.csv",             # where to save
    
    # HIERARCHY
    leaf_level_in_data="micro",          # level in Excel
    target_level="meso",                 # aggregation level
    
    # FILTERING
    period_start="2015",                 # optional
    period_end="2024",                   # optional
    drop_all_zero_rows=True,             # remove zeros
    
    # HILL (only if normalization="hill")
    hill_q=1.0,
    hill_base="possible",
    
    # OTHER
    value_field="count",                 # or "percent"
    verbose=True                         # print progress
)
```

## File Setup

Place these files together:
```
your_project/
├-- evolution_matrix_calculator.py
├-- ewb.py
├-- hir.py
├-- hierarchical_heatmap.py
├-- c3.xlsx
└-- citation_topics_2024_lean.csv
```

## Excel Format Required

Sheets named: `2008`, `2009`, ..., `2024` (production)
              `2008_c`, `2009_c`, ..., `2024_c` (impact)

Each sheet needs:
- `topic` column (topic names)
- `count` column (counts)
- `percent` column (percentages)

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Import error | Put ewb.py, hir.py in same folder |
| Wrong normalization | Use "max_row" for simple hierarchies |
| No data | Check leaf_level_in_data matches Excel |
| All zeros | Check topic names match taxonomy |

## Next Steps After Calculation

```python
# 1. Check the matrix
print(matrix.head())
print(matrix.shape)

# 2. Verify range [0, 1]
print(f"Range: [{matrix.min().min()}, {matrix.max().max()}]")

# 3. Visualize
from hierarchical_heatmap import plot_hierarchical_heatmap
fig = plot_hierarchical_heatmap(...)
```