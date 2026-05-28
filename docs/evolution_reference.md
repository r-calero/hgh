# Evolution Matrix Calculator - Documentation

## Overview

`evolution_matrix_calculator.py` is a helper script that simplifies the process of calculating normalized evolution matrices from your Excel data. It bridges your existing data processing classes (`ewb.py`, `hir.py`) with the new `hierarchical_heatmap.py` visualization package.

## Purpose

This script handles the **data preparation step** that comes before visualization:

```
Excel Data -> [Calculator] -> Normalized CSV -> [hierarchical_heatmap] -> Visualization
```

## Requirements

### Files Needed
1. `evolution_matrix_calculator.py` (this script)
2. `ewb.py` (EvolutionWorkbook class)
3. `hir.py` (HierarchyIndex class)
4. Your Excel data file
5. Your classification CSV file

### Python Packages
```bash
pip install pandas numpy
```

## Quick Start

### 1. Basic Usage

```python
from evolution_matrix_calculator import calculate_evolution_matrix
import pandas as pd

# Calculate a normalized matrix
matrix = calculate_evolution_matrix(
    excel_path="c3.xlsx",
    classification_csv="citation_topics_2024_lean.csv",
    measure="impact",
    normalization="coverage",
    output_csv="impact_matrix.csv"
)

# Matrix is ready to use
print(matrix.head())
```

### 2. Use with Hierarchical Heatmap

```python
from evolution_matrix_calculator import calculate_evolution_matrix
from hierarchical_heatmap import plot_hierarchical_heatmap
import pandas as pd

# Step 1: Calculate matrix
matrix = calculate_evolution_matrix(
    excel_path="c3.xlsx",
    classification_csv="citation_topics_2024_lean.csv",
    measure="impact",
    normalization="coverage",
    output_csv="impact_coverage.csv"
)

# Step 2: Load classification
taxonomy = pd.read_csv("citation_topics_2024_lean.csv")

# Step 3: Visualize
fig = plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=taxonomy,
    title="Impact Evolution (Coverage Normalized)",
    output_html="visualization.html"
)
```

### 3. Load Pre-calculated Matrix

```python
import pandas as pd
from hierarchical_heatmap import plot_hierarchical_heatmap

# Load previously saved matrix
matrix = pd.read_csv("impact_coverage.csv", index_col=0)
taxonomy = pd.read_csv("citation_topics_2024_lean.csv")

# Visualize
fig = plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=taxonomy,
    title="Impact Evolution",
    output_html="visualization.html"
)
```

## Main Function: `calculate_evolution_matrix()`

### Parameters

#### Required
- **`excel_path`**: Path to Excel file with production/impact sheets
- **`classification_csv`**: Path to hierarchy CSV

#### Common Options
- **`measure`**: `"production"` or `"impact"` (default: `"production"`)
- **`normalization`**: Normalization method (default: `"coverage"`)
  - `"auto"`: Automatic selection based on hierarchy depth
  - `"max_row"`: Normalize each topic by its maximum value
  - `"period_max"`: Normalize each period by its maximum
  - `"coverage"`: Impacted/possible (requires depth >= 3)
  - `"hill"`: Hill diversity normalized (requires depth >= 3)
  - `"impacted_max_row"`: #impacted / max #impacted
- **`output_csv`**: Path to save CSV file (optional)

#### Hierarchy Levels
- **`leaf_level_in_data`**: Level in Excel data (default: `"micro"`)
- **`target_level`**: Aggregation level (default: `"meso"`)

#### Data Selection
- **`value_field`**: `"count"` or `"percent"` (default: `"count"`)
- **`period_start`**: Start year (optional)
- **`period_end`**: End year (optional)
- **`drop_all_zero_rows`**: Remove zero rows (default: `True`)

#### Hill Parameters (only for normalization="hill")
- **`hill_q`**: Hill number q (default: `1.0`)
- **`hill_base`**: `"possible"` or `"observed"` (default: `"possible"`)

#### Other
- **`verbose`**: Print progress (default: `True`)

### Returns
- **DataFrame**: Normalized evolution matrix ready for visualization

## Normalization Methods Explained

### 1. Coverage (N1)
```python
matrix = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    normalization="coverage"
)
```
- Formula: `impacted_leafs / possible_leafs`
- Range: [0, 1]
- **Use when**: You want to measure "coverage" or "breadth" of research
- **Requires**: Hierarchy depth >= 3

### 2. Max Row (N2)
```python
matrix = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    normalization="max_row"
)
```
- Formula: `value / max_value_in_row`
- Range: [0, 1]
- **Use when**: You want to see relative trends within each topic
- **Works with**: Any hierarchy

### 3. Period Max (N2 alternative)
```python
matrix = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    normalization="period_max"
)
```
- Formula: `value / max_value_in_period`
- Range: [0, 1]
- **Use when**: Comparing topics within each time period

### 4. Hill Diversity (N3)
```python
matrix = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    normalization="hill",
    hill_q=1.0,
    hill_base="possible"
)
```
- Formula: `Hill_q / base`
- Range: [0, 1]
- **Use when**: Measuring diversity/specialization
- **Requires**: Hierarchy depth >= 3
- **q=0**: Species richness
- **q=1**: Shannon entropy
- **q=2**: Simpson diversity

### 5. Impacted Max Row (N4)
```python
matrix = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    normalization="impacted_max_row"
)
```
- Formula: `#impacted_leafs / max_#impacted_leafs`
- Range: [0, 1]
- **Use when**: Similar to coverage but normalized by historical max
- **Requires**: Hierarchy depth >= 3

## Batch Processing: `calculate_multiple_matrices()`

Calculate multiple matrices at once:

```python
from evolution_matrix_calculator import calculate_multiple_matrices

matrices = calculate_multiple_matrices(
    excel_path="c3.xlsx",
    classification_csv="citation_topics_2024_lean.csv",
    output_dir="matrices",
    measures=["production", "impact"],
    normalizations=["coverage", "max_row", "hill"],
    target_level="meso"
)

# Returns dictionary: (measure, normalization) -> DataFrame
# Also saves CSVs to output_dir/
```

This generates:
- `production_coverage_meso.csv`
- `production_max_row_meso.csv`
- `production_hill_meso.csv`
- `impact_coverage_meso.csv`
- `impact_max_row_meso.csv`
- `impact_hill_meso.csv`

## Excel File Format

Your Excel file should have sheets named:
- **Production**: `2008`, `2009`, `2010`, ... (year names)
- **Impact**: `2008_c`, `2009_c`, `2010_c`, ... (year + `_c` suffix)

Each sheet must have columns:
- `topic`: Topic names (at leaf level)
- `count`: Count values
- `percent`: Percentage values

Example sheet "2015":
```
topic              count    percent
1.1.1 Genomics     150      0.025
1.1.2 Proteomics   200      0.033
...
```

## Classification CSV Format

Your classification CSV should have hierarchical columns (left to right = top to bottom):

```csv
macro,meso,micro
1 Clinical Sciences,1.1 Medicine,1.1.1 Genomics
1 Clinical Sciences,1.1 Medicine,1.1.2 Proteomics
2 Physics,2.1 Quantum,2.1.1 Computing
...
```

The script auto-detects column names or you can specify them.

## Complete Workflow Example

```python
from evolution_matrix_calculator import calculate_evolution_matrix
from hierarchical_heatmap import plot_hierarchical_heatmap
import pandas as pd

# 1. Calculate impact matrix with coverage normalization
print("Calculating impact matrix...")
impact_matrix = calculate_evolution_matrix(
    excel_path="c3.xlsx",
    classification_csv="citation_topics_2024_lean.csv",
    measure="impact",
    normalization="coverage",
    target_level="meso",
    leaf_level_in_data="micro",
    period_start="2015",
    period_end="2024",
    output_csv="impact_2015_2024.csv",
    verbose=True
)

# 2. Load classification
print("\nLoading classification...")
taxonomy = pd.read_csv("citation_topics_2024_lean.csv")

# 3. Create visualization
print("\nCreating visualization...")
fig = plot_hierarchical_heatmap(
    evolution_matrix=impact_matrix,
    classification_df=taxonomy,
    title="Research Impact Evolution (2015-2024) | Coverage Normalization",
    macro_filter=[
        "1 Clinical & Life Sciences",
        "4 Electrical Engineering, Electronics & Computer Science",
        "6 Social Sciences"
    ],
    figure_kwargs={
        'cell_height_px': 14,
        'label_orientation': 'horizontal',
    },
    output_html="impact_visualization.html",
    auto_open=True
)

print("\n✓ Complete! Check impact_visualization.html")
```

## Command-Line Usage

Run the script directly to see examples:

```bash
python evolution_matrix_calculator.py
```

This will:
1. Check for required files
2. Calculate example matrices
3. Show preview of results
4. Provide next steps

## Troubleshooting

### "Cannot import ewb.py or hir.py"
**Solution**: Make sure all three files are in the same directory:
- `evolution_matrix_calculator.py`
- `ewb.py`
- `hir.py`

### "Excel file not found"
**Solution**: Update `EXCEL_PATH` in the script or provide full path

### "Sheet 'YYYY' missing columns"
**Solution**: Ensure each sheet has `topic`, `count`, `percent` columns

### "Normalization requires depth >= 3"
**Solution**: Use `"max_row"` or `"period_max"` for simpler hierarchies, or ensure your classification has at least 3 levels

### "No mappable rows"
**Solution**: Check that:
- `leaf_level_in_data` matches your Excel topic level
- `target_level` exists in your classification
- Topic names match between Excel and classification

## Output CSV Format

The generated CSV has this format:

```csv
Meso/Year,2015,2016,2017,2018,2019,...
1.1 Medicine,0.45,0.52,0.61,0.68,0.72,...
1.2 Biology,0.32,0.38,0.41,0.47,0.51,...
2.1 Physics,0.71,0.75,0.79,0.82,0.85,...
...
```

This is **exactly** the format expected by `hierarchical_heatmap.py`.

## Tips

### 1. Start Simple
Begin with `"max_row"` normalization - it always works:
```python
matrix = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    normalization="max_row",
    output_csv="simple_matrix.csv"
)
```

### 2. Compare Normalizations
Generate multiple versions to compare:
```python
for norm in ["max_row", "coverage", "hill"]:
    calculate_evolution_matrix(
        excel_path="data.xlsx",
        classification_csv="taxonomy.csv",
        normalization=norm,
        output_csv=f"matrix_{norm}.csv"
    )
```

### 3. Filter Periods
Focus on recent data:
```python
matrix = calculate_evolution_matrix(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    period_start="2020",
    period_end="2024",
    output_csv="recent_matrix.csv"
)
```

### 4. Preserve Intermediate Results
Always save to CSV for reproducibility:
```python
matrix = calculate_evolution_matrix(
    ...,
    output_csv="matrix.csv"  # Always save!
)
```

## Integration with Your Workflow

### Old Workflow
```python
from ghm import build_grid_heatmap

outs = build_grid_heatmap(
    excel_path="c3.xlsx",
    classification_csv="taxonomy.csv",
    measure="impact",
    normalization="coverage",
    ...
)
```

### New Workflow (2 steps)
```python
# Step 1: Calculate matrix (once)
from evolution_matrix_calculator import calculate_evolution_matrix
matrix = calculate_evolution_matrix(
    excel_path="c3.xlsx",
    classification_csv="taxonomy.csv",
    measure="impact",
    normalization="coverage",
    output_csv="impact_matrix.csv"
)

# Step 2: Visualize (can repeat with different settings)
from hierarchical_heatmap import plot_hierarchical_heatmap
fig = plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=pd.read_csv("taxonomy.csv"),
    title="My Viz",
    ...
)
```

**Advantages**:
- [ok] Matrices cached as CSV (faster iterations)
- [ok] Can visualize same matrix with different styles
- [ok] Clear separation: data processing vs. visualization
- [ok] Easier debugging
- [ok] Reproducible

## See Also

- `hierarchical_heatmap.py` - Visualization package
- `ewb.py` - Your Excel workbook handler
- `hir.py` - Your hierarchy index