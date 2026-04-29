# Complete Workflow Guide: From Excel to Visualization

## Overview

This guide shows the complete end-to-end workflow using both tools:

```
Excel + Taxonomy → [Calculator] → CSV Matrix → [Heatmap] → Visualization
```

## Files You Need

### Your Data
- `your_data.xlsx` - Excel with production/impact sheets
- `your_taxonomy.csv` - Classification hierarchy

### Scripts (in same directory)
- `evolution_matrix_calculator.py` - Calculates matrices
- `ewb.py` - Excel workbook handler
- `hir.py` - Hierarchy index
- `hierarchical_heatmap.py` - Visualization package

## Complete Example: Impact Analysis

### Step 1: Calculate Evolution Matrix

```python
from evolution_matrix_calculator import calculate_evolution_matrix

# Calculate impact matrix with coverage normalization
impact_matrix = calculate_evolution_matrix(
    excel_path="c3.xlsx",
    classification_csv="citation_topics_2024_lean.csv",
    
    # What to calculate
    measure="impact",
    normalization="coverage",
    
    # Hierarchy mapping
    leaf_level_in_data="micro",
    target_level="meso",
    
    # Time period
    period_start="2015",
    period_end="2024",
    
    # Save for later
    output_csv="impact_coverage_2015_2024.csv",
    
    # Show progress
    verbose=True
)

print(f"✓ Matrix calculated: {impact_matrix.shape}")
```

### Step 2: Create Visualization

```python
from hierarchical_heatmap import plot_hierarchical_heatmap
import pandas as pd

# Load the matrix (if not already in memory)
impact_matrix = pd.read_csv("impact_coverage_2015_2024.csv", index_col=0)

# Load classification
taxonomy = pd.read_csv("citation_topics_2024_lean.csv")

# Create visualization
fig = plot_hierarchical_heatmap(
    evolution_matrix=impact_matrix,
    classification_df=taxonomy,
    
    title="Research Impact Evolution (2015-2024) | Coverage Normalization",
    
    # Filter to specific macros
    macro_filter=[
        "1 Clinical & Life Sciences",
        "4 Electrical Engineering, Electronics & Computer Science",
        "6 Social Sciences"
    ],
    
    # Visual styling
    figure_kwargs={
        'cell_height_px': 14,
        'cell_width_px': 14,
        'trace_gap_px': 4,
        'label_orientation': 'horizontal',
        'y_tickfont_size': 9,
        'colorbar_thickness': 10,
        'margin': {'l': 85, 'r': 230, 't': 120, 'b': 30},
    },
    
    # Save and display
    output_html="impact_visualization.html",
    auto_open=True
)

print("✓ Visualization created!")
```

## Single-Script Complete Workflow

Save this as `complete_workflow.py`:

```python
"""
Complete workflow: Excel → Matrix → Visualization
"""
from evolution_matrix_calculator import calculate_evolution_matrix
from hierarchical_heatmap import plot_hierarchical_heatmap
import pandas as pd

# Configuration
EXCEL_PATH = "c3.xlsx"
TAXONOMY_CSV = "citation_topics_2024_lean.csv"
MEASURE = "impact"
NORMALIZATION = "coverage"
OUTPUT_CSV = f"{MEASURE}_{NORMALIZATION}_matrix.csv"
OUTPUT_HTML = f"{MEASURE}_{NORMALIZATION}_viz.html"

print("="*70)
print("COMPLETE WORKFLOW: EXCEL → MATRIX → VISUALIZATION")
print("="*70)

# Step 1: Calculate Matrix
print("\nStep 1: Calculating evolution matrix...")
matrix = calculate_evolution_matrix(
    excel_path=EXCEL_PATH,
    classification_csv=TAXONOMY_CSV,
    measure=MEASURE,
    normalization=NORMALIZATION,
    target_level="meso",
    leaf_level_in_data="micro",
    drop_all_zero_rows=True,
    output_csv=OUTPUT_CSV,
    verbose=True
)

# Step 2: Load Taxonomy
print("\nStep 2: Loading classification...")
taxonomy = pd.read_csv(TAXONOMY_CSV)
print(f"✓ Loaded taxonomy with {len(taxonomy)} rows")

# Step 3: Create Visualization
print("\nStep 3: Creating visualization...")
fig = plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=taxonomy,
    title=f"{MEASURE.title()} Evolution | {NORMALIZATION.title()} Normalization",
    filter_zero_rows=True,
    figure_kwargs={
        'cell_height_px': 14,
        'label_orientation': 'horizontal',
    },
    output_html=OUTPUT_HTML,
    auto_open=False
)

print("\n" + "="*70)
print("WORKFLOW COMPLETED!")
print("="*70)
print(f"\n✓ Matrix saved: {OUTPUT_CSV}")
print(f"✓ Visualization saved: {OUTPUT_HTML}")
print(f"\nOpen {OUTPUT_HTML} in your browser to view the result.")
```

Run it:
```bash
python complete_workflow.py
```

## Batch Processing: Multiple Configurations

Save this as `batch_workflow.py`:

```python
"""
Batch processing: Generate multiple matrix/visualization pairs
"""
from evolution_matrix_calculator import calculate_evolution_matrix
from hierarchical_heatmap import plot_hierarchical_heatmap
import pandas as pd
from pathlib import Path

# Configuration
EXCEL_PATH = "c3.xlsx"
TAXONOMY_CSV = "citation_topics_2024_lean.csv"
OUTPUT_DIR = Path("batch_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Configurations to generate
CONFIGS = [
    {"measure": "production", "normalization": "coverage"},
    {"measure": "production", "normalization": "max_row"},
    {"measure": "impact", "normalization": "coverage"},
    {"measure": "impact", "normalization": "max_row"},
]

# Load taxonomy once
taxonomy = pd.read_csv(TAXONOMY_CSV)

print("="*70)
print(f"BATCH PROCESSING: {len(CONFIGS)} CONFIGURATIONS")
print("="*70)

for i, config in enumerate(CONFIGS, 1):
    measure = config["measure"]
    norm = config["normalization"]
    
    print(f"\n[{i}/{len(CONFIGS)}] Processing: {measure} / {norm}")
    print("-" * 70)
    
    # Calculate matrix
    matrix_csv = OUTPUT_DIR / f"{measure}_{norm}_matrix.csv"
    matrix = calculate_evolution_matrix(
        excel_path=EXCEL_PATH,
        classification_csv=TAXONOMY_CSV,
        measure=measure,
        normalization=norm,
        output_csv=matrix_csv,
        verbose=False
    )
    print(f"✓ Matrix: {matrix.shape}")
    
    # Create visualization
    viz_html = OUTPUT_DIR / f"{measure}_{norm}_viz.html"
    fig = plot_hierarchical_heatmap(
        evolution_matrix=matrix,
        classification_df=taxonomy,
        title=f"{measure.title()} | {norm.title()}",
        figure_kwargs={'label_orientation': 'horizontal'},
        output_html=viz_html
    )
    print(f"✓ Visualization saved")

print("\n" + "="*70)
print("BATCH COMPLETED!")
print("="*70)
print(f"\nAll results in: {OUTPUT_DIR}/")
print("\nGenerated:")
for config in CONFIGS:
    m, n = config["measure"], config["normalization"]
    print(f"  - {m}_{n}_matrix.csv")
    print(f"  - {m}_{n}_viz.html")
```

## Iterative Exploration Workflow

Perfect for exploring different visualizations of the same matrix:

```python
from hierarchical_heatmap import plot_hierarchical_heatmap
import pandas as pd

# Load matrix once (already calculated)
matrix = pd.read_csv("impact_coverage_matrix.csv", index_col=0)
taxonomy = pd.read_csv("citation_topics_2024_lean.csv")

# Experiment 1: All macros, vertical labels
plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=taxonomy,
    title="All Topics - Vertical Labels",
    output_html="exp1_all_vertical.html"
)

# Experiment 2: Filtered macros, horizontal labels
plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=taxonomy,
    title="Selected Topics - Horizontal Labels",
    macro_filter=["1 Clinical Sciences", "2 Physics"],
    figure_kwargs={'label_orientation': 'horizontal'},
    output_html="exp2_filtered_horizontal.html"
)

# Experiment 3: Compact style
plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=taxonomy,
    title="Compact View",
    figure_kwargs={
        'cell_height_px': 12,
        'label_orientation': 'horizontal',
        'trace_gap_px': 4,
    },
    output_html="exp3_compact.html"
)

# Experiment 4: Large detailed
plot_hierarchical_heatmap(
    evolution_matrix=matrix,
    classification_df=taxonomy,
    title="Detailed View",
    figure_kwargs={
        'cell_height_px': 20,
        'title_font_size': 28,
    },
    output_html="exp4_detailed.html"
)

print("✓ Generated 4 different visualizations from same matrix!")
```

## Common Use Cases

### Use Case 1: Annual Report

```python
# Calculate matrices for this year
from evolution_matrix_calculator import calculate_evolution_matrix
from hierarchical_heatmap import plot_hierarchical_heatmap
import pandas as pd

# Production trends
prod_matrix = calculate_evolution_matrix(
    excel_path="annual_data.xlsx",
    classification_csv="taxonomy.csv",
    measure="production",
    normalization="max_row",
    period_start="2020",
    output_csv="annual_production.csv"
)

# Impact coverage
impact_matrix = calculate_evolution_matrix(
    excel_path="annual_data.xlsx",
    classification_csv="taxonomy.csv",
    measure="impact",
    normalization="coverage",
    period_start="2020",
    output_csv="annual_impact.csv"
)

# Create report visualizations
taxonomy = pd.read_csv("taxonomy.csv")

plot_hierarchical_heatmap(
    prod_matrix, taxonomy,
    title="Production Trends 2020-2024",
    output_html="report_production.html"
)

plot_hierarchical_heatmap(
    impact_matrix, taxonomy,
    title="Impact Coverage 2020-2024",
    output_html="report_impact.html"
)
```

### Use Case 2: Compare Normalizations

```python
# Calculate same data with different normalizations
normalizations = ["max_row", "coverage", "hill"]

matrices = {}
for norm in normalizations:
    matrices[norm] = calculate_evolution_matrix(
        excel_path="data.xlsx",
        classification_csv="taxonomy.csv",
        measure="impact",
        normalization=norm,
        output_csv=f"impact_{norm}.csv"
    )

# Visualize all
taxonomy = pd.read_csv("taxonomy.csv")
for norm, matrix in matrices.items():
    plot_hierarchical_heatmap(
        matrix, taxonomy,
        title=f"Impact - {norm.title()} Normalization",
        output_html=f"compare_{norm}.html"
    )
```

### Use Case 3: Dashboard Data Prep

```python
# Prepare multiple matrices for a Dash dashboard
from evolution_matrix_calculator import calculate_multiple_matrices

# Generate all combinations
matrices = calculate_multiple_matrices(
    excel_path="data.xlsx",
    classification_csv="taxonomy.csv",
    output_dir="dashboard_data",
    measures=["production", "impact"],
    normalizations=["coverage", "max_row", "hill"]
)

# Now use in Dash app
import dash
from dash import dcc, html, Input, Output
from hierarchical_heatmap import get_figure_for_dash
import pandas as pd

app = dash.Dash(__name__)

app.layout = html.Div([
    dcc.Dropdown(
        id='measure-dropdown',
        options=[
            {'label': 'Production', 'value': 'production'},
            {'label': 'Impact', 'value': 'impact'}
        ],
        value='production'
    ),
    dcc.Dropdown(
        id='norm-dropdown',
        options=[
            {'label': 'Coverage', 'value': 'coverage'},
            {'label': 'Max Row', 'value': 'max_row'},
            {'label': 'Hill', 'value': 'hill'}
        ],
        value='coverage'
    ),
    dcc.Graph(id='heatmap')
])

@app.callback(
    Output('heatmap', 'figure'),
    Input('measure-dropdown', 'value'),
    Input('norm-dropdown', 'value')
)
def update_heatmap(measure, norm):
    matrix_path = f"dashboard_data/{measure}_{norm}_meso.csv"
    matrix = pd.read_csv(matrix_path, index_col=0)
    taxonomy = pd.read_csv("taxonomy.csv")
    
    return get_figure_for_dash(
        matrix, taxonomy,
        title=f"{measure.title()} - {norm.title()}"
    )

app.run_server(debug=True)
```

## Best Practices

### 1. Cache Matrices
Always save calculated matrices to CSV:
```python
matrix = calculate_evolution_matrix(..., output_csv="matrix.csv")
```
This allows fast iteration on visualizations without recalculating.

### 2. Use Descriptive Names
```python
# Good
output_csv="impact_coverage_meso_2015_2024.csv"

# Less good
output_csv="matrix.csv"
```

### 3. Document Parameters
Add comments for reproducibility:
```python
# Impact analysis with coverage normalization
# Period: 2015-2024
# Aggregation: meso level
# Date generated: 2026-01-29
matrix = calculate_evolution_matrix(
    excel_path="c3.xlsx",
    ...
)
```

### 4. Separate Calculation from Visualization
```python
# Do this (2 steps):
matrix = calculate_evolution_matrix(...)  # Step 1: Calculate once
fig1 = plot_hierarchical_heatmap(matrix, ...)  # Step 2: Visualize many times
fig2 = plot_hierarchical_heatmap(matrix, ...)

# Not this (recalculates every time):
fig = build_grid_heatmap(...)  # Old way
```

### 5. Version Control Matrices
Keep track of different versions:
```python
from datetime import date
today = date.today().isoformat()
output_csv = f"impact_coverage_{today}.csv"
```

## Troubleshooting Workflow Issues

| Issue | Solution |
|-------|----------|
| Matrix values outside [0,1] | Check normalization method |
| Blank visualization | Verify topic names match between Excel and taxonomy |
| Wrong aggregation level | Check leaf_level_in_data and target_level |
| Missing periods | Check period_start/period_end |
| Out of memory | Process smaller time ranges |

## Directory Structure Recommendation

```
project/
├── scripts/
│   ├── evolution_matrix_calculator.py
│   ├── hierarchical_heatmap.py
│   ├── ewb.py
│   └── hir.py
├── data/
│   ├── c3.xlsx
│   └── citation_topics_2024_lean.csv
├── matrices/
│   ├── impact_coverage_2015_2024.csv
│   ├── production_max_row_2015_2024.csv
│   └── ...
├── visualizations/
│   ├── impact_coverage_viz.html
│   ├── production_max_row_viz.html
│   └── ...
└── workflows/
    ├── complete_workflow.py
    ├── batch_workflow.py
    └── annual_report.py
```

## Next Steps

1. ✅ Calculate your first matrix
2. ✅ Create your first visualization
3. ✅ Experiment with different normalizations
4. ✅ Try different visual styles
5. ✅ Build your custom workflow
6. ✅ Integrate into your pipeline