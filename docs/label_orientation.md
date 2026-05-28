# Label Orientation Feature

## Overview

Added a new parameter `label_orientation` to control whether macro topic labels are displayed vertically (default) or horizontally.

## Why This Feature?

When many zero rows are filtered out, some macro topics may end up with very few visible rows (1-3 rows). In these cases, vertical text labels can be difficult to read. Horizontal labels provide better readability for small traces.

## Usage

### Option 1: Set globally via `figure_kwargs`

```python
from hierarchical_heatmap import plot_hierarchical_heatmap

fig = plot_hierarchical_heatmap(
    evolution_matrix=data,
    classification_df=taxonomy,
    title="My Heatmap",
    filter_zero_rows=True,
    figure_kwargs={
        'label_orientation': 'horizontal',  # or 'vertical' (default)
    },
    output_html="output.html"
)
```

### Option 2: In DEFAULT_FIGURE_CONFIG

The default is `'vertical'`. You can change it in the config:

```python
DEFAULT_FIGURE_CONFIG = {
    ...
    'label_orientation': 'vertical',  # Change to 'horizontal' if desired
    ...
}
```

## Examples

### Example 1: Vertical Labels (Default)

```python
fig = plot_hierarchical_heatmap(
    evolution_matrix=data,
    classification_df=taxonomy,
    title="Standard View",
    output_html="vertical.html"
)
# Macro labels appear vertically (90 degrees rotation)
```

### Example 2: Horizontal Labels

```python
fig = plot_hierarchical_heatmap(
    evolution_matrix=data,
    classification_df=taxonomy,
    title="Compact View",
    filter_zero_rows=True,
    figure_kwargs={
        'label_orientation': 'horizontal',
    },
    output_html="horizontal.html"
)
# Macro labels appear horizontally (0 degrees rotation)
```

### Example 3: Compact Style with Horizontal Labels

Useful when you have many macros with few rows each:

```python
fig = plot_hierarchical_heatmap(
    evolution_matrix=data,
    classification_df=taxonomy,
    title="Compact + Horizontal",
    filter_zero_rows=True,
    hide_empty_macros=True,
    figure_kwargs={
        'label_orientation': 'horizontal',
        'cell_height_px': 12,
        'trace_gap_px': 4,
        'y_tickfont_size': 8,
    },
    output_html="compact.html"
)
```

## When to Use Each Orientation

### Use Vertical (Default)
- [ok] Standard visualizations with 5+ rows per macro
- [ok] When macro labels are long
- [ok] Traditional scientific publications

### Use Horizontal
- [ok] When many zero rows are filtered (1-3 rows per macro)
- [ok] Compact visualizations
- [ok] When you want labels to be more prominent
- [ok] Dashboard or presentation views

## Visual Comparison

```
VERTICAL (default):
┌------------┐
│            │ M
│  Heatmap   │ a
│            │ c
│            │ r
│            │ o
└------------┘

HORIZONTAL:
┌------------┐
│            │ 
│  Heatmap   │ Macro Topic --->
│            │ 
└------------┘
```

## Implementation Details

The feature works by controlling the `textangle` parameter in Plotly annotations:
- `textangle=90` -> Vertical (rotated 90 degrees)
- `textangle=0` -> Horizontal (no rotation)

The label positioning (`label_mode`: 'center' or 'top') still works with both orientations.

## Complete Example

```python
import pandas as pd
from hierarchical_heatmap import plot_hierarchical_heatmap

# Load your data
evolution_matrix = pd.read_csv('evolution.csv', index_col=0)
classification_df = pd.read_csv('taxonomy.csv')

# Create visualization with horizontal labels
fig = plot_hierarchical_heatmap(
    evolution_matrix=evolution_matrix,
    classification_df=classification_df,
    title="Research Evolution (2015-2024)",
    
    # Filtering
    filter_zero_rows=True,
    macro_filter=["1 Clinical Sciences", "2 Physics"],
    
    # Horizontal labels for compact display
    figure_kwargs={
        'label_orientation': 'horizontal',
        'cell_height_px': 14,
        'trace_gap_px': 4,
    },
    
    output_html="output.html"
)
```

## Testing

Run the test script to see both orientations:

```bash
python test_label_orientation.py
```

This creates three HTML files:
1. `test_vertical_labels.html` - Default vertical orientation
2. `test_horizontal_labels.html` - Horizontal orientation
3. `test_compact_horizontal.html` - Compact style with horizontal

## Backward Compatibility

[ok] Fully backward compatible. Existing code continues to work with vertical labels (default).

## Configuration Reference

```python
figure_kwargs = {
    'label_orientation': 'vertical',  # or 'horizontal'
    'label_mode': 'center',           # or 'top' (positioning)
    'label_gap_px': 42,               # spacing from colorbar
}
```