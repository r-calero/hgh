# Hierarchical Heatmap Visualization Package

A standalone Python package for creating beautiful stacked hierarchical heatmaps from evolution matrices, perfect for visualizing temporal trends across hierarchical categories.

## Features

- 🎨 **Beautiful Visualizations**: Professional, publication-ready heatmaps
- 🔲 **Square Cells**: Configurable cell dimensions with automatic sizing
- 📊 **Hierarchical Data**: Built for macro→meso hierarchies
- 🎯 **Flexible Filtering**: Filter by macro topics, remove zero rows, hide empty categories
- 🌈 **Customizable Colors**: Choose from any Plotly colorscale
- 📱 **Responsive**: Auto-sizing with min/max constraints
- 🚀 **Easy Integration**: Works standalone or with Dash/Streamlit
- 💾 **Export Ready**: Save as interactive HTML files

## Installation

### Requirements

```bash
pip install pandas numpy plotly
```

### Quick Setup

Simply copy `hierarchical_heatmap.py` into your project directory and import it:

```python
from hierarchical_heatmap import plot_hierarchical_heatmap
```

## Quick Start

### Basic Usage

```python
import pandas as pd
from hierarchical_heatmap import plot_hierarchical_heatmap

# Your pre-normalized evolution matrix (values in [0, 1])
# Index = meso topics, Columns = years
evolution_matrix = pd.DataFrame(...)

# Your classification hierarchy
# Must have at least 'macro' and 'meso' columns
classification_df = pd.DataFrame({
    'macro': ['1 Clinical Sciences', '1 Clinical Sciences', '2 Physics', ...],
    'meso': ['1.1 Cardiology', '1.2 Neurology', '2.1 Quantum Physics', ...]
})

# Create visualization
fig = plot_hierarchical_heatmap(
    evolution_matrix=evolution_matrix,
    classification_df=classification_df,
    title="Research Evolution 2015-2024",
    output_html="heatmap.html"
)
```

### Run the Demo

```python
from hierarchical_heatmap import create_example_data, plot_hierarchical_heatmap

# Generate example data
evolution_matrix, classification_df = create_example_data()

# Create visualization
fig = plot_hierarchical_heatmap(
    evolution_matrix=evolution_matrix,
    classification_df=classification_df,
    title="Example Heatmap",
    output_html="demo.html",
    auto_open=True
)
```

## Parameters Reference

### Main Function: `plot_hierarchical_heatmap()`

#### Required Parameters

- **`evolution_matrix`** (DataFrame): Matrix with meso topics as index, years as columns. Values must be normalized to [0, 1].
- **`classification_df`** (DataFrame): Hierarchy with at least macro and meso level columns.
- **`title`** (str): Title for the visualization.

#### Optional Parameters

**Hierarchy Configuration:**
- **`macro_level`** (str, default="macro"): Column name for macro (top) level
- **`meso_level`** (str, default="meso"): Column name for meso (middle) level

**Data Selection:**
- **`years`** (list, optional): Custom year labels. If None, uses matrix columns
- **`macro_filter`** (list, optional): List of macro topics to show. None = show all

**Filtering Options:**
- **`filter_zero_rows`** (bool, default=True): Remove all-zero meso rows
- **`hide_empty_macros`** (bool, default=False): Hide macros with no data

**Visual Customization:**
- **`colorscales`** (list, optional): List of Plotly colorscale names
- **`figure_kwargs`** (dict, optional): Override visual parameters (see below)

**Output Options:**
- **`output_html`** (str/Path, optional): Path to save HTML
- **`auto_open`** (bool, default=False): Open HTML in browser
- **`return_figure`** (bool, default=True): Return Plotly figure object

## Visual Customization

Override defaults via `figure_kwargs`:

```python
fig = plot_hierarchical_heatmap(
    evolution_matrix=data,
    classification_df=taxonomy,
    title="Custom Styled Heatmap",
    figure_kwargs={
        # Cell sizing (square by default)
        'cell_height_px': 20,          # Cell height in pixels
        'cell_width_px': 20,           # Cell width (omit for square)
        'trace_gap_px': 8,             # Gap between macro groups
        
        # Auto-sizing
        'auto_height': True,           # Auto-calculate height
        'auto_width': True,            # Auto-calculate width
        'min_height_px': 600,
        'max_height_px': 30000,
        'min_width_px': 900,
        'max_width_px': 30000,
        
        # Fonts
        'title_font_size': 28,
        'x_tickfont_size': 12,         # Year labels
        'y_tickfont_size': 11,         # Meso labels
        
        # Colorbar
        'colorbar_thickness': 15,
        'label_gap_px': 50,            # Macro label spacing
        
        # Margins
        'margin': {'l': 100, 'r': 250, 't': 140, 'b': 40},
        
        # Data range
        'zmin': 0.0,
        'zmax': 1.0,
    }
)
```

### Default Configuration

```python
DEFAULT_FIGURE_CONFIG = {
    'auto_height': True,
    'auto_width': True,
    'cell_height_px': 16,
    'cell_width_px': 16,
    'trace_gap_px': 6,
    'min_height_px': 500,
    'min_width_px': 800,
    'label_mode': 'center',
    'y_ticklabel_standoff': 6,
    'title_font_size': 24,
    'x_tickfont_size': 11,
    'y_tickfont_size': 10,
    'colorbar_thickness': 12,
    'label_gap_px': 42,
    'margin': {'l': 90, 'r': 235, 't': 130, 'b': 35},
}
```

## Advanced Examples

### Filter Specific Macro Topics

```python
fig = plot_hierarchical_heatmap(
    evolution_matrix=data,
    classification_df=taxonomy,
    title="Selected Research Areas",
    macro_filter=[
        "1 Clinical & Life Sciences",
        "4 Engineering & Computer Science",
        "6 Social Sciences"
    ]
)
```

### Compact Visualization (More Data, Less Space)

```python
fig = plot_hierarchical_heatmap(
    evolution_matrix=data,
    classification_df=taxonomy,
    title="Compact View",
    figure_kwargs={
        'cell_height_px': 12,
        'cell_width_px': 12,
        'trace_gap_px': 4,
        'y_tickfont_size': 8,
        'x_tickfont_size': 9,
        'colorbar_thickness': 10,
        'margin': {'l': 80, 'r': 220, 't': 120, 'b': 30},
    }
)
```

### Large Detailed Visualization

```python
fig = plot_hierarchical_heatmap(
    evolution_matrix=data,
    classification_df=taxonomy,
    title="Detailed Analysis",
    figure_kwargs={
        'cell_height_px': 24,
        'cell_width_px': 24,
        'trace_gap_px': 10,
        'title_font_size': 32,
        'y_tickfont_size': 12,
        'x_tickfont_size': 14,
    }
)
```

### Custom Color Schemes

```python
fig = plot_hierarchical_heatmap(
    evolution_matrix=data,
    classification_df=taxonomy,
    title="Custom Colors",
    colorscales=[
        'Viridis', 'Plasma', 'Inferno', 'Magma',
        'Cividis', 'Turbo', 'Hot', 'Cool'
    ]
)
```

## Integration Examples

### Dash Application

```python
import dash
from dash import dcc, html, Input, Output
from hierarchical_heatmap import get_figure_for_dash

app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("Interactive Hierarchical Heatmap"),
    dcc.Graph(id='heatmap')
])

@app.callback(
    Output('heatmap', 'figure'),
    Input('some-filter', 'value')
)
def update_heatmap(filter_value):
    # Load or filter your data
    evolution_matrix, classification_df = load_data()
    
    return get_figure_for_dash(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title=f"Filtered View: {filter_value}",
        macro_filter=filter_value
    )

if __name__ == '__main__':
    app.run_server(debug=True)
```

### Streamlit Application

```python
import streamlit as st
from hierarchical_heatmap import plot_hierarchical_heatmap

st.title("Hierarchical Heatmap Viewer")

# Load data
evolution_matrix, classification_df = load_data()

# Filters
macro_options = classification_df['macro'].unique().tolist()
selected_macros = st.multiselect("Select Macro Topics", macro_options)

# Generate
if st.button("Generate Heatmap"):
    fig = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Research Evolution",
        macro_filter=selected_macros if selected_macros else None,
        return_figure=True
    )
    st.plotly_chart(fig, use_container_width=True)
```

### Jupyter Notebook

```python
from hierarchical_heatmap import plot_hierarchical_heatmap

# Create and display inline
fig = plot_hierarchical_heatmap(
    evolution_matrix=data,
    classification_df=taxonomy,
    title="Interactive Analysis",
    return_figure=True
)

fig.show()  # Displays inline in Jupyter
```

## Data Format Requirements

### Evolution Matrix Format

The evolution matrix must be a pandas DataFrame:

- **Index**: Meso topic names (strings)
- **Columns**: Year labels (strings or integers)
- **Values**: Normalized scores in [0, 1] range

```python
# Example structure
#                     2015   2016   2017   2018   ...
# 1.1 Cardiology      0.45   0.52   0.61   0.68   ...
# 1.2 Neurology       0.32   0.38   0.41   0.47   ...
# 2.1 Quantum Physics 0.71   0.75   0.79   0.82   ...
```

### Classification Format

The classification DataFrame must have at least two columns:

- **macro_level column**: Macro (top-level) category names
- **meso_level column**: Meso (mid-level) category names

```python
# Example structure
#   macro                           meso
# 0 1 Clinical & Life Sciences      1.1 Cardiology
# 1 1 Clinical & Life Sciences      1.2 Neurology
# 2 2 Physical Sciences              2.1 Quantum Physics
# 3 2 Physical Sciences              2.2 Astrophysics
```

**Important Notes:**
- Each meso topic should map to exactly one macro topic
- Topics will be naturally sorted (handles numeric prefixes like "1.1", "10.2")
- Empty or NaN values are automatically filtered out

## Tips & Best Practices

### 1. Square Cells
For square cells (recommended), either:
- Set both `cell_height_px` and `cell_width_px` to the same value, OR
- Only set `cell_height_px` (width will match automatically)

### 2. Performance
- For large datasets (50+ macros, 100+ mesos), consider:
  - Using `filter_zero_rows=True`
  - Setting `hide_empty_macros=True`
  - Filtering data before passing to the function

### 3. Visual Balance
- **Compact** (10-20 years, 50-100 mesos): `cell_height_px=12-16`
- **Standard** (10-20 years, 20-50 mesos): `cell_height_px=16-20`
- **Detailed** (5-10 years, 10-30 mesos): `cell_height_px=20-24`

### 4. Margins
If labels are cut off:
- Increase `margin['r']` for macro labels on the right
- Increase `margin['l']` for meso labels on the left
- Increase `margin['t']` for title and year labels

### 5. Color Accessibility
For accessibility, consider:
- `'Blues'`, `'Greens'`, `'Purples'` (colorblind-friendly)
- Avoid `'Reds'` and `'Greens'` together
- Test with grayscale preview

## Troubleshooting

### Issue: Labels are cut off
**Solution**: Increase the relevant margin:
```python
figure_kwargs={'margin': {'l': 120, 'r': 280, 't': 150}}
```

### Issue: Cells are not square
**Solution**: Ensure equal cell dimensions:
```python
figure_kwargs={'cell_height_px': 18, 'cell_width_px': 18}
```

### Issue: "No macros selected after filtering"
**Solution**: Check your `macro_filter` list matches exactly the macro names in your classification_df

### Issue: "Column 'macro' not found"
**Solution**: Specify your column names explicitly:
```python
plot_hierarchical_heatmap(..., macro_level='your_macro_col', meso_level='your_meso_col')
```

### Issue: Figure is too tall/wide
**Solution**: Set size limits:
```python
figure_kwargs={'max_height_px': 8000, 'max_width_px': 3000}
```

## API Reference

### Main Functions

- `plot_hierarchical_heatmap()` - Main visualization function
- `get_figure_for_dash()` - Convenience wrapper for Dash apps
- `create_example_data()` - Generate sample data for testing

### Classes (Internal)

- `HierarchyMapper` - Maps meso→macro relationships
- `StackedHeatmapBuilder` - Constructs the Plotly figure

## License

This is free and unencumbered software released into the public domain.

## Contributing

This is a standalone package. Feel free to modify for your needs.

## Credits

Built with:
- [Plotly](https://plotly.com/) - Interactive visualizations
- [Pandas](https://pandas.pydata.org/) - Data manipulation
- [NumPy](https://numpy.org/) - Numerical operations