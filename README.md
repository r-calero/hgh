# hgh - Hierarchical Grid Heatmap

Python package for building hierarchical evolution heatmaps from bibliometric data.
Designed for visualizing how thematic structures evolve across time at micro, meso,
and macro levels of a topic taxonomy.

## Installation

```bash
pip install hgh
```

Static image export (PDF, PNG, SVG) requires kaleido:

```bash
pip install hgh[export]
```

## Quick start

### Single workbook (Excel)

```python
from hgh.main import build_grid_heatmap

build_grid_heatmap(
    excel_path="workbook.xlsx",
    classification_csv="taxonomy.csv",
    measure="impact",
    normalization="coverage",
    out_html="output.html",
)
```

### Multi-unit comparison from CSV

```python
from hgh.main import build_multi_hgh

build_multi_hgh(
    source="multi_long.csv",
    taxonomy="taxonomy.csv",
    focal_units=["Unit A", "Unit B"],
    kinds=["production", "impact"],
    normalization="coverage",
    export={"html": "comparison.html", "pdf": True, "paper": "a4-landscape", "dpi": 300},
    show=False,
)
```

### Two-unit comparison with delta

```python
from hgh import MultipleCSVEvolutionWorkbook
from hgh.main import build_comparison_heatmap

mewb = MultipleCSVEvolutionWorkbook("multi_long.csv")

build_comparison_heatmap(
    left_source=mewb.get("Unit A"),
    right_source=mewb.get("Unit B"),
    taxonomy="taxonomy.csv",
    measure="impact",
    normalization="coverage",
    show_delta=True,
    export={"html": "delta.html", "png": True, "paper": "double-column", "dpi": 300},
    show=False,
)
```

### Direct workbook mode (no CSV intermediate)

```python
from hgh import EvolutionWorkbook
from hgh.main import build_multi_hgh

build_multi_hgh(
    source=[
        (EvolutionWorkbook("unit_a.xlsx"), "Unit A"),
        (EvolutionWorkbook("unit_b.xlsx"), "Unit B"),
    ],
    taxonomy="taxonomy.csv",
    kinds=["production", "impact"],
    normalization="hill",
    hill_q=1.0,
    export={"html": "output.html"},
)
```

## Data sources

### EvolutionWorkbook

Reads an Excel file with period sheets (`YYYY` for production, `YYYY_c` for impact).
Each sheet must have columns `topic`, `count`, `percent`.

```python
from hgh import EvolutionWorkbook

wb = EvolutionWorkbook("workbook.xlsx")
print(wb.periods("impact"))   # ['2010', '2011', ...]
```

Export to long-format CSV:

```python
wb.to_long_csv("output.csv", focal_unit="My Unit", fill_empty_years=True)
```

### CSVEvolutionWorkbook

Reads the long-format CSV produced by `to_long_csv()`.
Columns: `focal_unit` (optional), `year`, `event_type`, `topic`, `count`, `percent`.

```python
from hgh import CSVEvolutionWorkbook

wb = CSVEvolutionWorkbook("long.csv")
```

### MultipleCSVEvolutionWorkbook

Loads a multi-unit long-format CSV once and exposes per-unit workbook views.

```python
from hgh import MultipleCSVEvolutionWorkbook

mewb = MultipleCSVEvolutionWorkbook("multi_long.csv")
print(mewb.focal_units())       # ['Unit A', 'Unit B']

wb_a = mewb.get("Unit A")      # CSVEvolutionWorkbook
```

## Normalization modes

| Mode | Description |
|---|---|
| `coverage` | Active micro-topics / possible micro-topics under each meso |
| `hill` | Normalized Hill diversity number (order `hill_q`); q=1 equals Shannon |
| `max_row` | Each meso divided by its maximum across all periods |
| `period_max` | Each period divided by its maximum across all meso topics |
| `impacted_max_row` | Active micro-topics per period / max active in span |

`coverage` and `hill` require a taxonomy with at least three levels and
`target_level != leaf_level_in_data`.

## Taxonomy format

A CSV with one column per hierarchy level. The default level names are
`macro`, `meso`, `micro` - each row defines one leaf topic path.

```
macro,meso,micro
1 Clinical Sciences,1.1 Cardiology,1.1.4 Heart failure biomarkers
1 Clinical Sciences,1.1 Cardiology,1.1.7 Cardiac imaging
1 Clinical Sciences,1.2 Neurology,1.2.1 Stroke rehabilitation
```

## Export

All `build_*` functions accept an `export` dict:

```python
export={
    "html":         "figure.html",   # interactive
    "pdf":          True,            # same stem as html
    "png":          True,
    "svg":          "/path/to/fig.svg",
    "paper":        "a4-landscape",  # size preset
    "dpi":          300,
    "matrices_dir": "matrices/",     # export evolution matrices as CSV
}
```

Paper presets: `single-column`, `double-column`, `a4`, `a4-landscape`,
`a3`, `a3-landscape`, `letter`, `letter-landscape`.

Static formats require `pip install hgh[export]`.

## CLI

```bash
# Single workbook heatmap
hgh heneh --excel-path workbook.xlsx --taxonomy taxonomy.csv \
          --measure impact --normalization coverage --out-html output.html

# Side-by-side comparison
hgh heneh-compare --sources a.xlsx b.xlsx --labels "Unit A" "Unit B" \
                  --taxonomy taxonomy.csv --out-html comparison.html
```

## Use in notebooks and applications

### Jupyter

```python
from hgh import MultipleCSVEvolutionWorkbook
from hgh.main import build_comparison_heatmap

mewb = MultipleCSVEvolutionWorkbook("multi_long.csv")

fig = build_comparison_heatmap(
    left_source=mewb.get("Unit A"),
    right_source=mewb.get("Unit B"),
    taxonomy="taxonomy.csv",
    measure="impact",
    show_delta=True,
    show=False,
)
fig.show()
```

### Dash

```python
import dash
from dash import dcc, html, Input, Output
from hgh import EvolutionWorkbook
from hgh.io.hierarchy import HierarchyIndex
from hgh.viz.figure import plot_hierarchical_heatmap

wb = EvolutionWorkbook("workbook.xlsx")
hierarchy = HierarchyIndex.from_csv("taxonomy.csv")

app = dash.Dash(__name__)
app.layout = html.Div([
    dcc.Dropdown(
        id="normalization",
        options=["coverage", "hill", "max_row"],
        value="coverage",
    ),
    dcc.Graph(id="heatmap"),
])

@app.callback(Output("heatmap", "figure"), Input("normalization", "value"))
def update(normalization):
    import pandas as pd
    mat = wb.evolution_matrix(
        hierarchy=hierarchy,
        leaf_level_in_data="micro",
        target_level="meso",
        kind="impact",
        normalization_mode=normalization,
    )
    return plot_hierarchical_heatmap(
        evolution_matrix=mat,
        classification_df=pd.read_csv("taxonomy.csv"),
        title=f"Impact evolution ({normalization})",
        return_figure=True,
    )

if __name__ == "__main__":
    app.run(debug=True)
```

### Streamlit

```python
import streamlit as st
import pandas as pd
from hgh import EvolutionWorkbook
from hgh.io.hierarchy import HierarchyIndex
from hgh.viz.figure import plot_hierarchical_heatmap

@st.cache_resource
def load_data():
    wb = EvolutionWorkbook("workbook.xlsx")
    hierarchy = HierarchyIndex.from_csv("taxonomy.csv")
    taxonomy = pd.read_csv("taxonomy.csv")
    return wb, hierarchy, taxonomy

wb, hierarchy, taxonomy = load_data()

normalization = st.selectbox("Normalization", ["coverage", "hill", "max_row"])
kind = st.radio("Measure", ["impact", "production"], horizontal=True)

mat = wb.evolution_matrix(
    hierarchy=hierarchy,
    leaf_level_in_data="micro",
    target_level="meso",
    kind=kind,
    normalization_mode=normalization,
)

fig = plot_hierarchical_heatmap(
    evolution_matrix=mat,
    classification_df=taxonomy,
    title=f"{kind.title()} evolution ({normalization})",
    return_figure=True,
)
st.plotly_chart(fig, use_container_width=True)
```

## API reference

### High-level functions (`hgh.main`)

| Function | Description |
|---|---|
| `build_multi_hgh` | N-unit side-by-side HGHM from CSV or workbook list |
| `build_comparison_heatmap` | Two-unit comparison with optional delta panel |
| `build_grid_heatmap` | Single Excel workbook heatmap |
| `run_temporal_analysis` | Pivot years, adoption waves, trend detection |
| `run_persistence_analysis` | Core/emerging/declining/sporadic classification |
| `run_delta_analysis` | Cell-level delta and dominance between two matrices |

### Workbooks

| Class | Source |
|---|---|
| `EvolutionWorkbook` | Excel file (`.xlsx`) |
| `CSVEvolutionWorkbook` | Long-format CSV |
| `MultipleCSVEvolutionWorkbook` | Multi-unit long-format CSV |

### Analytics

| Class | Description |
|---|---|
| `TemporalDynamicsAnalyzer` | Pivot years, waves, growth rates |
| `PersistenceAnalyzer` | Topic persistence profiles and bands |
| `DeltaAnalyzer` | Delta matrix and dominance analysis |

## License

MIT
