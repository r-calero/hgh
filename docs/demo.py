"""
Hierarchical Heatmap - Demonstration Script
============================================

Run with: python docs/demo.py [basic|filter|compact|colors|zeros|realistic|dash]
"""

import numpy as np
import pandas as pd

from hghm.viz.figure import plot_hierarchical_heatmap, create_example_data, get_figure_for_dash


def demo_basic():
    print("\n" + "=" * 70)
    print("DEMO 1: Basic Usage")
    print("=" * 70)

    evolution_matrix, classification_df = create_example_data()
    print(f"\nMatrix shape: {evolution_matrix.shape}")
    print(evolution_matrix.head())

    plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 1: Basic Hierarchical Heatmap",
        output_html="demo_1_basic.html",
    )
    print("saved: demo_1_basic.html")


def demo_filtering():
    print("\n" + "=" * 70)
    print("DEMO 2: Filtering Macro Topics")
    print("=" * 70)

    evolution_matrix, classification_df = create_example_data()
    macro_filter = ["1 Clinical Sciences", "2 Physics"]

    plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 2: Filtered View (Clinical & Physics Only)",
        macro_filter=macro_filter,
        output_html="demo_2_filtered.html",
    )
    print(f"saved: demo_2_filtered.html  (filter: {macro_filter})")


def demo_compact_style():
    print("\n" + "=" * 70)
    print("DEMO 3: Compact Style")
    print("=" * 70)

    years = [str(y) for y in range(2010, 2025)]
    mesos, macros = [], []
    for i in range(1, 6):
        for j in range(1, 8):
            mesos.append(f"{i}.{j} Topic {i}.{j}")
            macros.append(f"{i} Category {i}")

    np.random.seed(42)
    evolution_matrix = pd.DataFrame(
        np.random.rand(len(mesos), len(years)), index=mesos, columns=years
    )
    classification_df = pd.DataFrame({"macro": macros, "meso": mesos})

    plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 3: Compact Visualization (2010-2024)",
        figure_kwargs={
            "cell_height_px": 12,
            "cell_width_px": 12,
            "trace_gap_px": 4,
            "y_tickfont_size": 8,
            "x_tickfont_size": 9,
            "title_font_size": 20,
            "colorbar_thickness": 10,
            "margin": {"l": 85, "r": 220, "t": 110, "b": 30},
        },
        output_html="demo_3_compact.html",
    )
    print(f"saved: demo_3_compact.html  ({len(mesos)} meso topics)")


def demo_custom_colors():
    print("\n" + "=" * 70)
    print("DEMO 4: Custom Color Schemes")
    print("=" * 70)

    evolution_matrix, classification_df = create_example_data()
    custom_colors = ["Viridis", "Plasma", "Inferno", "Magma", "Cividis"]

    plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 4: Custom Color Schemes",
        colorscales=custom_colors,
        output_html="demo_4_colors.html",
    )
    print(f"saved: demo_4_colors.html  (colorscales: {custom_colors})")


def demo_zero_filtering():
    print("\n" + "=" * 70)
    print("DEMO 5: Zero Row Filtering")
    print("=" * 70)

    years = [str(y) for y in range(2015, 2025)]
    mesos = [
        "1.1 Active Topic A", "1.2 Zero Topic", "1.3 Active Topic B",
        "2.1 Active Topic C", "2.2 Another Zero", "2.3 Active Topic D",
    ]
    np.random.seed(42)
    data = np.random.rand(len(mesos), len(years))
    data[1, :] = 0.0
    data[4, :] = 0.0

    evolution_matrix = pd.DataFrame(data, index=mesos, columns=years)
    classification_df = pd.DataFrame({
        "macro": ["1 Category A"] * 3 + ["2 Category B"] * 3,
        "meso": mesos,
    })

    plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 5a: With Zero Rows",
        filter_zero_rows=False,
        output_html="demo_5a_with_zeros.html",
    )
    print("saved: demo_5a_with_zeros.html")

    plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 5b: Zero Rows Filtered",
        filter_zero_rows=True,
        output_html="demo_5b_no_zeros.html",
    )
    print("saved: demo_5b_no_zeros.html")


def demo_auto_orientation():
    print("\n" + "=" * 70)
    print("DEMO 6: Auto Label Orientation")
    print("=" * 70)

    years = [str(y) for y in range(2015, 2025)]
    mesos = [
        "1.1 Topic A", "1.2 Topic B", "1.3 Topic C",
        "2.1 Topic D",
        "3.1 Topic E", "3.2 Topic F", "3.3 Topic G", "3.4 Topic H",
    ]
    np.random.seed(42)
    data = np.random.rand(len(mesos), len(years))
    data[1, :] = 0.0  # will be filtered

    evolution_matrix = pd.DataFrame(data, index=mesos, columns=years)
    classification_df = pd.DataFrame({
        "macro": [
            "1 Category A", "1 Category A", "1 Category A",
            "2 Small Category",
            "3 Category B", "3 Category B", "3 Category B", "3 Category B",
        ],
        "meso": mesos,
    })

    # "auto" mode: label orientation is chosen per macro based on geometry
    plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 6: Auto Label Orientation",
        filter_zero_rows=True,
        output_html="demo_6_auto_orientation.html",
    )
    print("saved: demo_6_auto_orientation.html")
    print("  '2 Small Category' has 1 row -> horizontal label")
    print("  Other macros have enough rows -> vertical label")


def demo_dash_ready():
    print("\n" + "=" * 70)
    print("DEMO 7: Dash-Ready Figure")
    print("=" * 70)

    evolution_matrix, classification_df = create_example_data()
    fig = get_figure_for_dash(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Dash-Ready Heatmap",
    )
    print(f"figure type: {type(fig).__name__}")
    print("ready to use in: dcc.Graph(figure=fig)")


def run_all_demos():
    print("\n" + "=" * 70)
    print("HIERARCHICAL HEATMAP - DEMONSTRATION SUITE")
    print("=" * 70)

    demo_basic()
    demo_filtering()
    demo_compact_style()
    demo_custom_colors()
    demo_zero_filtering()
    demo_auto_orientation()
    demo_dash_ready()

    print("\n" + "=" * 70)
    print("ALL DEMOS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    import sys

    demos = {
        "basic": demo_basic,
        "filter": demo_filtering,
        "compact": demo_compact_style,
        "colors": demo_custom_colors,
        "zeros": demo_zero_filtering,
        "orientation": demo_auto_orientation,
        "dash": demo_dash_ready,
    }

    if len(sys.argv) > 1 and sys.argv[1] in demos:
        demos[sys.argv[1]]()
    else:
        run_all_demos()
