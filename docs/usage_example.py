"""
Hierarchical Heatmap - Usage Examples
======================================

Shows how to use the hghm package end-to-end:
  1. Load an Excel workbook with EvolutionWorkbook
  2. Load a taxonomy with HierarchyIndex
  3. Build an evolution matrix
  4. Visualize with plot_hierarchical_heatmap
"""

import pandas as pd
import numpy as np

from hghm import EvolutionWorkbook, HierarchyIndex
from hghm.viz.figure import plot_hierarchical_heatmap


def example_with_simulated_data():
    """End-to-end example using simulated data (no files required)."""

    years = [str(y) for y in range(2008, 2025)]

    mesos = [
        "1.01 Mathematics",
        "1.02 Computer Science",
        "1.03 Engineering",
        "1.04 Physics & Astronomy",
        "4.01 Clinical Medicine",
        "4.02 Health Sciences",
        "4.03 Biomedical Research",
        "6.01 Psychology",
        "6.02 Economics & Business",
        "6.03 Sociology",
    ]

    np.random.seed(42)
    normalized_data = np.random.rand(len(mesos), len(years))

    evolution_matrix = pd.DataFrame(normalized_data, index=mesos, columns=years)

    print("Evolution matrix (normalized values):")
    print(evolution_matrix.head())
    print(f"Shape: {evolution_matrix.shape}\n")

    classification_df = pd.DataFrame({
        "macro": [
            "1 Clinical & Life Sciences",
            "1 Clinical & Life Sciences",
            "1 Clinical & Life Sciences",
            "1 Clinical & Life Sciences",
            "4 Electrical Engineering, Electronics & Computer Science",
            "4 Electrical Engineering, Electronics & Computer Science",
            "4 Electrical Engineering, Electronics & Computer Science",
            "6 Social Sciences",
            "6 Social Sciences",
            "6 Social Sciences",
        ],
        "meso": mesos,
    })

    fig = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Research Impact Evolution (2008-2024) | Coverage Normalization",
        macro_filter=[
            "1 Clinical & Life Sciences",
            "4 Electrical Engineering, Electronics & Computer Science",
            "6 Social Sciences",
        ],
        figure_kwargs={
            "cell_height_px": 14,
            "cell_width_px": 14,
            "trace_gap_px": 4,
            "title_font_size": 16,
            "x_tickfont_size": 10,
            "y_tickfont_size": 9,
            "colorbar_thickness": 10,
            "margin": {"l": 85, "r": 230, "t": 120, "b": 30},
        },
        output_html="example_output.html",
        auto_open=False,
    )

    print("saved: example_output.html")
    return fig


def complete_pipeline_example():
    """Complete example: raw counts -> normalize -> visualize."""

    print("=" * 70)
    print("COMPLETE PIPELINE EXAMPLE")
    print("=" * 70)
    print()

    years = ["2020", "2021", "2022", "2023", "2024"]

    raw_data = {
        "1.1 Genomics":             [120, 145, 168, 195, 220],
        "1.2 Neuroscience":         [89, 95, 102, 108, 115],
        "1.3 Immunology":           [156, 178, 201, 225, 248],
        "2.1 AI & Machine Learning":[201, 289, 398, 521, 678],
        "2.2 Quantum Computing":    [34, 45, 61, 78, 98],
        "3.1 Economics":            [78, 82, 85, 89, 92],
        "3.2 Political Science":    [45, 48, 51, 53, 56],
    }

    raw_df = pd.DataFrame(raw_data, index=years).T

    print("Raw counts:")
    print(raw_df)
    print()

    normalized_df = raw_df.div(raw_df.max(axis=1), axis=0)

    print("Normalized (max row):")
    print(normalized_df.round(3))
    print()

    classification = pd.DataFrame({
        "macro": [
            "1 Life Sciences", "1 Life Sciences", "1 Life Sciences",
            "2 Engineering & CS", "2 Engineering & CS",
            "3 Social Sciences", "3 Social Sciences",
        ],
        "meso": list(raw_data.keys()),
    })

    fig = plot_hierarchical_heatmap(
        evolution_matrix=normalized_df,
        classification_df=classification,
        title="Research Production Evolution (2020-2024)",
        output_html="complete_example.html",
    )

    print("saved: complete_example.html")
    return fig


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("HIERARCHICAL HEATMAP - USAGE EXAMPLES")
    print("=" * 70)
    print()

    print("Running example with simulated data...")
    example_with_simulated_data()

    print("\n" + "-" * 70)
    print("\nRunning complete pipeline example...")
    complete_pipeline_example()

    print("\n" + "=" * 70)
    print("EXAMPLES COMPLETED")
    print("=" * 70)
    print("\nFiles created:")
    print("  - example_output.html")
    print("  - complete_example.html")
