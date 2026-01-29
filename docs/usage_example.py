"""
Example: Converting from the old multi-file system to the new single-file package

This example shows how to use hierarchical_heatmap.py as a replacement for the 
old system that used ghm.py, ewb.py, hir.py, and shmf.py together.
"""

import pandas as pd
import numpy as np
from hierarchical_heatmap import plot_hierarchical_heatmap


def example_with_your_data():
    """
    Example showing how to use the package with your actual data structure.
    
    This replaces the old workflow:
      1. Load Excel with EvolutionWorkbook (ewb.py)
      2. Load classification with HierarchyIndex (hir.py)
      3. Call build_grid_heatmap (ghm.py)
      4. Which internally uses StackedHeatmapFigure (shmf.py)
    
    New workflow:
      1. Load and normalize your evolution matrix yourself
      2. Load classification CSV
      3. Call plot_hierarchical_heatmap()
    """
    
    # STEP 1: Load your evolution matrix
    # ----------------------------------
    # In your old system, this came from EvolutionWorkbook.evolution_matrix()
    # Now you need to prepare this matrix yourself with normalized values [0,1]
    
    # Example: Load from Excel sheets (YYYY for production, YYYY_c for impact)
    # and normalize as needed (coverage, hill, max_row, etc.)
    
    # For this example, let's create sample data that mimics your structure
    years = [str(y) for y in range(2008, 2025)]
    
    # Your meso topics (from citation_topics_2024_lean.csv)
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
    
    # Simulate normalized evolution data (in your case, this would come from
    # your normalization process: coverage, hill, impacted_max_row, etc.)
    np.random.seed(42)
    normalized_data = np.random.rand(len(mesos), len(years))
    
    evolution_matrix = pd.DataFrame(
        normalized_data,
        index=mesos,
        columns=years
    )
    
    print("Evolution Matrix (normalized values):")
    print(evolution_matrix.head())
    print(f"Shape: {evolution_matrix.shape}\n")
    
    
    # STEP 2: Load classification
    # ---------------------------
    # Your citation_topics_2024_lean.csv
    
    classification_df = pd.DataFrame({
        'macro': [
            '1 Clinical & Life Sciences',
            '1 Clinical & Life Sciences',
            '1 Clinical & Life Sciences',
            '1 Clinical & Life Sciences',
            '4 Electrical Engineering, Electronics & Computer Science',
            '4 Electrical Engineering, Electronics & Computer Science',
            '4 Electrical Engineering, Electronics & Computer Science',
            '6 Social Sciences',
            '6 Social Sciences',
            '6 Social Sciences',
        ],
        'meso': mesos
    })
    
    print("Classification:")
    print(classification_df)
    print()
    
    
    # STEP 3: Create visualization
    # ----------------------------
    # This replaces your old build_grid_heatmap() call
    
    fig = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Research Impact Evolution (2008-2024) | Coverage Normalization",
        
        # Hierarchy levels (match your CSV columns)
        macro_level='macro',
        meso_level='meso',
        
        # Filter to specific macros (like your macro_filter parameter)
        macro_filter=[
            "1 Clinical & Life Sciences",
            "4 Electrical Engineering, Electronics & Computer Science",
            "6 Social Sciences"
        ],
        
        # Visual customization (like your figure_overrides)
        figure_kwargs={
            'cell_height_px': 14,
            'cell_width_px': 14,  # square cells
            'trace_gap_px': 4,
            'y_ticklabel_standoff': 4,
            'title_font_size': 16,
            'x_tickfont_size': 10,
            'y_tickfont_size': 9,
            'colorbar_thickness': 10,
            'margin': {'l': 85, 'r': 230, 't': 120, 'b': 30},
        },
        
        # Output
        output_html='example_output.html',
        auto_open=False
    )
    
    print("✓ Visualization created and saved to: example_output.html")
    return fig


def migrate_from_old_system():
    """
    Guide for migrating from the old multi-file system.
    
    OLD SYSTEM WORKFLOW:
    --------------------
    from ghm import build_grid_heatmap
    
    outs = build_grid_heatmap(
        excel_path="c3.xlsx",
        classification_csv="citation_topics_2024_lean.csv",
        out_html="c3_ct.html",
        measure="impact",
        normalization="coverage",
        macro_filter=["1 Clinical & Life Sciences", ...],
        figure_overrides=dict(...),
    )
    
    
    NEW SYSTEM WORKFLOW:
    --------------------
    from hierarchical_heatmap import plot_hierarchical_heatmap
    import pandas as pd
    
    # 1. You now handle loading and normalizing the data yourself
    #    (gives you more control and transparency)
    
    # Load your Excel and normalize
    evolution_matrix = load_and_normalize_your_excel(
        excel_path="c3.xlsx",
        normalization="coverage"
    )
    
    # Load classification
    classification_df = pd.read_csv("citation_topics_2024_lean.csv")
    
    # 2. Create visualization
    fig = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Your Title",
        macro_filter=["1 Clinical & Life Sciences", ...],
        figure_kwargs=dict(...),
        output_html="c3_ct.html"
    )
    
    
    ADVANTAGES OF NEW SYSTEM:
    -------------------------
    1. Single file - easier to integrate and maintain
    2. Clearer separation: you control normalization, package handles viz
    3. More flexible - works with any normalized data source
    4. Easier to integrate into Dash/Streamlit/Jupyter
    5. Better documented with type hints
    """
    pass


def complete_pipeline_example():
    """
    Complete example showing data loading, normalization, and visualization.
    """
    
    print("="*70)
    print("COMPLETE PIPELINE EXAMPLE")
    print("="*70)
    print()
    
    # Simulate loading from your Excel structure
    # In reality, you'd use pandas.read_excel() and process each sheet
    
    # Example: Load production data for 2020-2024
    years = ['2020', '2021', '2022', '2023', '2024']
    
    # Your topics and their raw counts
    raw_data = {
        '1.1 Genomics': [120, 145, 168, 195, 220],
        '1.2 Neuroscience': [89, 95, 102, 108, 115],
        '1.3 Immunology': [156, 178, 201, 225, 248],
        '2.1 AI & Machine Learning': [201, 289, 398, 521, 678],
        '2.2 Quantum Computing': [34, 45, 61, 78, 98],
        '3.1 Economics': [78, 82, 85, 89, 92],
        '3.2 Political Science': [45, 48, 51, 53, 56],
    }
    
    # Create DataFrame
    raw_df = pd.DataFrame(raw_data, index=years).T
    
    print("Raw counts:")
    print(raw_df)
    print()
    
    # NORMALIZATION - Your choice of method
    # Option 1: Max row normalization (each topic normalized to its own max)
    normalized_df = raw_df.div(raw_df.max(axis=1), axis=0)
    
    print("Normalized (max_row):")
    print(normalized_df.round(3))
    print()
    
    # Classification
    classification = pd.DataFrame({
        'macro': [
            '1 Life Sciences', '1 Life Sciences', '1 Life Sciences',
            '2 Engineering & CS', '2 Engineering & CS',
            '3 Social Sciences', '3 Social Sciences',
        ],
        'meso': list(raw_data.keys())
    })
    
    # Visualize
    fig = plot_hierarchical_heatmap(
        evolution_matrix=normalized_df,
        classification_df=classification,
        title="Research Production Evolution (2020-2024)",
        years=years,
        output_html='complete_example.html'
    )
    
    print("✓ Complete example saved to: complete_example.html")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("HIERARCHICAL HEATMAP - USAGE EXAMPLES")
    print("="*70)
    print()
    
    print("Running example with simulated data structure...")
    example_with_your_data()
    
    print("\n" + "-"*70)
    print("\nRunning complete pipeline example...")
    complete_pipeline_example()
    
    print("\n" + "="*70)
    print("EXAMPLES COMPLETED")
    print("="*70)
    print("\nFiles created:")
    print("  - example_output.html")
    print("  - complete_example.html")
    print("\nSee migrate_from_old_system() docstring for migration guide.")