"""
Hierarchical Heatmap - Demonstration Script
============================================

This script demonstrates various use cases of the hierarchical_heatmap package.
Run with: python demo.py
"""

import numpy as np
import pandas as pd
from hierarchical_heatmap import plot_hierarchical_heatmap, create_example_data


def demo_basic():
    """Demo 1: Basic usage with example data"""
    print("\n" + "="*70)
    print("DEMO 1: Basic Usage")
    print("="*70)
    
    evolution_matrix, classification_df = create_example_data()
    
    print("\nEvolution Matrix:")
    print(evolution_matrix.head())
    print(f"\nShape: {evolution_matrix.shape}")
    
    print("\nClassification:")
    print(classification_df)
    
    fig = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 1: Basic Hierarchical Heatmap",
        output_html="demo_1_basic.html"
    )
    
    print("\n✓ Saved to: demo_1_basic.html")


def demo_filtering():
    """Demo 2: Filtering specific macros"""
    print("\n" + "="*70)
    print("DEMO 2: Filtering Macro Topics")
    print("="*70)
    
    evolution_matrix, classification_df = create_example_data()
    
    # Show only Clinical Sciences and Physics
    macro_filter = ["1 Clinical Sciences", "2 Physics"]
    
    fig = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 2: Filtered View (Clinical & Physics Only)",
        macro_filter=macro_filter,
        output_html="demo_2_filtered.html"
    )
    
    print(f"\n✓ Filtered to show only: {macro_filter}")
    print("✓ Saved to: demo_2_filtered.html")


def demo_compact_style():
    """Demo 3: Compact visualization style"""
    print("\n" + "="*70)
    print("DEMO 3: Compact Style (More Data, Less Space)")
    print("="*70)
    
    # Create more data for compact demo
    years = [str(y) for y in range(2010, 2025)]  # 15 years
    mesos = []
    macros = []
    
    for i in range(1, 6):
        for j in range(1, 8):
            mesos.append(f"{i}.{j} Topic {i}.{j}")
            macros.append(f"{i} Category {i}")
    
    np.random.seed(42)
    data = np.random.rand(len(mesos), len(years))
    evolution_matrix = pd.DataFrame(data, index=mesos, columns=years)
    
    classification_df = pd.DataFrame({
        "macro": macros,
        "meso": mesos
    })
    
    fig = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 3: Compact Visualization (2010-2024)",
        figure_kwargs={
            'cell_height_px': 12,
            'cell_width_px': 12,
            'trace_gap_px': 4,
            'y_tickfont_size': 8,
            'x_tickfont_size': 9,
            'title_font_size': 20,
            'colorbar_thickness': 10,
            'margin': {'l': 85, 'r': 220, 't': 110, 'b': 30},
        },
        output_html="demo_3_compact.html"
    )
    
    print(f"\n✓ Created compact view with {len(mesos)} meso topics")
    print("✓ Saved to: demo_3_compact.html")


def demo_custom_colors():
    """Demo 4: Custom colorscales"""
    print("\n" + "="*70)
    print("DEMO 4: Custom Color Schemes")
    print("="*70)
    
    evolution_matrix, classification_df = create_example_data()
    
    custom_colors = ['Viridis', 'Plasma', 'Inferno', 'Magma', 'Cividis']
    
    fig = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 4: Custom Color Schemes",
        colorscales=custom_colors,
        output_html="demo_4_colors.html"
    )
    
    print(f"\n✓ Used custom colorscales: {custom_colors}")
    print("✓ Saved to: demo_4_colors.html")


def demo_zero_filtering():
    """Demo 5: Zero row filtering"""
    print("\n" + "="*70)
    print("DEMO 5: Zero Row Filtering")
    print("="*70)
    
    # Create data with some zero rows
    years = [str(y) for y in range(2015, 2025)]
    mesos = [
        "1.1 Active Topic A", "1.2 Zero Topic", "1.3 Active Topic B",
        "2.1 Active Topic C", "2.2 Another Zero", "2.3 Active Topic D",
    ]
    
    np.random.seed(42)
    data = np.random.rand(len(mesos), len(years))
    
    # Make some rows all zeros
    data[1, :] = 0.0  # 1.2 Zero Topic
    data[4, :] = 0.0  # 2.2 Another Zero
    
    evolution_matrix = pd.DataFrame(data, index=mesos, columns=years)
    
    classification_df = pd.DataFrame({
        "macro": ["1 Category A", "1 Category A", "1 Category A",
                  "2 Category B", "2 Category B", "2 Category B"],
        "meso": mesos
    })
    
    print("\n--- With zero rows (filter_zero_rows=False) ---")
    fig1 = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 5a: With Zero Rows",
        filter_zero_rows=False,
        output_html="demo_5a_with_zeros.html"
    )
    print("✓ Saved to: demo_5a_with_zeros.html")
    
    print("\n--- Without zero rows (filter_zero_rows=True) ---")
    fig2 = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 5b: Zero Rows Filtered",
        filter_zero_rows=True,
        output_html="demo_5b_no_zeros.html"
    )
    print("✓ Saved to: demo_5b_no_zeros.html")


def demo_realistic_scenario():
    """Demo 6: Realistic research evolution scenario"""
    print("\n" + "="*70)
    print("DEMO 6: Realistic Research Evolution Scenario")
    print("="*70)
    
    # Simulate realistic research evolution patterns
    years = [str(y) for y in range(2015, 2025)]
    
    # Define topics with realistic evolution patterns
    topics_config = [
        # Clinical Sciences - growing
        ("1 Clinical & Life Sciences", "1.1 Immunology", "growing"),
        ("1 Clinical & Life Sciences", "1.2 Genomics", "exponential"),
        ("1 Clinical & Life Sciences", "1.3 Neuroscience", "steady"),
        ("1 Clinical & Life Sciences", "1.4 Oncology", "growing"),
        
        # Physics - stable
        ("2 Physical Sciences", "2.1 Quantum Computing", "exponential"),
        ("2.2 Physical Sciences", "2.2 Particle Physics", "declining"),
        ("2 Physical Sciences", "2.3 Astrophysics", "steady"),
        
        # Engineering - rapidly growing
        ("3 Engineering & Technology", "3.1 Machine Learning", "exponential"),
        ("3 Engineering & Technology", "3.2 Robotics", "growing"),
        ("3 Engineering & Technology", "3.3 IoT", "growing"),
        ("3 Engineering & Technology", "3.4 Cybersecurity", "exponential"),
        
        # Social Sciences - moderate growth
        ("4 Social Sciences", "4.1 Behavioral Economics", "growing"),
        ("4 Social Sciences", "4.2 Data Science", "exponential"),
        ("4 Social Sciences", "4.3 Urban Studies", "steady"),
    ]
    
    def generate_pattern(pattern_type, n_years):
        """Generate realistic temporal patterns"""
        t = np.linspace(0, 1, n_years)
        base = np.random.uniform(0.2, 0.4)
        noise = np.random.normal(0, 0.05, n_years)
        
        if pattern_type == "exponential":
            values = base + 0.6 * (np.exp(2 * t) - 1) / (np.exp(2) - 1)
        elif pattern_type == "growing":
            values = base + 0.4 * t
        elif pattern_type == "declining":
            values = base + 0.3 - 0.2 * t
        else:  # steady
            values = base + 0.3 + 0.05 * np.sin(2 * np.pi * t)
        
        values = np.clip(values + noise, 0, 1)
        return values
    
    # Generate data
    macros = []
    mesos = []
    data_rows = []
    
    for macro, meso, pattern in topics_config:
        macros.append(macro)
        mesos.append(meso)
        data_rows.append(generate_pattern(pattern, len(years)))
    
    evolution_matrix = pd.DataFrame(data_rows, index=mesos, columns=years)
    classification_df = pd.DataFrame({"macro": macros, "meso": mesos})
    
    fig = plot_hierarchical_heatmap(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Demo 6: Research Evolution Across Disciplines (2015-2024)",
        filter_zero_rows=True,
        figure_kwargs={
            'cell_height_px': 18,
            'trace_gap_px': 8,
            'title_font_size': 22,
        },
        output_html="demo_6_realistic.html"
    )
    
    print("\n✓ Created realistic research evolution visualization")
    print("✓ Patterns: exponential growth (AI, Genomics), steady, declining")
    print("✓ Saved to: demo_6_realistic.html")


def demo_dash_ready():
    """Demo 7: Dash-compatible figure"""
    print("\n" + "="*70)
    print("DEMO 7: Dash-Ready Figure (No HTML Output)")
    print("="*70)
    
    from hierarchical_heatmap import get_figure_for_dash
    
    evolution_matrix, classification_df = create_example_data()
    
    fig = get_figure_for_dash(
        evolution_matrix=evolution_matrix,
        classification_df=classification_df,
        title="Dash-Ready Heatmap"
    )
    
    print("\n✓ Created Plotly figure object (not saved to HTML)")
    print("✓ Ready to use in Dash with: dcc.Graph(figure=fig)")
    print(f"✓ Figure type: {type(fig)}")


def run_all_demos():
    """Run all demonstrations"""
    print("\n" + "="*70)
    print("HIERARCHICAL HEATMAP PACKAGE - DEMONSTRATION SUITE")
    print("="*70)
    print("\nThis will create several example visualizations...")
    print("Each demo will be saved as a separate HTML file.")
    
    try:
        demo_basic()
        demo_filtering()
        demo_compact_style()
        demo_custom_colors()
        demo_zero_filtering()
        demo_realistic_scenario()
        demo_dash_ready()
        
        print("\n" + "="*70)
        print("ALL DEMOS COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\nGenerated files:")
        print("  - demo_1_basic.html")
        print("  - demo_2_filtered.html")
        print("  - demo_3_compact.html")
        print("  - demo_4_colors.html")
        print("  - demo_5a_with_zeros.html")
        print("  - demo_5b_no_zeros.html")
        print("  - demo_6_realistic.html")
        print("\nOpen any HTML file in your browser to view the interactive visualization!")
        
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        demo_name = sys.argv[1].lower()
        demos = {
            'basic': demo_basic,
            'filter': demo_filtering,
            'compact': demo_compact_style,
            'colors': demo_custom_colors,
            'zeros': demo_zero_filtering,
            'realistic': demo_realistic_scenario,
            'dash': demo_dash_ready,
        }
        
        if demo_name in demos:
            demos[demo_name]()
        else:
            print(f"Unknown demo: {demo_name}")
            print(f"Available demos: {', '.join(demos.keys())}")
    else:
        run_all_demos()