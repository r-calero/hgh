#!/usr/bin/env python3
"""
Script 1: Delta Analysis
========================

Computes cell-by-cell differences between two Citation Topics.

Outputs:
- delta_matrix.csv: CT1 - CT2 values for each meso×period
- dominance_matrix.csv: Who leads each cell (1=CT1, -1=CT2, 0=tie)
- dominance_by_macro.csv: Aggregated dominance by macro area
- top_differences.csv: Largest differences ranked
- delta_heatmap.html: Interactive visualization

Usage:
------
    python 01_delta_analysis.py \\
        --ct1 cognitive_systems.csv \\
        --ct2 clustering_algorithms.csv \\
        --taxonomy citation_topics.csv \\
        --output delta_results/
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go


# ═══════════════════════════════════════════════════════════════════════════
# DELTA ANALYSIS CLASS
# ═══════════════════════════════════════════════════════════════════════════

class DeltaAnalyzer:
    """Analyzes differences between two CT evolution matrices."""
    
    def __init__(
        self,
        ct1: pd.DataFrame,
        ct2: pd.DataFrame,
        ct1_label: str = "CT1",
        ct2_label: str = "CT2",
        tie_threshold: float = 0.01,
    ):
        # Align matrices
        common_index = ct1.index.intersection(ct2.index)
        common_cols = ct1.columns.intersection(ct2.columns)
        
        self.ct1 = ct1.reindex(index=common_index, columns=common_cols).fillna(0.0)
        self.ct2 = ct2.reindex(index=common_index, columns=common_cols).fillna(0.0)
        self.ct1_label = ct1_label
        self.ct2_label = ct2_label
        self.tie_threshold = tie_threshold
        
        # Compute delta
        self.delta = self.ct1 - self.ct2
        
        # Compute dominance
        self.dominance = pd.DataFrame(0, index=self.delta.index, columns=self.delta.columns)
        self.dominance[self.delta > tie_threshold] = 1
        self.dominance[self.delta < -tie_threshold] = -1
    
    def summary_stats(self) -> dict:
        """Get summary statistics."""
        ct1_leads = int((self.dominance == 1).sum().sum())
        ct2_leads = int((self.dominance == -1).sum().sum())
        ties = int((self.dominance == 0).sum().sum())
        total = ct1_leads + ct2_leads + ties
        
        return {
            "total_cells": total,
            "ct1_leads": ct1_leads,
            "ct2_leads": ct2_leads,
            "ties": ties,
            "ct1_leads_pct": 100 * ct1_leads / max(total, 1),
            "ct2_leads_pct": 100 * ct2_leads / max(total, 1),
            "mean_delta": float(self.delta.values.mean()),
            "std_delta": float(self.delta.values.std()),
            "max_ct1_advantage": float(self.delta.values.max()),
            "max_ct2_advantage": float(-self.delta.values.min()),
        }
    
    def dominance_by_period(self) -> pd.DataFrame:
        """Aggregate dominance by period."""
        records = []
        for col in self.delta.columns:
            dom_col = self.dominance[col]
            records.append({
                "period": col,
                "ct1_leads": int((dom_col == 1).sum()),
                "ct2_leads": int((dom_col == -1).sum()),
                "ties": int((dom_col == 0).sum()),
                "mean_delta": float(self.delta[col].mean()),
            })
        return pd.DataFrame(records)
    
    def dominance_by_meso(self) -> pd.DataFrame:
        """Aggregate dominance by meso topic."""
        records = []
        for meso in self.delta.index:
            dom_row = self.dominance.loc[meso]
            records.append({
                "meso": meso,
                "ct1_leads": int((dom_row == 1).sum()),
                "ct2_leads": int((dom_row == -1).sum()),
                "ties": int((dom_row == 0).sum()),
                "mean_delta": float(self.delta.loc[meso].mean()),
                "ct1_mean": float(self.ct1.loc[meso].mean()),
                "ct2_mean": float(self.ct2.loc[meso].mean()),
            })
        return pd.DataFrame(records).sort_values("mean_delta", ascending=False)
    
    def dominance_by_macro(
        self,
        taxonomy: pd.DataFrame,
        macro_col: str = "macro",
        meso_col: str = "meso",
    ) -> pd.DataFrame:
        """Aggregate dominance by macro area."""
        # Build mapping
        meso_to_macro = dict(zip(
            taxonomy[meso_col].astype(str).str.strip(),
            taxonomy[macro_col].astype(str).str.strip()
        ))
        
        # Aggregate
        macro_stats = {}
        for meso in self.delta.index:
            macro = meso_to_macro.get(str(meso))
            if not macro:
                continue
            
            if macro not in macro_stats:
                macro_stats[macro] = {
                    "ct1_leads": 0, "ct2_leads": 0, "ties": 0,
                    "delta_sum": 0, "cell_count": 0
                }
            
            dom_row = self.dominance.loc[meso]
            macro_stats[macro]["ct1_leads"] += int((dom_row == 1).sum())
            macro_stats[macro]["ct2_leads"] += int((dom_row == -1).sum())
            macro_stats[macro]["ties"] += int((dom_row == 0).sum())
            macro_stats[macro]["delta_sum"] += float(self.delta.loc[meso].sum())
            macro_stats[macro]["cell_count"] += len(self.delta.columns)
        
        records = []
        for macro, stats in macro_stats.items():
            n = max(stats["cell_count"], 1)
            records.append({
                "macro": macro,
                "ct1_leads": stats["ct1_leads"],
                "ct2_leads": stats["ct2_leads"],
                "ties": stats["ties"],
                "mean_delta": stats["delta_sum"] / n,
                "dominance_ratio": stats["ct1_leads"] / max(stats["ct2_leads"], 1),
            })
        
        return pd.DataFrame(records).sort_values("mean_delta", ascending=False)
    
    def top_differences(self, n: int = 50, direction: str = "absolute") -> pd.DataFrame:
        """Get top N cells with largest differences."""
        records = []
        for meso in self.delta.index:
            for period in self.delta.columns:
                records.append({
                    "meso": meso,
                    "period": period,
                    "ct1_value": float(self.ct1.loc[meso, period]),
                    "ct2_value": float(self.ct2.loc[meso, period]),
                    "delta": float(self.delta.loc[meso, period]),
                    "abs_delta": abs(float(self.delta.loc[meso, period])),
                })
        
        df = pd.DataFrame(records)
        
        if direction == "ct1":
            df = df.sort_values("delta", ascending=False)
        elif direction == "ct2":
            df = df.sort_values("delta", ascending=True)
        else:
            df = df.sort_values("abs_delta", ascending=False)
        
        return df.head(n).reset_index(drop=True)
    
    def to_long_format(self) -> pd.DataFrame:
        """Convert to long format for further analysis."""
        records = []
        for meso in self.delta.index:
            for period in self.delta.columns:
                records.append({
                    "meso": meso,
                    "period": period,
                    "ct1": float(self.ct1.loc[meso, period]),
                    "ct2": float(self.ct2.loc[meso, period]),
                    "delta": float(self.delta.loc[meso, period]),
                    "dominance": int(self.dominance.loc[meso, period]),
                })
        return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════

DIVERGING_COLORSCALE = [
    [0.0, "#d73027"],
    [0.25, "#fc8d59"],
    [0.45, "#fee08b"],
    [0.5, "#ffffbf"],
    [0.55, "#d9ef8b"],
    [0.75, "#91cf60"],
    [1.0, "#1a9850"],
]


def plot_delta_heatmap(
    delta_matrix: pd.DataFrame,
    ct1_label: str,
    ct2_label: str,
    output_path: Path,
    title: str = None,
):
    """Create interactive delta heatmap."""
    if title is None:
        title = f"Delta Heatmap: {ct1_label} - {ct2_label}"
    
    n_rows = len(delta_matrix.index)
    height = max(400, min(50 + n_rows * 18, 3000))
    
    fig = go.Figure(data=go.Heatmap(
        z=delta_matrix.values,
        x=[str(c) for c in delta_matrix.columns],
        y=[str(r) for r in delta_matrix.index],
        colorscale=DIVERGING_COLORSCALE,
        zmin=-1,
        zmax=1,
        colorbar=dict(
            title=f"Δ ({ct1_label} - {ct2_label})",
            tickvals=[-1, -0.5, 0, 0.5, 1],
            ticktext=[f"{ct2_label} +1", "-0.5", "0", "+0.5", f"{ct1_label} +1"],
        ),
        hovertemplate="<b>%{y}</b><br><b>%{x}</b><br>Delta: %{z:.3f}<extra></extra>",
    ))
    
    fig.update_layout(
        title=dict(text=title, x=0.5),
        xaxis=dict(title="Period", tickangle=45, side="top"),
        yaxis=dict(title="Meso Topic", autorange="reversed"),
        height=height,
        width=1000,
        margin=dict(l=200, r=100, t=100, b=50),
    )
    
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig


def plot_dominance_map(
    dominance_matrix: pd.DataFrame,
    ct1_label: str,
    ct2_label: str,
    output_path: Path,
):
    """Create dominance map (categorical)."""
    n_rows = len(dominance_matrix.index)
    height = max(400, min(50 + n_rows * 18, 3000))
    
    # Normalize: -1,0,1 -> 0,0.5,1
    z_normalized = (dominance_matrix.values + 1) / 2
    
    colorscale = [
        [0.0, "#e41a1c"],
        [0.5, "#f0f0f0"],
        [1.0, "#4daf4a"],
    ]
    
    fig = go.Figure(data=go.Heatmap(
        z=z_normalized,
        x=[str(c) for c in dominance_matrix.columns],
        y=[str(r) for r in dominance_matrix.index],
        colorscale=colorscale,
        zmin=0,
        zmax=1,
        colorbar=dict(
            title="Dominance",
            tickvals=[0, 0.5, 1],
            ticktext=[ct2_label, "Tie", ct1_label],
        ),
        hovertemplate="<b>%{y}</b><br><b>%{x}</b><extra></extra>",
    ))
    
    fig.update_layout(
        title=dict(text=f"Dominance Map: {ct1_label} vs {ct2_label}", x=0.5),
        xaxis=dict(title="Period", tickangle=45, side="top"),
        yaxis=dict(title="Meso Topic", autorange="reversed"),
        height=height,
        width=1000,
        margin=dict(l=200, r=100, t=100, b=50),
    )
    
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Delta Analysis between two CTs")
    parser.add_argument("--ct1", required=True, help="Path to CT1 matrix CSV")
    parser.add_argument("--ct2", required=True, help="Path to CT2 matrix CSV")
    parser.add_argument("--ct1-label", default="CT1", help="Label for CT1")
    parser.add_argument("--ct2-label", default="CT2", help="Label for CT2")
    parser.add_argument("--taxonomy", help="Path to taxonomy CSV (for macro analysis)")
    parser.add_argument("--macro-col", default="macro", help="Macro column name")
    parser.add_argument("--meso-col", default="meso", help="Meso column name")
    parser.add_argument("--output", default="delta_results", help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.01, help="Tie threshold")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("DELTA ANALYSIS")
    print("=" * 70)
    
    # Load data
    print(f"\nLoading {args.ct1}...")
    ct1 = pd.read_csv(args.ct1, index_col=0)
    print(f"  Shape: {ct1.shape}")
    
    print(f"\nLoading {args.ct2}...")
    ct2 = pd.read_csv(args.ct2, index_col=0)
    print(f"  Shape: {ct2.shape}")
    
    # Run analysis
    print("\nComputing delta analysis...")
    analyzer = DeltaAnalyzer(
        ct1, ct2,
        ct1_label=args.ct1_label,
        ct2_label=args.ct2_label,
        tie_threshold=args.threshold,
    )
    
    # Summary
    stats = analyzer.summary_stats()
    print(f"\n{'─' * 40}")
    print("SUMMARY")
    print(f"{'─' * 40}")
    print(f"  Total cells: {stats['total_cells']:,}")
    print(f"  {args.ct1_label} leads: {stats['ct1_leads']:,} ({stats['ct1_leads_pct']:.1f}%)")
    print(f"  {args.ct2_label} leads: {stats['ct2_leads']:,} ({stats['ct2_leads_pct']:.1f}%)")
    print(f"  Ties: {stats['ties']:,}")
    print(f"  Mean delta: {stats['mean_delta']:+.4f}")
    print(f"  Max {args.ct1_label} advantage: {stats['max_ct1_advantage']:+.4f}")
    print(f"  Max {args.ct2_label} advantage: {stats['max_ct2_advantage']:+.4f}")
    
    # Save outputs
    print(f"\n{'─' * 40}")
    print("SAVING OUTPUTS")
    print(f"{'─' * 40}")
    
    # Delta matrix
    path = output_dir / "delta_matrix.csv"
    analyzer.delta.to_csv(path)
    print(f"  ✓ {path}")
    
    # Dominance matrix
    path = output_dir / "dominance_matrix.csv"
    analyzer.dominance.to_csv(path)
    print(f"  ✓ {path}")
    
    # By period
    path = output_dir / "dominance_by_period.csv"
    analyzer.dominance_by_period().to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # By meso
    path = output_dir / "dominance_by_meso.csv"
    analyzer.dominance_by_meso().to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # By macro (if taxonomy provided)
    if args.taxonomy:
        taxonomy = pd.read_csv(args.taxonomy)
        path = output_dir / "dominance_by_macro.csv"
        analyzer.dominance_by_macro(
            taxonomy, args.macro_col, args.meso_col
        ).to_csv(path, index=False)
        print(f"  ✓ {path}")
    
    # Top differences
    path = output_dir / "top_differences.csv"
    analyzer.top_differences(100).to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Long format
    path = output_dir / "comparison_long.csv"
    analyzer.to_long_format().to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Visualizations
    print(f"\n{'─' * 40}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'─' * 40}")
    
    path = output_dir / "delta_heatmap.html"
    plot_delta_heatmap(analyzer.delta, args.ct1_label, args.ct2_label, path)
    print(f"  ✓ {path}")
    
    path = output_dir / "dominance_map.html"
    plot_dominance_map(analyzer.dominance, args.ct1_label, args.ct2_label, path)
    print(f"  ✓ {path}")
    
    print(f"\n{'=' * 70}")
    print("DELTA ANALYSIS COMPLETE")
    print(f"{'=' * 70}")
    print(f"\nAll outputs saved to: {output_dir.absolute()}/")


if __name__ == "__main__":
    main()