#!/usr/bin/env python3
"""
Script 3: Temporal Dynamics Analysis
====================================

Analyzes temporal patterns in CT evolution.

Detects:
- Pivot years: Moments of rapid expansion or contraction
- Adoption waves: Clusters of new topic entries
- Growth/decline trends: Linear trajectory per meso topic

Outputs:
- pivot_years.csv: Analysis of each period
- adoption_waves.csv: Detected waves of adoption
- trends.csv: Linear trend analysis per meso
- activity_timeline.csv: Activity statistics by period
- pivot_years.html: Interactive timeline visualization

Usage:
------
    python 03_temporal_analysis.py \\
        --matrix clustering_algorithms.csv \\
        --label "Clustering Algorithms" \\
        --output temporal_results/
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats


# ═══════════════════════════════════════════════════════════════════════════
# TEMPORAL DYNAMICS ANALYZER
# ═══════════════════════════════════════════════════════════════════════════

class TemporalDynamicsAnalyzer:
    """Analyzes temporal dynamics in a CT evolution matrix."""
    
    def __init__(
        self,
        matrix: pd.DataFrame,
        ct_label: str = "CT",
        active_threshold: float = 0.05,
        pivot_threshold_pct: float = 20.0,
        wave_min_entries: int = 3,
    ):
        self.matrix = matrix.copy()
        self.ct_label = ct_label
        self.active_threshold = active_threshold
        self.pivot_threshold_pct = pivot_threshold_pct
        self.wave_min_entries = wave_min_entries
        
        self.meso_topics = list(matrix.index)
        self.periods = list(matrix.columns)
    
    def activity_timeline(self) -> pd.DataFrame:
        """Compute activity statistics by period."""
        active = self.matrix >= self.active_threshold
        
        records = []
        for col in self.periods:
            active_mask = active[col]
            records.append({
                "period": col,
                "active_count": int(active_mask.sum()),
                "mean_coverage": float(self.matrix[col].mean()),
                "max_coverage": float(self.matrix[col].max()),
                "total_coverage": float(self.matrix[col].sum()),
            })
        
        return pd.DataFrame(records)
    
    def detect_pivot_years(self) -> pd.DataFrame:
        """Detect pivot years (rapid expansion/contraction)."""
        active = self.matrix >= self.active_threshold
        
        records = []
        prev_active_set: Optional[set] = None
        prev_count: Optional[int] = None
        prev_mean: Optional[float] = None
        
        for period in self.periods:
            active_mask = active[period]
            current_active_set = set(self.matrix.index[active_mask])
            current_count = int(active_mask.sum())
            current_mean = float(self.matrix[period].mean())
            
            if prev_count is not None:
                activity_change = current_count - prev_count
                if prev_count > 0:
                    activity_change_pct = 100 * activity_change / prev_count
                else:
                    activity_change_pct = 100.0 if activity_change > 0 else 0.0
                
                coverage_change = current_mean - prev_mean
                new_entries = len(current_active_set - prev_active_set)
                exits = len(prev_active_set - current_active_set)
            else:
                activity_change = 0
                activity_change_pct = 0.0
                coverage_change = 0.0
                new_entries = current_count
                exits = 0
            
            is_pivot = abs(activity_change_pct) >= self.pivot_threshold_pct
            pivot_type = None
            if is_pivot:
                pivot_type = "expansion" if activity_change > 0 else "contraction"
            
            records.append({
                "period": period,
                "active_count": current_count,
                "activity_change": activity_change,
                "activity_change_pct": activity_change_pct,
                "mean_coverage": current_mean,
                "coverage_change": coverage_change,
                "new_entries": new_entries,
                "exits": exits,
                "is_pivot": is_pivot,
                "pivot_type": pivot_type,
            })
            
            prev_active_set = current_active_set
            prev_count = current_count
            prev_mean = current_mean
        
        return pd.DataFrame(records)
    
    def detect_adoption_waves(self) -> pd.DataFrame:
        """Detect waves of adoption (clusters of new entries)."""
        pivots = self.detect_pivot_years()
        
        # Track first appearance
        first_appearance: Dict[str, str] = {}
        active = self.matrix >= self.active_threshold
        prev_active_set: set = set()
        
        for period in self.periods:
            active_mask = active[period]
            current_active_set = set(self.matrix.index[active_mask])
            
            for meso in current_active_set - prev_active_set:
                if meso not in first_appearance:
                    first_appearance[meso] = period
            
            prev_active_set = current_active_set
        
        # Group into waves
        waves = []
        current_wave_periods: List[str] = []
        current_wave_mesos: List[str] = []
        wave_id = 0
        
        for _, pr in pivots.iterrows():
            if pr["new_entries"] >= self.wave_min_entries:
                current_wave_periods.append(pr["period"])
                
                for meso, first_per in first_appearance.items():
                    if first_per == pr["period"]:
                        current_wave_mesos.append(meso)
            
            elif current_wave_periods:
                if len(current_wave_mesos) >= self.wave_min_entries:
                    wave_id += 1
                    
                    wave_pivots = pivots[pivots["period"].isin(current_wave_periods)]
                    peak_idx = wave_pivots["new_entries"].idxmax()
                    peak_period = wave_pivots.loc[peak_idx, "period"]
                    peak_entries = int(wave_pivots.loc[peak_idx, "new_entries"])
                    
                    waves.append({
                        "wave_id": wave_id,
                        "start_period": current_wave_periods[0],
                        "end_period": current_wave_periods[-1],
                        "duration": len(current_wave_periods),
                        "mesos_affected": len(current_wave_mesos),
                        "peak_period": peak_period,
                        "peak_new_entries": peak_entries,
                        "cumulative_entries": len(current_wave_mesos),
                    })
                
                current_wave_periods = []
                current_wave_mesos = []
        
        # Handle trailing wave
        if current_wave_periods and len(current_wave_mesos) >= self.wave_min_entries:
            wave_id += 1
            wave_pivots = pivots[pivots["period"].isin(current_wave_periods)]
            peak_idx = wave_pivots["new_entries"].idxmax()
            peak_period = wave_pivots.loc[peak_idx, "period"]
            peak_entries = int(wave_pivots.loc[peak_idx, "new_entries"])
            
            waves.append({
                "wave_id": wave_id,
                "start_period": current_wave_periods[0],
                "end_period": current_wave_periods[-1],
                "duration": len(current_wave_periods),
                "mesos_affected": len(current_wave_mesos),
                "peak_period": peak_period,
                "peak_new_entries": peak_entries,
                "cumulative_entries": len(current_wave_mesos),
            })
        
        return pd.DataFrame(waves)
    
    def compute_trends(self) -> pd.DataFrame:
        """Compute linear trends for all meso topics."""
        records = []
        x = np.arange(len(self.periods))
        
        for meso in self.meso_topics:
            y = self.matrix.loc[meso].values.astype(float)
            
            if len(x) >= 2 and np.std(y) > 0:
                slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
                r_squared = r_value ** 2
            else:
                slope = 0.0
                r_squared = 0.0
            
            if slope > 0.005:
                trend_direction = "increasing"
            elif slope < -0.005:
                trend_direction = "decreasing"
            else:
                trend_direction = "stable"
            
            records.append({
                "meso": meso,
                "slope": float(slope),
                "r_squared": float(r_squared),
                "trend_direction": trend_direction,
                "start_value": float(y[0]),
                "end_value": float(y[-1]),
                "total_change": float(y[-1] - y[0]),
            })
        
        return pd.DataFrame(records).sort_values("slope", ascending=False)
    
    def growth_rates(self) -> pd.DataFrame:
        """Compute growth rates between periods."""
        timeline = self.activity_timeline()
        
        records = []
        for i in range(1, len(timeline)):
            prev = timeline.iloc[i - 1]
            curr = timeline.iloc[i]
            
            if prev["mean_coverage"] > 0:
                coverage_growth = (curr["mean_coverage"] - prev["mean_coverage"]) / prev["mean_coverage"]
            else:
                coverage_growth = 1.0 if curr["mean_coverage"] > 0 else 0.0
            
            if prev["active_count"] > 0:
                activity_growth = (curr["active_count"] - prev["active_count"]) / prev["active_count"]
            else:
                activity_growth = 1.0 if curr["active_count"] > 0 else 0.0
            
            records.append({
                "period": curr["period"],
                "coverage_growth_rate": coverage_growth,
                "activity_growth_rate": activity_growth,
                "active_count": curr["active_count"],
                "mean_coverage": curr["mean_coverage"],
            })
        
        return pd.DataFrame(records)
    
    def aggregate_metrics(self) -> Dict[str, float]:
        """Compute aggregate temporal metrics."""
        pivots = self.detect_pivot_years()
        waves = self.detect_adoption_waves()
        trends = self.compute_trends()
        timeline = self.activity_timeline()
        
        return {
            "total_periods": len(self.periods),
            "pivot_years_expansion": int((pivots["pivot_type"] == "expansion").sum()),
            "pivot_years_contraction": int((pivots["pivot_type"] == "contraction").sum()),
            "adoption_waves": len(waves),
            "mesos_increasing": int((trends["trend_direction"] == "increasing").sum()),
            "mesos_decreasing": int((trends["trend_direction"] == "decreasing").sum()),
            "mesos_stable": int((trends["trend_direction"] == "stable").sum()),
            "initial_active_count": int(timeline.iloc[0]["active_count"]),
            "final_active_count": int(timeline.iloc[-1]["active_count"]),
            "initial_mean_coverage": float(timeline.iloc[0]["mean_coverage"]),
            "final_mean_coverage": float(timeline.iloc[-1]["mean_coverage"]),
            "max_active_count": int(timeline["active_count"].max()),
        }


# ═══════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════

def plot_pivot_years(
    pivots_df: pd.DataFrame,
    ct_label: str,
    output_path: Path,
):
    """Visualize pivot years timeline."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        row_heights=[0.6, 0.4],
        subplot_titles=("Active Meso Topics Over Time", "Period-to-Period Change"),
    )
    
    # Activity over time
    fig.add_trace(
        go.Scatter(
            x=pivots_df["period"],
            y=pivots_df["active_count"],
            mode="lines+markers",
            name="Active Count",
            line=dict(color="#2171b5", width=2),
            marker=dict(size=8),
        ),
        row=1, col=1
    )
    
    # Highlight pivots
    pivot_rows = pivots_df[pivots_df["is_pivot"]]
    for _, row in pivot_rows.iterrows():
        color = "#2ca02c" if row["pivot_type"] == "expansion" else "#d62728"
        fig.add_vline(
            x=row["period"],
            line_dash="dash",
            line_color=color,
            opacity=0.5,
            row=1, col=1
        )
    
    # Change bars
    colors = [
        "#2ca02c" if v > 0 else "#d62728" if v < 0 else "#999999"
        for v in pivots_df["activity_change"]
    ]
    
    fig.add_trace(
        go.Bar(
            x=pivots_df["period"],
            y=pivots_df["activity_change"],
            name="Change",
            marker_color=colors,
            hovertemplate="<b>%{x}</b><br>Change: %{y:+d}<extra></extra>",
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        title=dict(text=f"Pivot Years Analysis: {ct_label}", x=0.5),
        height=500,
        width=1000,
        showlegend=False,
    )
    
    fig.update_xaxes(title_text="Period", row=2, col=1)
    fig.update_yaxes(title_text="Active Mesos", row=1, col=1)
    fig.update_yaxes(title_text="Change", row=2, col=1)
    
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig


def plot_trend_distribution(
    trends_df: pd.DataFrame,
    ct_label: str,
    output_path: Path,
):
    """Histogram of trend slopes."""
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=trends_df["slope"],
        nbinsx=50,
        marker_color="#1f77b4",
        hovertemplate="Slope: %{x:.4f}<br>Count: %{y}<extra></extra>",
    ))
    
    # Add vertical line at 0
    fig.add_vline(x=0, line_dash="dash", line_color="red")
    
    fig.update_layout(
        title=dict(text=f"Trend Slope Distribution: {ct_label}", x=0.5),
        xaxis_title="Slope (coverage/period)",
        yaxis_title="Count",
        height=400,
        width=800,
    )
    
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Temporal Dynamics Analysis for CT")
    parser.add_argument("--matrix", required=True, help="Path to CT matrix CSV")
    parser.add_argument("--label", default="CT", help="CT label")
    parser.add_argument("--output", default="temporal_results", help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.05, help="Active threshold")
    parser.add_argument("--pivot-threshold", type=float, default=20.0, help="Pivot threshold %")
    parser.add_argument("--wave-min", type=int, default=3, help="Min entries for wave")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("TEMPORAL DYNAMICS ANALYSIS")
    print("=" * 70)
    
    # Load data
    print(f"\nLoading {args.matrix}...")
    matrix = pd.read_csv(args.matrix, index_col=0)
    print(f"  Shape: {matrix.shape}")
    print(f"  Period range: {matrix.columns[0]} to {matrix.columns[-1]}")
    
    # Run analysis
    print("\nAnalyzing temporal dynamics...")
    analyzer = TemporalDynamicsAnalyzer(
        matrix,
        ct_label=args.label,
        active_threshold=args.threshold,
        pivot_threshold_pct=args.pivot_threshold,
        wave_min_entries=args.wave_min,
    )
    
    # Metrics
    metrics = analyzer.aggregate_metrics()
    
    print(f"\n{'─' * 40}")
    print("SUMMARY")
    print(f"{'─' * 40}")
    print(f"  Total periods: {metrics['total_periods']}")
    print(f"  Expansion pivots: {metrics['pivot_years_expansion']}")
    print(f"  Contraction pivots: {metrics['pivot_years_contraction']}")
    print(f"  Adoption waves: {metrics['adoption_waves']}")
    print(f"  Initial → Final active: {metrics['initial_active_count']} → {metrics['final_active_count']}")
    print(f"  Mesos increasing: {metrics['mesos_increasing']}")
    print(f"  Mesos decreasing: {metrics['mesos_decreasing']}")
    print(f"  Mesos stable: {metrics['mesos_stable']}")
    
    # Save outputs
    print(f"\n{'─' * 40}")
    print("SAVING OUTPUTS")
    print(f"{'─' * 40}")
    
    # Pivot years
    pivots = analyzer.detect_pivot_years()
    path = output_dir / "pivot_years.csv"
    pivots.to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Waves
    waves = analyzer.detect_adoption_waves()
    path = output_dir / "adoption_waves.csv"
    waves.to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Trends
    trends = analyzer.compute_trends()
    path = output_dir / "trends.csv"
    trends.to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Timeline
    timeline = analyzer.activity_timeline()
    path = output_dir / "activity_timeline.csv"
    timeline.to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Growth rates
    growth = analyzer.growth_rates()
    path = output_dir / "growth_rates.csv"
    growth.to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Metrics
    path = output_dir / "aggregate_metrics.csv"
    pd.DataFrame([metrics]).to_csv(path, index=False)
    print(f"  ✓ {path}")
    
    # Visualizations
    print(f"\n{'─' * 40}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'─' * 40}")
    
    path = output_dir / "pivot_years.html"
    plot_pivot_years(pivots, args.label, path)
    print(f"  ✓ {path}")
    
    path = output_dir / "trend_distribution.html"
    plot_trend_distribution(trends, args.label, path)
    print(f"  ✓ {path}")
    
    print(f"\n{'=' * 70}")
    print("TEMPORAL DYNAMICS ANALYSIS COMPLETE")
    print(f"{'=' * 70}")
    print(f"\nAll outputs saved to: {output_dir.absolute()}/")
    
    # Show pivot years
    expansion_pivots = pivots[pivots["pivot_type"] == "expansion"]
    if not expansion_pivots.empty:
        print(f"\nExpansion Pivot Years:")
        for _, row in expansion_pivots.head(5).iterrows():
            print(f"  • {row['period']}: +{row['activity_change']} mesos ({row['activity_change_pct']:+.0f}%)")


if __name__ == "__main__":
    main()